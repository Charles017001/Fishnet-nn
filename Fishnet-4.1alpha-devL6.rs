use std::{
    cell::Cell,
    env,
    fs::{self, File},
    io::Read,
    path::Path,
    sync::{
        Arc,
        atomic::{AtomicBool, AtomicU64, Ordering},
        mpsc,
    },
    thread,
    time::{Instant, SystemTime, UNIX_EPOCH},
};

use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{ChessBucketsMirrored, SparseInputType, get_num_buckets},
        outputs::{MaterialCount, OutputBuckets},
    },
    nn::{
        InitSettings, Shape,
        optimiser::{AdamW, AdamWParams},
    },
    trainer::{
        save::SavedFormat,
        schedule::{TrainingSchedule, TrainingSteps, lr, wdl},
        settings::LocalSettings,
    },
    value::{
        ValueTrainerBuilder,
        loader::sfbinpack::{Color, MoveType, PieceType, SfBinpackLoader, TrainingDataEntry},
    },
};
use bullet_trainer::reader::DataReader;

// ============================================================================
// Architecture & Quantization Constants (strictly aligned with pre 4.1/nnue.hpp)
// ============================================================================
const HL_SIZE: usize = 1024;
const NUM_OUTPUT_BUCKETS: usize = 8;
const QA: i16 = 255;
const QB: i16 = 64;
const EVAL_SCALE: f32 = 400.0;
const EVAL_SCALE_I64: i64 = 400;
const MAX_ABS_SCORE: u16 = 3_000;

#[rustfmt::skip]
const BUCKET_LAYOUT: [usize; 32] = [
     0,  1,  2,  3,
     4,  5,  6,  7,
     8,  8,  9,  9,
    10, 10, 11, 11,
    12, 12, 13, 13,
    12, 12, 13, 13,
    14, 14, 15, 15,
    14, 14, 15, 15,
];

const NUM_INPUT_BUCKETS: usize = get_num_buckets(&BUCKET_LAYOUT);
const FT_INPUT_DIMS: usize = NUM_INPUT_BUCKETS * 768; // 12,288
const RAW_FILE_SIZE: usize =
    (FT_INPUT_DIMS * HL_SIZE + HL_SIZE + NUM_OUTPUT_BUCKETS * (2 * HL_SIZE) + NUM_OUTPUT_BUCKETS) * 2;
const PADDED_FILE_SIZE: usize = RAW_FILE_SIZE.div_ceil(64) * 64;

const _: () = assert!(NUM_INPUT_BUCKETS == 16);
const _: () = assert!(RAW_FILE_SIZE == 25_200_656);
const _: () = assert!(PADDED_FILE_SIZE == 25_200_704);

// BT4-tf13tune training mix on D:\BT4 (test80 x4 = 4 x 12.5 = 50 / UHO 30 / dfrc 17 / wrongIsRight 3 = 100%)
// Per-file min_pieces: 6 for vondele n5000 packs (skip anomalous B0 2-5pc),
// 2 for test80-2tb7p packs (clean Syzygy-backed B0 2-5pc endgames).
// sf-searchtree-n200k.00x are intentionally excluded (all-draw results, placeholder ply/move fields).
const DATASET_SPECS: &[(&str, f64, u32)] = &[
    (r"D:\BT4\test80-2024-03-mar-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 12.5, 2),
    (r"D:\BT4\test80-2024-04-apr-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 12.5, 2),
    (r"D:\BT4\test80-2024-05-may-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 12.5, 2),
    (r"D:\BT4\test80-2024-06-jun-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 12.5, 2),
    (r"D:\BT4\nodes5000pv2_UHO.relabel-BT4-tf13tune.binpack", 30.0, 6),
    (r"D:\BT4\dfrc_n5000.relabel-BT4-tf13tune.binpack", 17.0, 6),
    (r"D:\BT4\wrongIsRight_nodes5000pv2.relabel-BT4-tf13tune.binpack", 3.0, 6),
];

// Held-out validation pack (NOT part of DATASET_SPECS; never fed to the trainer).
// Bullet's built-in `test_set` is not implemented in this Bullet version, so validation is done offline
// by evaluating saved checkpoints on this file (same filters as training: |score| <= MAX_ABS_SCORE, ply >= 16, quiet).
const VALIDATION_SPEC: (&str, u32) = (r"D:\BT4\fishpack32.relabel-BT4-tf13tune.binpack", 6);

// 4 parity-check FENs (all guaranteed scale == 64 in SparkFish nnue.hpp)
const PARITY_FENS: &[(&str, &str)] = &[
    (
        "startpos",
        "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
    ),
    (
        "white_king_g1_mirrored",
        "2kr1b1r/ppp1qppp/2np1n2/4p3/2B1P3/2NP1N2/PPP2PPP/R1BQ1RK1 w - - 0 8",
    ),
    (
        "black_to_move",
        "r2q1rk1/pp2bppp/2np1n2/2p1p3/3PP3/2N1BN2/PPP1QPPP/2KR1B1R b - - 0 9",
    ),
    (
        "low_material_endgame_scale64",
        "8/1p3p2/2k1b3/3p4/3P4/2N1K3/1P3P2/2R2r2 w - - 0 35",
    ),
];

// ============================================================================
// Fast Thread-Local RNG & Stockfish Binpack Filter (with random-fen-skipping)
// ============================================================================

static SEED_COUNTER: AtomicU64 = AtomicU64::new(1);

thread_local! {
    static THREAD_RNG: Cell<u64> = const { Cell::new(0) };
}

#[inline]
fn next_thread_rand_u64() -> u64 {
    THREAD_RNG.with(|cell| {
        let mut x = cell.get();
        if x == 0 {
            let nanos = SystemTime::now()
                .duration_since(UNIX_EPOCH)
                .map(|d| d.as_nanos() as u64)
                .unwrap_or(0xCAFE_BABE_DEAD_BEEF);
            let tid = SEED_COUNTER.fetch_add(1, Ordering::Relaxed);
            x = nanos ^ tid.wrapping_mul(0x9E37_79B9_7F4A_7C15) ^ 0xA076_1D64_78BD_642F;
            if x == 0 {
                x = 0x5A17_9F3C_2B4E_1D67;
            }
        }
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        cell.set(x);
        x
    })
}

#[inline]
fn entry_piece_count(entry: &TrainingDataEntry) -> u32 {
    (entry.pos.pieces_bb(Color::White).bits() | entry.pos.pieces_bb(Color::Black).bits())
        .count_ones()
}

fn sf_base_filter(entry: &TrainingDataEntry, min_pieces: u32) -> bool {
    entry.ply >= 16
        && entry.score.unsigned_abs() <= MAX_ABS_SCORE
        && (min_pieces <= 2 || entry_piece_count(entry) >= min_pieces)
        && entry.mv.mtype() == MoveType::Normal
        && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
        && !entry.pos.is_checked(entry.pos.side_to_move())
}

/// Filter matching nnue-pytorch `--random-fen-skipping K`:
/// keeps each quiet non-check position independently with probability 1 / (K + 1).
/// Running the cheap RNG skip before `is_checked()` is mathematically identical
/// while cutting attack-ray check work by (K + 1)x.
fn make_sf_filter(
    random_skip: usize,
) -> impl Fn(&TrainingDataEntry) -> bool + Clone + Send + Sync + 'static {
    let denom = (random_skip + 1) as u64;
    move |entry: &TrainingDataEntry| -> bool {
        if entry.ply < 16
            || entry.score.unsigned_abs() > MAX_ABS_SCORE
            || entry.mv.mtype() != MoveType::Normal
            || entry.pos.piece_at(entry.mv.to()).piece_type() != PieceType::None
        {
            return false;
        }
        if denom > 1 && (next_thread_rand_u64() % denom) != 0 {
            return false;
        }
        !entry.pos.is_checked(entry.pos.side_to_move())
    }
}

fn is_complete_binpack(path: &str) -> bool {
    let p = Path::new(path);
    let Ok(meta) = fs::metadata(p) else {
        return false;
    };
    if !meta.is_file() || meta.len() < 16 {
        return false;
    }

    // Skip files that have active partial-download sidecar markers
    for suffix in [".part", ".aria2", ".crdownload", ".tmp", ".downloading"] {
        if Path::new(&format!("{path}{suffix}")).exists() {
            return false;
        }
    }

    let Ok(mut f) = File::open(p) else {
        return false;
    };
    let mut magic = [0u8; 4];
    if f.read_exact(&mut magic).is_err() {
        return false;
    }
    &magic == b"BINP"
}

// ============================================================================
// Weighted Multi-Source DataReader<ChessBoard>
// ============================================================================

#[derive(Clone)]
struct WeightedSource {
    path: String,
    weight: f64,
    min_pieces: u32,
    buffer_size_mb: usize,
    threads: usize,
}

#[derive(Clone)]
pub struct WeightedBinpackLoader<T: Fn(&TrainingDataEntry) -> bool> {
    sources: Vec<WeightedSource>,
    mixed_chunk_size: usize,
    filter: T,
}

impl<T: Fn(&TrainingDataEntry) -> bool> WeightedBinpackLoader<T> {
    pub fn from_available(
        specs: &[(&str, f64, u32)],
        total_buffer_mb: usize,
        total_decode_threads: usize,
        mixed_chunk_size: usize,
        filter: T,
    ) -> Self {
        let mut active: Vec<(&str, f64, u32)> = Vec::new();
        for &(path, weight, min_pieces) in specs {
            if is_complete_binpack(path) {
                active.push((path, weight, min_pieces));
            } else {
                println!("[WeightedBinpackLoader] Skipping missing/incomplete binpack: {path}");
            }
        }
        assert!(
            !active.is_empty(),
            "No complete .binpack files found in DATASET_SPECS!"
        );

        let weight_sum: f64 = active.iter().map(|(_, w, _)| *w).sum();
        assert!(weight_sum > 0.0);

        let n = active.len();
        let mut thread_alloc = vec![1usize; n];
        if total_decode_threads > n {
            let extra = total_decode_threads - n;
            let mut assigned = 0usize;
            for (i, (_, w, _)) in active.iter().enumerate() {
                let add = ((extra as f64) * (*w / weight_sum)).floor() as usize;
                thread_alloc[i] += add;
                assigned += add;
            }
            // Give remainder threads to highest-weight sources
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| active[b].1.partial_cmp(&active[a].1).unwrap());
            for k in 0..(extra - assigned) {
                thread_alloc[order[k % n]] += 1;
            }
        }

        let mut sources = Vec::with_capacity(n);
        println!("[WeightedBinpackLoader] Active sources ({n}):");
        for (i, &(path, w, min_pieces)) in active.iter().enumerate() {
            let norm = w / weight_sum;
            let buf_mb = ((total_buffer_mb as f64) * norm).round().max(16.0) as usize;
            let threads = thread_alloc[i];
            println!(
                "  - {:<72} ratio={:5.2}%  min_pieces>={}  buf={:>4} MB  decode_threads={}",
                path,
                norm * 100.0,
                min_pieces,
                buf_mb,
                threads
            );
            sources.push(WeightedSource {
                path: path.to_string(),
                weight: norm,
                min_pieces,
                buffer_size_mb: buf_mb,
                threads,
            });
        }

        Self {
            sources,
            mixed_chunk_size: mixed_chunk_size.max(16_384),
            filter,
        }
    }
}

struct XorShift64(u64);

impl XorShift64 {
    fn next_u64(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn shuffle<T>(&mut self, data: &mut [T]) {
        for i in (1..data.len()).rev() {
            let j = (self.next_u64() as usize) % (i + 1);
            data.swap(i, j);
        }
    }
}

impl<T> DataReader<ChessBoard> for WeightedBinpackLoader<T>
where
    T: Fn(&TrainingDataEntry) -> bool + Clone + Send + Sync + 'static,
{
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip_count: usize, mut f: F) {
        let n = self.sources.len();
        let stop_flag = Arc::new(AtomicBool::new(false));
        let mut receivers = Vec::with_capacity(n);

        // Compute exact stratified quota per mixed chunk
        let mut quotas = vec![0usize; n];
        let mut quota_sum = 0usize;
        for (i, src) in self.sources.iter().enumerate() {
            let q = ((self.mixed_chunk_size as f64) * src.weight).floor() as usize;
            quotas[i] = q;
            quota_sum += q;
        }
        if quota_sum < self.mixed_chunk_size {
            quotas[0] += self.mixed_chunk_size - quota_sum;
        }

        for src in &self.sources {
            // Bounded capacity=1 keeps double-buffering active while capping peak RAM to ~1.5x total_buffer_mb
            let (tx, rx) = mpsc::sync_channel::<Vec<ChessBoard>>(1);
            let base_filter = self.filter.clone();
            let min_pieces = src.min_pieces;
            let src_filter = move |entry: &TrainingDataEntry| -> bool {
                if min_pieces > 2 && entry_piece_count(entry) < min_pieces {
                    return false;
                }
                base_filter(entry)
            };
            let loader = SfBinpackLoader::new(
                &src.path,
                src.buffer_size_mb,
                src.threads,
                src_filter,
            );
            let stop = Arc::clone(&stop_flag);
            thread::spawn(move || {
                loader.read_chunks(0, |chunk| {
                    if stop.load(Ordering::Relaxed) {
                        return true;
                    }
                    tx.send(chunk.to_vec()).is_err()
                });
            });
            receivers.push(rx);
        }

        struct SourceCursor {
            rx: mpsc::Receiver<Vec<ChessBoard>>,
            buf: Vec<ChessBoard>,
            pos: usize,
        }

        impl SourceCursor {
            fn take_into(&mut self, dst: &mut Vec<ChessBoard>, mut count: usize) -> bool {
                while count > 0 {
                    if self.pos >= self.buf.len() {
                        match self.rx.recv() {
                            Ok(next) => {
                                self.buf = next;
                                self.pos = 0;
                            }
                            Err(_) => return false,
                        }
                    }
                    let avail = self.buf.len() - self.pos;
                    let take = avail.min(count);
                    dst.extend_from_slice(&self.buf[self.pos..self.pos + take]);
                    self.pos += take;
                    count -= take;
                }
                true
            }
        }

        let mut cursors: Vec<SourceCursor> = receivers
            .into_iter()
            .map(|rx| SourceCursor { rx, buf: Vec::new(), pos: 0 })
            .collect();

        let seed = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .map(|d| d.as_nanos() as u64)
            .unwrap_or(0x5A17_9F3C_2B4E_1D67)
            ^ 0x5A17_9F3C_2B4E_1D67;
        let mut rng = XorShift64(if seed == 0 { 1 } else { seed });
        let mut mixed = Vec::with_capacity(self.mixed_chunk_size);

        loop {
            mixed.clear();
            let mut ok = true;
            for (cursor, &quota) in cursors.iter_mut().zip(&quotas) {
                if !cursor.take_into(&mut mixed, quota) {
                    ok = false;
                    break;
                }
            }
            if !ok {
                break;
            }

            rng.shuffle(&mut mixed);
            if f(&mixed) {
                stop_flag.store(true, Ordering::Relaxed);
                break;
            }
        }

        drop(cursors);
    }
}

// ============================================================================
// Quantized Bullet 1.0 CPU Forward Inference (for exact C++ parity check)
// ============================================================================

struct QuantisedNet {
    ft_weights: Vec<i16>,  // [12288 * 1024]
    ft_biases: Vec<i16>,   // [1024]
    out_weights: Vec<i16>, // [8 * 2048]
    out_biases: Vec<i16>,  // [8]
}

impl QuantisedNet {
    fn load(path: &str) -> Self {
        let bytes = fs::read(path).expect("Failed to read quantised.bin");
        assert!(
            bytes.len() == RAW_FILE_SIZE || bytes.len() == PADDED_FILE_SIZE,
            "Unexpected quantised.bin size: {} (expected {} or {})",
            bytes.len(),
            RAW_FILE_SIZE,
            PADDED_FILE_SIZE
        );

        let mut offset = 0usize;
        let mut read_i16_vec = |count: usize| -> Vec<i16> {
            let byte_len = count * 2;
            let slice = &bytes[offset..offset + byte_len];
            offset += byte_len;
            slice
                .chunks_exact(2)
                .map(|c| i16::from_le_bytes([c[0], c[1]]))
                .collect()
        };

        let ft_weights = read_i16_vec(FT_INPUT_DIMS * HL_SIZE);
        let ft_biases = read_i16_vec(HL_SIZE);
        let out_weights = read_i16_vec(NUM_OUTPUT_BUCKETS * 2 * HL_SIZE);
        let out_biases = read_i16_vec(NUM_OUTPUT_BUCKETS);
        assert_eq!(offset, RAW_FILE_SIZE);

        Self {
            ft_weights,
            ft_biases,
            out_weights,
            out_biases,
        }
    }

    fn eval_fen(&self, fen: &str) -> (i32, usize, i16) {
        let pos: ChessBoard = format!("{fen} | 0 | 0.0")
            .parse()
            .expect("Failed to parse FEN into ChessBoard");
        let input = ChessBucketsMirrored::new(BUCKET_LAYOUT);
        let out_bucket = usize::from(MaterialCount::<NUM_OUTPUT_BUCKETS>.bucket(&pos));

        let mut stm_acc = self.ft_biases.clone();
        let mut ntm_acc = self.ft_biases.clone();

        input.map_features(&pos, |stm_feat, ntm_feat| {
            let stm_row = &self.ft_weights[stm_feat * HL_SIZE..(stm_feat + 1) * HL_SIZE];
            let ntm_row = &self.ft_weights[ntm_feat * HL_SIZE..(ntm_feat + 1) * HL_SIZE];
            for i in 0..HL_SIZE {
                stm_acc[i] = stm_acc[i].wrapping_add(stm_row[i]);
                ntm_acc[i] = ntm_acc[i].wrapping_add(ntm_row[i]);
            }
        });

        let w_base = out_bucket * (2 * HL_SIZE);
        let stm_w = &self.out_weights[w_base..w_base + HL_SIZE];
        let ntm_w = &self.out_weights[w_base + HL_SIZE..w_base + 2 * HL_SIZE];

        let mut max_abs_w: i16 = 0;
        let mut sum: i64 = 0;
        for i in 0..HL_SIZE {
            let u = i64::from(stm_acc[i].clamp(0, QA));
            let t = i64::from(ntm_acc[i].clamp(0, QA));
            max_abs_w = max_abs_w.max(stm_w[i].abs()).max(ntm_w[i].abs());
            sum += u * u * i64::from(stm_w[i]);
            sum += t * t * i64::from(ntm_w[i]);
        }

        let qa = i64::from(QA);
        let qb = i64::from(QB);
        let cp = (((sum / qa) + i64::from(self.out_biases[out_bucket])) * EVAL_SCALE_I64) / (qa * qb);
        (cp as i32, out_bucket, max_abs_w)
    }
}

fn check_binpacks_preflight() {
    use sfbinpack::{ChunkReader, read_chunk_into};
    use std::io::BufReader;

    println!("=== Preflight check on first chunk of each BT4 binpack (train mix + validation) ===");
    let weight_total: f64 = DATASET_SPECS.iter().map(|s| s.1).sum();
    println!("  Train mix weight total = {weight_total:.1}% ({} files); validation (held-out): {}", DATASET_SPECS.len(), VALIDATION_SPEC.0);
    let mut all_specs: Vec<(&str, f64, u32)> = DATASET_SPECS.to_vec();
    all_specs.push((VALIDATION_SPEC.0, 0.0, VALIDATION_SPEC.1));
    for &(path, weight, min_pieces) in &all_specs {
        if !is_complete_binpack(path) {
            println!("  [SKIP] {path} (missing or incomplete)");
            continue;
        }
        let mut reader = BufReader::new(File::open(path).unwrap());
        let mut chunk = Vec::new();
        let has_chunk = read_chunk_into(&mut reader, &mut chunk).unwrap();
        let mut total = 0usize;
        let mut kept = 0usize;
        if has_chunk {
            let mut cr = ChunkReader::default();
            while cr.has_next(&chunk) {
                let entry = cr.next(&chunk);
                total += 1;
                if sf_base_filter(&entry, min_pieces) {
                    kept += 1;
                }
            }
        }
        let pct = if total > 0 { 100.0 * (kept as f64) / (total as f64) } else { 0.0 };
        println!(
            "  [OK] {:<72} weight={:4.1}%  min_pieces>={}  chunk0_entries={:<6} kept={:<6} ({:5.1}%)",
            path, weight, min_pieces, total, kept, pct
        );
    }
}

fn infer_next_superbatch(checkpoint_dir: &str) -> Option<usize> {
    let trimmed = checkpoint_dir.trim_end_matches(['\\', '/']);
    let name = Path::new(trimmed).file_name()?.to_str()?;
    let suffix = name.rsplit('-').next()?;
    let sb: usize = suffix.parse().ok()?;
    Some(sb + 1)
}

fn arg_val<'a>(args: &'a [String], flag: &str) -> Option<&'a str> {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .map(String::as_str)
}

fn main() {
    let args: Vec<String> = env::args().collect();

    if args.iter().any(|a| a == "--check-binpacks") {
        check_binpacks_preflight();
        return;
    }

    if let Some(qpath) = arg_val(&args, "--eval-only") {
        let net = QuantisedNet::load(qpath);
        let file_len = fs::metadata(qpath).unwrap().len();
        println!("Loaded {qpath} ({file_len} bytes)");
        for &(name, fen) in PARITY_FENS {
            let (cp, ob, max_w) = net.eval_fen(fen);
            println!("  {name:<30} | ob={ob} | max_|l1w|={max_w:<3} | bullet_quant_cp={cp:<6} | FEN={fen}");
        }
        return;
    }

    let smoke_mode = args.iter().any(|a| a == "--smoke");

    let resume_path: Option<String> = arg_val(&args, "--resume").map(str::to_string);

    let net_id: String = arg_val(&args, "--net-id")
        .map(str::to_string)
        .unwrap_or_else(|| {
            if smoke_mode {
                "smoke_test".to_string()
            } else {
                "sparkfish_1024".to_string()
            }
        });

    let batches_per_superbatch: usize = arg_val(&args, "--batches")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 1536 } else { 6104 });

    let superbatches: usize = arg_val(&args, "--superbatches")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 2 } else { 180 });

    let start_superbatch: usize = arg_val(&args, "--start-superbatch")
        .and_then(|s| s.parse().ok())
        .unwrap_or_else(|| {
            resume_path
                .as_deref()
                .and_then(infer_next_superbatch)
                .unwrap_or(1)
        });

    assert!(
        start_superbatch >= 1 && start_superbatch <= superbatches,
        "Invalid superbatch range: start={start_superbatch}, end={superbatches}"
    );

    let save_rate: usize = arg_val(&args, "--save-rate")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { superbatches } else { 20 });

    let decode_threads: usize = arg_val(&args, "--decode-threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(12);

    let map_threads: usize = arg_val(&args, "--map-threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);

    let total_buffer_mb: usize = arg_val(&args, "--buffer-mb")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 1024 } else { 8192 });

    let random_skip: usize = arg_val(&args, "--random-skip")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);

    // Bullet WDL = weight on game outcome (result); 0.2 matches nnue-pytorch `--lambda 0.8` (80% score + 20% result).
    let wdl_proportion: f32 = arg_val(&args, "--wdl")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.2);

    let initial_lr: f32 = arg_val(&args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.001);

    let final_lr: f32 = arg_val(&args, "--final-lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1e-6);

    let lr_final_superbatch: usize = arg_val(&args, "--lr-max-sb")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 180 } else { superbatches });

    let run_sbs = superbatches - start_superbatch + 1;

    println!("=== SparkFish-4.1 Bullet 1.0 Trainer ===");
    println!(
        "Mode: {} | NetID: {} | Arch: (768x{}hm + 768f) -> {} (SCReLU) x 2 -> 1x{}",
        if smoke_mode { "SMOKE TEST" } else { "FULL TRAINING" },
        net_id,
        NUM_INPUT_BUCKETS,
        HL_SIZE,
        NUM_OUTPUT_BUCKETS
    );
    println!(
        "Quant: QA={QA}, QB={QB}, eval_scale={EVAL_SCALE}, raw={RAW_FILE_SIZE} B, padded={PADDED_FILE_SIZE} B"
    );
    println!(
        "Config: SB {start_superbatch}..={superbatches} ({run_sbs} SBs x {batches_per_superbatch} batches x 16384 = {} pos)",
        run_sbs * batches_per_superbatch * 16_384
    );
    println!(
        "Hyper: wdl={wdl_proportion:.3} (score_weight={:.3}, nnue-pytorch lambda={:.3}) | lr={initial_lr} -> {final_lr} (cosine T={lr_final_superbatch}) | save_rate={save_rate}",
        1.0 - wdl_proportion,
        1.0 - wdl_proportion
    );
    println!(
        "Loader: total_buffer={total_buffer_mb} MB | max_|score|<={MAX_ABS_SCORE} | random_skip={random_skip} (keep {:.2}%) | decode_threads={decode_threads} | map_threads={map_threads}",
        100.0 / ((random_skip + 1) as f64)
    );

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(ChessBucketsMirrored::new(BUCKET_LAYOUT))
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(|store, weights| {
                    let factoriser = store.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
                    weights.into_iter().zip(factoriser).map(|(a, b)| a + b).collect()
                })
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i16>(QB).transpose(),
            SavedFormat::id("l1b").round().quantise::<i16>(QA * QB),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            // 768-feature shared factoriser
            let l0f = builder.new_weights("l0f", Shape::new(HL_SIZE, 768), InitSettings::Zeroed);
            let expanded_factoriser = l0f.repeat(NUM_INPUT_BUCKETS);

            // 16 horizontally mirrored king buckets -> 1024 hidden layer
            let mut l0 = builder.new_affine("l0", 768 * NUM_INPUT_BUCKETS, HL_SIZE);
            l0.weights = l0.weights + expanded_factoriser;

            // 8 material output buckets
            let l1 = builder.new_affine("l1", 2 * HL_SIZE, NUM_OUTPUT_BUCKETS);

            let stm_hidden = l0.forward(stm_inputs).screlu();
            let ntm_hidden = l0.forward(ntm_inputs).screlu();
            let hidden_layer = stm_hidden.concat(ntm_hidden);
            l1.forward(hidden_layer).select(output_buckets)
        });

    // Preserve default Bullet AdamW clipping [-1.98, 1.98] on l1w/l0b/l1b (critical for AVX2 i16 mullo safety),
    // and clip l0w/l0f to [-0.99, 0.99] so merged (l0w + l0f) also stays within [-1.98, 1.98].
    let factorised_clip = AdamWParams {
        min_weight: -0.99,
        max_weight: 0.99,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", factorised_clip);
    trainer.optimiser.set_params_for_weight("l0f", factorised_clip);

    if let Some(ref ckpt) = resume_path {
        println!("[Resume] Loading weights + AdamW state from: {ckpt}");
        trainer.load_from_checkpoint(ckpt);
        println!("[Resume] Checkpoint loaded successfully; continuing at superbatch {start_superbatch}.");
    }

    let out_dir = r"D:\Bullet\checkpoints";
    fs::create_dir_all(out_dir).expect("Failed to create checkpoints directory on D:\\");

    let schedule = TrainingSchedule {
        net_id: net_id.clone(),
        eval_scale: EVAL_SCALE,
        steps: TrainingSteps {
            batch_size: 16_384,
            batches_per_superbatch,
            start_superbatch,
            end_superbatch: superbatches,
        },
        wdl_scheduler: wdl::ConstantWDL { value: wdl_proportion },
        lr_scheduler: lr::CosineDecayLR {
            initial_lr,
            final_lr,
            final_superbatch: lr_final_superbatch,
        },
        save_rate,
    };

    let settings = LocalSettings {
        threads: map_threads,
        test_set: None,
        output_directory: out_dir,
        batch_queue_size: 32,
    };

    let dataloader = WeightedBinpackLoader::from_available(
        DATASET_SPECS,
        total_buffer_mb,
        decode_threads,
        65_536,
        make_sf_filter(random_skip),
    );

    println!(
        "[Info] Filling initial shuffle buffers (total {total_buffer_mb} MB) before batch 1..."
    );
    let t0 = Instant::now();
    trainer.run(&schedule, &settings, &dataloader);
    let elapsed = t0.elapsed().as_secs_f64();
    let total_pos = (run_sbs * batches_per_superbatch * 16_384) as f64;
    println!(
        "\n=== Training Complete: {:.2}s | Avg Throughput: {:.0} pos/s ===",
        elapsed,
        total_pos / elapsed
    );

    if smoke_mode {
        let smoke_dir = r"D:\Bullet\checkpoints\smoke_test";
        fs::create_dir_all(smoke_dir).expect("Failed to create smoke_test directory");
        trainer.save_to_checkpoint(smoke_dir);
        let qpath = format!(r"{smoke_dir}\quantised.bin");
        let qlen = fs::metadata(&qpath).expect("Missing quantised.bin").len();
        println!("Exported smoke test checkpoint to {smoke_dir}");
        println!("quantised.bin size = {qlen} bytes");

        let net = QuantisedNet::load(&qpath);
        let (l0w_merged, l0b_f32, l1w_raw, l1b_f32) = {
            let cpu_w = trainer.optimiser.cpu_weights().unwrap();
            let l0f_rep = cpu_w.get("l0f").values.f32().repeat(NUM_INPUT_BUCKETS);
            let l0w_merged: Vec<f32> = cpu_w
                .get("l0w")
                .values
                .f32()
                .iter()
                .zip(l0f_rep)
                .map(|(&a, b)| a + b)
                .collect();
            let l0b_f32 = cpu_w.get("l0b").values.f32().to_vec();
            let l1w_raw = cpu_w.get("l1w").values.f32().to_vec(); // col-major (8 x 2048)
            let l1b_f32 = cpu_w.get("l1b").values.f32().to_vec();
            (l0w_merged, l0b_f32, l1w_raw, l1b_f32)
        };
        let input_enc = ChessBucketsMirrored::new(BUCKET_LAYOUT);

        println!("\n=== Bullet End-to-End Parity Reference (GPU f32 vs CPU f32 vs Quantised i16) ===");
        for &(name, fen) in PARITY_FENS {
            let f32_gpu_cp = trainer.eval(fen) * EVAL_SCALE;
            let pos: ChessBoard = format!("{fen} | 0 | 0.0").parse().unwrap();
            let ob = usize::from(MaterialCount::<NUM_OUTPUT_BUCKETS>.bucket(&pos));
            let mut stm_f = l0b_f32.to_vec();
            let mut ntm_f = l0b_f32.to_vec();
            input_enc.map_features(&pos, |sf, nf| {
                for i in 0..HL_SIZE {
                    stm_f[i] += l0w_merged[sf * HL_SIZE + i];
                    ntm_f[i] += l0w_merged[nf * HL_SIZE + i];
                }
            });
            let mut f_sum = l1b_f32[ob];
            for i in 0..HL_SIZE {
                let u = stm_f[i].clamp(0.0, 1.0);
                let t = ntm_f[i].clamp(0.0, 1.0);
                f_sum += u * u * l1w_raw[NUM_OUTPUT_BUCKETS * i + ob];
                f_sum += t * t * l1w_raw[NUM_OUTPUT_BUCKETS * (HL_SIZE + i) + ob];
            }
            let f32_cpu_cp = f_sum * EVAL_SCALE;
            let (q_cp, _, max_w) = net.eval_fen(fen);
            println!(
                "  {name:<30} | ob={ob} | max_|l1w|={max_w:<3} | gpu_f32={f32_gpu_cp:8.2} | cpu_f32={f32_cpu_cp:8.2} | bullet_quant_cp={q_cp:<6} | FEN={fen}"
            );
        }
    }
}
