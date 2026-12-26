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
        inputs::{Chess768, Factorised, Factorises, SparseInputType, get_num_buckets},
        outputs::MaterialCount,
    },
    nn::optimiser::{AdamW, AdamWParams},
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
// Architecture & Quantization Constants (SparkFish 4.2 Deep Threats v2 — Scheme B)
// (768x16hm + 23,296 Threats) -> (1024 -> 512 Pairwise) x 2 -> L2(16, SCReLU) -> L3(32, SCReLU)
// -> Concat(L2[16], L3[32]) -> 1 (x 8 Output Buckets)
// ============================================================================
const HL_SIZE: usize = 1024;
const L1_IN: usize = HL_SIZE; // Pairwise: (1024 / 2) * 2 = 1024
const L2_SIZE: usize = 16;
const L3_SIZE: usize = 32;
const OUT_IN: usize = L2_SIZE + L3_SIZE; // 48 (Scheme B: Concat(L2, L3))
const NUM_OUTPUT_BUCKETS: usize = 8;
const QA: i16 = 255;
const FT_SHIFT: u32 = 9; // (255 * 255) >> 9 = 127 (fits in signed-safe uint8 [0..127])
const Q1: i16 = 64;      // L1 (1024 -> 16) int8 weight quantisation factor
const EVAL_SCALE: f32 = 400.0;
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
const PSQ_INPUT_DIMS: usize = NUM_INPUT_BUCKETS * 768; // 12,288
const NUM_SLIDER_RAYS: usize = 2_912;                  // Q: 1456 + R: 896 + B: 560
const NUM_THREAT_TARGETS: usize = 4;                   // Q, R, B, N
const NUM_THREAT_DIRS: usize = 2;                      // 0: friendly->enemy, 1: enemy->friendly
const THREAT_INPUT_DIMS: usize = NUM_SLIDER_RAYS * NUM_THREAT_TARGETS * NUM_THREAT_DIRS; // 23,296
const FT_INPUT_DIMS: usize = PSQ_INPUT_DIMS + THREAT_INPUT_DIMS; // 35,584

// Exact binary layout (little-endian, naturally 64-byte aligned):
//   l0w: FT_INPUT_DIMS * HL_SIZE * i16  (72,876,032 B)
//   l0b: HL_SIZE * i16                  (     2,048 B)
//   l1w: 8 * 16 * 1024 * i8             (   131,072 B)  [bucket*16 + out][in]
//   l1b: 8 * 16 * f32                   (       512 B)  [bucket*16 + out]
//   l2w: 8 * 32 * 16 * f32              (    16,384 B)  [bucket*32 + out][in]
//   l2b: 8 * 32 * f32                   (     1,024 B)  [bucket*32 + out]
//   l3w: 8 * 48 * f32                   (     1,536 B)  [bucket][in]
//   l3b: 8 * f32                        (        32 B)  [bucket]
const RAW_FILE_SIZE: usize = FT_INPUT_DIMS * HL_SIZE * 2
    + HL_SIZE * 2
    + NUM_OUTPUT_BUCKETS * L2_SIZE * L1_IN
    + NUM_OUTPUT_BUCKETS * L2_SIZE * 4
    + NUM_OUTPUT_BUCKETS * L3_SIZE * L2_SIZE * 4
    + NUM_OUTPUT_BUCKETS * L3_SIZE * 4
    + NUM_OUTPUT_BUCKETS * OUT_IN * 4
    + NUM_OUTPUT_BUCKETS * 4;
const PADDED_FILE_SIZE: usize = RAW_FILE_SIZE.div_ceil(64) * 64;

const _: () = assert!(NUM_INPUT_BUCKETS == 16);
const _: () = assert!(PSQ_INPUT_DIMS == 12_288);
const _: () = assert!(THREAT_INPUT_DIMS == 23_296);
const _: () = assert!(FT_INPUT_DIMS == 35_584);
const _: () = assert!(RAW_FILE_SIZE == 73_028_640);
const _: () = assert!(PADDED_FILE_SIZE == 73_028_672);

// ============================================================================
// Compile-Time {Q, R, B} Slider Threat Ray Table (bit-exact match with C++ nnue.hpp)
// ============================================================================

struct SliderRayTable {
    empty_mask: [[u64; 64]; 3],
    ray_offset: [[u16; 64]; 3],
    total_rays: u16,
}

const fn build_slider_ray_table() -> SliderRayTable {
    let mut empty_mask = [[0u64; 64]; 3];
    let mut ray_offset = [[0u16; 64]; 3];
    let mut offset: u16 = 0;

    let mut att = 0usize;
    while att < 3 {
        let do_orth = att == 0 || att == 1; // Queen, Rook
        let do_diag = att == 0 || att == 2; // Queen, Bishop
        let mut from = 0usize;
        while from < 64 {
            let fr = (from >> 3) as i32;
            let ff = (from & 7) as i32;
            let mut mask = 0u64;
            let mut to = 0usize;
            while to < 64 {
                if from != to {
                    let tr = (to >> 3) as i32;
                    let tf = (to & 7) as i32;
                    let dr = tr - fr;
                    let df = tf - ff;
                    let orth = dr == 0 || df == 0;
                    let diag = dr == df || dr == -df;
                    if (do_orth && orth) || (do_diag && diag) {
                        mask |= 1u64 << to;
                    }
                }
                to += 1;
            }
            empty_mask[att][from] = mask;
            ray_offset[att][from] = offset;
            offset += mask.count_ones() as u16;
            from += 1;
        }
        att += 1;
    }

    SliderRayTable {
        empty_mask,
        ray_offset,
        total_rays: offset,
    }
}

const SLIDER_RAYS: SliderRayTable = build_slider_ray_table();
const _: () = assert!(SLIDER_RAYS.total_rays as usize == NUM_SLIDER_RAYS);
const _: () = assert!(SLIDER_RAYS.ray_offset[1][0] == 1456);
const _: () = assert!(SLIDER_RAYS.ray_offset[2][0] == 1456 + 896);

#[inline]
fn slider_ray_id(att_slot: usize, rel_from: usize, rel_to: usize) -> usize {
    let mask = SLIDER_RAYS.empty_mask[att_slot][rel_from];
    debug_assert!((mask & (1u64 << rel_to)) != 0);
    let below = (1u64 << rel_to) - 1;
    (SLIDER_RAYS.ray_offset[att_slot][rel_from] as usize) + (mask & below).count_ones() as usize
}

/// Canonical attacker slot: Queen(4)->0, Rook(3)->1, Bishop(2)->2
#[inline]
fn attacker_slot(pt: usize) -> Option<usize> {
    match pt {
        4 => Some(0), // Queen
        3 => Some(1), // Rook
        2 => Some(2), // Bishop
        _ => None,
    }
}

/// Canonical target slot: Queen(4)->0, Rook(3)->1, Bishop(2)->2, Knight(1)->3
#[inline]
fn target_slot(pt: usize) -> Option<usize> {
    match pt {
        4 => Some(0), // Queen
        3 => Some(1), // Rook
        2 => Some(2), // Bishop
        1 => Some(3), // Knight
        _ => None,
    }
}

/// Exact slider attacks on an occupied bitboard (branch-light ray walk per direction)
#[inline]
fn slider_attacks(att_slot: usize, sq: usize, occ: u64) -> u64 {
    const ORTH_DIRS: [(i32, i32); 4] = [(1, 0), (-1, 0), (0, 1), (0, -1)];
    const DIAG_DIRS: [(i32, i32); 4] = [(1, 1), (1, -1), (-1, 1), (-1, -1)];

    let r0 = (sq >> 3) as i32;
    let f0 = (sq & 7) as i32;
    let mut att = 0u64;

    let mut trace = |dirs: &[(i32, i32); 4]| {
        for &(dr, df) in dirs {
            let mut r = r0 + dr;
            let mut f = f0 + df;
            while (0..8).contains(&r) && (0..8).contains(&f) {
                let bit = 1u64 << ((r as usize) * 8 + (f as usize));
                att |= bit;
                if (occ & bit) != 0 {
                    break;
                }
                r += dr;
                f += df;
            }
        }
    };

    if att_slot == 0 || att_slot == 1 {
        trace(&ORTH_DIRS);
    }
    if att_slot == 0 || att_slot == 2 {
        trace(&DIAG_DIRS);
    }
    att
}

// ============================================================================
// Custom Bullet SparseInputType: PSQ (768x16hm) + Slider Threats (23,296) = 35,584
// ============================================================================

#[derive(Clone, Copy, Debug)]
pub struct SparkFishThreatsInput {
    buckets: [usize; 64],
    num_buckets: usize,
}

impl Default for SparkFishThreatsInput {
    fn default() -> Self {
        Self::new(BUCKET_LAYOUT)
    }
}

impl SparkFishThreatsInput {
    pub fn new(buckets: [usize; 32]) -> Self {
        let num_buckets = get_num_buckets(&buckets);
        let mut expanded = [0usize; 64];
        for (idx, elem) in expanded.iter_mut().enumerate() {
            *elem = buckets[(idx / 8) * 4 + [0, 1, 2, 3, 3, 2, 1, 0][idx % 8]];
        }
        Self {
            buckets: expanded,
            num_buckets,
        }
    }
}

impl SparseInputType for SparkFishThreatsInput {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        768 * self.num_buckets + THREAT_INPUT_DIMS
    }

    fn max_active(&self) -> usize {
        96
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let get = |ksq: u8| {
            (
                if ksq % 8 > 3 { 7usize } else { 0usize },
                768 * self.buckets[usize::from(ksq)],
            )
        };
        let (stm_flip, stm_bucket) = get(pos.our_ksq());
        let (ntm_flip, ntm_bucket) = get(pos.opp_ksq());

        let mut occ = 0u64;
        let mut sliders = [[0u64; 3]; 2];
        let mut targets = [0u64; 2];
        let mut pt_on_sq = [255u8; 64];

        // 1. PSQ pass [0..12287] + collect STM-perspective board bitboards
        for (piece, square) in pos.into_iter() {
            let c = usize::from(piece & 8 > 0); // 0 = STM, 1 = NTM
            let pt = usize::from(piece & 7);    // 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
            let sq = usize::from(square);

            let stm_psq = stm_bucket + [0, 384][c] + 64 * pt + (sq ^ stm_flip);
            let ntm_psq = ntm_bucket + [384, 0][c] + 64 * pt + ((sq ^ 56) ^ ntm_flip);
            f(stm_psq, ntm_psq);

            let bit = 1u64 << sq;
            occ |= bit;
            pt_on_sq[sq] = pt as u8;
            if let Some(a_slot) = attacker_slot(pt) {
                sliders[c][a_slot] |= bit;
            }
            if target_slot(pt).is_some() {
                targets[c] |= bit;
            }
        }

        // 2. Slider Threats pass [12288..35583]
        for att_c in 0..2 {
            let enemy_targets = targets[att_c ^ 1];
            if enemy_targets == 0 {
                continue;
            }
            for att_slot in 0..3 {
                let mut bb = sliders[att_c][att_slot];
                while bb != 0 {
                    let from_sq = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let mut hits = slider_attacks(att_slot, from_sq, occ) & enemy_targets;
                    while hits != 0 {
                        let to_sq = hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        let tgt_slot = target_slot(pt_on_sq[to_sq] as usize).unwrap();

                        let stm_ray = slider_ray_id(att_slot, from_sq ^ stm_flip, to_sq ^ stm_flip);
                        let ntm_ray = slider_ray_id(
                            att_slot,
                            (from_sq ^ 56) ^ ntm_flip,
                            (to_sq ^ 56) ^ ntm_flip,
                        );

                        let stm_feat = PSQ_INPUT_DIMS + (att_c * NUM_SLIDER_RAYS + stm_ray) * NUM_THREAT_TARGETS + tgt_slot;
                        let ntm_feat = PSQ_INPUT_DIMS + ((att_c ^ 1) * NUM_SLIDER_RAYS + ntm_ray) * NUM_THREAT_TARGETS + tgt_slot;
                        f(stm_feat, ntm_feat);
                    }
                }
            }
        }
    }

    fn shorthand(&self) -> String {
        format!("768x{}hm+threats23296", self.num_buckets)
    }

    fn description(&self) -> String {
        "Parallel PSQ (768x16hm) + Slider Threats (23,296) chess inputs".to_string()
    }
}

/// Factoriser applied ONLY to PSQ features [0..12288); Threat features [12288..35584) remain unfactorised.
impl Factorises<SparkFishThreatsInput> for Chess768 {
    fn derive_feature(&self, _: &SparkFishThreatsInput, feat: usize) -> Option<usize> {
        if feat < PSQ_INPUT_DIMS {
            Some(feat % 768)
        } else {
            None
        }
    }
}

// ============================================================================
// Training Dataset & Filter (mirrors sparkfish_1024.rs)
// ============================================================================

// 10x test80 (65.0%, min_pieces=2) + UHO (10.0%) + DFRC (19.0%) + fishpack32 (3.0%) + wrongIsRight (3.0%) = 100.0%
const DATASET_SPECS: &[(&str, f64, u32)] = &[
    ("test80-2023-09-sep-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 6.5, 2),
    ("test80-2023-10-oct-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 6.5, 2),
    ("test80-2023-11-nov-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 6.5, 2),
    ("test80-2023-12-dec-2tb7p.min-v2.v6.relabel-BT4-tf13tune.binpack", 6.5, 2),
    ("test80-2024-01-jan-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 6.5, 2),
    ("test80-2024-02-feb-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 6.5, 2),
    ("test80-2024-03-mar-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 6.5, 2),
    ("test80-2024-04-apr-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 6.5, 2),
    ("test80-2024-05-may-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 6.5, 2),
    ("test80-2024-06-jun-2tb7p.min-v2.v6.relabel-BT4-tf13tune-histfix.binpack", 6.5, 2),
    ("nodes5000pv2_UHO.relabel-BT4-tf13tune.binpack", 10.0, 6),
    ("dfrc_n5000.relabel-BT4-tf13tune.binpack", 19.0, 6),
    ("fishpack32.relabel-BT4-tf13tune.binpack", 3.0, 6),
    ("wrongIsRight_nodes5000pv2.relabel-BT4-tf13tune.binpack", 3.0, 6),
];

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

fn make_sf_filter(random_skip: usize) -> impl Fn(&TrainingDataEntry, u32) -> bool + Send + Sync + Clone {
    let denom = (random_skip as u64).saturating_add(1);
    move |entry: &TrainingDataEntry, min_pieces: u32| {
        if denom > 1 && (next_thread_rand_u64() % denom) != 0 {
            return false;
        }
        entry.ply >= 16
            && entry.score.unsigned_abs() <= MAX_ABS_SCORE
            && (min_pieces <= 2 || entry_piece_count(entry) >= min_pieces)
            && entry.mv.mtype() == MoveType::Normal
            && entry.pos.piece_at(entry.mv.to()).piece_type() == PieceType::None
            && !entry.pos.is_checked(entry.pos.side_to_move())
    }
}

fn is_complete_binpack(path: &str) -> bool {
    let p = Path::new(path);
    if !p.exists() {
        return false;
    }
    let Ok(meta) = fs::metadata(p) else { return false };
    if meta.len() < 16 {
        return false;
    }
    let Ok(mut f) = File::open(p) else { return false };
    let mut magic = [0u8; 4];
    f.read_exact(&mut magic).is_ok() && &magic == b"BINP"
}

#[derive(Clone)]
struct WeightedSource {
    path: String,
    weight: f64,
    min_pieces: u32,
    buffer_size_mb: usize,
    threads: usize,
}

#[derive(Clone)]
struct WeightedBinpackLoader<T> {
    sources: Vec<WeightedSource>,
    mixed_chunk_size: usize,
    filter: T,
}

impl<T> WeightedBinpackLoader<T>
where
    T: Fn(&TrainingDataEntry, u32) -> bool + Send + Sync + Clone + 'static,
{
    fn from_available(
        data_dir: &str,
        specs: &[(&str, f64, u32)],
        total_buffer_mb: usize,
        total_decode_threads: usize,
        mixed_chunk_size: usize,
        filter: T,
    ) -> Self {
        let dir = data_dir.trim_end_matches(['\\', '/']);
        let mut active: Vec<(String, f64, u32)> = Vec::new();
        for &(name, weight, min_pieces) in specs {
            let full_path = if Path::new(name).is_absolute() {
                name.to_string()
            } else {
                format!("{dir}/{name}")
            };
            if is_complete_binpack(&full_path) {
                active.push((full_path, weight, min_pieces));
            }
        }
        assert!(!active.is_empty(), "No complete .binpack files found in {dir}!");
        let weight_sum: f64 = active.iter().map(|(_, w, _)| *w).sum();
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
            let mut order: Vec<usize> = (0..n).collect();
            order.sort_by(|&a, &b| active[b].1.partial_cmp(&active[a].1).unwrap());
            for k in 0..(extra - assigned) {
                thread_alloc[order[k % n]] += 1;
            }
        }
        let mut sources = Vec::with_capacity(n);
        println!("[WeightedBinpackLoader] Active sources ({n}):");
        for (i, (path, w, min_pieces)) in active.iter().enumerate() {
            let norm = *w / weight_sum;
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
                path: path.clone(),
                weight: norm,
                min_pieces: *min_pieces,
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
    fn next_f64(&mut self) -> f64 {
        (self.next_u64() >> 11) as f64 * (1.0 / ((1u64 << 53) as f64))
    }
}

impl<T> DataReader<ChessBoard> for WeightedBinpackLoader<T>
where
    T: Fn(&TrainingDataEntry, u32) -> bool + Send + Sync + Clone + 'static,
{
    fn read_chunks<F: FnMut(&[ChessBoard]) -> bool>(&self, _skip_count: usize, mut f: F) {
        let stop = Arc::new(AtomicBool::new(false));
        let mut receivers = Vec::with_capacity(self.sources.len());
        let mut handles = Vec::with_capacity(self.sources.len());

        for src in &self.sources {
            let (tx, rx) = mpsc::sync_channel::<Vec<ChessBoard>>(2);
            let stop_c = Arc::clone(&stop);
            let path = src.path.clone();
            let buf_mb = src.buffer_size_mb;
            let threads = src.threads;
            let min_pieces = src.min_pieces;
            let filter_c = self.filter.clone();
            let handle = thread::spawn(move || {
                let loader = SfBinpackLoader::new(&path, buf_mb, threads, move |e| filter_c(e, min_pieces));
                loader.read_chunks(0, |chunk| {
                    if stop_c.load(Ordering::Relaxed) {
                        return true;
                    }
                    tx.send(chunk.to_vec()).is_err()
                });
            });
            receivers.push(rx);
            handles.push(handle);
        }

        let mut buffers: Vec<Vec<ChessBoard>> = vec![Vec::new(); receivers.len()];
        let mut cursors: Vec<usize> = vec![0; receivers.len()];
        let mut cdf = Vec::with_capacity(self.sources.len());
        let mut acc = 0.0;
        for src in &self.sources {
            acc += src.weight;
            cdf.push(acc);
        }
        if let Some(last) = cdf.last_mut() {
            *last = 1.0;
        }
        let mut rng = XorShift64(0x9E37_79B9_7F4A_7C15);
        let mut mixed = Vec::with_capacity(self.mixed_chunk_size);

        'outer: loop {
            mixed.clear();
            while mixed.len() < self.mixed_chunk_size {
                let u = rng.next_f64();
                let mut idx = 0usize;
                while idx + 1 < cdf.len() && u > cdf[idx] {
                    idx += 1;
                }
                if cursors[idx] >= buffers[idx].len() {
                    match receivers[idx].recv() {
                        Ok(chunk) if !chunk.is_empty() => {
                            buffers[idx] = chunk;
                            cursors[idx] = 0;
                        }
                        _ => break 'outer,
                    }
                }
                mixed.push(buffers[idx][cursors[idx]]);
                cursors[idx] += 1;
            }
            if f(&mixed) {
                break;
            }
        }
        stop.store(true, Ordering::Relaxed);
        drop(receivers);
        for h in handles {
            let _ = h.join();
        }
    }
}

fn infer_next_superbatch(checkpoint_dir: &str) -> Option<usize> {
    let trimmed = checkpoint_dir.trim_end_matches(['\\', '/']);
    let name = Path::new(trimmed).file_name()?.to_str()?;
    let suffix = name.rsplit('-').next()?;
    let sb: usize = suffix.parse().ok()?;
    Some(sb + 1)
}

fn arg_val(args: &[String], flag: &str) -> Option<String> {
    args.windows(2).find(|w| w[0] == flag).map(|w| w[1].clone())
}

fn main() {
    let args: Vec<String> = env::args().collect();

    // 1. CLI Feature-Parity Dump Mode: --dump-features "<fen>"
    if let Some(fen) = arg_val(&args, "--dump-features") {
        let input_enc = SparkFishThreatsInput::new(BUCKET_LAYOUT);
        let pos: ChessBoard = format!("{fen} | 0 | 0.0").parse().expect("Invalid FEN");
        let mut stm_feats = Vec::new();
        let mut ntm_feats = Vec::new();
        input_enc.map_features(&pos, |s, n| {
            stm_feats.push(s);
            ntm_feats.push(n);
        });
        stm_feats.sort_unstable();
        ntm_feats.sort_unstable();
        print!("STM:");
        for idx in &stm_feats {
            print!(" {idx}");
        }
        println!();
        print!("NTM:");
        for idx in &ntm_feats {
            print!(" {idx}");
        }
        println!();
        return;
    }

    // 2. CLI Batch Parity & Factoriser Merge Verification Mode: --verify-factoriser
    if args.iter().any(|a| a == "--verify-factoriser") {
        let normal = SparkFishThreatsInput::new(BUCKET_LAYOUT);
        let fact = Factorised::from_parts(normal, Chess768);
        assert_eq!(normal.num_inputs(), FT_INPUT_DIMS);
        assert_eq!(fact.num_inputs(), FT_INPUT_DIMS + 768);

        // Verify merge_factoriser folds [0..12288) with Chess768 and leaves [12288..35584) untouched
        let layer_size = 4usize;
        let mut unmerged = vec![0.0f32; fact.num_inputs() * layer_size];
        // Set factoriser row 5 (0..768) to +10.0
        for d in 0..layer_size {
            unmerged[5 * layer_size + d] = 10.0;
        }
        // Set bucket 2, feat 5 -> normal idx = 2*768 + 5 = 1541 (unmerged row 768 + 1541) to +3.0
        for d in 0..layer_size {
            unmerged[(768 + 1541) * layer_size + d] = 3.0;
        }
        // Set threat feature 0 -> normal idx = 12288 (unmerged row 768 + 12288) to +7.0
        for d in 0..layer_size {
            unmerged[(768 + PSQ_INPUT_DIMS) * layer_size + d] = 7.0;
        }
        let merged = fact.merge_factoriser(unmerged);
        assert_eq!(merged.len(), FT_INPUT_DIMS * layer_size);
        assert_eq!(merged[1541 * layer_size], 13.0, "PSQ feature must add factoriser");
        assert_eq!(merged[PSQ_INPUT_DIMS * layer_size], 7.0, "Threat feature must NOT add factoriser");
        println!(
            "[PASS] Factorised<SparkFishThreatsInput, Chess768> verified: train_inputs={}, merged_inputs={}, raw={} B, padded={} B",
            fact.num_inputs(),
            FT_INPUT_DIMS,
            RAW_FILE_SIZE,
            PADDED_FILE_SIZE
        );
        return;
    }

    // 3. Full / Smoke CUDA Training Mode
    let smoke_mode = args.iter().any(|a| a == "--smoke");
    let resume_path = arg_val(&args, "--resume");
    let net_id = arg_val(&args, "--id")
        .or_else(|| arg_val(&args, "--net-id"))
        .unwrap_or_else(|| {
            if smoke_mode {
                "sparkfish_deep_smoke".to_string()
            } else {
                "sparkfish_deep_v1".to_string()
            }
        });
    let superbatches: usize = arg_val(&args, "--superbatches")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 1 } else { 1200 });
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
    let batches_per_superbatch: usize = arg_val(&args, "--batches")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 100 } else { 6104 });
    let save_rate: usize = arg_val(&args, "--save-rate")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { superbatches } else { 20 });
    let decode_threads: usize = arg_val(&args, "--decode-threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(8);
    let map_threads: usize = arg_val(&args, "--map-threads")
        .and_then(|s| s.parse().ok())
        .unwrap_or(4);
    let total_buffer_mb: usize = arg_val(&args, "--buffer-mb")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 1024 } else { 4096 });
    let random_skip: usize = arg_val(&args, "--random-skip")
        .and_then(|s| s.parse().ok())
        .unwrap_or(3);
    let wdl_proportion: f32 = arg_val(&args, "--wdl")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.15);
    let initial_lr: f32 = arg_val(&args, "--lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(0.001);
    let final_lr: f32 = arg_val(&args, "--final-lr")
        .and_then(|s| s.parse().ok())
        .unwrap_or(1e-6);
    let lr_final_superbatch: usize = arg_val(&args, "--lr-max-sb")
        .and_then(|s| s.parse().ok())
        .unwrap_or(superbatches);

    let input_enc = Factorised::from_parts(SparkFishThreatsInput::new(BUCKET_LAYOUT), Chess768);
    let input_enc_for_save = input_enc;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(input_enc)
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            SavedFormat::id("l0w")
                .transform(move |_, weights| input_enc_for_save.merge_factoriser(weights))
                .round()
                .quantise::<i16>(QA),
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            SavedFormat::id("l1w").round().quantise::<i8>(Q1).transpose(),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0 = builder.new_affine("l0", input_enc.num_inputs(), HL_SIZE);
            let l1 = builder.new_affine("l1", L1_IN, NUM_OUTPUT_BUCKETS * L2_SIZE);
            let l2 = builder.new_affine("l2", L2_SIZE, NUM_OUTPUT_BUCKETS * L3_SIZE);
            let l3 = builder.new_affine("l3", OUT_IN, NUM_OUTPUT_BUCKETS);

            // Pairwise multiplication: (1024 -> 512) x 2 -> 1024
            let stm_ft = l0.forward(stm_inputs).crelu();
            let ntm_ft = l0.forward(ntm_inputs).crelu();
            let stm_hidden = stm_ft.slice_rows(0, HL_SIZE / 2) * stm_ft.slice_rows(HL_SIZE / 2, HL_SIZE);
            let ntm_hidden = ntm_ft.slice_rows(0, HL_SIZE / 2) * ntm_ft.slice_rows(HL_SIZE / 2, HL_SIZE);
            let ft_out = stm_hidden.concat(ntm_hidden);

            // Scheme B: L2(16, SCReLU) -> L3(32, SCReLU) -> Concat(L2, L3) -> 1
            let l2_act = l1.forward(ft_out).select(output_buckets).screlu();
            let l3_act = l2.forward(l2_act).select(output_buckets).screlu();
            let head_in = l2_act.concat(l3_act);
            l3.forward(head_in).select(output_buckets)
        });

    let factorised_clip = AdamWParams {
        min_weight: -0.99,
        max_weight: 0.99,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", factorised_clip);

    let l1_i8_clip = AdamWParams {
        min_weight: -1.98,
        max_weight: 1.98,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l1w", l1_i8_clip);

    if let Some(ref ckpt) = resume_path {
        println!("[Resume] Loading weights + AdamW state from: {ckpt}");
        trainer.load_from_checkpoint(ckpt);
        println!("[Resume] Checkpoint loaded successfully; continuing at superbatch {start_superbatch}.");
    }

    let out_dir = arg_val(&args, "--out-dir").unwrap_or_else(|| {
        if cfg!(windows) {
            "D:/Bullet/checkpoints".to_string()
        } else if Path::new("/mnt/workspace").exists() {
            "/mnt/workspace/Bullet/checkpoints".to_string()
        } else {
            format!(
                "{}/Bullet/checkpoints",
                env::var("HOME").unwrap_or_else(|_| ".".to_string())
            )
        }
    });
    fs::create_dir_all(&out_dir).expect("Failed to create checkpoints directory");

    let schedule = TrainingSchedule {
        net_id,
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
        output_directory: &out_dir,
        batch_queue_size: 32,
    };

    let data_dir = arg_val(&args, "--data-dir").unwrap_or_else(|| {
        if cfg!(windows) {
            "D:/BT4".to_string()
        } else if Path::new("/data/BT4").exists() {
            "/data/BT4".to_string()
        } else {
            "/mnt/workspace/BT4".to_string()
        }
    });

    let dataloader = WeightedBinpackLoader::from_available(
        &data_dir,
        DATASET_SPECS,
        total_buffer_mb,
        decode_threads,
        65_536,
        make_sf_filter(random_skip),
    );

    let t0 = Instant::now();
    trainer.run(&schedule, &settings, &dataloader);
    println!("=== Training Complete in {:.2}s ===", t0.elapsed().as_secs_f64());

    if smoke_mode {
        let smoke_dir = format!("{out_dir}/sparkfish_deep_smoke_export");
        fs::create_dir_all(&smoke_dir).expect("Failed to create smoke export dir");
        trainer.save_to_checkpoint(&smoke_dir);
        let qpath = format!("{smoke_dir}/quantised.bin");
        let bytes = fs::read(&qpath).expect("Failed to read exported quantised.bin");
        assert_eq!(
            bytes.len(),
            PADDED_FILE_SIZE,
            "Exported quantised.bin size mismatch!"
        );

        let mut off = 0usize;
        let read_i16 = |buf: &[u8], off: &mut usize, n: usize| -> Vec<i16> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(i16::from_le_bytes([buf[*off], buf[*off + 1]]));
                *off += 2;
            }
            v
        };
        let read_i8 = |buf: &[u8], off: &mut usize, n: usize| -> Vec<i8> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(buf[*off] as i8);
                *off += 1;
            }
            v
        };
        let read_f32 = |buf: &[u8], off: &mut usize, n: usize| -> Vec<f32> {
            let mut v = Vec::with_capacity(n);
            for _ in 0..n {
                v.push(f32::from_le_bytes([
                    buf[*off],
                    buf[*off + 1],
                    buf[*off + 2],
                    buf[*off + 3],
                ]));
                *off += 4;
            }
            v
        };

        let psq_w = read_i16(&bytes, &mut off, PSQ_INPUT_DIMS * HL_SIZE);
        let thr_w = read_i16(&bytes, &mut off, THREAT_INPUT_DIMS * HL_SIZE);
        let ft_b  = read_i16(&bytes, &mut off, HL_SIZE);
        let l1_w  = read_i8(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L2_SIZE * L1_IN);
        let l1_b  = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L2_SIZE);
        let l2_w  = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L3_SIZE * L2_SIZE);
        let l2_b  = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L3_SIZE);
        let l3_w  = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * OUT_IN);
        let l3_b  = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS);
        assert_eq!(off, RAW_FILE_SIZE);

        let psq_nz = psq_w.iter().filter(|&&x| x != 0).count();
        let thr_nz = thr_w.iter().filter(|&&x| x != 0).count();
        let l1_max = l1_w.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
        println!("\n=== Smoke Export & Deep Head Verification ===");
        println!("  quantised.bin : {qpath} ({} bytes == PADDED_FILE_SIZE)", bytes.len());
        println!("  psq_ft_weights    non-zero: {psq_nz} / {}", psq_w.len());
        println!("  threat_ft_weights non-zero: {thr_nz} / {}", thr_w.len());
        println!("  l1_weights (i8)   max_abs : {l1_max} / 127");
        assert!(thr_nz > 0, "threat_ft_weights are all zero!");

        // Quantised forward pass strictly matching C++ nnue.hpp (kEvalScale = 220)
        const SMOKE_FENS: &[(&str, &str)] = &[
            ("kiwipete_w", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            ("kiwipete_b", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"),
            ("crossfire_w", "r2q1rk1/1b2bppp/p2p1n2/1pp1n3/3NP3/1BN1BQ2/PPP2PPP/R3R1K1 w - - 0 1"),
            ("crossfire_b", "r2q1rk1/1b2bppp/p2p1n2/1pp1n3/3NP3/1BN1BQ2/PPP2PPP/R3R1K1 b - - 0 1"),
            ("heavy_snipe_w", "2k5/1q1r1b1n/8/2B1R1Q1/2n1b1r1/8/1Q1R1B1N/5K2 w - - 0 1"),
        ];

        let plain_enc = SparkFishThreatsInput::new(BUCKET_LAYOUT);
        let l1_dequant = 1.0f32 / (((QA as f32) * (QA as f32) / ((1u32 << FT_SHIFT) as f32)) * (Q1 as f32));
        println!("\n=== Rust Quantised Eval Reference (Deep Scheme B, kEvalScale=220) ===");
        for &(name, fen) in SMOKE_FENS {
            let pos: ChessBoard = format!("{fen} | 0 | 0.0").parse().unwrap();
            let ob = usize::from(bullet_lib::game::outputs::OutputBuckets::bucket(&MaterialCount::<NUM_OUTPUT_BUCKETS>, &pos));
            let mut stm_acc = ft_b.clone();
            let mut ntm_acc = ft_b.clone();
            let mut active_thr = 0usize;
            plain_enc.map_features(&pos, |sf, nf| {
                if sf >= PSQ_INPUT_DIMS {
                    active_thr += 1;
                }
                let s_row = if sf < PSQ_INPUT_DIMS {
                    &psq_w[sf * HL_SIZE..(sf + 1) * HL_SIZE]
                } else {
                    let ti = sf - PSQ_INPUT_DIMS;
                    &thr_w[ti * HL_SIZE..(ti + 1) * HL_SIZE]
                };
                let n_row = if nf < PSQ_INPUT_DIMS {
                    &psq_w[nf * HL_SIZE..(nf + 1) * HL_SIZE]
                } else {
                    let ti = nf - PSQ_INPUT_DIMS;
                    &thr_w[ti * HL_SIZE..(ti + 1) * HL_SIZE]
                };
                for i in 0..HL_SIZE {
                    stm_acc[i] = stm_acc[i].wrapping_add(s_row[i]);
                    ntm_acc[i] = ntm_acc[i].wrapping_add(n_row[i]);
                }
            });

            // 1. Pairwise multiplication -> 1024 uint8 in [0..127]
            let mut ft_u8 = [0u8; L1_IN];
            for i in 0..(HL_SIZE / 2) {
                let s0 = (stm_acc[i] as i32).clamp(0, QA as i32);
                let s1 = (stm_acc[i + HL_SIZE / 2] as i32).clamp(0, QA as i32);
                ft_u8[i] = ((s0 * s1) >> FT_SHIFT) as u8;

                let n0 = (ntm_acc[i] as i32).clamp(0, QA as i32);
                let n1 = (ntm_acc[i + HL_SIZE / 2] as i32).clamp(0, QA as i32);
                ft_u8[HL_SIZE / 2 + i] = ((n0 * n1) >> FT_SHIFT) as u8;
            }

            // 2. L2: 1024 (u8) -> 16 (SCReLU f32)
            let mut l2_act = [0.0f32; L2_SIZE];
            for o in 0..L2_SIZE {
                let row = &l1_w[(ob * L2_SIZE + o) * L1_IN..(ob * L2_SIZE + o + 1) * L1_IN];
                let mut acc_i32 = 0i32;
                for i in 0..L1_IN {
                    acc_i32 += (ft_u8[i] as i32) * (row[i] as i32);
                }
                let pre = (acc_i32 as f32) * l1_dequant + l1_b[ob * L2_SIZE + o];
                let c = pre.clamp(0.0, 1.0);
                l2_act[o] = c * c;
            }

            // 3. L3: 16 -> 32 (SCReLU f32)
            let mut l3_act = [0.0f32; L3_SIZE];
            for o in 0..L3_SIZE {
                let row = &l2_w[(ob * L3_SIZE + o) * L2_SIZE..(ob * L3_SIZE + o + 1) * L2_SIZE];
                let mut pre = l2_b[ob * L3_SIZE + o];
                for i in 0..L2_SIZE {
                    pre += l2_act[i] * row[i];
                }
                let c = pre.clamp(0.0, 1.0);
                l3_act[o] = c * c;
            }

            // 4. Scheme B Output: Concat(L2[16], L3[32]) -> 1
            let ow = &l3_w[ob * OUT_IN..(ob + 1) * OUT_IN];
            let mut out_val = l3_b[ob];
            for i in 0..L2_SIZE {
                out_val += l2_act[i] * ow[i];
            }
            for i in 0..L3_SIZE {
                out_val += l3_act[i] * ow[L2_SIZE + i];
            }
            let cp_220 = (out_val * 220.0).round() as i32;
            println!("  EVAL_PARITY|{name}|{cp_220}|threats={active_thr}|{fen}");
        }
    }
}
