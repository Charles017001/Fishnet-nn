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

use bullet_compiler::tensor::TValue;
use bullet_lib::{
    game::{
        formats::bulletformat::ChessBoard,
        inputs::{Factorised, Factorises, SparseInputType},
        outputs::MaterialCount,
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

// SparkFish 4.2 Deep FullThreats Pairwise — Input-PSQT + CReLU Pairwise Mixed-Precision NNUE
//
// Inputs (86,896 dims):
//   [A] PSQ (HalfKAv2_hm): 32 mirrored king buckets x 704 = 22,528 (i16, QA=254)
//   [B] FullThreats      : 59,808 (i8, QT=127; << 1 matches QA=254 exactly)
//   [C] PP_3Wide         :  4,560 (i8, QT=127; concatenated after FullThreats)
//
// Track 1 (Input-Level Linear PSQT, bypasses FT activation completely):
//   PSQT : 86,896 -> 8 (i16, Q_PSQT=1024), output = (stm_psqt[ob] - ntm_psqt[ob])
//
// Track 2 (CReLU Pairwise FT + Deep Head, x 8 Output Buckets):
//   FT   : 86,896 -> 1024 -> CReLU Pairwise(512) -> concat(stm, ntm) = 1024 u8 in [0..126]
//   L1   : 1024 -> 32 (i8, Q1=64) -> Concat(CReLU(32), SCReLU(32)) = 64
//   L2   :   64 -> 32 (f32)       -> SCReLU(32)
//   L3   :   32 ->  1 (f32)
//   Total = PSQT + L3

const HL_SIZE: usize = 1024;
const HL_PAIR_SIZE: usize = HL_SIZE / 2; // Split-half CReLU Pairwise: 512 per perspective
const L1_IN: usize = HL_PAIR_SIZE * 2;   // Dual-perspective Pairwise: 512 * 2 = 1024
const L2_SIZE: usize = 32;
const L2_ACT_SIZE: usize = L2_SIZE * 2; // CReLU(32) || SCReLU(32) = 64
const L3_SIZE: usize = 32;
const NUM_OUTPUT_BUCKETS: usize = 8;

// Exact 2:1 mixed-precision FT quantisation: QA == 2 * QT
// AdamW clips l0w to [-0.99, 0.99] -> PSQ in [-251, 251] (i16), Aux in [-126, 126] (i8, zero clipping)
const QA: i16 = 254;
const QT: i16 = 127;
const FT_SHIFT: u32 = 9;     // (254 * 254) >> 9 = 126 (fits safely in signed-safe u8 [0..126])
const Q_PSQT: i16 = 1024;    // Input-level linear PSQT (86,896 x 8) i16 quantisation factor
const Q1: i16 = 64;          // L1 (1024 -> 32) i8 quantisation factor
const EVAL_SCALE: f32 = 400.0;
const MAX_ABS_SCORE: u16 = 3_000;

const NUM_INPUT_BUCKETS: usize = 32;
const PSQ_PLANES: usize = 11; // own P,N,B,R,Q (0..4), opp P,N,B,R,Q,K (5..10)
const PSQ_BUCKET_DIMS: usize = PSQ_PLANES * 64; // 704
const PSQ_INPUT_DIMS: usize = NUM_INPUT_BUCKETS * PSQ_BUCKET_DIMS; // 22,528
const THREAT_INPUT_DIMS: usize = 59_808;
const PP_INPUT_DIMS: usize = 4_560; // 96 * 95 / 2
const AUX_INPUT_DIMS: usize = THREAT_INPUT_DIMS + PP_INPUT_DIMS; // 64,368
const FT_INPUT_DIMS: usize = PSQ_INPUT_DIMS + AUX_INPUT_DIMS; // 86,896

// Exact binary layout (little-endian):
//   psq_w  : 22,528 * 1024 * i16          (46,137,344 B)
//   aux_w  : 64,368 * 1024 * i8           (65,912,832 B) [FullThreats(59808) || PP_3Wide(4560)]
//   l0b    : 1024 * i16                   (     2,048 B)
//   psqt_w : 86,896 * 8 * i16             ( 1,390,336 B) [feat][bucket]
//   l1w    : 8 * 32 * 1024 * i8           (   262,144 B) [bucket*32 + out][in]
//   l1b    : 8 * 32 * f32                 (     1,024 B) [bucket*32 + out]
//   l2w    : 8 * 32 * 64 * f32            (    65,536 B) [bucket*32 + out][in]
//   l2b    : 8 * 32 * f32                 (     1,024 B) [bucket*32 + out]
//   l3w    : 8 * 32 * f32                 (     1,024 B) [bucket][in]
//   l3b    : 8 * f32                      (        32 B) [bucket]
const RAW_FILE_SIZE: usize = PSQ_INPUT_DIMS * HL_SIZE * 2
    + AUX_INPUT_DIMS * HL_SIZE
    + HL_SIZE * 2
    + FT_INPUT_DIMS * NUM_OUTPUT_BUCKETS * 2
    + NUM_OUTPUT_BUCKETS * L2_SIZE * L1_IN
    + NUM_OUTPUT_BUCKETS * L2_SIZE * 4
    + NUM_OUTPUT_BUCKETS * L3_SIZE * L2_ACT_SIZE * 4
    + NUM_OUTPUT_BUCKETS * L3_SIZE * 4
    + NUM_OUTPUT_BUCKETS * L3_SIZE * 4
    + NUM_OUTPUT_BUCKETS * 4;
const PADDED_FILE_SIZE: usize = RAW_FILE_SIZE.div_ceil(64) * 64;

const _: () = assert!(PSQ_INPUT_DIMS == 22_528);
const _: () = assert!(AUX_INPUT_DIMS == 64_368);
const _: () = assert!(FT_INPUT_DIMS == 86_896);
const _: () = assert!(RAW_FILE_SIZE == 113_773_344);
const _: () = assert!(QA == QT * 2);

// Compile-Time FullThreats (59,808) + PP_3Wide (4,560) Tables
// Piece indexing (non-king): 0..4 = own P,N,B,R,Q; 5..9 = opp P,N,B,R,Q

const NUM_VALID_TARGETS: [usize; 10] = [4, 10, 8, 8, 10, 4, 10, 8, 8, 10];

// [attacker_pt (0..4)][attacked_pt (0..4)] -> compact target slot or -1
const THREAT_MAP: [[i32; 5]; 5] = [
    [-1, 0, -1, 1, -1], // P -> N, R
    [0, 1, 2, 3, 4],    // N -> P, N, B, R, Q
    [0, 1, 2, 3, -1],   // B -> P, N, B, R
    [0, 1, 2, 3, -1],   // R -> P, N, B, R
    [0, 1, 2, 3, 4],    // Q -> P, N, B, R, Q
];

const fn pseudo_attacks(piece: usize, sq: usize) -> u64 {
    let pt = piece % 5;
    let is_opp = piece >= 5;
    let r0 = (sq >> 3) as i32;
    let f0 = (sq & 7) as i32;
    let mut bb = 0u64;

    if pt == 0 {
        // Pawn attacks: own (0..4) attacks +rank, opp (5..9) attacks -rank
        let nr = if is_opp { r0 - 1 } else { r0 + 1 };
        if nr >= 0 && nr < 8 {
            if f0 > 0 {
                bb |= 1u64 << ((nr as usize) * 8 + (f0 - 1) as usize);
            }
            if f0 < 7 {
                bb |= 1u64 << ((nr as usize) * 8 + (f0 + 1) as usize);
            }
        }
        return bb;
    }

    if pt == 1 {
        // Knight
        const KNIGHT_DIRS: [(i32, i32); 8] = [
            (2, 1), (2, -1), (-2, 1), (-2, -1),
            (1, 2), (1, -2), (-1, 2), (-1, -2),
        ];
        let mut i = 0;
        while i < 8 {
            let nr = r0 + KNIGHT_DIRS[i].0;
            let nf = f0 + KNIGHT_DIRS[i].1;
            if nr >= 0 && nr < 8 && nf >= 0 && nf < 8 {
                bb |= 1u64 << ((nr as usize) * 8 + nf as usize);
            }
            i += 1;
        }
        return bb;
    }

    // Sliders: B(2), R(3), Q(4)
    let do_diag = pt == 2 || pt == 4;
    let do_orth = pt == 3 || pt == 4;
    let mut to = 0usize;
    while to < 64 {
        if to != sq {
            let dr = (to >> 3) as i32 - r0;
            let df = (to & 7) as i32 - f0;
            let diag = dr == df || dr == -df;
            let orth = dr == 0 || df == 0;
            if (do_diag && diag) || (do_orth && orth) {
                bb |= 1u64 << to;
            }
        }
        to += 1;
    }
    bb
}

struct FullThreatsTables {
    index_lut1: [[[u32; 2]; 10]; 10], // [att][tgt][from < to]
    offsets: [[u32; 64]; 10],         // [att][from]
    index_lut2: [[[u8; 64]; 64]; 10], // [att][from][to]
    pseudo_bb: [[u64; 64]; 10],       // [att][from]
    pawn_pair_bb: [u64; 64],          // 3-file band on ranks 2..7 excluding sq
    total_dims: u32,
}

const fn build_full_threats_tables() -> FullThreatsTables {
    let mut index_lut1 = [[[THREAT_INPUT_DIMS as u32; 2]; 10]; 10];
    let mut offsets = [[0u32; 64]; 10];
    let mut index_lut2 = [[[0u8; 64]; 64]; 10];
    let mut pseudo_bb = [[0u64; 64]; 10];
    let mut pawn_pair_bb = [0u64; 64];

    let mut helper_piece_off = [0u32; 10];
    let mut helper_cum_off = [0u32; 10];

    let mut cum_off = 0u32;
    let mut p = 0usize;
    while p < 10 {
        let mut piece_off = 0u32;
        let pt = p % 5;
        let mut sq = 0usize;
        while sq < 64 {
            offsets[p][sq] = piece_off;
            let att = pseudo_attacks(p, sq);
            pseudo_bb[p][sq] = att;

            let mut to = 0usize;
            while to < 64 {
                let below = (1u64 << to) - 1;
                index_lut2[p][sq][to] = (att & below).count_ones() as u8;
                to += 1;
            }

            if pt != 0 || (sq >= 8 && sq <= 55) {
                piece_off += att.count_ones();
            }
            sq += 1;
        }
        helper_piece_off[p] = piece_off;
        helper_cum_off[p] = cum_off;
        cum_off += (NUM_VALID_TARGETS[p] as u32) * piece_off;
        p += 1;
    }

    let mut att = 0usize;
    while att < 10 {
        let att_c = att / 5;
        let att_pt = att % 5;
        let mut tgt = 0usize;
        while tgt < 10 {
            let tgt_c = tgt / 5;
            let tgt_pt = tgt % 5;
            let enemy = att_c != tgt_c;
            let map = THREAT_MAP[att_pt][tgt_pt];
            let semi_excluded = att_pt == tgt_pt && (enemy || att_pt != 0);
            if map >= 0 {
                let half = (NUM_VALID_TARGETS[att] / 2) as u32;
                let feat = helper_cum_off[att]
                    + ((tgt_c as u32) * half + (map as u32)) * helper_piece_off[att];
                index_lut1[att][tgt][0] = feat;
                index_lut1[att][tgt][1] = if semi_excluded {
                    THREAT_INPUT_DIMS as u32
                } else {
                    feat
                };
            }
            tgt += 1;
        }
        att += 1;
    }

    // Build 3-file pawn_pair_bb: own file + adjacent files, ranks 2..7 (sq 8..55), excluding sq
    let mut sq = 0usize;
    while sq < 64 {
        let f = (sq & 7) as i32;
        let mut mask = 0u64;
        let mut s2 = 8usize;
        while s2 < 56 {
            let f2 = (s2 & 7) as i32;
            let df = if f2 >= f { f2 - f } else { f - f2 };
            if s2 != sq && df <= 1 {
                mask |= 1u64 << s2;
            }
            s2 += 1;
        }
        pawn_pair_bb[sq] = mask;
        sq += 1;
    }

    FullThreatsTables {
        index_lut1,
        offsets,
        index_lut2,
        pseudo_bb,
        pawn_pair_bb,
        total_dims: cum_off,
    }
}

const FT_TABLES: FullThreatsTables = build_full_threats_tables();
const _: () = assert!(FT_TABLES.total_dims as usize == THREAT_INPUT_DIMS);

#[inline]
fn slider_attacks(pt: usize, sq: usize, occ: u64) -> u64 {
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

    if pt == 3 || pt == 4 {
        trace(&ORTH_DIRS);
    }
    if pt == 2 || pt == 4 {
        trace(&DIAG_DIRS);
    }
    att
}

#[inline]
fn full_threat_index(
    att_rel_piece: usize,
    tgt_rel_piece: usize,
    from_oriented: usize,
    to_oriented: usize,
) -> usize {
    let lt = usize::from(from_oriented < to_oriented);
    let base = FT_TABLES.index_lut1[att_rel_piece][tgt_rel_piece][lt] as usize;
    if base >= THREAT_INPUT_DIMS {
        return THREAT_INPUT_DIMS;
    }
    base + (FT_TABLES.offsets[att_rel_piece][from_oriented] as usize)
        + (FT_TABLES.index_lut2[att_rel_piece][from_oriented][to_oriented] as usize)
}

#[inline]
fn pp_3wide_index(c_a: usize, sq_a_oriented: usize, c_b: usize, sq_b_oriented: usize) -> usize {
    debug_assert!((8..56).contains(&sq_a_oriented));
    debug_assert!((8..56).contains(&sq_b_oriented));
    let id_a = 48 * c_a + (sq_a_oriented - 8);
    let id_b = 48 * c_b + (sq_b_oriented - 8);
    let (hi, lo) = if id_a > id_b { (id_a, id_b) } else { (id_b, id_a) };
    hi * (hi - 1) / 2 + lo
}

// Factoriser: 704-dim Chess704 (own P..Q = 0..4, opp P..K = 5..10)

#[derive(Clone, Copy, Debug, Default)]
pub struct Chess704;

impl SparseInputType for Chess704 {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        PSQ_BUCKET_DIMS
    }

    fn max_active(&self) -> usize {
        31
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let stm_ksq = usize::from(pos.our_ksq());
        // Note: in Bullet ChessBoard, opp_ksq() is already vertically flipped (^ 56) to NTM's perspective!
        let ntm_ksq_in_ntm = usize::from(pos.opp_ksq());
        let ntm_ksq_in_stm = ntm_ksq_in_ntm ^ 56;
        for (piece, square) in pos.into_iter() {
            let c = usize::from(piece & 8 > 0);
            let pt = usize::from(piece & 7);
            if pt == 5 {
                continue;
            }
            let sq = usize::from(square);
            let stm_plane = c * 5 + pt;
            let ntm_plane = (c ^ 1) * 5 + pt;
            f(stm_plane * 64 + sq, ntm_plane * 64 + (sq ^ 56));
        }
        // Pair STM's opp-king (ntm_ksq_in_stm) with NTM's opp-king (stm_ksq ^ 56)
        f(10 * 64 + ntm_ksq_in_stm, 10 * 64 + (stm_ksq ^ 56));
    }

    fn shorthand(&self) -> String {
        "704".to_string()
    }

    fn description(&self) -> String {
        "704-dim HalfKAv2_hm factoriser (11 non-own-king planes x 64)".to_string()
    }
}

// Main SparseInputType: PSQ (32x704) + FullThreats (59,808) + PP_3Wide (4,560)

#[derive(Clone, Copy, Debug, Default)]
pub struct SparkFish42FullThreatsInput;

impl SparkFish42FullThreatsInput {
    #[inline]
    fn king_bucket_and_flip(rel_ksq: usize) -> (usize, usize) {
        let h_flip = if (rel_ksq & 7) > 3 { 7usize } else { 0usize };
        let mir_ksq = rel_ksq ^ h_flip;
        let bucket = (mir_ksq >> 3) * 4 + (mir_ksq & 3);
        (bucket, h_flip)
    }
}

impl SparseInputType for SparkFish42FullThreatsInput {
    type RequiredDataType = ChessBoard;

    fn num_inputs(&self) -> usize {
        FT_INPUT_DIMS
    }

    fn max_active(&self) -> usize {
        256
    }

    fn map_features<F: FnMut(usize, usize)>(&self, pos: &Self::RequiredDataType, mut f: F) {
        let stm_ksq = usize::from(pos.our_ksq());
        // Note: in Bullet ChessBoard, opp_ksq() is already vertically flipped (^ 56) into NTM's perspective!
        let ntm_ksq_in_ntm = usize::from(pos.opp_ksq());
        let ntm_ksq_in_stm = ntm_ksq_in_ntm ^ 56;

        let (stm_bucket, stm_flip) = Self::king_bucket_and_flip(stm_ksq);
        let (ntm_bucket, ntm_flip) = Self::king_bucket_and_flip(ntm_ksq_in_ntm);
        let stm_psq_base = stm_bucket * PSQ_BUCKET_DIMS;
        let ntm_psq_base = ntm_bucket * PSQ_BUCKET_DIMS;
        let stm_orient = stm_flip;
        let ntm_orient = 56 ^ ntm_flip;

        let mut occ = 0u64;
        let mut by_cp = [[0u64; 5]; 2]; // [c (0=stm,1=ntm)][pt (0..4)]
        let mut piece_on_sq = [255u8; 64]; // 0..4 own P..Q, 5..9 opp P..Q, 255 = empty/king

        // 1. PSQ pass [0..22527] (30 non-king pieces + 1 paired opp-king = 31 pairs)
        for (piece, square) in pos.into_iter() {
            let c = usize::from(piece & 8 > 0); // 0 = STM, 1 = NTM
            let pt = usize::from(piece & 7);    // 0=P, 1=N, 2=B, 3=R, 4=Q, 5=K
            let sq = usize::from(square);
            let bit = 1u64 << sq;
            occ |= bit;

            if pt == 5 {
                continue;
            }
            by_cp[c][pt] |= bit;
            piece_on_sq[sq] = (c * 5 + pt) as u8;

            let stm_plane = c * 5 + pt;
            let ntm_plane = (c ^ 1) * 5 + pt;
            let stm_psq = stm_psq_base + stm_plane * 64 + (sq ^ stm_orient);
            let ntm_psq = ntm_psq_base + ntm_plane * 64 + (sq ^ ntm_orient);
            f(stm_psq, ntm_psq);
        }
        // Paired opponent king feature (plane 10)
        f(
            stm_psq_base + 10 * 64 + (ntm_ksq_in_stm ^ stm_orient),
            ntm_psq_base + 10 * 64 + (stm_ksq ^ ntm_orient),
        );

        // 2. FullThreats pass [22528..82335]
        // Collect STM & NTM valid indices separately because semi_excluded flips under vertical mirror.
        // Mathematically stm_len == ntm_len always holds.
        let mut stm_thr = [0usize; 256];
        let mut ntm_thr = [0usize; 256];
        let mut stm_len = 0usize;
        let mut ntm_len = 0usize;

        let pawn_targets = by_cp[0][1] | by_cp[1][1] | by_cp[0][3] | by_cp[1][3];
        let minor_slider_targets = by_cp[0][0]
            | by_cp[1][0]
            | by_cp[0][1]
            | by_cp[1][1]
            | by_cp[0][2]
            | by_cp[1][2]
            | by_cp[0][3]
            | by_cp[1][3];
        let queen_targets = minor_slider_targets | by_cp[0][4] | by_cp[1][4];

        for c in 0..2 {
            for pt in 0..5 {
                let mut bb = by_cp[c][pt];
                if bb == 0 {
                    continue;
                }
                let targets = match pt {
                    0 => pawn_targets,
                    1 | 4 => queen_targets,
                    _ => minor_slider_targets,
                };
                if targets == 0 {
                    continue;
                }
                let stm_att_p = c * 5 + pt;
                let ntm_att_p = (c ^ 1) * 5 + pt;
                while bb != 0 {
                    let from = bb.trailing_zeros() as usize;
                    bb &= bb - 1;
                    let mut hits = match pt {
                        0 | 1 => FT_TABLES.pseudo_bb[stm_att_p][from] & targets,
                        _ => slider_attacks(pt, from, occ) & targets,
                    };
                    while hits != 0 {
                        let to = hits.trailing_zeros() as usize;
                        hits &= hits - 1;
                        let tgt_stm_p = piece_on_sq[to] as usize;
                        debug_assert!(tgt_stm_p < 10);
                        let tgt_ntm_p = if tgt_stm_p < 5 { tgt_stm_p + 5 } else { tgt_stm_p - 5 };

                        let s_idx = full_threat_index(
                            stm_att_p,
                            tgt_stm_p,
                            from ^ stm_orient,
                            to ^ stm_orient,
                        );
                        if s_idx < THREAT_INPUT_DIMS && stm_len < 256 {
                            stm_thr[stm_len] = PSQ_INPUT_DIMS + s_idx;
                            stm_len += 1;
                        }

                        let n_idx = full_threat_index(
                            ntm_att_p,
                            tgt_ntm_p,
                            from ^ ntm_orient,
                            to ^ ntm_orient,
                        );
                        if n_idx < THREAT_INPUT_DIMS && ntm_len < 256 {
                            ntm_thr[ntm_len] = PSQ_INPUT_DIMS + n_idx;
                            ntm_len += 1;
                        }
                    }
                }
            }
        }
        debug_assert_eq!(stm_len, ntm_len, "FullThreats STM/NTM active count mismatch!");
        let pair_len = stm_len.min(ntm_len);
        for i in 0..pair_len {
            f(stm_thr[i], ntm_thr[i]);
        }

        // 3. PP_3Wide pass [82336..86895]
        let pp_base = PSQ_INPUT_DIMS + THREAT_INPUT_DIMS;
        let own_pawns = by_cp[0][0];
        let opp_pawns = by_cp[1][0];

        let mut bb = own_pawns;
        while bb != 0 {
            let from = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            let band = FT_TABLES.pawn_pair_bb[from];
            let mut ww = band & bb;
            while ww != 0 {
                let to = ww.trailing_zeros() as usize;
                ww &= ww - 1;
                let s_pp = pp_3wide_index(0, from ^ stm_orient, 0, to ^ stm_orient);
                let n_pp = pp_3wide_index(1, from ^ ntm_orient, 1, to ^ ntm_orient);
                f(pp_base + s_pp, pp_base + n_pp);
            }
            let mut wb = band & opp_pawns;
            while wb != 0 {
                let to = wb.trailing_zeros() as usize;
                wb &= wb - 1;
                let s_pp = pp_3wide_index(0, from ^ stm_orient, 1, to ^ stm_orient);
                let n_pp = pp_3wide_index(1, from ^ ntm_orient, 0, to ^ ntm_orient);
                f(pp_base + s_pp, pp_base + n_pp);
            }
        }

        let mut bb = opp_pawns;
        while bb != 0 {
            let from = bb.trailing_zeros() as usize;
            bb &= bb - 1;
            let band = FT_TABLES.pawn_pair_bb[from];
            let mut bbk = band & bb;
            while bbk != 0 {
                let to = bbk.trailing_zeros() as usize;
                bbk &= bbk - 1;
                let s_pp = pp_3wide_index(1, from ^ stm_orient, 1, to ^ stm_orient);
                let n_pp = pp_3wide_index(0, from ^ ntm_orient, 0, to ^ ntm_orient);
                f(pp_base + s_pp, pp_base + n_pp);
            }
        }
    }

    fn shorthand(&self) -> String {
        "704x32hm+fullthreats59808+pp4560".to_string()
    }

    fn description(&self) -> String {
        "SparkFish 4.2 inputs: PSQ(32x704) + FullThreats(59,808) + PP_3Wide(4,560)".to_string()
    }
}

/// Factoriser applied ONLY to PSQ [0..22528); FullThreats & PP_3Wide remain unfactorised.
impl Factorises<SparkFish42FullThreatsInput> for Chess704 {
    fn derive_feature(&self, _: &SparkFish42FullThreatsInput, feat: usize) -> Option<usize> {
        if feat < PSQ_INPUT_DIMS {
            Some(feat % PSQ_BUCKET_DIMS)
        } else {
            None
        }
    }
}

// Training Dataset & Filter (mirrors sparkfish_1024_threats_deep.rs)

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

fn make_train_filter(random_skip: usize) -> impl Fn(&TrainingDataEntry, u32) -> bool + Send + Sync + Clone {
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
        let input_enc = SparkFish42FullThreatsInput;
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

    // 2. CLI Factoriser & Split-Export Verification Mode: --verify-factoriser
    if args.iter().any(|a| a == "--verify-factoriser") {
        let normal = SparkFish42FullThreatsInput;
        let fact = Factorised::from_parts(normal, Chess704);
        assert_eq!(normal.num_inputs(), FT_INPUT_DIMS);
        assert_eq!(fact.num_inputs(), FT_INPUT_DIMS + PSQ_BUCKET_DIMS);

        let layer_size = 4usize;
        let mut unmerged = vec![0.0f32; fact.num_inputs() * layer_size];
        // Factoriser row 5 (0..704) = +10.0
        for d in 0..layer_size {
            unmerged[5 * layer_size + d] = 10.0;
        }
        // Bucket 2, feat 5 -> normal idx = 2*704 + 5 = 1413 (unmerged row 704 + 1413) = +3.0
        for d in 0..layer_size {
            unmerged[(PSQ_BUCKET_DIMS + 1413) * layer_size + d] = 3.0;
        }
        // Aux feature 0 (FullThreats[0]) -> normal idx = 22528 (unmerged row 704 + 22528) = +7.0
        for d in 0..layer_size {
            unmerged[(PSQ_BUCKET_DIMS + PSQ_INPUT_DIMS) * layer_size + d] = 7.0;
        }
        // Aux feature last (PP_3Wide[4559]) -> normal idx = 86895
        for d in 0..layer_size {
            unmerged[(PSQ_BUCKET_DIMS + FT_INPUT_DIMS - 1) * layer_size + d] = -2.5;
        }
        let merged = fact.merge_factoriser(unmerged.clone());
        assert_eq!(merged.len(), FT_INPUT_DIMS * layer_size);
        assert_eq!(merged[1413 * layer_size], 13.0, "PSQ must add Chess704 factoriser");
        assert_eq!(merged[PSQ_INPUT_DIMS * layer_size], 7.0, "FullThreats must NOT add factoriser");
        assert_eq!(merged[(FT_INPUT_DIMS - 1) * layer_size], -2.5, "PP_3Wide must NOT add factoriser");

        // Verify direct slice of aux matches merged[PSQ_INPUT_DIMS..]
        let aux_start = (PSQ_BUCKET_DIMS + PSQ_INPUT_DIMS) * layer_size;
        assert_eq!(
            &unmerged[aux_start..aux_start + AUX_INPUT_DIMS * layer_size],
            &merged[PSQ_INPUT_DIMS * layer_size..]
        );

        // Quick symmetry & feature-count sanity check on classic FENs
        const CHECK_FENS: &[&str] = &[
            "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1",
            "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1",
            "r2q1rk1/1b2bppp/p2p1n2/1pp1n3/3NP3/1BN1BQ2/PPP2PPP/R3R1K1 b - - 0 1",
            "8/2p5/3p4/KP5r/1R3p1k/8/4P1P1/8 w - - 0 1",
        ];
        for fen in CHECK_FENS {
            let pos: ChessBoard = format!("{fen} | 0 | 0.0").parse().unwrap();
            let mut n_psq = 0usize;
            let mut n_thr = 0usize;
            let mut n_pp = 0usize;
            normal.map_features(&pos, |s, n| {
                assert!(s < FT_INPUT_DIMS && n < FT_INPUT_DIMS);
                if s < PSQ_INPUT_DIMS {
                    n_psq += 1;
                } else if s < PSQ_INPUT_DIMS + THREAT_INPUT_DIMS {
                    n_thr += 1;
                } else {
                    n_pp += 1;
                }
            });
            println!("  [FEN OK] psq={n_psq:2} thr={n_thr:3} pp={n_pp:2} total={:3} | {fen}", n_psq + n_thr + n_pp);
        }

        println!(
            "[PASS] SparkFish42FullThreatsInput verified: train_inputs={}, merged_inputs={}, raw={} B ({:.2} MiB)",
            fact.num_inputs(),
            FT_INPUT_DIMS,
            RAW_FILE_SIZE,
            (RAW_FILE_SIZE as f64) / (1024.0 * 1024.0)
        );
        return;
    }

    // 3. Full / Smoke CUDA Training Mode
    let smoke_mode = args.iter().any(|a| a == "--smoke");
    let verify_after = smoke_mode || args.iter().any(|a| a == "--verify-after");
    let resume_path = arg_val(&args, "--resume");
    let net_id = arg_val(&args, "--id")
        .or_else(|| arg_val(&args, "--net-id"))
        .unwrap_or_else(|| {
            if smoke_mode {
                "sparkfish_42_ft_pw_smoke".to_string()
            } else {
                "sparkfish_42_ft_pw_v1".to_string()
            }
        });
    let superbatches: usize = arg_val(&args, "--superbatches")
        .and_then(|s| s.parse().ok())
        .unwrap_or(if smoke_mode { 1 } else { 1000 });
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
        .unwrap_or(if smoke_mode { 512 } else { 4096 });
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

    let input_enc = Factorised::from_parts(SparkFish42FullThreatsInput, Chess704);
    let input_enc_for_psq = input_enc;
    let input_enc_for_psqt = input_enc;

    let mut trainer = ValueTrainerBuilder::default()
        .dual_perspective()
        .optimiser(AdamW)
        .inputs(input_enc)
        .output_buckets(MaterialCount::<NUM_OUTPUT_BUCKETS>)
        .save_format(&[
            // 1. psq_w: 22,528 x 1024 x i16 (QA = 254, merged with Chess704 factoriser)
            SavedFormat::id("l0w")
                .transform(move |_, weights| {
                    let merged = input_enc_for_psq.merge_factoriser(weights);
                    merged[..PSQ_INPUT_DIMS * HL_SIZE].to_vec()
                })
                .round()
                .quantise::<i16>(QA),
            // 2. aux_w: 64,368 x 1024 x i8 (QT = 127; unfactorised tail of l0w)
            SavedFormat::id("l0w")
                .transform(move |_, weights| {
                    let start = (PSQ_BUCKET_DIMS + PSQ_INPUT_DIMS) * HL_SIZE;
                    weights[start..start + AUX_INPUT_DIMS * HL_SIZE].to_vec()
                })
                .round()
                .quantise::<i8>(QT),
            // 3. l0b: 1024 x i16 (QA = 254)
            SavedFormat::id("l0b").round().quantise::<i16>(QA),
            // 4. Input-level linear PSQT: 86,896 x 8 x i16 (Q_PSQT = 1024, merged with Chess704 factoriser)
            SavedFormat::id("psqtw")
                .transform(move |_, weights| input_enc_for_psqt.merge_factoriser(weights))
                .round()
                .quantise::<i16>(Q_PSQT),
            // 5. DeepHead: L1(1024->32, i8) -> CReLU||SCReLU(64) -> L2(64->32, f32) -> L3(32->1, f32)
            SavedFormat::id("l1w").round().quantise::<i8>(Q1).transpose(),
            SavedFormat::id("l1b"),
            SavedFormat::id("l2w").transpose(),
            SavedFormat::id("l2b"),
            SavedFormat::id("l3w").transpose(),
            SavedFormat::id("l3b"),
        ])
        .loss_fn(|output, target| output.sigmoid().squared_error(target))
        .build(|builder, stm_inputs, ntm_inputs, output_buckets| {
            let l0w = builder.new_weights(
                "l0w",
                Shape::new(HL_SIZE, input_enc.num_inputs()),
                InitSettings::Normal { mean: 0.0, stdev: (2.0f32 / 4096.0).sqrt() },
            );
            let l0b = builder.new_weights("l0b", Shape::new(HL_SIZE, 1), InitSettings::Zeroed);

            // Seed Chess704 factoriser rows (0..704) of psqtw with standard chess piece values
            // across all 8 output buckets; bucket-specific PSQ and aux rows start at 0.0.
            let mut psqt_init = vec![0.0f32; input_enc.num_inputs() * NUM_OUTPUT_BUCKETS];
            const PIECE_PRIOR_CP: [f32; 5] = [100.0, 320.0, 330.0, 500.0, 900.0];
            for pt in 0..5 {
                let v = PIECE_PRIOR_CP[pt] / (2.0 * EVAL_SCALE);
                for sq in 0..64 {
                    let own_feat = pt * 64 + sq;
                    let opp_feat = (5 + pt) * 64 + sq;
                    for ob in 0..NUM_OUTPUT_BUCKETS {
                        psqt_init[own_feat * NUM_OUTPUT_BUCKETS + ob] = v;
                        psqt_init[opp_feat * NUM_OUTPUT_BUCKETS + ob] = -v;
                    }
                }
            }
            let psqtw = builder.new_weights(
                "psqtw",
                Shape::new(NUM_OUTPUT_BUCKETS, input_enc.num_inputs()),
                InitSettings::Custom(TValue::F32(psqt_init)),
            );

            let l1 = builder.new_affine("l1", L1_IN, NUM_OUTPUT_BUCKETS * L2_SIZE);
            let l2 = builder.new_affine("l2", L2_ACT_SIZE, NUM_OUTPUT_BUCKETS * L3_SIZE);
            let l3 = builder.new_affine("l3", L3_SIZE, NUM_OUTPUT_BUCKETS);

            // [Track 1] Input-level linear PSQT (bypasses FT activation completely)
            let psqt_out = (psqtw.matmul(stm_inputs) - psqtw.matmul(ntm_inputs)).select(output_buckets);

            // [Track 2] Dual-perspective CReLU Pairwise FT (512 x 2 = 1024) + DeepHead
            let stm_crelu = (l0w.matmul(stm_inputs) + l0b).crelu();
            let ntm_crelu = (l0w.matmul(ntm_inputs) + l0b).crelu();
            let stm_hidden = stm_crelu.slice_rows(0, HL_PAIR_SIZE)
                * stm_crelu.slice_rows(HL_PAIR_SIZE, HL_SIZE);
            let ntm_hidden = ntm_crelu.slice_rows(0, HL_PAIR_SIZE)
                * ntm_crelu.slice_rows(HL_PAIR_SIZE, HL_SIZE);
            let ft_out = stm_hidden.concat(ntm_hidden);

            let l1_pre = l1.forward(ft_out).select(output_buckets);
            let l1_act = l1_pre.crelu().concat(l1_pre.screlu());
            let l2_act = l2.forward(l1_act).select(output_buckets).screlu();
            let deep_out = l3.forward(l2_act).select(output_buckets);

            psqt_out + deep_out
        });

    let l0_clip = AdamWParams {
        min_weight: -0.99,
        max_weight: 0.99,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("l0w", l0_clip);

    let psqt_params = AdamWParams {
        decay: 0.0,
        min_weight: -3.5,
        max_weight: 3.5,
        ..Default::default()
    };
    trainer.optimiser.set_params_for_weight("psqtw", psqt_params);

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
        lr_scheduler: lr::Warmup {
            inner: lr::CosineDecayLR {
                initial_lr,
                final_lr,
                final_superbatch: lr_final_superbatch,
            },
            warmup_batches: 500,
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
        make_train_filter(random_skip),
    );

    let t0 = Instant::now();
    trainer.run(&schedule, &settings, &dataloader);
    println!("=== Training Complete in {:.2}s ===", t0.elapsed().as_secs_f64());

    if verify_after {
        let export_dir = format!("{out_dir}/{}_export", schedule.net_id);
        fs::create_dir_all(&export_dir).expect("Failed to create verification export dir");
        trainer.save_to_checkpoint(&export_dir);
        let qpath = format!("{export_dir}/quantised.bin");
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

        let psq_w  = read_i16(&bytes, &mut off, PSQ_INPUT_DIMS * HL_SIZE);
        let aux_w  = read_i8(&bytes, &mut off, AUX_INPUT_DIMS * HL_SIZE);
        let ft_b   = read_i16(&bytes, &mut off, HL_SIZE);
        let psqt_w = read_i16(&bytes, &mut off, FT_INPUT_DIMS * NUM_OUTPUT_BUCKETS);
        let l1_w   = read_i8(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L2_SIZE * L1_IN);
        let l1_b   = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L2_SIZE);
        let l2_w   = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L3_SIZE * L2_ACT_SIZE);
        let l2_b   = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L3_SIZE);
        let l3_w   = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS * L3_SIZE);
        let l3_b   = read_f32(&bytes, &mut off, NUM_OUTPUT_BUCKETS);
        assert_eq!(off, RAW_FILE_SIZE);

        let psq_nz = psq_w.iter().filter(|&&x| x != 0).count();
        let aux_nz = aux_w.iter().filter(|&&x| x != 0).count();
        let aux_max = aux_w.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
        let aux_sat = aux_w.iter().filter(|&&x| (x as i32).abs() >= 120).count();
        let psqt_max = psqt_w.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
        let l1_max = l1_w.iter().map(|&x| (x as i32).abs()).max().unwrap_or(0);
        println!("\nExport & Pairwise Verification:");
        println!("  quantised.bin : {qpath} ({} bytes == PADDED_FILE_SIZE, raw={RAW_FILE_SIZE})", bytes.len());
        println!("  psq_w  (i16)  non-zero: {psq_nz} / {}", psq_w.len());
        println!("  aux_w  (i8)   non-zero: {aux_nz} / {}  max_abs={aux_max}/127  sat(>=120)={aux_sat}", aux_w.len());
        println!("  psqt_w (i16)  max_abs : {psqt_max} / 32767");
        println!("  l1_w   (i8)   max_abs : {l1_max} / 127");
        assert!(aux_nz > 0, "aux_w (FullThreats+PP_3Wide) are all zero!");

        // Cover all 8 output buckets (ob = (pieces-2)/4 => 0..7) + material monotonicity probes
        const SMOKE_FENS: &[(&str, &str)] = &[
            ("ob0_4p_w_upP",  "8/8/4k3/8/3PP3/4K3/8/8 w - - 0 1"),
            ("ob1_7p_b_dnR",  "6k1/5ppp/8/8/8/8/5PPP/R5K1 b - - 0 1"),
            ("ob2_11p_w_upQ", "4r1k1/p4pp1/8/3p4/3P4/3Q4/P4PP1/4R1K1 w - - 0 1"),
            ("ob3_15p_b_dnB", "3r2k1/pp3ppp/8/3p4/3P4/2N1B3/PP3PPP/3R2K1 b - - 0 1"),
            ("ob4_19p_w_upR", "2r2rk1/pp2bppp/2n5/3p4/3P4/2N1BN2/PP2BPPP/2RQ1RK1 w - - 0 1"),
            ("ob5_23p_b_dnQ", "2r2rk1/pp2bppp/2n1bn2/3pp3/4P3/1NN1BP2/PPP1B1PP/R2Q1RK1 b - - 0 1"),
            ("ob6_27p_w_upN", "r2q1rk1/1b2bppp/p2p1n2/1pp5/3NP3/1BN1BQ2/PPP2PPP/R3R1K1 w - - 0 1"),
            ("ob7_31p_w_upQ", "r3k2r/p1pp1pb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R w KQkq - 0 1"),
            ("ob7_32p_b_kiw", "r3k2r/p1ppqpb1/bn2pnp1/3PN3/1p2P3/2N2Q1p/PPPBBPPP/R3K2R b KQkq - 0 1"),
            ("ob7_30p_w_sac", "r1bqk2r/pppp1ppp/2n2n2/2b1p3/2B1P3/5N2/PPPP1PPP/RNBQ1RK1 w kq - 0 1"),
            ("mono_start",    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            ("mono_w_upQ",    "rnb1kbnr/pppppppp/8/8/8/8/PPPPPPPP/RNBQKBNR w KQkq - 0 1"),
            ("mono_w_dnQ",    "rnbqkbnr/pppppppp/8/8/8/8/PPPPPPPP/RNB1KBNR w KQkq - 0 1"),
        ];

        let plain_enc = SparkFish42FullThreatsInput;
        let dequant = 1.0f32 / (((QA as f32) * (QA as f32) / ((1u32 << FT_SHIFT) as f32)) * (Q1 as f32));
        println!("\n3-Way Parity & Neuron Health Reference (Bullet f32 vs Rust Quantised, scale=220):");
        let mut max_diff_cp = 0i32;
        let mut ft_seen_alive = [false; L1_IN];
        let mut ft_nz_total = 0usize;
        let mut l1_nz_total = 0usize;
        let mut mono_start_cp = 0i32;
        let mut mono_upq_cp = 0i32;
        let mut mono_dnq_cp = 0i32;
        for &(name, fen) in SMOKE_FENS {
            let pos: ChessBoard = format!("{fen} | 0 | 0.0").parse().unwrap();
            let ob = usize::from(bullet_lib::game::outputs::OutputBuckets::bucket(
                &MaterialCount::<NUM_OUTPUT_BUCKETS>,
                &pos,
            ));

            let bullet_raw = trainer.eval(fen);
            let bullet_cp_220 = (bullet_raw * 220.0).round() as i32;

            let mut stm_acc = ft_b.clone();
            let mut ntm_acc = ft_b.clone();
            let mut stm_psqt = [0i32; NUM_OUTPUT_BUCKETS];
            let mut ntm_psqt = [0i32; NUM_OUTPUT_BUCKETS];
            let mut active_thr = 0usize;
            let mut active_pp = 0usize;
            plain_enc.map_features(&pos, |sf, nf| {
                if sf >= PSQ_INPUT_DIMS + THREAT_INPUT_DIMS {
                    active_pp += 1;
                } else if sf >= PSQ_INPUT_DIMS {
                    active_thr += 1;
                }
                for b in 0..NUM_OUTPUT_BUCKETS {
                    stm_psqt[b] += psqt_w[sf * NUM_OUTPUT_BUCKETS + b] as i32;
                    ntm_psqt[b] += psqt_w[nf * NUM_OUTPUT_BUCKETS + b] as i32;
                }
                if sf < PSQ_INPUT_DIMS {
                    let s_row = &psq_w[sf * HL_SIZE..(sf + 1) * HL_SIZE];
                    for i in 0..HL_SIZE {
                        stm_acc[i] = stm_acc[i].wrapping_add(s_row[i]);
                    }
                } else {
                    let ai = sf - PSQ_INPUT_DIMS;
                    let s_row = &aux_w[ai * HL_SIZE..(ai + 1) * HL_SIZE];
                    for i in 0..HL_SIZE {
                        stm_acc[i] = stm_acc[i].wrapping_add((s_row[i] as i16) << 1);
                    }
                }
                if nf < PSQ_INPUT_DIMS {
                    let n_row = &psq_w[nf * HL_SIZE..(nf + 1) * HL_SIZE];
                    for i in 0..HL_SIZE {
                        ntm_acc[i] = ntm_acc[i].wrapping_add(n_row[i]);
                    }
                } else {
                    let ai = nf - PSQ_INPUT_DIMS;
                    let n_row = &aux_w[ai * HL_SIZE..(ai + 1) * HL_SIZE];
                    for i in 0..HL_SIZE {
                        ntm_acc[i] = ntm_acc[i].wrapping_add((n_row[i] as i16) << 1);
                    }
                }
            });

            // 1. Dual-perspective CReLU Pairwise -> 1024 u8 in [0..126]
            let mut ft_u8 = [0u8; L1_IN];
            let mut pos_ft_nz = 0usize;
            for i in 0..HL_PAIR_SIZE {
                let sa = (stm_acc[i] as i32).clamp(0, QA as i32);
                let sb = (stm_acc[i + HL_PAIR_SIZE] as i32).clamp(0, QA as i32);
                let sv = ((sa * sb) >> FT_SHIFT) as u8;
                ft_u8[i] = sv;
                if sv > 0 {
                    pos_ft_nz += 1;
                    ft_seen_alive[i] = true;
                }

                let na = (ntm_acc[i] as i32).clamp(0, QA as i32);
                let nb = (ntm_acc[i + HL_PAIR_SIZE] as i32).clamp(0, QA as i32);
                let nv = ((na * nb) >> FT_SHIFT) as u8;
                ft_u8[HL_PAIR_SIZE + i] = nv;
                if nv > 0 {
                    pos_ft_nz += 1;
                    ft_seen_alive[HL_PAIR_SIZE + i] = true;
                }
            }
            ft_nz_total += pos_ft_nz;

            // 2. Input-level linear PSQT
            let psqt_val = ((stm_psqt[ob] - ntm_psqt[ob]) as f32) / (Q_PSQT as f32);

            // 3. L1: 1024 (u8) -> 32 -> CReLU(32) || SCReLU(32) = 64
            let mut l1_act = [0.0f32; L2_ACT_SIZE];
            let mut pos_l1_nz = 0usize;
            for o in 0..L2_SIZE {
                let row = &l1_w[(ob * L2_SIZE + o) * L1_IN..(ob * L2_SIZE + o + 1) * L1_IN];
                let mut acc_i32 = 0i32;
                for i in 0..L1_IN {
                    acc_i32 += (ft_u8[i] as i32) * (row[i] as i32);
                }
                let pre = (acc_i32 as f32) * dequant + l1_b[ob * L2_SIZE + o];
                let c = pre.clamp(0.0, 1.0);
                if c > 0.0 {
                    pos_l1_nz += 1;
                }
                l1_act[o] = c;
                l1_act[L2_SIZE + o] = c * c;
            }
            l1_nz_total += pos_l1_nz;

            // 4. L2: 64 -> 32 (SCReLU f32)
            let mut l2_act = [0.0f32; L3_SIZE];
            for o in 0..L3_SIZE {
                let row = &l2_w[(ob * L3_SIZE + o) * L2_ACT_SIZE..(ob * L3_SIZE + o + 1) * L2_ACT_SIZE];
                let mut pre = l2_b[ob * L3_SIZE + o];
                for i in 0..L2_ACT_SIZE {
                    pre += l1_act[i] * row[i];
                }
                let c = pre.clamp(0.0, 1.0);
                l2_act[o] = c * c;
            }

            // 5. L3: 32 -> 1
            let ow = &l3_w[ob * L3_SIZE..(ob + 1) * L3_SIZE];
            let mut deep_val = l3_b[ob];
            for i in 0..L3_SIZE {
                deep_val += l2_act[i] * ow[i];
            }

            let total_val = psqt_val + deep_val;
            let quant_cp_220 = (total_val * 220.0).round() as i32;
            let diff = (bullet_cp_220 - quant_cp_220).abs();
            if diff > max_diff_cp {
                max_diff_cp = diff;
            }
            if name == "mono_start" { mono_start_cp = quant_cp_220; }
            if name == "mono_w_upQ" { mono_upq_cp = quant_cp_220; }
            if name == "mono_w_dnQ" { mono_dnq_cp = quant_cp_220; }
            println!(
                "  EVAL_PARITY|{name}|ob={ob}|bullet={bullet_cp_220}|quant={quant_cp_220}|diff={diff}|ft_nz={pos_ft_nz}/{L1_IN}|l1_nz={pos_l1_nz}/{L2_SIZE}|thr={active_thr}|pp={active_pp}|{fen}"
            );
        }
        let ft_alive_union = ft_seen_alive.iter().filter(|&&x| x).count();
        let avg_ft_nz = (ft_nz_total as f64) / (SMOKE_FENS.len() as f64);
        let avg_l1_nz = (l1_nz_total as f64) / (SMOKE_FENS.len() as f64);
        println!("  Max |Bullet_f32 - Rust_quant| across all 13 probes: {max_diff_cp} cp");
        println!(
            "  Neuron health: FT pairwise union alive = {ft_alive_union}/{L1_IN} ({:.1}%), avg active/pos = {avg_ft_nz:.1}/{L1_IN} ({:.1}%), avg L1 active/pos = {avg_l1_nz:.1}/{L2_SIZE} ({:.1}%)",
            100.0 * (ft_alive_union as f64) / (L1_IN as f64),
            100.0 * avg_ft_nz / (L1_IN as f64),
            100.0 * avg_l1_nz / (L2_SIZE as f64)
        );
        println!(
            "  Material monotonicity (scale=220): upQ={mono_upq_cp} > start={mono_start_cp} > dnQ={mono_dnq_cp} => {}",
            if mono_upq_cp > mono_start_cp && mono_start_cp > mono_dnq_cp { "PASS" } else { "FAIL" }
        );
    }
}
