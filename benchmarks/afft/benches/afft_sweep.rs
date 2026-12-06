//! Strip-width sweep for the column-blocked walk (butterfly-fft#32).
//!
//! Forces column-strip widths through the `internals` schedule and reports
//! forward time per gathered-strip size. The minimum selects the
//! `BLOCKED_SCRATCH_BYTES` budget in `src/transform/walk.rs`. This bench
//! depends on the `internals` schedule, so it builds against the candidate
//! only, not the pristine base.
//!
//! Run: `cargo bench --bench afft_sweep`.

use std::hint::black_box;
use std::time::Instant;

use butterfly_fft::basis::cantor_basis;
use butterfly_fft::internals::afft_forward_bytes_blocked_strip;
use butterfly_fft::transform::TransformPlan;
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::FiniteField;

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// (points, row_len) cells to sweep.
const CELLS: &[(usize, usize)] = &[
    (32, 65_536),
    (64, 65_536),
    (128, 65_536),
    (256, 65_536),
];

/// Gathered-strip sizes to try, in KiB. The gathered strip is
/// `points * strip_width` bytes, packed contiguously in the scratch.
const GATHERED_KIB: &[usize] = &[8, 12, 16, 24, 32, 40, 48, 64, 96];

fn input_bytes(len: usize) -> Vec<u8> {
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

fn cantor_plan(points: usize) -> TransformPlan<Gf16> {
    let log = points.ilog2() as usize;
    let elements = cantor_basis::<Gf16>()
        .expect("Cantor basis for Gf16")
        .elements()
        .to_vec();
    TransformPlan::<Gf16>::with_basis(points, &elements[..log]).expect("valid Cantor plan")
}

fn main() {
    for &(points, row_len) in CELLS {
        let plan = cantor_plan(points);
        let input = input_bytes(points * row_len);
        for &kib in GATHERED_KIB {
            let gathered = kib * 1024;
            // Whole two-byte elements; the walk requires this alignment.
            let strip_width = gathered / points / 2 * 2;
            if strip_width == 0 || strip_width > row_len {
                continue;
            }
            let mut rows = input.clone();
            let mut scratch = vec![0u8; points * strip_width];
            for _ in 0..3 {
                afft_forward_bytes_blocked_strip(
                    black_box(&mut rows),
                    row_len,
                    &plan,
                    strip_width,
                    &mut scratch,
                );
            }
            let mut best = f64::MAX;
            let mut total = 0.0;
            let reps = 15;
            for _ in 0..reps {
                let start = Instant::now();
                afft_forward_bytes_blocked_strip(
                    black_box(&mut rows),
                    row_len,
                    &plan,
                    strip_width,
                    &mut scratch,
                );
                let elapsed = start.elapsed().as_secs_f64();
                best = best.min(elapsed);
                total += elapsed;
            }
            println!(
                "SWEEP p{points}_r{row_len} gathered={kib}KiB strip={strip_width} \
                 min_us={:.1} mean_us={:.1}",
                best * 1e6,
                total / reps as f64 * 1e6
            );
        }
    }
}