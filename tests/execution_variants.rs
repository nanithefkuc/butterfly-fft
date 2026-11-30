#![cfg(feature = "std")]

//! Differential coverage for the restricted execution models.
//!
//! Every variant is checked against the full element-domain transform, which
//! the in-crate tests anchor to a naive O(n²) novel-basis evaluation. The
//! angles here are the ones single-element rows cannot reach:
//!
//! - **Multi-element rows.** The walkers compute `half_rows` from
//!   `rows.len() / 2 / row_len` and slice copies as `active * row_len`; with
//!   one element per row those two units coincide and a unit confusion is
//!   invisible. Every case below uses several elements per row, with
//!   independent payload per lane.
//! - **Awkward truncations.** `active` values that are neither halves nor
//!   powers of two drive the `active > half` branch of the truncated inverse
//!   several levels deep, where the scratch-based tail subtraction runs.
//! - **Sub-ranges of the high coset**, not just the whole half.

use butterfly_fft::transform::TransformPlan;
use fgf::binary::{AES, BinaryField, Polynomial, Rijndael16};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FiniteField};

use std::panic::{AssertUnwindSafe, catch_unwind};

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// Assert that a caught panic's message contains `fragment` (S2).
fn assert_panic_contains(payload: &Box<dyn std::any::Any + Send>, fragment: &str) {
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .expect("panic payload must be a string");
    assert!(
        message.contains(fragment),
        "panic message {message:?} does not contain {fragment:?}"
    );
}

/// Deterministic per-test element stream.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn elem<F: FieldBuffer>(&mut self) -> Elem<F> {
        F::decode(&self.next_u64().to_le_bytes()[..F::BYTES])
    }
}

/// `lanes` independent coefficient vectors of `size` elements each.
fn random_lanes<F: FieldBuffer>(rng: &mut Rng, lanes: usize, size: usize) -> Vec<Vec<Elem<F>>> {
    (0..lanes)
        .map(|_| (0..size).map(|_| rng.elem::<F>()).collect())
        .collect()
}

/// Interleave lanes into byte rows: row `i` holds lane `l`'s element `i` at
/// byte offset `l * F::BYTES`.
fn pack<F: FieldBuffer>(lanes: &[Vec<Elem<F>>], rows_used: usize) -> Vec<u8> {
    let row_len = lanes.len() * F::BYTES;
    let mut rows = vec![0u8; rows_used * row_len];
    for (lane_index, lane) in lanes.iter().enumerate() {
        for (row, &value) in lane.iter().take(rows_used).enumerate() {
            let start = row * row_len + lane_index * F::BYTES;
            F::encode(&mut rows[start..start + F::BYTES], value);
        }
    }
    rows
}

fn unpack<F: FieldBuffer>(rows: &[u8], lanes: usize, row: usize, lane: usize) -> Elem<F> {
    let start = row * lanes * F::BYTES + lane * F::BYTES;
    F::decode(&rows[start..start + F::BYTES])
}

/// Full forward transform of each lane, in the element domain.
fn forward_lanes<F: BinaryField + FieldBuffer>(
    plan: &TransformPlan<F>,
    lanes: &[Vec<Elem<F>>],
) -> Vec<Vec<Elem<F>>> {
    lanes
        .iter()
        .map(|lane| {
            let mut values = lane.clone();
            plan.forward(&mut values);
            values
        })
        .collect()
}

/// Assert that every lane of `rows` matches `reference` on `indices`.
fn assert_rows<F: FieldBuffer>(
    rows: &[u8],
    lanes: usize,
    reference: &[Vec<Elem<F>>],
    indices: impl IntoIterator<Item = usize>,
    what: &str,
) {
    for index in indices {
        for (lane, expected) in reference.iter().enumerate().take(lanes) {
            assert_eq!(
                unpack::<F>(rows, lanes, index, lane),
                expected[index],
                "{} row {index} lane {lane} ({})",
                what,
                F::NAME
            );
        }
    }
}

const LANES: usize = 3;

/// Sweep ceiling: the exhaustive range/truncation enumerations are
/// quadratic in the size, so the miri run checks the same boundary classes
/// (multi-element rows, awkward truncations, sub-ranges) at smaller sizes.
fn max_log() -> usize {
    if cfg!(miri) { 4 } else { 7 }
}

fn selected_matches_full<F: BinaryField + FieldBuffer>(seed: u64) {
    let mut rng = Rng(seed);
    for log_size in 1..=max_log() {
        let size = 1 << log_size;
        let plan = TransformPlan::<F>::new(size);
        let lanes = random_lanes::<F>(&mut rng, LANES, size);
        let reference = forward_lanes(&plan, &lanes);
        let row_len = LANES * F::BYTES;

        // Every prime-strided subset, plus a pseudo-random one, plus the
        // extremes.
        let mut subsets: Vec<Vec<usize>> = vec![
            vec![0],
            vec![size - 1],
            (0..size).collect(),
            (0..size).step_by(5).collect(),
        ];
        let mut random: Vec<usize> = (0..size)
            .filter(|_| rng.next_u64().is_multiple_of(3))
            .collect::<Vec<_>>();
        random.dedup();
        subsets.push(random);

        for selected in &subsets {
            let mut rows = pack::<F>(&lanes, size);
            plan.forward_bytes_selected(&mut rows, row_len, selected);
            assert_rows::<F>(
                &rows,
                LANES,
                &reference,
                selected.iter().copied(),
                "selected",
            );
        }
    }
}

#[test]
fn selected_matches_full_transform_on_wide_rows() {
    selected_matches_full::<Gf8B>(0x1234_5678_9abc_def0);
    selected_matches_full::<Gf16>(0x0fed_cba9_8765_4321);
}

fn range_matches_full<F: BinaryField + FieldBuffer>(seed: u64) {
    let mut rng = Rng(seed);
    for log_size in 1..=max_log() {
        let size = 1 << log_size;
        let plan = TransformPlan::<F>::new(size);
        let lanes = random_lanes::<F>(&mut rng, LANES, size);
        let reference = forward_lanes(&plan, &lanes);
        let row_len = LANES * F::BYTES;

        for start in 0..size {
            for end in start..=size {
                let mut rows = pack::<F>(&lanes, size);
                plan.forward_bytes_range(&mut rows, row_len, start..end);
                assert_rows::<F>(&rows, LANES, &reference, start..end, "range");
            }
        }
    }
}

#[test]
fn every_contiguous_range_matches_full_transform() {
    range_matches_full::<Gf8B>(0xdead_beef_cafe_0001);
    range_matches_full::<Gf16>(0xdead_beef_cafe_0002);
}

fn trunc_range_matches_padded<F: BinaryField + FieldBuffer>(seed: u64) {
    let mut rng = Rng(seed);
    for log_size in 1..=max_log() {
        let size = 1 << log_size;
        let plan = TransformPlan::<F>::new(size);
        let row_len = LANES * F::BYTES;

        for active in 1..=size {
            // Coefficients beyond `active` are zero: that is the contract
            // the truncated walker exploits.
            let mut lanes = random_lanes::<F>(&mut rng, LANES, size);
            for lane in &mut lanes {
                lane[active..].fill(Elem::<F>::ZERO);
            }
            let reference = forward_lanes(&plan, &lanes);

            for range in [
                0..size,
                0..1,
                size - 1..size,
                size / 2..size,
                active.min(size - 1)..size,
            ] {
                let mut rows = pack::<F>(&lanes, size);
                plan.forward_bytes_truncated_range(&mut rows, row_len, active, range.clone());
                assert_rows::<F>(&rows, LANES, &reference, range, "trunc");
            }
        }
    }
}

#[test]
fn truncated_forward_matches_zero_padded_full_transform() {
    trunc_range_matches_padded::<Gf8B>(0xfeed_face_0000_0001);
    trunc_range_matches_padded::<Gf16>(0xfeed_face_0000_0002);
}

/// `active == 0` means "nothing to evaluate": the buffer must be untouched.
#[test]
fn truncated_forward_with_no_active_prefix_is_a_no_op() {
    let plan = TransformPlan::<Gf16>::new(16);
    let mut rng = Rng(0x5555_aaaa_5555_aaaa);
    let lanes = random_lanes::<Gf16>(&mut rng, LANES, 16);
    let original = pack::<Gf16>(&lanes, 16);
    let mut rows = original.clone();
    plan.forward_bytes_truncated_range(&mut rows, LANES * 2, 0, 0..16);
    assert_eq!(rows, original);
    // An empty output range is equally inert.
    plan.forward_bytes_range(&mut rows, LANES * 2, 4..4);
    assert_eq!(rows, original);
}

fn high_coset_matches_full<F: BinaryField + FieldBuffer>(seed: u64) {
    let mut rng = Rng(seed);
    for log_size in 2..=max_log() {
        let size = 1 << log_size;
        let half = size / 2;
        let plan = TransformPlan::<F>::new(size);
        let row_len = LANES * F::BYTES;

        // The high coset evaluates `half` coefficients zero-padded to the
        // full domain, and reports transform points `half..size`.
        let mut lanes = random_lanes::<F>(&mut rng, LANES, size);
        for lane in &mut lanes {
            lane[half..].fill(Elem::<F>::ZERO);
        }
        let reference = forward_lanes(&plan, &lanes);

        for start in 0..half {
            for end in start..=half {
                let mut rows = pack::<F>(&lanes, half);
                plan.forward_bytes_high_coset_range(&mut rows, row_len, start..end);
                for index in start..end {
                    for (lane, expected) in reference.iter().enumerate().take(LANES) {
                        assert_eq!(
                            unpack::<F>(&rows, LANES, index, lane),
                            expected[half + index],
                            "high coset row {index} lane {lane} size {size} ({})",
                            F::NAME
                        );
                    }
                }
            }
        }
    }
}

#[test]
fn high_coset_sub_ranges_match_full_transform() {
    high_coset_matches_full::<Gf8B>(0xabcd_ef01_2345_6789);
    high_coset_matches_full::<Gf16>(0x9876_5432_10fe_dcba);
}

fn inverse_truncated_recovers<F: BinaryField + FieldBuffer>(seed: u64) {
    let mut rng = Rng(seed);
    for log_size in 1..=max_log() {
        let size = 1 << log_size;
        let plan = TransformPlan::<F>::new(size);
        let row_len = LANES * F::BYTES;

        for active in 1..=size {
            let mut lanes = random_lanes::<F>(&mut rng, LANES, size);
            for lane in &mut lanes {
                lane[active..].fill(Elem::<F>::ZERO);
            }
            let evaluations = forward_lanes(&plan, &lanes);

            let mut rows = pack::<F>(&evaluations, size);
            let scratch_rows = plan.inverse_bytes_truncated_scratch_rows(active);
            // Poison the scratch: a walker that reads it before writing must
            // not pass.
            let mut scratch = vec![0xA5u8; scratch_rows * row_len];
            plan.inverse_bytes_truncated_scratch(&mut rows, row_len, active, &mut scratch);
            assert_rows::<F>(&rows, LANES, &lanes, 0..active, "inverse truncated");
        }
    }
}

#[test]
fn truncated_inverse_recovers_every_active_prefix() {
    inverse_truncated_recovers::<Gf8B>(0x0102_0304_0506_0708);
    inverse_truncated_recovers::<Gf16>(0x0807_0605_0403_0201);
}

/// The scratch requirement must be exactly what the walker uses: one byte
/// less has to be rejected, and the stated amount has to suffice.
#[test]
fn scratch_sizing_is_tight() {
    let plan = TransformPlan::<Gf16>::new(64);
    let row_len = 2;
    for active in 1..=64usize {
        let rows_needed = plan.inverse_bytes_truncated_scratch_rows(active);
        if rows_needed == 0 {
            continue;
        }
        let pristine = vec![0u8; 64 * row_len];
        let mut rows = pristine.clone();
        let mut short = vec![0u8; rows_needed * row_len - 1];
        let short_pristine = short.clone();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            plan.inverse_bytes_truncated_scratch(&mut rows, row_len, active, &mut short);
        }))
        .expect_err("active {active} accepted undersized scratch");
        assert_panic_contains(&panic, "scratch too small");
        assert_eq!(rows, pristine, "active {active} mutated rows");
        assert_eq!(short, short_pristine, "active {active} mutated scratch");
    }
}

#[test]
fn invalid_geometry_preserves_destination_and_workspace() {
    let plan = TransformPlan::<Gf16>::new(8);
    let mut rows = [0x5au8; 16];
    let mut scratch = [0xa5u8; 8];
    let rows_pristine = rows;
    let scratch_pristine = scratch;

    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_selected(&mut rows, 2, &[8]);
    }))
    .expect_err("out-of-range selection must panic");
    assert_panic_contains(&panic, "selected rows must be in range");
    assert_eq!(rows, rows_pristine);

    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_truncated_range(&mut rows, 2, 9, 0..8);
    }))
    .expect_err("oversized active prefix must panic");
    assert_panic_contains(&panic, "active prefix 9 is invalid for size 8");
    assert_eq!(rows, rows_pristine);

    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.inverse_bytes_truncated_scratch(&mut rows, 2, 0, &mut scratch);
    }))
    .expect_err("zero active prefix must panic");
    assert_panic_contains(&panic, "active prefix 0 is invalid for size 8");
    assert_eq!(rows, rows_pristine);
    assert_eq!(scratch, scratch_pristine);

    let minimal = TransformPlan::<Gf16>::new(1);
    let mut row = [0x5au8; 2];
    let panic = catch_unwind(AssertUnwindSafe(|| {
        minimal.forward_bytes_high_coset_range(&mut row, 2, 0..0);
    }))
    .expect_err("size-one high coset must panic");
    assert_panic_contains(&panic, "plan size 1 is unsupported: need at least 2");
    assert_eq!(row, [0x5a; 2]);
}
