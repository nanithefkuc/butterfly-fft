//! Padded binary fields (`F::DEGREE < F::STORAGE_BITS`) must emit canonical
//! lanes from every byte-row entry point.
//!
//! The butterfly and conversion kernels move lanes as opaque byte strings, so
//! padding bits above the degree survive to the output unless the public
//! boundary canonicalizes them. Every test here feeds a dirty-padding copy of
//! the same field values and requires byte-identical canonical output.

use std::panic::{AssertUnwindSafe, catch_unwind};

use butterfly_fft::basis::{
    conversion_scratch_elements, interpolate_bytes_scratch, monomial_to_novel_bytes_scratch,
    monomial_to_novel_scratch, novel_to_monomial_bytes_scratch, novel_to_monomial_scratch,
};
use butterfly_fft::ntt::NttPlan;
use butterfly_fft::transform::TransformPlan;
use fgf::binary::{BinaryField, Polynomial};
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};

type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;
type Gf12 = FiniteField<2, 12, Polynomial<0x1009>>;

const LANES: usize = 3;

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

struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn elem<F: FieldBuffer>(&mut self) -> Elem<F> {
        let mut bytes = [0u8; 8];
        for byte in &mut bytes[..F::BYTES] {
            *byte = self.next_u64().to_le_bytes()[3];
        }
        F::decode(&bytes[..F::BYTES])
    }
}

/// Pack each value into `lanes` canonical little-endian lanes of one row.
// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks_mut`.
#[allow(clippy::chunks_exact_to_as_chunks)]
fn canonical_rows<F: FieldBuffer>(values: &[Elem<F>], lanes: usize) -> Vec<u8> {
    let row_len = lanes * F::BYTES;
    let mut rows = vec![0u8; values.len() * row_len];
    for (row, &value) in rows.chunks_exact_mut(row_len).zip(values) {
        for lane in row.chunks_exact_mut(F::BYTES) {
            F::encode(lane, value);
        }
    }
    rows
}

/// Set every padding bit above `F::DEGREE` in every lane.
// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks_mut`.
#[allow(clippy::chunks_exact_to_as_chunks)]
fn dirty_rows<F: FieldBuffer>(canonical: &[u8]) -> Vec<u8> {
    assert!(
        F::DEGREE < F::STORAGE_BITS,
        "fixture field must have padding bits"
    );
    let mask = ((1u64 << (F::STORAGE_BITS - F::DEGREE)) - 1) << F::DEGREE;
    let mut dirty = canonical.to_vec();
    for lane in dirty.chunks_exact_mut(F::BYTES) {
        for (byte, slot) in lane.iter_mut().enumerate() {
            *slot |= u8::try_from(mask >> (8 * byte)).unwrap_or(0);
        }
    }
    dirty
}

// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks`.
#[allow(clippy::chunks_exact_to_as_chunks)]
fn assert_canonical<F: FieldBuffer>(rows: &[u8], context: &str) {
    let mut expected = vec![0u8; F::BYTES];
    for (index, lane) in rows.chunks_exact(F::BYTES).enumerate() {
        F::encode(&mut expected, F::decode(lane));
        assert_eq!(
            lane,
            &expected[..],
            "{context}: lane {index} is noncanonical for {}",
            F::NAME
        );
    }
}

fn rows_of(rows: &[u8], row_len: usize, index: usize) -> &[u8] {
    &rows[index * row_len..(index + 1) * row_len]
}

/// The element with the little-endian bit pattern `1 << bit`.
fn element_from_bit<F: FieldBuffer>(bit: usize) -> Elem<F> {
    let value = 1u64 << bit;
    let bytes = value.to_le_bytes();
    F::decode(&bytes[..F::BYTES])
}

#[test]
fn full_transform_paths_canonicalize_padded_lanes() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let cap = (F::DEGREE as usize).min(4);
        for log_size in 0..=cap {
            let size = 1usize << log_size;
            let plan = TransformPlan::<F>::new(size);
            let row_len = LANES * F::BYTES;
            let values: Vec<Elem<F>> = (0..size).map(|_| rng.elem::<F>()).collect();
            let canonical = canonical_rows::<F>(&values, LANES);
            let dirty = dirty_rows::<F>(&canonical);

            // forward_bytes: dirty and canonical ingress agree byte-for-byte.
            let mut reference = canonical.clone();
            plan.forward_bytes(&mut reference, row_len);
            let mut rows = dirty.clone();
            plan.forward_bytes(&mut rows, row_len);
            assert_eq!(rows, reference, "forward size {size}");
            assert_canonical::<F>(&rows, "forward");

            // inverse_bytes: same property in the other direction.
            let evaluation_dirty = dirty_rows::<F>(&reference);
            let mut inverse_reference = reference.clone();
            plan.inverse_bytes(&mut inverse_reference, row_len);
            let mut inverse = evaluation_dirty;
            plan.inverse_bytes(&mut inverse, row_len);
            assert_eq!(inverse, inverse_reference, "inverse size {size}");
            assert_canonical::<F>(&inverse, "inverse");

            // forward_bytes_selected: only selected rows are final outputs.
            let selected: Vec<usize> = (0..size).step_by(2).collect();
            let mut selected_reference = canonical.clone();
            plan.forward_bytes_selected(&mut selected_reference, row_len, &selected);
            let mut selected_rows = dirty.clone();
            plan.forward_bytes_selected(&mut selected_rows, row_len, &selected);
            for &index in &selected {
                assert_eq!(
                    rows_of(&selected_rows, row_len, index),
                    rows_of(&selected_reference, row_len, index),
                    "selected row {index} size {size}"
                );
            }
            assert_canonical::<F>(&selected_rows, "selected");

            // forward_bytes_range: same restriction, contiguous output.
            let range = 0..size;
            let mut range_reference = canonical.clone();
            plan.forward_bytes_range(&mut range_reference, row_len, range.clone());
            let mut range_rows = dirty.clone();
            plan.forward_bytes_range(&mut range_rows, row_len, range.clone());
            assert_eq!(range_rows, range_reference, "range size {size}");
            assert_canonical::<F>(&range_rows, "range");

            // forward_bytes_truncated_range with a nonzero active prefix.
            let active = size.div_ceil(2).max(1);
            let mut truncated_values = values[..active].to_vec();
            truncated_values.resize(size, Elem::<F>::ZERO);
            let truncated_canonical = canonical_rows::<F>(&truncated_values, LANES);
            let truncated_dirty = dirty_rows::<F>(&truncated_canonical);
            let mut truncated_reference = truncated_canonical.clone();
            plan.forward_bytes_truncated_range(
                &mut truncated_reference,
                row_len,
                active,
                range.clone(),
            );
            let mut truncated_rows = truncated_dirty;
            plan.forward_bytes_truncated_range(&mut truncated_rows, row_len, active, range.clone());
            for index in range.clone() {
                assert_eq!(
                    rows_of(&truncated_rows, row_len, index),
                    rows_of(&truncated_reference, row_len, index),
                    "truncated row {index} size {size} active {active}"
                );
            }
        }
    }
    check::<Gf4>(0x1234_5678_9abc_def0);
    check::<Gf12>(0x0fed_cba9_8765_4321);
}

#[test]
fn inactive_truncated_range_canonicalizes_only_the_requested_rows() {
    fn check<F: BinaryField + FieldBuffer>(_seed: u64) {
        let cap = (F::DEGREE as usize).min(4);
        for log_size in 1..=cap {
            let size = 1usize << log_size;
            let plan = TransformPlan::<F>::new(size);
            let row_len = LANES * F::BYTES;
            let zeros = canonical_rows::<F>(&vec![Elem::<F>::ZERO; size], LANES);
            let dirty = dirty_rows::<F>(&zeros);

            for range in [0..size, 0..size / 2, size / 4..size] {
                let mut rows = dirty.clone();
                plan.forward_bytes_truncated_range(&mut rows, row_len, 0, range.clone());
                for index in 0..size {
                    let row = rows_of(&rows, row_len, index);
                    if range.contains(&index) {
                        assert!(
                            row.iter().all(|&byte| byte == 0),
                            "range row {index} was not canonicalized (size {size})"
                        );
                    } else {
                        assert_eq!(
                            row,
                            rows_of(&dirty, row_len, index),
                            "out-of-range row {index} was modified (size {size})"
                        );
                    }
                }
            }
        }
    }
    check::<Gf4>(0x0102_0304_0506_0708);
    check::<Gf12>(0x0807_0605_0403_0201);
}

#[test]
fn high_coset_range_supports_size_two_and_canonicalizes() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let cap = (F::DEGREE as usize).min(4);
        for log_size in 1..=cap {
            let size = 1usize << log_size;
            let half = size / 2;
            let row_len = LANES * F::BYTES;
            let basis: Vec<Elem<F>> = (0..log_size).map(element_from_bit::<F>).collect();
            let shift = element_from_bit::<F>(0).add(element_from_bit::<F>(1));
            let plans = [
                ("plain", TransformPlan::<F>::new(size)),
                (
                    "shifted",
                    TransformPlan::<F>::with_basis_and_shift(size, &basis, shift).unwrap(),
                ),
            ];
            for (label, plan) in plans {
                let values: Vec<Elem<F>> = (0..half).map(|_| rng.elem::<F>()).collect();
                let mut full_values = values.clone();
                full_values.resize(size, Elem::<F>::ZERO);
                let mut reference = canonical_rows::<F>(&full_values, LANES);
                plan.forward_bytes(&mut reference, row_len);

                let canonical = canonical_rows::<F>(&values, LANES);
                let dirty = dirty_rows::<F>(&canonical);
                let ranges = [0..half, 0..half / 2, half / 2..half];
                for range in ranges {
                    let mut rows = dirty.clone();
                    plan.forward_bytes_high_coset_range(&mut rows, row_len, range.clone());
                    for index in range {
                        assert_eq!(
                            rows_of(&rows, row_len, index),
                            rows_of(&reference, row_len, half + index),
                            "{label} high coset row {index} size {size}"
                        );
                        assert_canonical::<F>(
                            rows_of(&rows, row_len, index),
                            &format!("{label} high coset row {index} size {size}"),
                        );
                    }
                }
            }
        }

        let mut row = vec![0u8; F::BYTES];
        let pristine = row.clone();
        let panic = catch_unwind(AssertUnwindSafe(|| {
            TransformPlan::<F>::new(1).forward_bytes_high_coset_range(&mut row, F::BYTES, 0..0);
        }))
        .expect_err("size-one high coset must panic");
        assert_panic_contains(&panic, "plan size 1 is unsupported: need at least 2");
        assert_eq!(row, pristine);
    }
    check::<Gf4>(0x1111_2222_3333_4444);
    check::<Gf12>(0x5555_6666_7777_8888);
}

#[test]
fn inverse_truncated_canonicalizes_the_read_subtree() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let cap = (F::DEGREE as usize).min(4);
        for log_size in 1..=cap {
            let size = 1usize << log_size;
            let plan = TransformPlan::<F>::new(size);
            let row_len = LANES * F::BYTES;
            for active in 1..=size {
                let mut values: Vec<Elem<F>> = (0..size).map(|_| rng.elem::<F>()).collect();
                values[active..].fill(Elem::<F>::ZERO);
                let mut evaluations = values.clone();
                plan.forward(&mut evaluations);
                let canonical = canonical_rows::<F>(&evaluations, LANES);
                let dirty = dirty_rows::<F>(&canonical);
                let scratch_rows = plan.inverse_bytes_truncated_scratch_rows(active);

                let mut reference = canonical.clone();
                let mut reference_scratch = vec![0u8; scratch_rows * row_len];
                plan.inverse_bytes_truncated_scratch(
                    &mut reference,
                    row_len,
                    active,
                    &mut reference_scratch,
                );
                let mut rows = dirty;
                let mut scratch = vec![0u8; scratch_rows * row_len];
                plan.inverse_bytes_truncated_scratch(&mut rows, row_len, active, &mut scratch);

                let prefix = active * row_len;
                assert_eq!(
                    &rows[..prefix],
                    &reference[..prefix],
                    "inverse truncated prefix size {size} active {active}"
                );
                let expected_coefficients = canonical_rows::<F>(&values, LANES);
                for index in 0..active {
                    assert_canonical::<F>(
                        rows_of(&rows, row_len, index),
                        &format!("inverse truncated row {index} size {size} active {active}"),
                    );
                    assert_eq!(
                        rows_of(&rows, row_len, index),
                        rows_of(&expected_coefficients, row_len, index),
                        "inverse truncated coefficient {index} size {size} active {active}"
                    );
                }
            }
        }
    }
    check::<Gf4>(0x0a0b_0c0d_0e0f_1011);
    check::<Gf12>(0x1213_1415_1617_1819);
}

#[test]
fn derivative_paths_canonicalize_padded_lanes() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let cap = (F::DEGREE as usize).min(3);
        for log_size in 1..=cap {
            let size = 1usize << log_size;
            let plan = TransformPlan::<F>::new(size);
            let row_len = LANES * F::BYTES;
            let values: Vec<Elem<F>> = (0..size).map(|_| rng.elem::<F>()).collect();
            let canonical = canonical_rows::<F>(&values, LANES);
            let dirty = dirty_rows::<F>(&canonical);

            let mut expected = vec![Elem::<F>::ZERO; size];
            plan.derivative_into(&mut expected, &values);
            let expected_rows = canonical_rows::<F>(&expected, LANES);

            // Production dispatch and every exposed schedule.
            let mut derivative = vec![0xA5u8; size * row_len];
            plan.derivative_into_bytes(&mut derivative, row_len, &dirty);
            assert_eq!(derivative, expected_rows, "derivative size {size}");
            assert_canonical::<F>(&derivative, "derivative");

            // Augmented derivative: dirty ingress is byte-identical to the
            // canonical ingress run.
            let mut augmented_reference = canonical.clone();
            plan.derivative_plus_identity_bytes(&mut augmented_reference, row_len);
            let mut augmented = dirty;
            plan.derivative_plus_identity_bytes(&mut augmented, row_len);
            assert_eq!(augmented, augmented_reference, "augmented size {size}");
            assert_canonical::<F>(&augmented, "augmented");
        }
    }
    check::<Gf4>(0x2021_2223_2425_2627);
    check::<Gf12>(0x2829_2a2b_2c2d_2e2f);
}

#[test]
fn basis_conversions_canonicalize_padded_lanes() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let cap = (F::DEGREE as usize).min(4);
        for log_size in 0..=cap {
            let size = 1usize << log_size;
            let plan = TransformPlan::<F>::new(size);
            let row_len = LANES * F::BYTES;
            let scratch_bytes = conversion_scratch_elements(size) * row_len;
            let values: Vec<Elem<F>> = (0..size).map(|_| rng.elem::<F>()).collect();
            let canonical = canonical_rows::<F>(&values, LANES);
            let dirty = dirty_rows::<F>(&canonical);

            let mut monomial_reference = canonical.clone();
            let mut reference_scratch = vec![0u8; scratch_bytes];
            monomial_to_novel_bytes_scratch(
                &mut monomial_reference,
                row_len,
                &plan,
                &mut reference_scratch,
            );
            let mut monomial = dirty.clone();
            let mut scratch = vec![0u8; scratch_bytes];
            monomial_to_novel_bytes_scratch(&mut monomial, row_len, &plan, &mut scratch);
            assert_eq!(monomial, monomial_reference, "monomial->novel size {size}");
            assert_canonical::<F>(&monomial, "monomial->novel");

            let mut novel_reference = canonical.clone();
            let mut reference_scratch = vec![0u8; scratch_bytes];
            novel_to_monomial_bytes_scratch(
                &mut novel_reference,
                row_len,
                &plan,
                &mut reference_scratch,
            );
            let mut novel = dirty.clone();
            let mut scratch = vec![0u8; scratch_bytes];
            novel_to_monomial_bytes_scratch(&mut novel, row_len, &plan, &mut scratch);
            assert_eq!(novel, novel_reference, "novel->monomial size {size}");
            assert_canonical::<F>(&novel, "novel->monomial");

            // Interpolation composes both conversions over dirty evaluations.
            let mut interpolated_reference = canonical.clone();
            let mut reference_scratch = vec![0u8; scratch_bytes];
            interpolate_bytes_scratch(
                &mut interpolated_reference,
                row_len,
                &plan,
                &mut reference_scratch,
            );
            let mut interpolated = dirty;
            let mut scratch = vec![0u8; scratch_bytes];
            interpolate_bytes_scratch(&mut interpolated, row_len, &plan, &mut scratch);
            assert_eq!(
                interpolated, interpolated_reference,
                "interpolate size {size}"
            );
            assert_canonical::<F>(&interpolated, "interpolate");
        }
    }
    check::<Gf4>(0x3031_3233_3435_3637);
    check::<Gf12>(0x3839_3a3b_3c3d_3e3f);
}

#[test]
fn forward_truncated_range_ignores_inactive_garbage_rows() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let size = 4;
        let active = 3;
        let plan = TransformPlan::<F>::new(size);
        let row_len = LANES * F::BYTES;
        let values: Vec<Elem<F>> = (0..active).map(|_| rng.elem::<F>()).collect();
        let mut padded = values.clone();
        padded.resize(size, Elem::<F>::ZERO);
        let canonical = canonical_rows::<F>(&padded, LANES);
        let mut rows = dirty_rows::<F>(&canonical);
        // Nonzero garbage in the inactive tail must never be read.
        rows[active * row_len..].fill(0xFF);

        let mut reference = canonical.clone();
        plan.forward_bytes(&mut reference, row_len);
        plan.forward_bytes_truncated_range(&mut rows, row_len, active, 0..size);
        assert_eq!(rows, reference, "truncated range read the inactive rows");
    }
    check::<Gf4>(0x5051_5253_5455_5657);
    check::<Gf12>(0x5859_5a5b_5c5d_5e5f);
}

#[test]
fn inverse_truncated_scratch_preserves_inactive_rows() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        let size = 4;
        let active = 3;
        let plan = TransformPlan::<F>::new(size);
        let row_len = LANES * F::BYTES;
        let values: Vec<Elem<F>> = (0..active).map(|_| rng.elem::<F>()).collect();
        let mut padded = values.clone();
        padded.resize(size, Elem::<F>::ZERO);
        let mut evaluations = padded.clone();
        plan.forward(&mut evaluations);
        let canonical = canonical_rows::<F>(&evaluations, LANES);
        let mut rows = dirty_rows::<F>(&canonical);
        let sentinel = vec![0xFEu8; row_len];
        rows[active * row_len..(active + 1) * row_len].copy_from_slice(&sentinel);

        let scratch_rows = plan.inverse_bytes_truncated_scratch_rows(active);
        let mut scratch = vec![0u8; scratch_rows * row_len];
        plan.inverse_bytes_truncated_scratch(&mut rows, row_len, active, &mut scratch);

        let expected = canonical_rows::<F>(&values, LANES);
        for index in 0..active {
            assert_eq!(
                rows_of(&rows, row_len, index),
                rows_of(&expected, row_len, index),
                "inverse truncated coefficient {index}"
            );
        }
        assert_eq!(
            rows_of(&rows, row_len, active),
            &sentinel[..],
            "inverse truncated modified the inactive row"
        );
    }
    check::<Gf4>(0x6061_6263_6465_6667);
    check::<Gf12>(0x6869_6a6b_6c6d_6e6f);
}

#[test]
fn derivative_matches_monomial_differentiation_from_dirty_coefficients() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        for log_size in 1..=4 {
            let size = 1usize << log_size;
            let plan = TransformPlan::<F>::new(size);
            let row_len = LANES * F::BYTES;
            let values: Vec<Elem<F>> = (0..size).map(|_| rng.elem::<F>()).collect();
            let canonical = canonical_rows::<F>(&values, LANES);
            let dirty = dirty_rows::<F>(&canonical);

            // Independent oracle: differentiate in monomial coordinates,
            // where x^e has derivative e·x^(e-1), then convert back.
            let scratch_len = conversion_scratch_elements(size);
            let mut scratch = vec![Elem::<F>::ZERO; scratch_len];
            let mut monomial = values.clone();
            novel_to_monomial_scratch(&mut monomial, &plan, &mut scratch);
            let mut derivative_monomial = vec![Elem::<F>::ZERO; size];
            for exponent in 1..size {
                if exponent & 1 == 1 {
                    derivative_monomial[exponent - 1] = monomial[exponent];
                }
            }
            let mut derivative_novel = derivative_monomial;
            monomial_to_novel_scratch(&mut derivative_novel, &plan, &mut scratch);
            let expected = canonical_rows::<F>(&derivative_novel, LANES);

            let pristine = dirty.clone();
            let mut derivative = vec![0xA5u8; size * row_len];
            plan.derivative_into_bytes(&mut derivative, row_len, &dirty);
            assert_eq!(derivative, expected, "derivative size {size}");
            assert_eq!(dirty, pristine, "derivative modified its coefficients");
            assert_canonical::<F>(&derivative, "derivative");
        }
    }
    check::<Gf4>(0x7071_7273_7475_7677);
}

#[test]
fn ntt_size_one_canonicalizes_padded_lanes() {
    let mut rng = Rng(0x4041_4243_4445_4647);
    let plan = NttPlan::<Gf4>::new(1);
    let row_len = LANES * Gf4::BYTES;
    let values: Vec<Elem<Gf4>> = (0..1).map(|_| rng.elem::<Gf4>()).collect();
    let canonical = canonical_rows::<Gf4>(&values, LANES);
    let dirty = dirty_rows::<Gf4>(&canonical);

    let mut scratch = plan.scratch(row_len);
    let mut forward = dirty.clone();
    plan.forward_bytes_scratch(&mut forward, row_len, &mut scratch);
    assert_eq!(forward, canonical);
    assert_canonical::<Gf4>(&forward, "ntt forward size one");

    let mut scratch = plan.scratch(row_len);
    let mut inverse = dirty;
    plan.inverse_bytes_scratch(&mut inverse, row_len, &mut scratch);
    assert_eq!(inverse, canonical);
    assert_canonical::<Gf4>(&inverse, "ntt inverse size one");
}
