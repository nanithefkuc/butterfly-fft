//! Monomial ↔ novel coefficient-basis conversion.
//!
//! The novel basis is `X_i(x) = ∏_j W̄_j(x)^{bit_j(i)}`. Direct
//! term-rewriting is `O(n²)`; the recursion below is `O(n log² n)` and
//! reads the transform's own split as polynomial algebra:
//!
//! ```text
//! f = Σ_{i < n} a_i X_i = f_lo(x) + W̄_{k-1}(x) · f_hi(x)
//! ```
//!
//! where `f_lo` and `f_hi` are the conversions of the two coefficient
//! halves over dimension `k-1`. Novel → monomial multiplies by the sparse
//! linearized `W̄_{k-1}` (`k` nonzero terms) on the way up; monomial → novel
//! divides by it on the way down. Both are `O(n·k)` per level.
//!
//! Invalid buffer lengths, scratch lengths, or byte-row geometry panic
//! before any coefficients or scratch are mutated.

use ::alloc::vec;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};

use crate::transform::TransformPlan;

/// Number of field elements required by scratch-taking coefficient
/// conversions for a domain of `size` coefficients.
#[inline]
#[must_use]
pub const fn conversion_scratch_elements(size: usize) -> usize {
    size / 2
}

/// Rewrite novel-basis coefficients as monomial coefficients in place.
///
/// On return `coefficients[d]` is the coefficient of `x^d` in the same
/// polynomial. Allocates one scratch buffer of `size / 2` elements.
///
/// # Panics
/// Panics unless `coefficients.len() == plan.size()`.
pub fn novel_to_monomial<F: BinaryField + FieldBuffer>(
    coefficients: &mut [Elem<F>],
    plan: &TransformPlan<F>,
) {
    check_len("novel_to_monomial", coefficients.len(), plan.size());
    if plan.log_size() == 0 {
        return;
    }
    let mut scratch = vec![Elem::<F>::ZERO; conversion_scratch_elements(plan.size())];
    novel_to_monomial_node(coefficients, plan, plan.log_size(), &mut scratch);
}
/// Rewrite novel-basis coefficients as monomial coefficients in place using
/// caller-provided scratch.
///
/// This allocation-free variant requires at least
/// [`conversion_scratch_elements`]`(plan.size())` scratch elements. All
/// coefficient entries are final outputs on return.
///
/// # Panics
/// Panics unless `coefficients.len() == plan.size()` and `scratch` is large
/// enough.
pub fn novel_to_monomial_scratch<F: BinaryField + FieldBuffer>(
    coefficients: &mut [Elem<F>],
    plan: &TransformPlan<F>,
    scratch: &mut [Elem<F>],
) {
    check_len("novel_to_monomial_scratch", coefficients.len(), plan.size());
    let required = conversion_scratch_elements(plan.size());
    check_min_len(
        "novel_to_monomial_scratch",
        scratch.len(),
        required,
        "coefficients",
    );
    if plan.log_size() != 0 {
        novel_to_monomial_node(
            coefficients,
            plan,
            plan.log_size(),
            &mut scratch[..required],
        );
    }
}

/// Rewrite monomial coefficients as novel-basis coefficients in place, the
/// inverse of [`novel_to_monomial`].
///
/// # Panics
/// Panics unless `coefficients.len() == plan.size()`.
pub fn monomial_to_novel<F: BinaryField + FieldBuffer>(
    coefficients: &mut [Elem<F>],
    plan: &TransformPlan<F>,
) {
    check_len("monomial_to_novel", coefficients.len(), plan.size());
    if plan.log_size() == 0 {
        return;
    }
    let mut scratch = vec![Elem::<F>::ZERO; conversion_scratch_elements(plan.size())];
    monomial_to_novel_node(coefficients, plan, plan.log_size(), &mut scratch);
}
/// Rewrite monomial coefficients as novel-basis coefficients in place using
/// caller-provided scratch.
///
/// This allocation-free variant requires at least
/// [`conversion_scratch_elements`]`(plan.size())` scratch elements. All
/// coefficient entries are final outputs on return.
///
/// # Panics
/// Panics unless `coefficients.len() == plan.size()` and `scratch` is large
/// enough.
pub fn monomial_to_novel_scratch<F: BinaryField + FieldBuffer>(
    coefficients: &mut [Elem<F>],
    plan: &TransformPlan<F>,
    scratch: &mut [Elem<F>],
) {
    check_len("monomial_to_novel_scratch", coefficients.len(), plan.size());
    let required = conversion_scratch_elements(plan.size());
    check_min_len(
        "monomial_to_novel_scratch",
        scratch.len(),
        required,
        "coefficients",
    );
    if plan.log_size() != 0 {
        monomial_to_novel_node(
            coefficients,
            plan,
            plan.log_size(),
            &mut scratch[..required],
        );
    }
}

/// Rewrite SIMD-batched novel-basis coefficient rows as monomial coefficient
/// rows in place.
///
/// Row `d` contains one or more packed field elements, each an independent
/// polynomial lane. On return every row is a final output: row `d` contains
/// the monomial coefficient of `x^d` for each lane. `scratch` must hold at
/// least `plan.size() / 2` rows of `row_len` bytes.
///
/// # Panics
/// Panics unless `coefficients` holds exactly `plan.size()` rows and
/// `scratch` is large enough. Also panics for zero or partial-element row
/// lengths and total byte lengths not representable by [`usize`]. Nothing
/// is mutated before every check passes.
pub fn novel_to_monomial_bytes_scratch<F: BinaryField + FieldBuffer>(
    coefficients: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    scratch: &mut [u8],
) {
    let required = check_byte_geometry::<F>(
        "novel_to_monomial_bytes_scratch",
        coefficients.len(),
        row_len,
        plan.size(),
    );
    check_min_len(
        "novel_to_monomial_bytes_scratch",
        scratch.len(),
        required,
        "bytes",
    );
    crate::transform::canonicalize_padded_binary::<F>(coefficients);
    if plan.log_size() != 0 {
        novel_to_monomial_bytes_node(
            coefficients,
            row_len,
            plan,
            plan.log_size(),
            &mut scratch[..required],
        );
    }
}

/// Rewrite SIMD-batched monomial coefficient rows as novel-basis coefficient
/// rows in place.
///
/// Row `d` contains one or more packed field elements, each an independent
/// polynomial lane. On return every row is a final output: row `i` contains
/// the novel-basis coefficient of `X_i` for each lane. `scratch` must hold at
/// least `plan.size() / 2` rows of `row_len` bytes.
///
/// # Panics
/// As [`novel_to_monomial_bytes_scratch`]. Nothing is mutated before every
/// check passes.
pub fn monomial_to_novel_bytes_scratch<F: BinaryField + FieldBuffer>(
    coefficients: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    scratch: &mut [u8],
) {
    let required = check_byte_geometry::<F>(
        "monomial_to_novel_bytes_scratch",
        coefficients.len(),
        row_len,
        plan.size(),
    );
    check_min_len(
        "monomial_to_novel_bytes_scratch",
        scratch.len(),
        required,
        "bytes",
    );
    crate::transform::canonicalize_padded_binary::<F>(coefficients);
    if plan.log_size() != 0 {
        monomial_to_novel_bytes_node(
            coefficients,
            row_len,
            plan,
            plan.log_size(),
            &mut scratch[..required],
        );
    }
}

/// Interpolate domain evaluations into monomial coefficients in place.
///
/// Composes [`TransformPlan::inverse_bytes`] with
/// [`novel_to_monomial_bytes_scratch`]: each `row_len`-byte row `i` starts as
/// the evaluation at the plan's point `i` and ends as the monomial
/// coefficient of `x^i` of the unique degree-`< plan.size()` interpolating
/// polynomial. Multiple independent polynomials may be packed across each
/// byte row.
///
/// `scratch` must hold at least `plan.size() / 2` rows of `row_len` bytes
/// (see [`conversion_scratch_elements`]).
///
/// # Panics
/// As [`TransformPlan::inverse_bytes`] and
/// [`novel_to_monomial_bytes_scratch`]. Both geometries are validated before
/// interpolation begins; nothing is mutated when a check fails.
pub fn interpolate_bytes_scratch<F: BinaryField + FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    scratch: &mut [u8],
) {
    // Both geometries are validated before the first row is touched, so a
    // rejected call leaves the input unchanged.
    let required = check_byte_geometry::<F>(
        "interpolate_bytes_scratch",
        rows.len(),
        row_len,
        plan.size(),
    );
    check_min_len(
        "interpolate_bytes_scratch",
        scratch.len(),
        required,
        "bytes",
    );
    plan.inverse_bytes(rows, row_len);
    novel_to_monomial_bytes_scratch(rows, row_len, plan, scratch);
}

/// Evaluate monomial-basis coefficient rows at the plan's points in place.
///
/// Composes [`monomial_to_novel_bytes_scratch`] with
/// [`TransformPlan::forward_bytes`]: each `row_len`-byte row `i` starts as
/// the monomial coefficient of `x^i` and ends as the evaluation at the
/// plan's point `i`. Multiple independent polynomials may be packed across
/// each byte row.
///
/// `scratch` must hold at least `plan.size() / 2` rows of `row_len` bytes
/// (see [`conversion_scratch_elements`]).
///
/// # Panics
/// As [`TransformPlan::forward_bytes`] and
/// [`monomial_to_novel_bytes_scratch`]. Both geometries are validated before
/// evaluation begins; nothing is mutated when a check fails.
pub fn evaluate_bytes_scratch<F: BinaryField + FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    scratch: &mut [u8],
) {
    let required =
        check_byte_geometry::<F>("evaluate_bytes_scratch", rows.len(), row_len, plan.size());
    check_min_len("evaluate_bytes_scratch", scratch.len(), required, "bytes");
    monomial_to_novel_bytes_scratch(rows, row_len, plan, scratch);
    plan.forward_bytes(rows, row_len);
}

fn check_len(operation: &str, got: usize, expected: usize) {
    assert_eq!(
        got, expected,
        "{operation}: expected {expected} coefficients, got {got}"
    );
}

fn check_min_len(operation: &str, got: usize, expected: usize, unit: &str) {
    assert!(
        got >= expected,
        "{operation}: scratch too small: need {expected} {unit}, have {got}"
    );
}

fn check_byte_geometry<F: BinaryField + FieldBuffer>(
    operation: &str,
    got: usize,
    row_len: usize,
    size: usize,
) -> usize {
    assert!(
        row_len != 0 && row_len.is_multiple_of(F::BYTES),
        "{operation}: row length {row_len} is zero or not a whole number of {}-byte elements",
        F::BYTES
    );
    let expected = size
        .checked_mul(row_len)
        .unwrap_or_else(|| panic!("{operation}: row buffer length overflowed"));
    let required = conversion_scratch_elements(size)
        .checked_mul(row_len)
        .unwrap_or_else(|| panic!("{operation}: scratch length overflowed"));
    assert_eq!(
        got, expected,
        "{operation}: expected {expected} bytes, got {got}"
    );
    required
}

/// Bottom-up: convert both halves, then fold them together as
/// `f = f_lo + W̄_{dimension-1}·f_hi`.
fn novel_to_monomial_node<F: BinaryField + FieldBuffer>(
    values: &mut [Elem<F>],
    plan: &TransformPlan<F>,
    dimension: usize,
    scratch: &mut [Elem<F>],
) {
    if dimension == 0 {
        return;
    }
    let half = values.len() / 2;
    {
        let (low, high) = values.split_at_mut(half);
        novel_to_monomial_node(low, plan, dimension - 1, scratch);
        novel_to_monomial_node(high, plan, dimension - 1, scratch);
    }

    // `f_hi` sits in the upper half as coefficients of degree
    // `0..half`; the product scatters it across the whole range, including
    // over itself, so it is lifted out first.
    let factor = plan.normalized_subspace_polynomial(dimension - 1);
    let product_source = &mut scratch[..half];
    product_source.copy_from_slice(&values[half..]);
    values[half..].fill(Elem::<F>::ZERO);
    for (degree, &coefficient) in product_source.iter().enumerate() {
        if coefficient.is_zero() {
            continue;
        }
        for (exponent, &term) in factor.iter().enumerate() {
            if term.is_zero() {
                continue;
            }
            let target = degree + (1 << exponent);
            values[target] = values[target].add(coefficient.mul(term));
        }
    }
}

/// Top-down: divide by `W̄_{dimension-1}`; the remainder is the low
/// coefficient half and the quotient is the high half, then recurse.
fn monomial_to_novel_node<F: BinaryField + FieldBuffer>(
    values: &mut [Elem<F>],
    plan: &TransformPlan<F>,
    dimension: usize,
    scratch: &mut [Elem<F>],
) {
    if dimension == 0 {
        return;
    }
    let length = values.len();
    let half = length / 2;
    let factor = plan.normalized_subspace_polynomial(dimension - 1);
    // `W̄` has degree `2^(dimension-1) == half`; its leading coefficient is
    // the only one that can normalize the division.
    let leading_inverse = factor[dimension - 1].inv();

    let quotient = &mut scratch[..half];
    for degree in (half..length).rev() {
        let coefficient = values[degree].mul(leading_inverse);
        quotient[degree - half] = coefficient;
        if coefficient.is_zero() {
            continue;
        }
        for (exponent, &term) in factor.iter().enumerate() {
            if term.is_zero() {
                continue;
            }
            let target = degree - half + (1 << exponent);
            values[target] = values[target].add(coefficient.mul(term));
        }
        debug_assert!(values[degree].is_zero(), "division left a leading term");
    }
    values[half..].copy_from_slice(quotient);

    // The quotient has been moved into `values`, so the whole scratch is
    // free again; children need only `half / 2` of it.
    let (low, high) = values.split_at_mut(half);
    monomial_to_novel_node(low, plan, dimension - 1, scratch);
    monomial_to_novel_node(high, plan, dimension - 1, scratch);
}

fn row_range(index: usize, row_len: usize) -> ::core::ops::Range<usize> {
    let start = index.checked_mul(row_len).expect("row offset overflow");
    let end = start.checked_add(row_len).expect("row end overflow");
    start..end
}

/// Byte-row form of the bottom-up coefficient conversion. Each row operation
/// runs across every packed lane through fgf's dispatched vector primitives.
fn novel_to_monomial_bytes_node<F: BinaryField + FieldBuffer>(
    values: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    dimension: usize,
    scratch: &mut [u8],
) {
    if dimension == 0 {
        return;
    }
    let shift = u32::try_from(dimension - 1).expect("coefficient dimension overflow");
    let half_rows = 1usize
        .checked_shl(shift)
        .expect("coefficient row count overflow");
    let half_bytes = half_rows
        .checked_mul(row_len)
        .expect("coefficient half length overflow");
    {
        let (low, high) = values.split_at_mut(half_bytes);
        novel_to_monomial_bytes_node(low, row_len, plan, dimension - 1, scratch);
        novel_to_monomial_bytes_node(high, row_len, plan, dimension - 1, scratch);
    }

    let prepared = plan.prepared_conversion_factors(dimension - 1);
    let terms = &prepared.terms;
    debug_assert_eq!(terms.len(), dimension);
    let (leading, lower_terms) = terms
        .split_last()
        .expect("subspace polynomial must have a leading term");
    debug_assert!(!leading.value().is_zero());
    if dimension == 1 {
        if !leading.value().is_one() {
            fgf::ops::mul_assign_with::<F>(&mut values[half_bytes..], leading);
        }
        return;
    }

    let product_source = &mut scratch[..half_bytes];
    product_source.copy_from_slice(&values[half_bytes..]);
    // Write the leading term (`exponent == dimension - 1`, range `half_bytes..`)
    // first instead of zero-filling the upper half; for a unit leading term,
    // `values[half_bytes..]` already matches `product_source`.
    if !leading.value().is_one() {
        fgf::ops::mul_into_with::<F>(&mut values[half_bytes..], leading, product_source);
    }
    for (exponent, term) in lower_terms.iter().enumerate() {
        let value = term.value();
        if value.is_zero() {
            continue;
        }
        let start = (1usize << exponent)
            .checked_mul(row_len)
            .expect("coefficient row index overflow");
        let end = start
            .checked_add(half_bytes)
            .expect("coefficient row end overflow");
        let target = &mut values[start..end];
        if value.is_one() {
            fgf::ops::add_assign::<F>(target, product_source);
        } else {
            fgf::ops::mul_add_with::<F>(target, term, product_source);
        }
    }
}

/// Byte-row form of top-down polynomial division. Quotient rows live in
/// scratch, letting each scaled row update batch every independent lane.
fn monomial_to_novel_bytes_node<F: BinaryField + FieldBuffer>(
    values: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    dimension: usize,
    scratch: &mut [u8],
) {
    if dimension == 0 {
        return;
    }
    let shift = u32::try_from(dimension).expect("coefficient dimension overflow");
    let length_rows = 1usize
        .checked_shl(shift)
        .expect("coefficient row count overflow");
    let half_rows = length_rows / 2;
    let half_bytes = half_rows
        .checked_mul(row_len)
        .expect("coefficient half length overflow");
    let prepared = plan.prepared_conversion_factors(dimension - 1);
    let terms = &prepared.terms;
    debug_assert_eq!(terms.len(), dimension);
    let lower_terms = &terms[..dimension - 1];
    let leading_inverse = &prepared.leading_inverse;
    let leading_is_one = leading_inverse.value().is_one();

    if dimension == 1 {
        if !leading_is_one {
            fgf::ops::mul_assign_with::<F>(&mut values[half_bytes..], leading_inverse);
        }
        return;
    }

    // The leading term (`exponent == dimension - 1`) targets `degree`, which
    // is never read again in descending order and is overwritten by `scratch`
    // below, so only `lower_terms` need to accumulate into `values`.
    for degree in (half_rows..length_rows).rev() {
        let quotient_index = degree - half_rows;
        let quotient_range = row_range(quotient_index, row_len);
        let quotient = &mut scratch[quotient_range];
        if leading_is_one {
            quotient.copy_from_slice(&values[row_range(degree, row_len)]);
        } else {
            fgf::ops::mul_into_with::<F>(
                quotient,
                leading_inverse,
                &values[row_range(degree, row_len)],
            );
        }
        let quotient = &*quotient;
        for (exponent, term) in lower_terms.iter().enumerate() {
            let value = term.value();
            if value.is_zero() {
                continue;
            }
            let target = quotient_index
                .checked_add(1usize << exponent)
                .expect("coefficient row index overflow");
            let destination = &mut values[row_range(target, row_len)];
            if value.is_one() {
                fgf::ops::add_assign::<F>(destination, quotient);
            } else {
                fgf::ops::mul_add_with::<F>(destination, term, quotient);
            }
        }
    }
    values[half_bytes..].copy_from_slice(&scratch[..half_bytes]);

    let (low, high) = values.split_at_mut(half_bytes);
    monomial_to_novel_bytes_node(low, row_len, plan, dimension - 1, scratch);
    monomial_to_novel_bytes_node(high, row_len, plan, dimension - 1, scratch);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::basis::{BitBasis, CantorBasis, OrderedBasis};
    use ::alloc::vec::Vec;
    use fgf::binary::{AES, Polynomial, Rijndael16};
    use fgf::extension::Extension;
    use fgf::{FieldBuffer, FiniteField};

    type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    /// Sweep ceiling: conversions are superlinear in the size, so the
    /// miri run checks the same round-trip and batched-variant classes at
    /// smaller powers of two.
    fn log_cap(default: usize) -> usize {
        if cfg!(miri) { default.min(4) } else { default }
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
            F::decode(&self.next_u64().to_le_bytes()[..F::BYTES])
        }

        fn elems<F: FieldBuffer>(&mut self, count: usize) -> Vec<Elem<F>> {
            (0..count).map(|_| self.elem::<F>()).collect()
        }
    }

    fn pack<F: FieldBuffer>(lanes: &[Vec<Elem<F>>]) -> Vec<u8> {
        let size = lanes.first().map_or(0, Vec::len);
        let row_len = lanes.len() * F::BYTES;
        let mut rows = vec![0u8; size * row_len];
        for (lane, coefficients) in lanes.iter().enumerate() {
            assert_eq!(coefficients.len(), size);
            for (degree, &coefficient) in coefficients.iter().enumerate() {
                let start = degree * row_len + lane * F::BYTES;
                F::encode(&mut rows[start..start + F::BYTES], coefficient);
            }
        }
        rows
    }

    fn assert_rows<F: FieldBuffer>(rows: &[u8], expected: &[Vec<Elem<F>>]) {
        let row_len = expected.len() * F::BYTES;
        for (lane, coefficients) in expected.iter().enumerate() {
            for (degree, &coefficient) in coefficients.iter().enumerate() {
                let start = degree * row_len + lane * F::BYTES;
                assert_eq!(
                    F::decode(&rows[start..start + F::BYTES]),
                    coefficient,
                    "{} degree {degree} lane {lane}",
                    F::NAME
                );
            }
        }
    }

    /// Ground truth: evaluate a monomial-basis polynomial by Horner.
    fn horner<E: FieldElem>(coefficients: &[E], point: E) -> E {
        coefficients
            .iter()
            .rev()
            .fold(E::ZERO, |accumulator, &coefficient| {
                accumulator.mul(point).add(coefficient)
            })
    }

    fn round_trip<F: BinaryField + FieldBuffer>(plan: &TransformPlan<F>, rng: &mut Rng) {
        let original = rng.elems::<F>(plan.size());
        let mut values = original.clone();
        novel_to_monomial(&mut values, plan);
        monomial_to_novel(&mut values, plan);
        assert_eq!(values, original, "{} size {}", F::NAME, plan.size());

        let mut values = original.clone();
        monomial_to_novel(&mut values, plan);
        novel_to_monomial(&mut values, plan);
        assert_eq!(values, original, "{} size {}", F::NAME, plan.size());
    }

    fn scratch_and_byte_variants<F: BinaryField + FieldBuffer>(
        plan: &TransformPlan<F>,
        lanes: usize,
        rng: &mut Rng,
    ) {
        let required = conversion_scratch_elements(plan.size());

        let monomial = rng.elems::<F>(plan.size());
        let mut expected_novel = monomial.clone();
        monomial_to_novel(&mut expected_novel, plan);
        let mut scratch_novel = monomial.clone();
        let mut element_scratch = vec![Elem::<F>::ZERO; required + 1];
        monomial_to_novel_scratch(&mut scratch_novel, plan, &mut element_scratch);
        assert_eq!(scratch_novel, expected_novel);

        let novel = rng.elems::<F>(plan.size());
        let mut expected_monomial = novel.clone();
        novel_to_monomial(&mut expected_monomial, plan);
        let mut scratch_monomial = novel.clone();
        novel_to_monomial_scratch(&mut scratch_monomial, plan, &mut element_scratch);
        assert_eq!(scratch_monomial, expected_monomial);

        let monomial_lanes: Vec<Vec<Elem<F>>> =
            (0..lanes).map(|_| rng.elems::<F>(plan.size())).collect();
        let expected_novel_lanes: Vec<Vec<Elem<F>>> = monomial_lanes
            .iter()
            .map(|lane| {
                let mut converted = lane.clone();
                monomial_to_novel(&mut converted, plan);
                converted
            })
            .collect();
        let row_len = lanes * F::BYTES;
        let mut rows = pack::<F>(&monomial_lanes);
        let mut byte_scratch = vec![0xa5; required * row_len + F::BYTES];
        monomial_to_novel_bytes_scratch(&mut rows, row_len, plan, &mut byte_scratch);
        assert_rows::<F>(&rows, &expected_novel_lanes);

        let novel_lanes: Vec<Vec<Elem<F>>> =
            (0..lanes).map(|_| rng.elems::<F>(plan.size())).collect();
        let expected_monomial_lanes: Vec<Vec<Elem<F>>> = novel_lanes
            .iter()
            .map(|lane| {
                let mut converted = lane.clone();
                novel_to_monomial(&mut converted, plan);
                converted
            })
            .collect();
        let mut rows = pack::<F>(&novel_lanes);
        novel_to_monomial_bytes_scratch(&mut rows, row_len, plan, &mut byte_scratch);
        assert_rows::<F>(&rows, &expected_monomial_lanes);
    }

    #[test]
    fn scratch_and_simd_batched_variants_match_element_conversions() {
        let mut rng = Rng(0x6a09_e667_f3bc_c909);
        for &(log_size, lanes) in &[(0usize, 1usize), (1, 3), (3, 17), (5, 33)] {
            scratch_and_byte_variants(&TransformPlan::<Gf8B>::new(1 << log_size), lanes, &mut rng);
            scratch_and_byte_variants(&TransformPlan::<Gf16>::new(1 << log_size), lanes, &mut rng);
        }
        let cantor = CantorBasis::<Gf16>::build().unwrap();
        scratch_and_byte_variants(
            &TransformPlan::<Gf16>::with_basis(32, &cantor.prefix(5)).unwrap(),
            19,
            &mut rng,
        );
        // Non-unit β_0 exercises the non-identity leading factor at dimension 1
        // alongside general sparse terms at higher dimensions.
        let mixed: Vec<_> = (0..5)
            .map(|index| {
                OrderedBasis::<Gf16>::element(&BitBasis, index)
                    .add(OrderedBasis::<Gf16>::element(&BitBasis, index + 1))
            })
            .collect();
        scratch_and_byte_variants(
            &TransformPlan::<Gf16>::with_basis(32, &mixed).unwrap(),
            17,
            &mut rng,
        );
    }

    #[test]
    fn conversions_are_mutual_inverses() {
        let mut rng = Rng(0x2545_f491_4f6c_dd1d);
        for log_size in 0..=log_cap(8) {
            round_trip(&TransformPlan::<Gf16>::new(1 << log_size), &mut rng);
        }
        for log_size in 0..=log_cap(8) {
            round_trip(&TransformPlan::<Gf8B>::new(1 << log_size), &mut rng);
        }
    }

    /// The contract that makes the conversion useful: converted coefficients
    /// evaluate, through the core transform, to exactly what Horner gives on
    /// the monomial form at every domain point.
    fn agrees_with_horner<F: BinaryField + FieldBuffer>(plan: &TransformPlan<F>, rng: &mut Rng) {
        let monomial = rng.elems::<F>(plan.size());
        let mut novel = monomial.clone();
        monomial_to_novel(&mut novel, plan);
        plan.forward(&mut novel);
        for (index, &value) in novel.iter().enumerate() {
            assert_eq!(
                value,
                horner(&monomial, plan.point_element(index)),
                "{} point {index} of {}",
                F::NAME,
                plan.size()
            );
        }
    }

    #[test]
    fn monomial_coefficients_evaluate_through_the_transform() {
        let mut rng = Rng(0x9e37_79b9_7f4a_7c15);
        for log_size in 0..=log_cap(8) {
            agrees_with_horner(&TransformPlan::<Gf16>::new(1 << log_size), &mut rng);
        }
        for log_size in 0..=log_cap(8) {
            agrees_with_horner(&TransformPlan::<Gf8B>::new(1 << log_size), &mut rng);
        }
    }

    /// Conversion is basis-relative: it must work over any ordered basis the
    /// plan was built with, not just the bit basis.
    #[test]
    fn conversion_follows_the_plan_basis() {
        let mut rng = Rng(0xdead_beef_0bad_f00d);
        let cantor = CantorBasis::<Gf16>::build().unwrap();
        for log_size in 1..=log_cap(8) {
            let plan =
                TransformPlan::<Gf16>::with_basis(1 << log_size, &cantor.prefix(log_size)).unwrap();
            round_trip(&plan, &mut rng);
            agrees_with_horner(&plan, &mut rng);
        }
        // A basis that is neither bit nor Cantor.
        let mixed: Vec<_> = (0..8)
            .map(|index| {
                OrderedBasis::<Gf16>::element(&BitBasis, index)
                    .add(OrderedBasis::<Gf16>::element(&BitBasis, index + 1))
            })
            .collect();
        let plan = TransformPlan::<Gf16>::with_basis(256, &mixed).expect("mixed basis independent");
        round_trip(&plan, &mut rng);
        agrees_with_horner(&plan, &mut rng);
    }

    /// `X_i` has degree exactly `i`: converting the `i`-th novel unit vector
    /// must give a monomial polynomial of degree `i`.
    #[test]
    fn novel_basis_is_degree_triangular() {
        let plan = TransformPlan::<Gf16>::new(64);
        for index in 0..plan.size() {
            let mut values = vec![Elem::<Gf16>::ZERO; plan.size()];
            values[index] = Elem::<Gf16>::ONE;
            novel_to_monomial(&mut values, &plan);
            assert!(!values[index].is_zero(), "X_{index} lost its leading term");
            assert!(
                values[index + 1..].iter().all(|value| value.is_zero()),
                "X_{index} has degree above {index}"
            );
        }
    }

    #[test]
    #[should_panic(expected = "novel_to_monomial: expected 8 coefficients, got 7")]
    fn short_coefficients_panic() {
        let plan = TransformPlan::<Gf16>::new(8);
        let mut values = vec![Elem::<Gf16>::ZERO; 7];
        novel_to_monomial(&mut values, &plan);
    }

    #[test]
    #[should_panic(expected = "scratch too small: need 4 coefficients")]
    fn short_element_scratch_panics() {
        let plan = TransformPlan::<Gf16>::new(8);
        let mut values = vec![Elem::<Gf16>::ZERO; 8];
        let mut scratch = vec![Elem::<Gf16>::ZERO; 3];
        monomial_to_novel_scratch(&mut values, &plan, &mut scratch);
    }

    #[test]
    #[should_panic(expected = "novel_to_monomial_bytes_scratch: expected 16 bytes, got 15")]
    fn short_byte_rows_panic() {
        let plan = TransformPlan::<Gf16>::new(8);
        let mut rows = vec![0u8; 15];
        let mut scratch = vec![0u8; 8];
        novel_to_monomial_bytes_scratch(&mut rows, 2, &plan, &mut scratch);
    }

    #[test]
    #[should_panic(expected = "scratch too small: need 8 bytes")]
    fn short_byte_scratch_panics() {
        let plan = TransformPlan::<Gf16>::new(8);
        let mut rows = vec![0u8; 16];
        let mut scratch = vec![0u8; 7];
        monomial_to_novel_bytes_scratch(&mut rows, 2, &plan, &mut scratch);
    }

    #[test]
    #[should_panic(expected = "row length 3 is zero or not a whole number of 2-byte elements")]
    fn partial_byte_rows_panic() {
        let plan = TransformPlan::<Gf16>::new(8);
        let mut rows = [0x5au8; 16];
        let mut scratch = [0xa5u8; 8];
        novel_to_monomial_bytes_scratch(&mut rows, 3, &plan, &mut scratch);
    }

    /// A short scratch is rejected before the inverse runs, so the input
    /// rows are left unchanged and a retry after resizing does not
    /// double-transform.
    #[cfg(feature = "std")]
    #[test]
    fn short_interpolation_scratch_leaves_rows_untouched() {
        let plan = TransformPlan::<Gf8B>::new(4);
        let mut rows = [1u8, 2, 3, 4];
        let original = rows;
        let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
            interpolate_bytes_scratch(&mut rows, 1, &plan, &mut []);
        }));
        assert!(result.is_err(), "short scratch must panic");
        assert_eq!(rows, original);
    }

    type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;

    fn evaluate_reference<F: BinaryField + FieldBuffer>(
        monomial: &[Elem<F>],
        plan: &TransformPlan<F>,
    ) -> Vec<Elem<F>> {
        (0..plan.size())
            .map(|point| horner(monomial, plan.point_element(point)))
            .collect()
    }

    #[test]
    fn evaluate_bytes_scratch_matches_horner() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u64, shifted: bool, lanes: usize) {
            for log_size in 0..=log_cap(6) {
                let size = 1 << log_size;
                let plan: TransformPlan<F> = if shifted {
                    *state = state
                        .wrapping_mul(6_364_136_223_846_793_005)
                        .wrapping_add(1);
                    let mut shift_bytes = [0u8; 8];
                    shift_bytes[..F::BYTES].copy_from_slice(&state.to_le_bytes()[..F::BYTES]);
                    shift_bytes[0] |= 1;
                    TransformPlan::new_shifted(size, F::decode(&shift_bytes[..F::BYTES]))
                } else {
                    TransformPlan::new(size)
                };
                let row_len = lanes * F::BYTES;
                let mut rows = vec![0u8; size * row_len];
                let mut monomials = Vec::new();
                for lane in 0..lanes {
                    let monomial = (0..size)
                        .map(|_| {
                            *state = state
                                .wrapping_mul(2_862_933_555_777_941_757)
                                .wrapping_add(3_037_000_493);
                            let mut bytes = [0u8; 8];
                            bytes[..F::BYTES].copy_from_slice(&state.to_le_bytes()[..F::BYTES]);
                            F::decode(&bytes[..F::BYTES])
                        })
                        .collect::<Vec<_>>();
                    for (degree, &coefficient) in monomial.iter().enumerate() {
                        let start = degree * row_len + lane * F::BYTES;
                        F::encode(&mut rows[start..start + F::BYTES], coefficient);
                    }
                    monomials.push(monomial);
                }
                let expected: Vec<Vec<Elem<F>>> = monomials
                    .iter()
                    .map(|monomial| evaluate_reference(monomial, &plan))
                    .collect();
                let mut scratch =
                    vec![0xA5u8; conversion_scratch_elements(size) * row_len + F::BYTES];
                evaluate_bytes_scratch(&mut rows, row_len, &plan, &mut scratch);
                for (lane, expected_lane) in expected.iter().enumerate() {
                    for (point, &value) in expected_lane.iter().enumerate() {
                        let start = point * row_len + lane * F::BYTES;
                        assert_eq!(
                            F::decode(&rows[start..start + F::BYTES]),
                            value,
                            "{} shifted {shifted} size {size} lane {lane} point {point}",
                            F::NAME
                        );
                    }
                }
            }
        }
        check::<Gf8B>(&mut 0x1234_5678, false, 1);
        check::<Gf8B>(&mut 0x0f0f_0f0f, true, 3);
        check::<Gf16>(&mut 0x9abc_def0, false, 3);
        check::<Gf16>(&mut 0x5555_aaaa, true, 1);
    }

    #[test]
    fn evaluate_bytes_scratch_canonicalizes_padded_lanes() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u64) {
            let size = 8;
            let lanes = 3;
            let row_len = lanes * F::BYTES;
            let plan = TransformPlan::<F>::new(size);
            let mut canonical = vec![0u8; size * row_len];
            let mut monomials = Vec::new();
            for lane in 0..lanes {
                let monomial = (0..size)
                    .map(|_| {
                        *state = state
                            .wrapping_mul(6_364_136_223_846_793_005)
                            .wrapping_add(1);
                        let mut bytes = [0u8; 8];
                        bytes[..F::BYTES].copy_from_slice(&state.to_le_bytes()[..F::BYTES]);
                        F::decode(&bytes[..F::BYTES])
                    })
                    .collect::<Vec<_>>();
                for (degree, &coefficient) in monomial.iter().enumerate() {
                    let start = degree * row_len + lane * F::BYTES;
                    F::encode(&mut canonical[start..start + F::BYTES], coefficient);
                }
                monomials.push(monomial);
            }
            let expected: Vec<Vec<Elem<F>>> = monomials
                .iter()
                .map(|monomial| evaluate_reference(monomial, &plan))
                .collect();
            let mask = ((1u64 << (F::STORAGE_BITS - F::DEGREE)) - 1) << F::DEGREE;
            let mut dirty = canonical.clone();
            for lane in dirty.chunks_exact_mut(F::BYTES) {
                for (byte, slot) in lane.iter_mut().enumerate() {
                    *slot |= u8::try_from(mask >> (8 * byte)).unwrap_or(0);
                }
            }
            let scratch = vec![0u8; conversion_scratch_elements(size) * row_len];
            let mut dirty_scratch = scratch.clone();
            evaluate_bytes_scratch(&mut dirty, row_len, &plan, &mut dirty_scratch);
            for (lane, expected_lane) in expected.iter().enumerate() {
                for (point, &value) in expected_lane.iter().enumerate() {
                    let start = point * row_len + lane * F::BYTES;
                    assert_eq!(
                        F::decode(&dirty[start..start + F::BYTES]),
                        value,
                        "{} size {size} lane {lane} point {point}",
                        F::NAME
                    );
                }
            }
        }
        check::<Gf4>(&mut 0x5eed_1234);
    }

    #[cfg(feature = "std")]
    #[test]
    fn evaluate_bytes_scratch_preserves_rows_on_panic() {
        let plan = TransformPlan::<Gf8B>::new(4);
        let mut rows = [1u8, 2, 3, 4];
        let original = rows;
        let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
            evaluate_bytes_scratch(&mut rows, 1, &plan, &mut []);
        }));
        assert!(result.is_err(), "short scratch must panic");
        assert_eq!(rows, original);
    }

    #[test]
    fn inverse_interpolate_recovers_monomial_coefficients() {
        fn check<F: BinaryField + FieldBuffer>(rng: &mut Rng) {
            for log_size in 1..=log_cap(7) {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let evaluations = rng.elems::<F>(size);
                let row_len = F::BYTES;
                let mut rows = vec![0u8; size * row_len];
                for (point, &evaluation) in evaluations.iter().enumerate() {
                    F::encode(
                        &mut rows[point * row_len..(point + 1) * row_len],
                        evaluation,
                    );
                }
                let mut scratch = vec![0u8; conversion_scratch_elements(size) * row_len];
                interpolate_bytes_scratch(&mut rows, row_len, &plan, &mut scratch);
                let monomial: Vec<Elem<F>> = (0..size)
                    .map(|degree| F::decode(&rows[degree * row_len..(degree + 1) * row_len]))
                    .collect();
                for (point, &evaluation) in evaluations.iter().enumerate() {
                    assert_eq!(
                        horner(&monomial, plan.point_element(point)),
                        evaluation,
                        "R(point) != received at size {size} point {point}"
                    );
                }
            }
        }
        let mut rng = Rng(0x9e37_79b9);
        check::<Gf8B>(&mut rng);
        check::<Gf16>(&mut rng);
    }

    #[test]
    fn inverse_interpolate_handles_affine_coset() {
        fn check<F: BinaryField + FieldBuffer>(rng: &mut Rng) {
            for log_size in 1..=log_cap(6) {
                let size = 1 << log_size;
                let mut shift_bytes = [0u8; 8];
                shift_bytes[0] = 1 << log_size;
                let shift = F::decode(&shift_bytes[..F::BYTES]);
                let basis = crate::transform::factors::bit_basis::<F>(log_size);
                let plan = TransformPlan::<F>::with_basis_and_shift(size, &basis, shift).unwrap();
                let evaluations = rng.elems::<F>(size);
                let row_len = F::BYTES;
                let mut rows = vec![0u8; size * row_len];
                for (point, &evaluation) in evaluations.iter().enumerate() {
                    F::encode(
                        &mut rows[point * row_len..(point + 1) * row_len],
                        evaluation,
                    );
                }
                let mut scratch = vec![0u8; conversion_scratch_elements(size) * row_len];
                interpolate_bytes_scratch(&mut rows, row_len, &plan, &mut scratch);
                let monomial: Vec<Elem<F>> = (0..size)
                    .map(|degree| F::decode(&rows[degree * row_len..(degree + 1) * row_len]))
                    .collect();
                for (point, &evaluation) in evaluations.iter().enumerate() {
                    assert_eq!(
                        horner(&monomial, plan.point_element(point)),
                        evaluation,
                        "affine R(point) != received at size {size} point {point}"
                    );
                }
            }
        }
        let mut rng = Rng(0x6c62_2c73);
        check::<Gf8B>(&mut rng);
        check::<Gf16>(&mut rng);
    }
}
