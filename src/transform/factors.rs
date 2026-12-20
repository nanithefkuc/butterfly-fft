//! Subspace polynomials and twiddle factor tables.
//!
//! Normalized subspace polynomials `W̄_k` over nested additive subspaces of
//! the field (Lin–Chung–Han novel-basis construction), their per-recursion-
//! node evaluations in binary-heap layout (the twiddle table), and the
//! derivative table powering formal derivatives in the novel basis.
//!
//! Given an ordered GF(2)-basis `β_0, …` with nested subspaces
//! `V_k = span{β_0..β_{k-1}}`:
//!
//! - `W_0(x) = x`, `W_{k+1}(x) = W_k(x)² + W_k(β_k)·W_k(x)` — the monic
//!   linearized polynomial vanishing on `V_k`, with `k+1` nonzero
//!   coefficients at positions `x^(2^j)`.
//! - `W̄_k = W_k / W_k(β_k)` is constant on each affine half-subspace and
//!   differs by exactly one between sibling halves, giving the butterfly
//!   `f = f₀ + W̄·f₁`.
//! - The twiddle at recursion node `ν` (depth `d`, coset shift `s`) is
//!   `W̄_d(s)`; the table precomputes the whole recursion tree once.

use ::alloc::{vec, vec::Vec};

use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};

/// A normalized subspace polynomial, stored as the coefficients of `x^(2^j)`
/// (low `j` first) plus the inverse of the normalizer `W_k(β_k)`.
#[derive(Clone, Debug)]
pub(crate) struct NormalizedSubspacePolynomial<E> {
    /// Coefficients of `x^(2^j)`, low exponent first.
    pub(crate) coefficients: Vec<E>,
    /// `1 / W_k(β_k)`.
    pub(crate) normalizer_inverse: E,
    /// Coefficients with `normalizer_inverse` folded in.
    pub(crate) normalized_coefficients: Vec<E>,
}

impl<E: FieldElem> NormalizedSubspacePolynomial<E> {
    /// Evaluate the normalized polynomial at `value` in `O(log degree)`.
    pub(crate) fn evaluate(&self, value: E) -> E {
        let mut power = value;
        let mut result = E::ZERO;
        for &coefficient in &self.coefficients {
            result = result.add(scale(coefficient, power));
            power = power.square();
        }
        scale(self.normalizer_inverse, result)
    }
}

/// Multiply while preserving the zero/one cases as pure selection. Besides
/// avoiding needless work generally, this makes Cantor factor-table
/// construction multiplication-free: all its coefficients and normalizers
/// are zero or one.
fn scale<E: FieldElem>(coefficient: E, value: E) -> E {
    if coefficient.is_zero() {
        E::ZERO
    } else if coefficient.is_one() {
        value
    } else {
        coefficient.mul(value)
    }
}

/// Evaluate an unnormalized linearized polynomial at `value`.
pub(crate) fn evaluate_linearized<E: FieldElem>(coefficients: &[E], value: E) -> E {
    let mut power = value;
    let mut result = E::ZERO;
    for &coefficient in coefficients {
        result = result.add(scale(coefficient, power));
        power = power.square();
    }
    result
}

/// The normalized subspace polynomials `W̄_0 … W̄_{n-1}` for the ordered
/// basis `β_0 … β_{n-1}`, or `None` if the basis elements are linearly
/// dependent (a zero normalizer).
pub(crate) fn subspace_polynomials<E: FieldElem>(
    basis: &[E],
) -> Option<Vec<NormalizedSubspacePolynomial<E>>> {
    let mut result = Vec::with_capacity(basis.len());
    let mut coefficients = vec![E::ONE]; // W_0(x) = x
    for (dimension, &basis_element) in basis.iter().enumerate() {
        let normalizer = evaluate_linearized(&coefficients, basis_element);
        if normalizer.is_zero() {
            return None;
        }
        let normalizer_inverse = normalizer.inv();
        result.push(NormalizedSubspacePolynomial {
            coefficients: coefficients.clone(),
            normalizer_inverse,
            normalized_coefficients: coefficients
                .iter()
                .map(|&coefficient| scale(normalizer_inverse, coefficient))
                .collect(),
        });

        if dimension + 1 != basis.len() {
            // W_{i+1}(x) = W_i(x)^2 + W_i(β_i)·W_i(x).
            let mut next = vec![E::ZERO; coefficients.len() + 1];
            for (index, &coefficient) in coefficients.iter().enumerate() {
                next[index] = next[index].add(scale(normalizer, coefficient));
                next[index + 1] = next[index + 1].add(coefficient.square());
            }
            coefficients = next;
        }
    }
    Some(result)
}

/// Coefficients of the monic subspace polynomial `W_L` vanishing on
/// `span(basis)`, at Frobenius positions `x^(2^0) … x^(2^L)` (length `L+1`).
///
/// This is one recurrence step beyond [`subspace_polynomials`], which stores
/// only `W_0 … W_{L-1}` for the butterfly twiddles. The caller must pass a
/// linearly independent basis (a validated plan guarantees this); a
/// dependent prefix would hit a zero normalizer and produce a non-monic
/// result.
pub(crate) fn monic_subspace_polynomial<E: FieldElem>(basis: &[E]) -> Vec<E> {
    let mut coefficients = vec![E::ONE]; // W_0(x) = x
    for &basis_element in basis {
        let normalizer = evaluate_linearized(&coefficients, basis_element);
        // W_{k+1}(x) = W_k(x)^2 + W_k(β_k)·W_k(x).
        let mut next = vec![E::ZERO; coefficients.len() + 1];
        for (index, &coefficient) in coefficients.iter().enumerate() {
            next[index] = next[index].add(scale(normalizer, coefficient));
            next[index + 1] = next[index + 1].add(coefficient.square());
        }
        coefficients = next;
    }
    coefficients
}

/// Fill the twiddle table level by level using the additivity of linearized
/// subspace polynomials in characteristic two:
/// `W̄_d(shift + β_k) = W̄_d(shift) + W̄_d(β_k)`.
///
/// At level `dimension = d + 1`, the binary-heap nodes sit contiguously at
/// `factors[level_len..2 * level_len]` where `level_len = 2^(log_size - 1 - d)`.
/// Doubling from `factors[level_len]` with `delta = W̄_d(β_{d + 1 + offset})`
/// populates every node with one field addition per non-leftmost node and
/// `L * (L - 1) / 2` basis evaluations (plus `L` when `shift` is nonzero).
pub(crate) fn fill_factors<E: FieldElem>(
    factors: &mut [E],
    polynomials: &[NormalizedSubspacePolynomial<E>],
    basis: &[E],
    shift: E,
) {
    let log_size = polynomials.len();
    debug_assert!(basis.len() >= log_size);
    debug_assert_eq!(factors.len(), 1usize << log_size);
    for (d, polynomial) in polynomials.iter().enumerate() {
        let depth = log_size - 1 - d;
        let level_len = 1usize << depth;
        let level = &mut factors[level_len..level_len * 2];
        level[0] = if shift.is_zero() {
            E::ZERO
        } else {
            polynomial.evaluate(shift)
        };
        for offset in 0..depth {
            let step = 1usize << offset;
            let delta = polynomial.evaluate(basis[d + 1 + offset]);
            let (prev, rest) = level.split_at_mut(step);
            for (dst, &src) in rest[..step].iter_mut().zip(&*prev) {
                *dst = src.add(delta);
            }
        }
    }
}

/// The twiddle and derivative tables for one transform plan.
///
/// `factors` uses binary-heap node layout (root at index 1, children of `ν`
/// at `2ν` and `2ν+1`); `derivative_factors[j]` is the formal derivative of
/// `W̄_j` (a constant, since `W̄_j` is linearized).
#[derive(Clone, Debug)]
pub struct FactorTable<F: BinaryField> {
    pub(crate) factors: Vec<Elem<F>>,
    pub(crate) derivative_factors: Vec<Elem<F>>,
    /// Normalized subspace polynomials retained for coefficient conversion.
    pub(crate) polynomials: Vec<NormalizedSubspacePolynomial<Elem<F>>>,
}

impl<F: BinaryField> FactorTable<F> {
    /// Build the table for a `2^log_size` domain over `basis` (at least
    /// `log_size` elements, linearly independent), evaluating over the coset
    /// `shift + V_log_size` (`shift` zero for the plain subspace transform).
    ///
    /// Returns `None` if the basis prefix is linearly dependent.
    pub(crate) fn build(log_size: usize, basis: &[Elem<F>], shift: Elem<F>) -> Option<Self> {
        debug_assert!(basis.len() >= log_size);
        let polynomials = subspace_polynomials(&basis[..log_size])?;
        let derivative_factors = polynomials
            .iter()
            .map(|polynomial| polynomial.normalized_coefficients[0])
            .collect();
        let mut factors = vec![Elem::<F>::ZERO; 1 << log_size];
        if log_size != 0 {
            fill_factors(&mut factors, &polynomials, basis, shift);
        }
        Some(Self {
            factors,
            derivative_factors,
            polynomials,
        })
    }
}

impl<F: BinaryField> FactorTable<F> {
    /// Binary-heap twiddle values; index zero is unused.
    // Reachable only through the `internals` facade.
    #[allow(dead_code)]
    #[must_use]
    pub fn factors(&self) -> &[Elem<F>] {
        &self.factors
    }

    /// Formal derivatives of the normalized subspace polynomials.
    // Reachable only through the `internals` facade.
    #[allow(dead_code)]
    #[must_use]
    pub fn derivative_factors(&self) -> &[Elem<F>] {
        &self.derivative_factors
    }
}

/// The element whose presentation index is `1 << index`: the
/// `index`-th bit-basis element `β_index`.
pub(crate) fn bit_basis_element<F: BinaryField>(index: usize) -> Elem<F> {
    debug_assert!(index < F::DEGREE as usize);
    Elem::<F>::from_index(1u128 << index).expect("bit basis index in range")
}

/// The first `count` bit-basis elements `β_0 … β_{count-1}`.
pub(crate) fn bit_basis<F: BinaryField>(count: usize) -> Vec<Elem<F>> {
    (0..count).map(bit_basis_element::<F>).collect()
}

/// The field element whose presentation index is `index`:
/// transform point `index` under the bit basis.
#[cfg(test)]
pub(crate) fn element_from_index<F: BinaryField>(index: usize) -> Elem<F> {
    Elem::<F>::from_index(index as u128).expect("subspace index in range")
}

/// The subspace points of `V_k` under the bit basis: elements with bit
/// pattern `< 2^k`.
#[cfg(test)]
pub(crate) fn subspace_points<F: BinaryField>(dimension: usize) -> Vec<Elem<F>> {
    (0..(1usize << dimension))
        .map(element_from_index::<F>)
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::binary::{AES, Polynomial, Rijndael16};
    use fgf::extension::Extension;
    use fgf::{FieldBuffer, FiniteField};

    type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    /// Ground truth: `W̄_k` vanishes on every point of `V_k`.
    fn vanishes_on_subspace<F: BinaryField>() {
        for dimension in 1..=5usize {
            let basis = bit_basis::<F>(dimension + 1);
            let polynomials = subspace_polynomials(&basis).unwrap();
            let top = &polynomials[dimension];
            for point in subspace_points::<F>(dimension) {
                assert!(
                    top.evaluate(point).is_zero(),
                    "W̄_{dimension} nonzero at subspace point"
                );
            }
        }
    }

    #[test]
    fn subspace_polynomials_vanish() {
        vanishes_on_subspace::<Gf8B>();
        vanishes_on_subspace::<Gf16>();
    }

    /// Ground truth: the normalizer `W_k(β_k)` is invertible and correctly
    /// recorded, i.e. `W_k(β_k) · normalizer_inverse == 1`.
    fn normalizer_inverts<F: BinaryField>() {
        for dimension in 1..=6usize {
            let basis = bit_basis::<F>(dimension);
            let polynomials = subspace_polynomials(&basis).unwrap();
            for (k, polynomial) in polynomials.iter().enumerate() {
                let normalizer = evaluate_linearized(&polynomial.coefficients, basis[k]);
                assert!(
                    normalizer.mul(polynomial.normalizer_inverse).is_one(),
                    "bad normalizer at level {k}"
                );
            }
        }
    }

    #[test]
    fn normalizers_match_definition() {
        normalizer_inverts::<Gf8B>();
        normalizer_inverts::<Gf16>();
    }

    #[test]
    fn bit_basis_elements_are_bit_patterns() {
        fn check<F: BinaryField>() {
            for index in 0..F::DEGREE as usize {
                let element = bit_basis_element::<F>(index);
                assert_eq!(element, element_from_index::<F>(1 << index));
            }
        }
        check::<Gf8B>();
        check::<Gf16>();
    }

    #[test]
    fn dependent_basis_yields_no_polynomials() {
        fn check<F: BinaryField>() {
            let basis = bit_basis::<F>(2);
            let dependent = [basis[0], basis[0]];
            assert!(subspace_polynomials(&dependent).is_none());
        }
        check::<Gf8B>();
        check::<Gf16>();
    }

    fn random_element<F: FieldBuffer>(state: &mut u32) -> Elem<F> {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        let mut bytes = [0u8; 8];
        bytes[..F::BYTES].copy_from_slice(&state.to_le_bytes()[..F::BYTES]);
        F::decode(&bytes[..F::BYTES])
    }

    /// The normalized-polynomial property the butterfly rests on: `W̄_d`
    /// differs by exactly one between sibling half-subspaces,
    /// `W̄_d(s) + W̄_d(s + β_d) == 1` for every shift `s`.
    #[test]
    fn normalized_siblings_differ_by_one() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for dimension in 1..=5usize {
                let basis = bit_basis::<F>(dimension + 1);
                let polynomials = subspace_polynomials(&basis).unwrap();
                let poly = &polynomials[dimension];
                for _ in 0..8 {
                    let shift = random_element::<F>(state);
                    let sum = poly
                        .evaluate(shift)
                        .add(poly.evaluate(shift.add(basis[dimension])));
                    assert!(sum.is_one(), "sibling property failed at level {dimension}");
                }
            }
        }
        check::<Gf8B>(&mut 0xdead_beef);
        check::<Gf16>(&mut 0x0bad_f00d);
    }

    /// Direct recursive `evaluate(shift)` reference for every node in the
    /// binary-heap twiddle table.
    fn fill_factors_reference<E: FieldElem>(
        factors: &mut [E],
        polynomials: &[NormalizedSubspacePolynomial<E>],
        basis: &[E],
        node: usize,
        dimension: usize,
        shift: E,
    ) {
        factors[node] = polynomials[dimension - 1].evaluate(shift);
        if dimension > 1 {
            fill_factors_reference(factors, polynomials, basis, node * 2, dimension - 1, shift);
            fill_factors_reference(
                factors,
                polynomials,
                basis,
                node * 2 + 1,
                dimension - 1,
                shift.add(basis[dimension - 1]),
            );
        }
    }

    /// Shift propagation through `fill_factors`: every node in the table
    /// matches direct `W̄_d(shift)` evaluation across sizes, shifts, and bases.
    #[test]
    fn shifted_table_matches_polynomial_evaluations() {
        fn check_basis<F: BinaryField>(basis: &[Elem<F>], shift: Elem<F>) {
            let log_size = basis.len();
            let polynomials = subspace_polynomials(basis).unwrap();
            let table = FactorTable::<F>::build(log_size, basis, shift).unwrap();
            let mut expected = vec![Elem::<F>::ZERO; 1 << log_size];
            fill_factors_reference(&mut expected, &polynomials, basis, 1, log_size, shift);
            assert_eq!(table.factors, expected, "table mismatch at log {log_size}");
        }
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 1..=6usize {
                let basis = bit_basis::<F>(log_size);
                check_basis::<F>(&basis, Elem::<F>::ZERO);
                assert!(
                    FactorTable::<F>::build(log_size, &basis, Elem::<F>::ZERO)
                        .unwrap()
                        .factors[1]
                        .is_zero()
                );
                let shift = random_element::<F>(state);
                check_basis::<F>(&basis, shift);
            }
            // Custom non-bit basis with nonzero shift.
            let raw = bit_basis::<F>(5);
            let mixed: Vec<_> = (0..4).map(|index| raw[index].add(raw[index + 1])).collect();
            check_basis::<F>(&mixed, Elem::<F>::ZERO);
            check_basis::<F>(&mixed, random_element::<F>(state));
        }
        check::<Gf8B>(&mut 0x1234_5678);
        check::<Gf16>(&mut 0x8765_4321);
    }
}
