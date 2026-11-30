#![cfg(feature = "std")]

//! Monomial-basis evaluation and interpolation over affine subspaces.
//!
//! A consumer holds a polynomial in the **monomial** basis and an
//! **arbitrary affine subspace** `α + span(δ)` of the field, and wants its
//! values at every point of that subspace in `O(n log n)`. butterfly-fft expresses
//! that as: convert the coefficients to the novel basis over `δ`, then run
//! a shifted forward transform. Nothing here evaluates point by point.
//!
//! Ground truth throughout is Horner over the monomial coefficients, which
//! shares no code with the transform.

use butterfly_fft::basis::{
    BitBasis, CantorBasis, CoordinateMap, OrderedBasis, conversion_scratch_elements,
    evaluate_bytes_scratch, monomial_to_novel, novel_to_monomial,
};
use butterfly_fft::transform::TransformPlan;
use fgf::binary::{AES, BinaryField, Polynomial, Rijndael16};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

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

fn horner<E: FieldElem>(coefficients: &[E], point: E) -> E {
    coefficients
        .iter()
        .rev()
        .fold(E::ZERO, |accumulator, &coefficient| {
            accumulator.mul(point).add(coefficient)
        })
}

/// A random affine subspace: an independent direction basis of `dimension`
/// elements plus a shift. Built by picking elements and rejecting dependent
/// ones, so the directions are genuinely arbitrary — not a bit-basis prefix.
fn random_subspace<F: BinaryField + FieldBuffer>(
    rng: &mut Rng,
    dimension: usize,
) -> (Vec<Elem<F>>, Elem<F>) {
    let map = CoordinateMap::<F>::from_basis(&BitBasis).expect("bit basis is full");
    let mut directions: Vec<Elem<F>> = Vec::new();
    let mut spanned: Vec<u64> = Vec::new();
    while directions.len() < dimension {
        let candidate = rng.elem::<F>();
        let mut reduced = map.to_coordinates(candidate);
        for &pivot in &spanned {
            reduced = reduced.min(reduced ^ pivot);
        }
        if reduced == 0 {
            continue;
        }
        for pivot in &mut spanned {
            *pivot = (*pivot).min(*pivot ^ reduced);
        }
        spanned.push(reduced);
        directions.push(candidate);
    }
    (directions, rng.elem::<F>())
}

/// Sweep ceiling: the per-dimension `active` enumerations are quadratic in
/// the size, so the miri run checks the same coset, truncation and basis
/// classes at smaller dimensions.
fn max_dimension(default: usize) -> usize {
    if cfg!(miri) { default.min(4) } else { default }
}

/// **The acceptance scenario.** Evaluate a monomial-basis polynomial over an
/// arbitrary affine subspace via convert → shifted forward.
fn evaluate_over_affine_subspace<F: BinaryField + FieldBuffer>(seed: u64) {
    let mut rng = Rng(seed);
    for dimension in 1..=max_dimension(7) {
        let size = 1 << dimension;
        let (directions, shift) = random_subspace::<F>(&mut rng, dimension);
        let plan = TransformPlan::<F>::with_basis_and_shift(size, &directions, shift).unwrap();

        // deg < size, in the monomial basis.
        let monomial = rng.elems::<F>(size);

        // Convert over the coset's direction basis, then transform.
        let mut values = monomial.clone();
        monomial_to_novel(&mut values, &plan);
        plan.forward(&mut values);

        for (index, &value) in values.iter().enumerate() {
            let point = plan.point_element(index);
            assert_eq!(
                value,
                horner(&monomial, point),
                "{} dimension {dimension} point {index}",
                F::NAME
            );
        }

        // The point set really is the affine subspace: `size` distinct
        // points, all of the form shift ⊕ (GF(2) combination of directions).
        let mut points = plan.points();
        assert_eq!(points[0], shift);
        points.sort_unstable_by_key(|point| {
            let mut bytes = [0u8; 8];
            F::encode(&mut bytes[..F::BYTES], *point);
            u64::from_le_bytes(bytes)
        });
        points.dedup();
        assert_eq!(points.len(), size, "coset points are not distinct");
    }
}

#[test]
fn monomial_polynomial_over_an_arbitrary_affine_subspace() {
    evaluate_over_affine_subspace::<Gf8B>(0x1111_2222_3333_4444);
    evaluate_over_affine_subspace::<Gf16>(0x4444_3333_2222_1111);
}

/// Truncation composes with the shift: a degree-`active` polynomial padded
/// into a larger coset domain evaluates identically, without paying for the
/// padding.
#[test]
fn truncated_forward_composes_with_a_shift() {
    let mut rng = Rng(0xcafe_f00d_1234_5678);
    for dimension in 1..=max_dimension(6) {
        let size = 1 << dimension;
        let (directions, shift) = random_subspace::<Gf16>(&mut rng, dimension);
        let plan = TransformPlan::<Gf16>::with_basis_and_shift(size, &directions, shift).unwrap();
        let row_len = 2;

        for active in 1..=size {
            let mut monomial = rng.elems::<Gf16>(size);
            monomial[active..].fill(Elem::<Gf16>::ZERO);

            // Novel coefficients of a polynomial of degree < active occupy
            // exactly the first `active` slots: the novel basis is degree
            // triangular.
            let mut novel = monomial.clone();
            monomial_to_novel(&mut novel, &plan);
            assert!(
                novel[active..].iter().all(|value| value.is_zero()),
                "novel tail not zero for active {active}"
            );

            let mut rows = vec![0u8; size * row_len];
            for (index, &value) in novel.iter().enumerate() {
                <Gf16 as FieldBuffer>::encode(&mut rows[index * row_len..][..row_len], value);
            }
            plan.forward_bytes_truncated_range(&mut rows, row_len, active, 0..size);

            for index in 0..size {
                let value = <Gf16 as FieldBuffer>::decode(&rows[index * row_len..][..row_len]);
                assert_eq!(
                    value,
                    horner(&monomial, plan.point_element(index)),
                    "dimension {dimension} active {active} point {index}"
                );
            }
        }
    }
}

/// `new_shifted` places the default bit basis in an affine coset; monomial
/// polynomials still evaluate against Horner there, and the point set is the
/// shift plus the bit-basis span.
#[test]
fn shifted_bit_basis_plan_evaluates_over_its_coset() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        for dimension in 0..=max_dimension(7) {
            let size = 1 << dimension;
            let shift = rng.elem::<F>();
            let plan = TransformPlan::<F>::new_shifted(size, shift);
            assert_eq!(plan.shift(), shift);

            let monomial = rng.elems::<F>(size);
            let mut values = monomial.clone();
            monomial_to_novel(&mut values, &plan);
            plan.forward(&mut values);
            for (index, &value) in values.iter().enumerate() {
                assert_eq!(
                    value,
                    horner(&monomial, plan.point_element(index)),
                    "{} dimension {dimension} point {index}",
                    F::NAME
                );
            }

            let points = plan.points();
            assert_eq!(points.len(), size);
            assert_eq!(points[0], shift);
            let mut distinct = points;
            distinct.sort_unstable_by_key(|point| {
                let mut bytes = [0u8; 8];
                F::encode(&mut bytes[..F::BYTES], *point);
                u64::from_le_bytes(bytes)
            });
            distinct.dedup();
            assert_eq!(distinct.len(), size, "coset points are not distinct");
        }
    }

    check::<Gf8B>(0x9e37_79b9_7f4a_7c15);
    check::<Gf16>(0x2545_f491_4f6c_dd1d);
}

/// `evaluate_bytes_scratch` applies the whole monomial→novel→forward path to
/// every lane of every row, over an arbitrary affine coset.
#[test]
fn byte_evaluation_matches_horner_over_arbitrary_cosets() {
    fn check<F: BinaryField + FieldBuffer>(seed: u64) {
        let mut rng = Rng(seed);
        for dimension in 1..=max_dimension(6) {
            let size = 1 << dimension;
            let (directions, shift) = random_subspace::<F>(&mut rng, dimension);
            let plan = TransformPlan::<F>::with_basis_and_shift(size, &directions, shift).unwrap();

            for lanes in 1..=3 {
                let row_len = lanes * F::BYTES;
                let monomial: Vec<Elem<F>> = (0..size * lanes).map(|_| rng.elem::<F>()).collect();
                let mut rows = vec![0u8; size * row_len];
                for index in 0..size {
                    for lane in 0..lanes {
                        let start = index * row_len + lane * F::BYTES;
                        F::encode(
                            &mut rows[start..start + F::BYTES],
                            monomial[index * lanes + lane],
                        );
                    }
                }

                let mut scratch = vec![0u8; conversion_scratch_elements(size) * row_len];
                evaluate_bytes_scratch(&mut rows, row_len, &plan, &mut scratch);

                for lane in 0..lanes {
                    let coefficients: Vec<Elem<F>> = (0..size)
                        .map(|degree| monomial[degree * lanes + lane])
                        .collect();
                    for index in 0..size {
                        let start = index * row_len + lane * F::BYTES;
                        let value = F::decode(&rows[start..start + F::BYTES]);
                        assert_eq!(
                            value,
                            horner(&coefficients, plan.point_element(index)),
                            "{} dimension {dimension} lanes {lanes} point {index} lane {lane}",
                            F::NAME
                        );
                    }
                }
            }
        }
    }

    check::<Gf8B>(0xdead_beef_cafe_f00d);
    check::<Gf16>(0x0123_4567_89ab_cdef);
}

/// Interpolation direction: coset evaluations back to monomial coefficients.
#[test]
fn coset_interpolation_recovers_monomial_coefficients() {
    let mut rng = Rng(0x0bad_c0de_dead_10cc);
    for dimension in 1..=max_dimension(7) {
        let size = 1 << dimension;
        let (directions, shift) = random_subspace::<Gf16>(&mut rng, dimension);
        let plan = TransformPlan::<Gf16>::with_basis_and_shift(size, &directions, shift).unwrap();

        let monomial = rng.elems::<Gf16>(size);
        let mut values: Vec<_> = (0..size)
            .map(|index| horner(&monomial, plan.point_element(index)))
            .collect();

        plan.inverse(&mut values);
        novel_to_monomial(&mut values, &plan);
        assert_eq!(values, monomial, "dimension {dimension}");
    }
}

/// The Cantor basis is a drop-in domain basis: same contracts, different
/// point order and cheaper tables.
#[test]
fn cantor_domain_basis_behaves_like_any_other() {
    let cantor = CantorBasis::<Gf16>::build().unwrap();
    let mut rng = Rng(0x5eed_5eed_5eed_5eed);
    for dimension in 1..=max_dimension(8) {
        let size = 1 << dimension;
        let plan = TransformPlan::<Gf16>::with_basis(size, &cantor.prefix(dimension)).unwrap();

        let monomial = rng.elems::<Gf16>(size);
        let mut values = monomial.clone();
        monomial_to_novel(&mut values, &plan);
        plan.forward(&mut values);
        for (index, &value) in values.iter().enumerate() {
            assert_eq!(value, horner(&monomial, plan.point_element(index)));
        }
    }
}

/// Change of basis: bit ↔ Cantor coordinate maps invert each other, over
/// every element of a small field and a sample of a larger one.
#[test]
fn change_of_basis_matrices_invert() {
    let cantor8 = CantorBasis::<Gf8B>::build().unwrap();
    let map = CoordinateMap::<Gf8B>::from_basis(&cantor8).unwrap();
    for pattern in 0..256u64 {
        let element = <Gf8B as FieldBuffer>::decode(&pattern.to_le_bytes()[..1]);
        assert_eq!(map.to_element(map.to_coordinates(element)), element);
        let coordinates = pattern;
        assert_eq!(map.to_coordinates(map.to_element(coordinates)), coordinates);
    }

    let cantor16 = CantorBasis::<Gf16>::build().unwrap();
    let map = CoordinateMap::<Gf16>::from_basis(&cantor16).unwrap();
    let mut rng = Rng(0xa5a5_5a5a_a5a5_5a5a);
    for _ in 0..2048 {
        let element = rng.elem::<Gf16>();
        assert_eq!(map.to_element(map.to_coordinates(element)), element);
    }

    // Composing bit → Cantor coordinates with Cantor → element reproduces
    // the direct GF(2) combination of Cantor basis elements.
    for _ in 0..256 {
        let element = rng.elem::<Gf16>();
        let coordinates = map.to_coordinates(element);
        let mut rebuilt = Elem::<Gf16>::ZERO;
        for bit in 0..16 {
            if coordinates & (1 << bit) != 0 {
                rebuilt = rebuilt.add(OrderedBasis::<Gf16>::element(&cantor16, bit));
            }
        }
        assert_eq!(rebuilt, element);
    }
}
