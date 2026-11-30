//! Ordered bases and change of coordinates over GF(2).

use ::alloc::vec::Vec;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldElem};

use super::gf2;
use crate::error::DependentBasisError;

/// An ordered GF(2)-basis of a binary extension field.
///
/// Implementors expose `β_i` for `i < bits()`; a transform of dimension `k`
/// consumes the prefix `β_0 … β_{k-1}`, whose span is the evaluation domain.
///
/// The bound is [`BinaryField`] because the coordinate algebra below
/// reads the element's presentation index as a GF(2) coordinate vector,
/// which is a basis fact only in characteristic two; prime fields have no
/// such basis here.
pub trait OrderedBasis<F: BinaryField>: Send + Sync {
    /// The `index`-th basis element `β_index`.
    ///
    /// # Panics
    /// May panic if `index >= bits()`.
    fn element(&self, index: usize) -> Elem<F>;

    /// Number of basis elements available, at most `F::DEGREE`.
    fn bits(&self) -> usize;

    /// The prefix `β_0 … β_{count-1}`, the form plan constructors take.
    ///
    /// Allocates `count` elements.
    ///
    /// # Panics
    /// Panics if `count > bits()`.
    fn prefix(&self, count: usize) -> Vec<Elem<F>> {
        assert!(
            count <= self.bits(),
            "OrderedBasis::prefix: count {count} exceeds basis length {}",
            self.bits()
        );
        (0..count).map(|index| self.element(index)).collect()
    }
}

/// The default ordered basis: `β_i` is the element whose little-endian byte
/// representation is `1 << i`.
///
/// Under this basis transform point `i` is the field element whose bytes
/// hold the value `i`, which is the row order every byte-row consumer
/// assumes.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub struct BitBasis;

impl<F: BinaryField> OrderedBasis<F> for BitBasis {
    #[inline]
    fn element(&self, index: usize) -> Elem<F> {
        assert!(
            index < F::DEGREE as usize,
            "BitBasis::element: index {index} out of range for degree {}",
            F::DEGREE
        );
        gf2::elem_of::<F>(1u64 << index)
    }

    #[inline]
    fn bits(&self) -> usize {
        F::DEGREE as usize
    }
}

/// The change of basis between an ordered basis and the field's bit pattern.
///
/// Holds both directions as GF(2) matrices over `F::DEGREE` bit-vector
/// columns, so each conversion is a fixed sequence of XORs rather than a
/// solve. The bit basis is the identity map, which is what makes this the
/// bit ↔ *anything* converter.
#[derive(Clone, Debug)]
pub struct CoordinateMap<F: BinaryField> {
    /// Column `j` is the bit pattern of `β_j`: coordinates → element.
    forward: Vec<u64>,
    /// Column `b` holds the coordinates of the element with bit pattern
    /// `1 << b`: element → coordinates.
    inverse: Vec<u64>,
    marker: ::core::marker::PhantomData<fn() -> F>,
}

impl<F: BinaryField> CoordinateMap<F> {
    /// Build the map for an ordered basis, given as its elements.
    ///
    /// # Errors
    /// Returns [`DependentBasisError`] when the elements are linearly
    /// dependent over GF(2).
    ///
    /// # Panics
    /// Panics unless `basis` holds exactly `F::DEGREE` elements.
    pub fn new(basis: &[Elem<F>]) -> Result<Self, DependentBasisError> {
        assert_eq!(
            basis.len(),
            F::DEGREE as usize,
            "CoordinateMap::new: expected {} basis elements for {}, got {}",
            F::DEGREE,
            F::NAME,
            basis.len()
        );
        let forward: Vec<u64> = basis.iter().copied().map(gf2::bits_of::<F>).collect();
        let solver = gf2::XorSolver::new(&forward);
        let inverse: Vec<u64> = (0..F::DEGREE as usize)
            .map(|bit| solver.solve(1u64 << bit))
            .collect::<Option<_>>()
            .ok_or(DependentBasisError {})?;
        Ok(Self {
            forward,
            inverse,
            marker: ::core::marker::PhantomData,
        })
    }

    /// Build the map for an [`OrderedBasis`] provider.
    ///
    /// # Errors
    /// Returns [`DependentBasisError`] when the elements are linearly
    /// dependent over GF(2).
    ///
    /// # Panics
    /// Panics unless the provider offers exactly `F::DEGREE` elements.
    pub fn from_basis(basis: &impl OrderedBasis<F>) -> Result<Self, DependentBasisError> {
        assert_eq!(
            basis.bits(),
            F::DEGREE as usize,
            "CoordinateMap::from_basis: expected {} basis elements for {}, got {}",
            F::DEGREE,
            F::NAME,
            basis.bits()
        );
        Self::new(&basis.prefix(F::DEGREE as usize))
    }

    /// The element with the given coordinates over this basis:
    /// `⊕_{j ∈ coordinates} β_j`.
    ///
    /// # Panics
    /// Panics if `coordinates` sets a bit at or above the field's `DEGREE`.
    #[must_use]
    pub fn to_element(&self, coordinates: u64) -> Elem<F> {
        if F::DEGREE < 64 {
            assert!(
                coordinates < (1u64 << F::DEGREE),
                "CoordinateMap::to_element: coordinates {coordinates:#x} out of range for {}-bit field {}",
                F::DEGREE,
                F::NAME
            );
        }
        gf2::elem_of::<F>(apply(&self.forward, coordinates))
    }

    /// The coordinates of `element` over this basis, the inverse of
    /// [`CoordinateMap::to_element`].
    #[must_use]
    pub fn to_coordinates(&self, element: Elem<F>) -> u64 {
        apply(&self.inverse, gf2::bits_of::<F>(element))
    }
}

/// Apply a GF(2) matrix given as columns: XOR the columns selected by the
/// set bits of `vector`.
fn apply(columns: &[u64], vector: u64) -> u64 {
    let mut result = 0u64;
    let mut remaining = vector;
    while remaining != 0 {
        let bit = remaining.trailing_zeros() as usize;
        debug_assert!(bit < columns.len(), "coordinate outside the basis");
        result ^= columns[bit];
        remaining &= remaining - 1;
    }
    result
}

/// The transform point selected by `index` over an ordered basis: the XOR of
/// the basis elements at the set bits of `index`.
///
/// A coset plan's points add their shift on top; see
/// [`crate::transform::TransformPlan::point_element`].
///
/// # Panics
/// Panics if `index` sets a bit at or above `basis.len()`.
#[must_use]
pub fn point_of<F: BinaryField>(basis: &[Elem<F>], index: usize) -> Elem<F> {
    if basis.len() < usize::BITS as usize {
        assert!(
            index < (1usize << basis.len()),
            "point_of: index {index} out of range for basis of length {}",
            basis.len()
        );
    }
    let mut element = Elem::<F>::ZERO;
    let mut remaining = index;
    while remaining != 0 {
        let bit = remaining.trailing_zeros() as usize;
        debug_assert!(bit < basis.len());
        element = element.add(basis[bit]);
        remaining &= remaining - 1;
    }
    element
}

#[cfg(test)]
mod tests {
    use super::*;
    use fgf::FiniteField;
    use fgf::binary::{AES, FanPaar16, Polynomial, Rijndael16, Rijndael32, Rijndael64};
    use fgf::extension::Extension;

    type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
    type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
    type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
    type Gf16Fp = FiniteField<2, 16, Extension<FanPaar16, 2>>;

    fn bit_basis_is_identity_map<F: BinaryField>() {
        let map = CoordinateMap::<F>::from_basis(&BitBasis).expect("bit basis is a full basis");
        for bit in 0..F::DEGREE as usize {
            let pattern = 1u64 << bit;
            assert_eq!(gf2::bits_of::<F>(map.to_element(pattern)), pattern);
            assert_eq!(map.to_coordinates(gf2::elem_of::<F>(pattern)), pattern);
        }
    }

    #[test]
    fn bit_basis_coordinates_are_bit_patterns() {
        bit_basis_is_identity_map::<Gf8B>();
        bit_basis_is_identity_map::<Gf16>();
        bit_basis_is_identity_map::<Gf32>();
        bit_basis_is_identity_map::<Gf64>();
        bit_basis_is_identity_map::<Gf16Fp>();
    }

    #[test]
    fn dependent_bases_have_no_coordinate_map() {
        let mut dependent: Vec<_> = (0..8)
            .map(|i| OrderedBasis::<Gf8B>::element(&BitBasis, i))
            .collect();
        dependent[7] = dependent[0].add(dependent[1]);
        assert!(matches!(
            CoordinateMap::<Gf8B>::new(&dependent),
            Err(DependentBasisError {})
        ));
    }

    #[test]
    #[should_panic(expected = "CoordinateMap::new: expected 8 basis elements")]
    fn short_bases_are_rejected() {
        let short: Vec<_> = (0..4)
            .map(|i| OrderedBasis::<Gf8B>::element(&BitBasis, i))
            .collect();
        let _ = CoordinateMap::<Gf8B>::new(&short);
    }

    #[test]
    fn point_of_matches_bit_pattern_under_the_bit_basis() {
        fn check<F: BinaryField>() {
            let basis: Vec<_> = (0..F::DEGREE as usize)
                .map(|i| OrderedBasis::<F>::element(&BitBasis, i))
                .collect();
            for index in [0usize, 1, 2, 3, 5, 17, 63, 200] {
                let masked = index & ((1usize << basis.len().min(16)) - 1);
                assert_eq!(
                    point_of::<F>(&basis, masked),
                    gf2::elem_of::<F>(masked as u64)
                );
            }
        }
        check::<Gf8B>();
        check::<Gf16>();
        check::<Gf32>();
    }

    #[test]
    #[should_panic(expected = "point_of: index 8 out of range")]
    fn point_of_rejects_an_index_above_the_basis() {
        let basis: Vec<_> = (0..3)
            .map(|i| OrderedBasis::<Gf8B>::element(&BitBasis, i))
            .collect();
        let _ = point_of::<Gf8B>(&basis, 8);
    }
}
