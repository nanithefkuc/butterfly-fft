//! Portable scalar butterfly kernels over any binary field.
//!
//! These are the reference implementation: every SIMD backend is
//! differentially tested against them, and vector kernels hand them their
//! sub-lane tails. They work element by element through the field's stable
//! byte encoding, so they are correct for every binary [`fgf::FieldBuffer`].

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};

/// Fused forward butterfly: `low' = low ⊕ c·high`, `high' = low' ⊕ high`.
///
/// Reads each half once and writes each once, in place. `low` and `high`
/// must have equal length, a whole number of elements.
///
/// The `BinaryField` bound is load-bearing: the fused identities are
/// characteristic-2 identities, and `high' = low' ⊕ high` inverts the
/// butterfly only when addition is XOR.
pub(crate) fn fused_forward<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    debug_assert_eq!(low.len(), high.len());
    debug_assert_eq!(low.len() % F::BYTES, 0);
    for start in (0..low.len()).step_by(F::BYTES) {
        let (l, h) = (
            &mut low[start..start + F::BYTES],
            &mut high[start..start + F::BYTES],
        );
        let lo = F::decode(l);
        let hi = F::decode(h);
        let new_low = lo.add(coefficient.mul(hi));
        let new_high = hi.add(new_low);
        F::encode(l, new_low);
        F::encode(h, new_high);
    }
}

/// Fused inverse butterfly: `high' = high ⊕ low`, `low' = low ⊕ c·high'`.
///
/// Undoes [`fused_forward`] with the same coefficient, in place.
pub(crate) fn fused_inverse<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    debug_assert_eq!(low.len(), high.len());
    for start in (0..low.len()).step_by(F::BYTES) {
        let (l, h) = (
            &mut low[start..start + F::BYTES],
            &mut high[start..start + F::BYTES],
        );
        let lo = F::decode(l);
        let hi = F::decode(h);
        let new_high = hi.add(lo);
        let new_low = lo.add(coefficient.mul(new_high));
        F::encode(l, new_low);
        F::encode(h, new_high);
    }
}

/// Out-of-place fused forward butterfly: reads `(src_low, src_high)` and
/// writes `dst_low = src_low ⊕ c·src_high`, `dst_high = dst_low ⊕ src_high`.
pub(crate) fn fused_forward_into<F: BinaryField + FieldBuffer>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    coefficient: Elem<F>,
) {
    debug_assert_eq!(dst_low.len(), dst_high.len());
    debug_assert_eq!(dst_low.len(), src_low.len());
    debug_assert_eq!(dst_low.len(), src_high.len());
    debug_assert_eq!(dst_low.len() % F::BYTES, 0);
    for start in (0..dst_low.len()).step_by(F::BYTES) {
        let lo = F::decode(&src_low[start..start + F::BYTES]);
        let hi = F::decode(&src_high[start..start + F::BYTES]);
        let new_low = lo.add(coefficient.mul(hi));
        let new_high = hi.add(new_low);
        F::encode(&mut dst_low[start..start + F::BYTES], new_low);
        F::encode(&mut dst_high[start..start + F::BYTES], new_high);
    }
}

/// Out-of-place fused inverse butterfly: reads `(src_low, src_high)` and
/// writes `dst_high = src_high ⊕ src_low`, `dst_low = src_low ⊕ c·dst_high`.
pub(crate) fn fused_inverse_into<F: BinaryField + FieldBuffer>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    coefficient: Elem<F>,
) {
    debug_assert_eq!(dst_low.len(), dst_high.len());
    debug_assert_eq!(dst_low.len(), src_low.len());
    debug_assert_eq!(dst_low.len(), src_high.len());
    debug_assert_eq!(dst_low.len() % F::BYTES, 0);
    for start in (0..dst_low.len()).step_by(F::BYTES) {
        let lo = F::decode(&src_low[start..start + F::BYTES]);
        let hi = F::decode(&src_high[start..start + F::BYTES]);
        let new_high = hi.add(lo);
        let new_low = lo.add(coefficient.mul(new_high));
        F::encode(&mut dst_low[start..start + F::BYTES], new_low);
        F::encode(&mut dst_high[start..start + F::BYTES], new_high);
    }
}
