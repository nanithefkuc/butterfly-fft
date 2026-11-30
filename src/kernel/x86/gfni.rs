//! GFNI butterfly kernels for one-byte binary fields and GF(2^16).
//!
//! `GF2P8MULB` multiplies 32 GF(2^8) lanes in the AES polynomial directly;
//! every other one-byte field uses `VGF2P8AFFINEQB` with a per-coefficient
//! map built from that field's multiplication. GF(2^16) uses the
//! interleaved-component trick over the AES base field.
//!
//! [`archmage`]: https://docs.rs/archmage

#[cfg(target_arch = "x86")]
use ::core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use ::core::arch::x86_64::*;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};

use super::scalar;
use super::{Gf8Aes, Gf16, SWAP_ADJACENT, affine_map_byte, factor_words};

/// `source * coefficient` for interleaved GF(2^16) elements, GFNI form.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn scaled_vector_gfni(source: __m256i, same: i16, cross: i16) -> __m256i {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let swapped = _mm256_shuffle_epi8(source, swap_mask);
    let direct = _mm256_gf2p8mul_epi8(source, _mm256_set1_epi16(same));
    let crossed = _mm256_gf2p8mul_epi8(swapped, _mm256_set1_epi16(cross));
    _mm256_xor_si256(direct, crossed)
}

/// `value * coefficient` per byte via `VGF2P8AFFINEQB`.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn multiply_affine_gfni(value: __m256i, map: __m256i) -> __m256i {
    _mm256_gf2p8affine_epi64_epi8::<0>(value, map)
}

/// Fused forward butterfly over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn gf8_aes_fused_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<Gf8Aes>,
) {
    let coeff = _mm256_set1_epi8(coefficient.to_raw().cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_low = _mm256_xor_si256(l, _mm256_gf2p8mul_epi8(h, coeff));
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<Gf8Aes>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<Gf8Aes>,
) {
    let coeff = _mm256_set1_epi8(coefficient.to_raw().cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, _mm256_gf2p8mul_epi8(new_high, coeff));
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf8Aes>(low_tail, high_tail, coefficient);
}

/// Fused forward butterfly over 32-byte GFNI lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn byte_fused_forward_gfni<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    let map = _mm256_set1_epi64x(affine_map_byte::<F>(coefficient).cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_low = _mm256_xor_si256(l, multiply_affine_gfni(h, map));
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<F>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 32-byte GFNI lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn byte_fused_inverse_gfni<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    let map = _mm256_set1_epi64x(affine_map_byte::<F>(coefficient).cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, multiply_affine_gfni(new_high, map));
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<F>(low_tail, high_tail, coefficient);
}

/// Fused forward butterfly over 32-byte GFNI lanes, `Rijndael16`
/// coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn rijndael16_fused_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    c0: Elem<Gf8Aes>,
    c1: Elem<Gf8Aes>,
    delta: Elem<Gf8Aes>,
) {
    let coefficient = Elem::<Gf16>::from_components([c0, c1]);
    let (same, cross) = factor_words(c0, c1, delta);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let scaled = scaled_vector_gfni(h, same, cross);
        let new_low = _mm256_xor_si256(l, scaled);
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<Gf16>(low_tail, high_tail, coefficient);
}

// ---------------------------------------------------------------------------
// Two-stage four-quarter codelet, AES field
// ---------------------------------------------------------------------------

/// One fused forward butterfly on a register pair, with the scalar kernels'
/// trivial-coefficient fast paths: zero couples the pair with one XOR and
/// one swaps it through two.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn pair_forward(x: &mut __m256i, y: &mut __m256i, coefficient: Elem<Gf8Aes>, scaled_by: __m256i) {
    if coefficient.is_zero() {
        *y = _mm256_xor_si256(*y, *x);
    } else if coefficient.is_one() {
        *x = _mm256_xor_si256(*x, *y);
        *y = _mm256_xor_si256(*y, *x);
    } else {
        *x = _mm256_xor_si256(*x, _mm256_gf2p8mul_epi8(*y, scaled_by));
        *y = _mm256_xor_si256(*y, *x);
    }
}

/// One fused inverse butterfly on a register pair, with the same
/// trivial-coefficient fast paths.
#[archmage::rite(v3_gfni_crypto, import_intrinsics)]
fn pair_inverse(x: &mut __m256i, y: &mut __m256i, coefficient: Elem<Gf8Aes>, scaled_by: __m256i) {
    *y = _mm256_xor_si256(*y, *x);
    if coefficient.is_zero() {
        return;
    }
    if coefficient.is_one() {
        *x = _mm256_xor_si256(*x, *y);
    } else {
        *x = _mm256_xor_si256(*x, _mm256_gf2p8mul_epi8(*y, scaled_by));
    }
}

/// Two-stage four-quarter forward codelet over AES GF(2^8) rows.
///
/// Stage one applies the node butterfly with `parent`, pairing `q0` with
/// `q2` and `q1` with `q3`; stage two applies the child butterflies with
/// `left` and `right`, pairing `q0` with `q1` and `q2` with `q3`. Each
/// quarter is loaded and stored exactly once, in safe unaligned 32-byte
/// chunks with the quarter's scalar tail, and the four vectors stay in
/// registers across both stages.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn gf8_aes_four_quarter_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    parent: Elem<Gf8Aes>,
    left: Elem<Gf8Aes>,
    right: Elem<Gf8Aes>,
) {
    debug_assert_eq!(rows.len() % 4, 0, "four-quarter rows must split evenly");
    let quarter = rows.len() / 4;
    let (q0, rest) = rows.split_at_mut(quarter);
    let (q1, rest) = rest.split_at_mut(quarter);
    let (q2, q3) = rest.split_at_mut(quarter);
    let parent_scaled = _mm256_set1_epi8(parent.to_raw().cast_signed());
    let left_scaled = _mm256_set1_epi8(left.to_raw().cast_signed());
    let right_scaled = _mm256_set1_epi8(right.to_raw().cast_signed());
    let (q0_lanes, q0_tail) = q0.as_chunks_mut::<32>();
    let (q1_lanes, q1_tail) = q1.as_chunks_mut::<32>();
    let (q2_lanes, q2_tail) = q2.as_chunks_mut::<32>();
    let (q3_lanes, q3_tail) = q3.as_chunks_mut::<32>();
    for (((q0_lane, q1_lane), q2_lane), q3_lane) in q0_lanes
        .iter_mut()
        .zip(q1_lanes.iter_mut())
        .zip(q2_lanes.iter_mut())
        .zip(q3_lanes.iter_mut())
    {
        let mut low_low = _mm256_loadu_si256(&*q0_lane);
        let mut low_high = _mm256_loadu_si256(&*q1_lane);
        let mut high_low = _mm256_loadu_si256(&*q2_lane);
        let mut high_high = _mm256_loadu_si256(&*q3_lane);
        pair_forward(&mut low_low, &mut high_low, parent, parent_scaled);
        pair_forward(&mut low_high, &mut high_high, parent, parent_scaled);
        pair_forward(&mut low_low, &mut low_high, left, left_scaled);
        pair_forward(&mut high_low, &mut high_high, right, right_scaled);
        _mm256_storeu_si256(q0_lane, low_low);
        _mm256_storeu_si256(q1_lane, low_high);
        _mm256_storeu_si256(q2_lane, high_low);
        _mm256_storeu_si256(q3_lane, high_high);
    }
    // The tail runs the same two stages through the scalar kernels.
    scalar::fused_forward::<Gf8Aes>(q0_tail, q2_tail, parent);
    scalar::fused_forward::<Gf8Aes>(q1_tail, q3_tail, parent);
    scalar::fused_forward::<Gf8Aes>(q0_tail, q1_tail, left);
    scalar::fused_forward::<Gf8Aes>(q2_tail, q3_tail, right);
}

/// Two-stage four-quarter inverse codelet over AES GF(2^8) rows: the child
/// butterflies run first, then the node's butterfly across quarters.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn gf8_aes_four_quarter_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    parent: Elem<Gf8Aes>,
    left: Elem<Gf8Aes>,
    right: Elem<Gf8Aes>,
) {
    debug_assert_eq!(rows.len() % 4, 0, "four-quarter rows must split evenly");
    let quarter = rows.len() / 4;
    let (q0, rest) = rows.split_at_mut(quarter);
    let (q1, rest) = rest.split_at_mut(quarter);
    let (q2, q3) = rest.split_at_mut(quarter);
    let parent_scaled = _mm256_set1_epi8(parent.to_raw().cast_signed());
    let left_scaled = _mm256_set1_epi8(left.to_raw().cast_signed());
    let right_scaled = _mm256_set1_epi8(right.to_raw().cast_signed());
    let (q0_lanes, q0_tail) = q0.as_chunks_mut::<32>();
    let (q1_lanes, q1_tail) = q1.as_chunks_mut::<32>();
    let (q2_lanes, q2_tail) = q2.as_chunks_mut::<32>();
    let (q3_lanes, q3_tail) = q3.as_chunks_mut::<32>();
    for (((q0_lane, q1_lane), q2_lane), q3_lane) in q0_lanes
        .iter_mut()
        .zip(q1_lanes.iter_mut())
        .zip(q2_lanes.iter_mut())
        .zip(q3_lanes.iter_mut())
    {
        let mut low_low = _mm256_loadu_si256(&*q0_lane);
        let mut low_high = _mm256_loadu_si256(&*q1_lane);
        let mut high_low = _mm256_loadu_si256(&*q2_lane);
        let mut high_high = _mm256_loadu_si256(&*q3_lane);
        pair_inverse(&mut low_low, &mut low_high, left, left_scaled);
        pair_inverse(&mut high_low, &mut high_high, right, right_scaled);
        pair_inverse(&mut low_low, &mut high_low, parent, parent_scaled);
        pair_inverse(&mut low_high, &mut high_high, parent, parent_scaled);
        _mm256_storeu_si256(q0_lane, low_low);
        _mm256_storeu_si256(q1_lane, low_high);
        _mm256_storeu_si256(q2_lane, high_low);
        _mm256_storeu_si256(q3_lane, high_high);
    }
    scalar::fused_inverse::<Gf8Aes>(q0_tail, q1_tail, left);
    scalar::fused_inverse::<Gf8Aes>(q2_tail, q3_tail, right);
    scalar::fused_inverse::<Gf8Aes>(q0_tail, q2_tail, parent);
    scalar::fused_inverse::<Gf8Aes>(q1_tail, q3_tail, parent);
}

/// Fused inverse butterfly over 32-byte GFNI lanes, `Rijndael16`
/// coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    c0: Elem<Gf8Aes>,
    c1: Elem<Gf8Aes>,
    delta: Elem<Gf8Aes>,
) {
    let coefficient = Elem::<Gf16>::from_components([c0, c1]);
    let (same, cross) = factor_words(c0, c1, delta);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let scaled = scaled_vector_gfni(new_high, same, cross);
        let new_low = _mm256_xor_si256(l, scaled);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf16>(low_tail, high_tail, coefficient);
}
