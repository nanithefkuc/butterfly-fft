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
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn scaled_vector_gfni(source: __m256i, same: i16, cross: i16) -> __m256i {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let swapped = _mm256_shuffle_epi8(source, swap_mask);
    let direct = _mm256_gf2p8mul_epi8(source, _mm256_set1_epi16(same));
    let crossed = _mm256_gf2p8mul_epi8(swapped, _mm256_set1_epi16(cross));
    _mm256_xor_si256(direct, crossed)
}

/// `value * coefficient` per byte via `VGF2P8AFFINEQB`.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn multiply_affine_gfni(value: __m256i, map: __m256i) -> __m256i {
    _mm256_gf2p8affine_epi64_epi8::<0>(value, map)
}

/// Fused forward butterfly over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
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
#[archmage::attune(wrap, import_intrinsics)]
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
#[archmage::attune(wrap, import_intrinsics)]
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
#[archmage::attune(wrap, import_intrinsics)]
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
#[archmage::attune(wrap, import_intrinsics)]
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

/// Fused inverse butterfly over 32-byte GFNI lanes, `Rijndael16`
/// coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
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
