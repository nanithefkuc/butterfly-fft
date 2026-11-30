//! `x86`/`x86_64` butterfly kernels for GF(2^8) and GF(2^16).
//!
//! Three tiers, selected at runtime by [`crate::kernel::backend`]:
//!
//! - **GFNI** (with AVX2): `GF2P8MULB` multiplies 32 GF(2^8) lanes in the
//!   AES polynomial directly. Every other one-byte field uses
//!   `VGF2P8AFFINEQB` with a per-coefficient map built from that field's own
//!   multiplication. GF(2^16) uses the interleaved-component trick:
//!   multiplying `[a, b]` by `c0 + c1·u` is
//!   `[c0·a + Δ·c1·b, c1·a + (c0+c1)·b]`, computed as one multiply of the
//!   source and one of its adjacent-byte swap, with no planar conversion.
//! - **AVX2**: split-nibble `PSHUFB` tables, `c·x = lo[x&0xF] ^ hi[x>>4]`.
//!   GF(2^16) uses four base-field tables with the same swap trick.
//! - **SSSE3**: the AVX2 scheme over 16-byte lanes.
//!
//! The tier entry points are generic over the binary field and choose the
//! concrete kernel by inspecting the field's degree and byte width; every
//! other field falls through to the portable scalar kernel.

#![allow(clippy::incompatible_msrv)]

#[cfg(target_arch = "x86")]
use ::core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use ::core::arch::x86_64::*;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer, FieldElem};

use super::scalar;
use super::{Gf8Aes, Gf16, is_aes8, is_byte_field, is_rijndael16};

/// Adjacent-byte swap mask for the interleaved GF(2^16) component trick.
///
/// Sixteen bytes; the 32-byte lanes broadcast it to both halves.
const SWAP_ADJACENT: [u8; 16] = [1, 0, 3, 2, 5, 4, 7, 6, 9, 8, 11, 10, 13, 12, 15, 14];

/// Split-nibble multiply table for one one-byte coefficient.
///
/// Sixteen entries per half; AVX2 lanes use each half broadcast to both
/// 128-bit lanes of the 32-byte registers. Entries are canonical coordinate
/// bytes, built through the field's own decode/multiply/encode so the table
/// is correct in any basis, not only a polynomial one.
struct ScaleTable {
    low: [u8; 16],
    high: [u8; 16],
}

fn scale_table_byte<F: BinaryField + FieldBuffer>(coefficient: Elem<F>) -> ScaleTable {
    let mut low = [0; 16];
    let mut high = [0; 16];
    for nibble in 0..16u8 {
        let mut byte = [0u8; 1];
        F::encode(&mut byte, F::decode(&[nibble]).mul(coefficient));
        low[nibble as usize] = byte[0];
        F::encode(&mut byte, F::decode(&[nibble << 4]).mul(coefficient));
        high[nibble as usize] = byte[0];
    }
    ScaleTable { low, high }
}

/// `VGF2P8AFFINEQB` matrix qword multiplying by `coefficient` in a one-byte
/// field.
///
/// Row `r` of the matrix carries, across bits `k`, bit `7 - r` of every
/// column `coefficient * x^k`. Built from `Elem::mul`, so no fgf table or
/// isomorphism constant is copied.
pub(super) fn affine_map_byte<F: BinaryField + FieldBuffer>(coefficient: Elem<F>) -> u64 {
    let mut columns = [0u8; 8];
    let mut k = 0u8;
    while k < 8 {
        let mut byte = [0u8; 1];
        F::encode(&mut byte, F::decode(&[1 << k]).mul(coefficient));
        columns[k as usize] = byte[0];
        k += 1;
    }
    let mut map = 0u64;
    let mut row = 0u8;
    while row < 8 {
        let mut bits = 0u8;
        let mut k = 0u8;
        while k < 8 {
            bits |= ((columns[k as usize] >> (7 - row)) & 1) << k;
            k += 1;
        }
        map |= (u64::from(bits)) << (8 * row);
        row += 1;
    }
    map
}

/// Broadcast pair of GF(2^8) coefficients for the GFNI GF(2^16) trick:
/// `same = [c0, c0+c1]`, `cross = [Δ·c1, c1]` in each 16-bit lane.
#[inline]
fn factor_words(c0: Elem<Gf8Aes>, c1: Elem<Gf8Aes>, delta: Elem<Gf8Aes>) -> (i16, i16) {
    let same = i16::from_le_bytes([c0.to_raw(), c0.add(c1).to_raw()]);
    let cross = i16::from_le_bytes([delta.mul(c1).to_raw(), c1.to_raw()]);
    (same, cross)
}

/// The four one-byte nibble tables for the AVX2/SSSE3 GF(2^16) trick:
/// `c0`, `c0+c1`, `Δ·c1`, `c1`.
fn factor_tables(c0: Elem<Gf8Aes>, c1: Elem<Gf8Aes>, delta: Elem<Gf8Aes>) -> [ScaleTable; 4] {
    [
        scale_table_byte::<Gf8Aes>(c0),
        scale_table_byte::<Gf8Aes>(c0.add(c1)),
        scale_table_byte::<Gf8Aes>(delta.mul(c1)),
        scale_table_byte::<Gf8Aes>(c1),
    ]
}

/// `value * coefficient` per GF(2^8) lane via the split-nibble tables, AVX2
/// form.
#[archmage::rite(v3, import_intrinsics)]
fn multiply_avx2(value: __m256i, table: &ScaleTable) -> __m256i {
    let low_nibbles = _mm256_and_si256(value, _mm256_set1_epi8(0x0f));
    let high_nibbles = _mm256_and_si256(_mm256_srli_epi16::<4>(value), _mm256_set1_epi8(0x0f));
    let (low_table, high_table) = (
        _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.low)),
        _mm256_broadcastsi128_si256(_mm_loadu_si128(&table.high)),
    );
    _mm256_xor_si256(
        _mm256_shuffle_epi8(low_table, low_nibbles),
        _mm256_shuffle_epi8(high_table, high_nibbles),
    )
}

/// `value * coefficient` per GF(2^8) lane via the split-nibble tables, SSSE3
/// form.
#[archmage::rite(v2, import_intrinsics)]
fn multiply_ssse3(value: __m128i, table: &ScaleTable) -> __m128i {
    let low_nibbles = _mm_and_si128(value, _mm_set1_epi8(0x0f));
    let high_nibbles = _mm_and_si128(_mm_srli_epi16::<4>(value), _mm_set1_epi8(0x0f));
    let (low_table, high_table) = (_mm_loadu_si128(&table.low), _mm_loadu_si128(&table.high));
    _mm_xor_si128(
        _mm_shuffle_epi8(low_table, low_nibbles),
        _mm_shuffle_epi8(high_table, high_nibbles),
    )
}

/// `source * coefficient` for interleaved GF(2^16) elements, AVX2 form.
#[archmage::rite(v3, import_intrinsics)]
fn scaled_vector_avx2(source: __m256i, tables: &[ScaleTable; 4]) -> __m256i {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let swapped = _mm256_shuffle_epi8(source, swap_mask);
    let even_mask = _mm256_set1_epi16(0x00ff);
    let (direct_even, direct_odd, cross_even, cross_odd) = (
        multiply_avx2(source, &tables[0]),
        multiply_avx2(source, &tables[1]),
        multiply_avx2(swapped, &tables[2]),
        multiply_avx2(swapped, &tables[3]),
    );
    let direct = _mm256_xor_si256(
        _mm256_and_si256(direct_even, even_mask),
        _mm256_andnot_si256(even_mask, direct_odd),
    );
    let crossed = _mm256_xor_si256(
        _mm256_and_si256(cross_even, even_mask),
        _mm256_andnot_si256(even_mask, cross_odd),
    );
    _mm256_xor_si256(direct, crossed)
}

/// `source * coefficient` for interleaved GF(2^16) elements, SSSE3 form.
#[archmage::rite(v2, import_intrinsics)]
fn scaled_vector_ssse3(source: __m128i, tables: &[ScaleTable; 4]) -> __m128i {
    let swap_mask = _mm_loadu_si128(&SWAP_ADJACENT);
    let swapped = _mm_shuffle_epi8(source, swap_mask);
    let even_mask = _mm_set1_epi16(0x00ff);
    let (direct_even, direct_odd, cross_even, cross_odd) = (
        multiply_ssse3(source, &tables[0]),
        multiply_ssse3(source, &tables[1]),
        multiply_ssse3(swapped, &tables[2]),
        multiply_ssse3(swapped, &tables[3]),
    );
    let direct = _mm_xor_si128(
        _mm_and_si128(direct_even, even_mask),
        _mm_andnot_si128(even_mask, direct_odd),
    );
    let crossed = _mm_xor_si128(
        _mm_and_si128(cross_even, even_mask),
        _mm_andnot_si128(even_mask, cross_odd),
    );
    _mm_xor_si128(direct, crossed)
}

// ---------------------------------------------------------------------------
// Generic one-byte fused butterflies, AVX2 and SSSE3
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn byte_fused_forward_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    let table = scale_table_byte::<F>(coefficient);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let scaled = multiply_avx2(h, &table);
        let new_low = _mm256_xor_si256(l, scaled);
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<F>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn byte_fused_inverse_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    let table = scale_table_byte::<F>(coefficient);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let scaled = multiply_avx2(new_high, &table);
        let new_low = _mm256_xor_si256(l, scaled);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<F>(low_tail, high_tail, coefficient);
}

/// Fused forward butterfly over 16-byte SSSE3 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn byte_fused_forward_ssse3<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    let table = scale_table_byte::<F>(coefficient);
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let scaled = multiply_ssse3(h, &table);
        let new_low = _mm_xor_si128(l, scaled);
        let new_high = _mm_xor_si128(h, new_low);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_forward::<F>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 16-byte SSSE3 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn byte_fused_inverse_ssse3<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    let table = scale_table_byte::<F>(coefficient);
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let new_high = _mm_xor_si128(h, l);
        let scaled = multiply_ssse3(new_high, &table);
        let new_low = _mm_xor_si128(l, scaled);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_inverse::<F>(low_tail, high_tail, coefficient);
}

// ---------------------------------------------------------------------------
// Rijndael16 fused butterflies, AVX2 and SSSE3
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte AVX2 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn rijndael16_fused_forward_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    c0: Elem<Gf8Aes>,
    c1: Elem<Gf8Aes>,
    delta: Elem<Gf8Aes>,
) {
    let coefficient = Elem::<Gf16>::from_components([c0, c1]);
    let tables = factor_tables(c0, c1, delta);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let scaled = scaled_vector_avx2(h, &tables);
        let new_low = _mm256_xor_si256(l, scaled);
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<Gf16>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 32-byte AVX2 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn rijndael16_fused_inverse_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    c0: Elem<Gf8Aes>,
    c1: Elem<Gf8Aes>,
    delta: Elem<Gf8Aes>,
) {
    let coefficient = Elem::<Gf16>::from_components([c0, c1]);
    let tables = factor_tables(c0, c1, delta);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let scaled = scaled_vector_avx2(new_high, &tables);
        let new_low = _mm256_xor_si256(l, scaled);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf16>(low_tail, high_tail, coefficient);
}

/// Fused forward butterfly over 16-byte SSSE3 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn rijndael16_fused_forward_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    c0: Elem<Gf8Aes>,
    c1: Elem<Gf8Aes>,
    delta: Elem<Gf8Aes>,
) {
    let coefficient = Elem::<Gf16>::from_components([c0, c1]);
    let tables = factor_tables(c0, c1, delta);
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let scaled = scaled_vector_ssse3(h, &tables);
        let new_low = _mm_xor_si128(l, scaled);
        let new_high = _mm_xor_si128(h, new_low);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_forward::<Gf16>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 16-byte SSSE3 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::arcane(import_intrinsics)]
fn rijndael16_fused_inverse_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    c0: Elem<Gf8Aes>,
    c1: Elem<Gf8Aes>,
    delta: Elem<Gf8Aes>,
) {
    let coefficient = Elem::<Gf16>::from_components([c0, c1]);
    let tables = factor_tables(c0, c1, delta);
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let new_high = _mm_xor_si128(h, l);
        let scaled = scaled_vector_ssse3(new_high, &tables);
        let new_low = _mm_xor_si128(l, scaled);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf16>(low_tail, high_tail, coefficient);
}

// ---------------------------------------------------------------------------
// Tier entry points
// ---------------------------------------------------------------------------

/// Decompose a `Rijndael16` coefficient into its base components and the
/// tower relation constant `Δ`, derived from the tower generator.
#[inline]
fn rijndael16_coefficient<F: BinaryField + FieldBuffer>(
    coefficient: Elem<F>,
) -> (Elem<Gf8Aes>, Elem<Gf8Aes>, Elem<Gf8Aes>) {
    let u = Elem::<Gf16>::from_components([Elem::<Gf8Aes>::ZERO, Elem::<Gf8Aes>::ONE]);
    let [delta, one] = u.mul(u).to_components();
    debug_assert!(one.is_one());
    let mut bytes = [0u8; 2];
    F::encode(&mut bytes, coefficient);
    let [c0, c1] = <Gf16 as FieldBuffer>::decode(&bytes).to_components();
    (c0, c1, delta)
}

/// GFNI fused forward butterfly for any binary field with byte lanes.
pub(super) fn fused_forward_gfni<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_aes8::<F>() {
        let mut bytes = [0u8; 1];
        F::encode(&mut bytes, coefficient);
        let coeff = <Gf8Aes as FieldBuffer>::decode(&bytes);
        gfni::gf8_aes_fused_forward_gfni(token, low, high, coeff);
    } else if is_byte_field::<F>() {
        gfni::byte_fused_forward_gfni(token, low, high, coefficient);
    } else if is_rijndael16::<F>() {
        let (c0, c1, delta) = rijndael16_coefficient(coefficient);
        gfni::rijndael16_fused_forward_gfni(token, low, high, c0, c1, delta);
    } else {
        scalar::fused_forward::<F>(low, high, coefficient);
    }
}

/// GFNI fused inverse butterfly for any binary field with byte lanes.
pub(super) fn fused_inverse_gfni<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_aes8::<F>() {
        let mut bytes = [0u8; 1];
        F::encode(&mut bytes, coefficient);
        let coeff = <Gf8Aes as FieldBuffer>::decode(&bytes);
        gfni::gf8_aes_fused_inverse_gfni(token, low, high, coeff);
    } else if is_byte_field::<F>() {
        gfni::byte_fused_inverse_gfni(token, low, high, coefficient);
    } else if is_rijndael16::<F>() {
        let (c0, c1, delta) = rijndael16_coefficient(coefficient);
        gfni::rijndael16_fused_inverse_gfni(token, low, high, c0, c1, delta);
    } else {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}

/// AVX2 fused forward butterfly for any binary field with byte lanes.
pub(super) fn fused_forward_avx2<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_byte_field::<F>() {
        byte_fused_forward_avx2(token, low, high, coefficient);
    } else if is_rijndael16::<F>() {
        let (c0, c1, delta) = rijndael16_coefficient(coefficient);
        rijndael16_fused_forward_avx2(token, low, high, c0, c1, delta);
    } else {
        scalar::fused_forward::<F>(low, high, coefficient);
    }
}

/// AVX2 fused inverse butterfly for any binary field with byte lanes.
pub(super) fn fused_inverse_avx2<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_byte_field::<F>() {
        byte_fused_inverse_avx2(token, low, high, coefficient);
    } else if is_rijndael16::<F>() {
        let (c0, c1, delta) = rijndael16_coefficient(coefficient);
        rijndael16_fused_inverse_avx2(token, low, high, c0, c1, delta);
    } else {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}

/// SSSE3 fused forward butterfly for any binary field with byte lanes.
pub(super) fn fused_forward_ssse3<F: BinaryField + FieldBuffer>(
    token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_byte_field::<F>() {
        byte_fused_forward_ssse3(token, low, high, coefficient);
    } else if is_rijndael16::<F>() {
        let (c0, c1, delta) = rijndael16_coefficient(coefficient);
        rijndael16_fused_forward_ssse3(token, low, high, c0, c1, delta);
    } else {
        scalar::fused_forward::<F>(low, high, coefficient);
    }
}

/// SSSE3 fused inverse butterfly for any binary field with byte lanes.
pub(super) fn fused_inverse_ssse3<F: BinaryField + FieldBuffer>(
    token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_byte_field::<F>() {
        byte_fused_inverse_ssse3(token, low, high, coefficient);
    } else if is_rijndael16::<F>() {
        let (c0, c1, delta) = rijndael16_coefficient(coefficient);
        rijndael16_fused_inverse_ssse3(token, low, high, c0, c1, delta);
    } else {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}

/// GFNI two-stage four-quarter forward codelet for AES field byte rows.
///
/// The caller proves field eligibility through
/// [`crate::kernel::ButterflyBackend::has_four_quarter`]; `coefficients`
/// carries the parent, left, and right factors in that order.
pub(super) fn four_quarter_forward_gfni<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    coefficients: [Elem<F>; 3],
) {
    let [parent, left, right] = coefficients.map(|coefficient| {
        let mut byte = [0u8; 1];
        F::encode(&mut byte, coefficient);
        <Gf8Aes as FieldBuffer>::decode(&byte)
    });
    gfni::gf8_aes_four_quarter_forward_gfni(token, rows, parent, left, right);
}

/// GFNI two-stage four-quarter inverse codelet for AES field byte rows: the
/// child butterflies run before the node's.
pub(super) fn four_quarter_inverse_gfni<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3GfniCryptoToken,
    rows: &mut [u8],
    coefficients: [Elem<F>; 3],
) {
    let [parent, left, right] = coefficients.map(|coefficient| {
        let mut byte = [0u8; 1];
        F::encode(&mut byte, coefficient);
        <Gf8Aes as FieldBuffer>::decode(&byte)
    });
    gfni::gf8_aes_four_quarter_inverse_gfni(token, rows, parent, left, right);
}

mod gfni;
