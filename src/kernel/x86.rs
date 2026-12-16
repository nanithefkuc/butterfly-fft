//! `x86`/`x86_64` butterfly kernels for GF(2^8) and GF(2^16).
//!
//! Three tiers, selected at runtime by [`crate::kernel::backend`]:
//!
//! - **GFNI** (with AVX2): `GF2P8MULB` multiplies 32 GF(2^8) lanes in the
//!   AES polynomial directly. Every other one-byte field uses
//!   `VGF2P8AFFINEQB` with a precomputed per-coefficient map built from that
//!   field's own multiplication. GF(2^16) uses the interleaved-component
//!   trick: multiplying `[a, b]` by `c0 + c1·u` is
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

use ::alloc::vec::Vec;
#[cfg(target_arch = "x86")]
use ::core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use ::core::arch::x86_64::*;

use fgf::binary::BinaryField;
use fgf::{Backend, Elem, FieldBuffer, FieldElem};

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
#[derive(Clone, Copy, Debug)]
pub(crate) struct ScaleTable {
    low: [u8; 16],
    high: [u8; 16],
}

/// Precomputed per-node multiplier constants for the active x86 SIMD tier.
///
/// Indexed by binary-heap node `1..size` (index 0 unused), matching
/// `FactorTable::factors`. Built once when a `TransformPlan` is constructed
/// so hot butterfly loops never rebuild affine matrices or nibble tables.
#[derive(Clone, Debug)]
pub(crate) enum PreparedX86Factors {
    /// Scalar backend or a field without dedicated x86 butterfly kernels.
    None,
    /// GFNI AES GF(2^8): raw byte per node.
    Gf8Aes(Vec<u8>),
    /// GFNI generic one-byte field: 64-bit affine matrix per node.
    ByteAffine(Vec<u64>),
    /// GFNI `Rijndael16`: `(same, cross)` 16-bit broadcast words per node.
    Rijndael16Words(Vec<(i16, i16)>),
    /// AVX2 / SSSE3 generic one-byte field: split-nibble table per node.
    ByteTables(Vec<ScaleTable>),
    /// AVX2 / SSSE3 `Rijndael16`: four split-nibble tables per node.
    Rijndael16Tables(Vec<[ScaleTable; 4]>),
}

/// Precompute x86 butterfly multiplier constants for `elements` under `backend`.
pub(crate) fn prepare_x86_factors<F: BinaryField + FieldBuffer>(
    elements: &[Elem<F>],
    backend: Backend,
) -> PreparedX86Factors {
    match backend {
        Backend::V4x | Backend::V3GfniCrypto => {
            if is_aes8::<F>() {
                PreparedX86Factors::Gf8Aes(elements.iter().map(|&c| aes8_raw(c)).collect())
            } else if is_byte_field::<F>() {
                PreparedX86Factors::ByteAffine(
                    elements.iter().map(|&c| affine_map_byte::<F>(c)).collect(),
                )
            } else if is_rijndael16::<F>() {
                let delta = rijndael16_delta();
                PreparedX86Factors::Rijndael16Words(
                    elements
                        .iter()
                        .map(|&c| {
                            let [c0, c1] = rijndael16_components(c);
                            factor_words(c0, c1, delta)
                        })
                        .collect(),
                )
            } else {
                PreparedX86Factors::None
            }
        }
        Backend::V3 | Backend::V2 => {
            if is_byte_field::<F>() {
                PreparedX86Factors::ByteTables(
                    elements.iter().map(|&c| scale_table_byte::<F>(c)).collect(),
                )
            } else if is_rijndael16::<F>() {
                let delta = rijndael16_delta();
                PreparedX86Factors::Rijndael16Tables(
                    elements
                        .iter()
                        .map(|&c| {
                            let [c0, c1] = rijndael16_components(c);
                            factor_tables(c0, c1, delta)
                        })
                        .collect(),
                )
            } else {
                PreparedX86Factors::None
            }
        }
        _ => PreparedX86Factors::None,
    }
}

#[inline]
fn aes8_raw<F: BinaryField + FieldBuffer>(coefficient: Elem<F>) -> u8 {
    let mut bytes = [0u8; 1];
    F::encode(&mut bytes, coefficient);
    bytes[0]
}

#[inline]
fn aes8_elem<F: BinaryField + FieldBuffer>(coefficient: Elem<F>) -> Elem<Gf8Aes> {
    let mut bytes = [0u8; 1];
    F::encode(&mut bytes, coefficient);
    <Gf8Aes as FieldBuffer>::decode(&bytes)
}

#[inline]
fn rijndael16_delta() -> Elem<Gf8Aes> {
    let u = Elem::<Gf16>::from_components([Elem::<Gf8Aes>::ZERO, Elem::<Gf8Aes>::ONE]);
    let [delta, one] = u.mul(u).to_components();
    debug_assert!(one.is_one());
    delta
}

#[inline]
fn rijndael16_components<F: BinaryField + FieldBuffer>(coefficient: Elem<F>) -> [Elem<Gf8Aes>; 2] {
    let mut bytes = [0u8; 2];
    F::encode(&mut bytes, coefficient);
    <Gf16 as FieldBuffer>::decode(&bytes).to_components()
}

#[inline]
fn rijndael16_elem<F: BinaryField + FieldBuffer>(coefficient: Elem<F>) -> Elem<Gf16> {
    let mut bytes = [0u8; 2];
    F::encode(&mut bytes, coefficient);
    <Gf16 as FieldBuffer>::decode(&bytes)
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
#[archmage::attune(v3, import_intrinsics)]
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
#[archmage::attune(v2, import_intrinsics)]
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
#[archmage::attune(v3, import_intrinsics)]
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
#[archmage::attune(v2, import_intrinsics)]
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

#[archmage::attune(v3, import_intrinsics)]
fn radix4_forward_byte_avx2_step(
    va: __m256i,
    vb: __m256i,
    vc: __m256i,
    vd: __m256i,
    top: &ScaleTable,
    lo: &ScaleTable,
    hi: &ScaleTable,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let va = _mm256_xor_si256(va, multiply_avx2(vc, top));
    let vc = _mm256_xor_si256(vc, va);
    let vb = _mm256_xor_si256(vb, multiply_avx2(vd, top));
    let vd = _mm256_xor_si256(vd, vb);
    let va = _mm256_xor_si256(va, multiply_avx2(vb, lo));
    let vb = _mm256_xor_si256(vb, va);
    let vc = _mm256_xor_si256(vc, multiply_avx2(vd, hi));
    let vd = _mm256_xor_si256(vd, vc);
    (va, vb, vc, vd)
}

#[archmage::attune(v3, import_intrinsics)]
fn radix4_inverse_byte_avx2_step(
    va: __m256i,
    vb: __m256i,
    vc: __m256i,
    vd: __m256i,
    top: &ScaleTable,
    lo: &ScaleTable,
    hi: &ScaleTable,
) -> (__m256i, __m256i, __m256i, __m256i) {
    let vb = _mm256_xor_si256(vb, va);
    let va = _mm256_xor_si256(va, multiply_avx2(vb, lo));
    let vd = _mm256_xor_si256(vd, vc);
    let vc = _mm256_xor_si256(vc, multiply_avx2(vd, hi));
    let vc = _mm256_xor_si256(vc, va);
    let va = _mm256_xor_si256(va, multiply_avx2(vc, top));
    let vd = _mm256_xor_si256(vd, vb);
    let vb = _mm256_xor_si256(vb, multiply_avx2(vd, top));
    (va, vb, vc, vd)
}

// ---------------------------------------------------------------------------
// Generic one-byte fused butterflies, AVX2 and SSSE3
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let scaled = multiply_avx2(h, table);
        let new_low = _mm256_xor_si256(l, scaled);
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<F>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let scaled = multiply_avx2(new_high, table);
        let new_low = _mm256_xor_si256(l, scaled);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<F>(low_tail, high_tail, coefficient);
}

/// Out-of-place fused forward butterfly over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_into_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<32>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<32>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<32>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<32>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm256_loadu_si256(sl);
        let h = _mm256_loadu_si256(sh);
        let new_low = _mm256_xor_si256(l, multiply_avx2(h, table));
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    scalar::fused_forward_into::<F>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

/// Out-of-place fused inverse butterfly over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_into_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<32>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<32>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<32>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<32>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm256_loadu_si256(sl);
        let h = _mm256_loadu_si256(sh);
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, multiply_avx2(new_high, table));
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    scalar::fused_inverse_into::<F>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

/// Radix-4 forward step over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_forward_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    tables: [&ScaleTable; 3],
    coefficients: [Elem<F>; 3],
) {
    let [top, lo, hi] = tables;
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_forward_byte_avx2_step(
            _mm256_loadu_si256(&*a),
            _mm256_loadu_si256(&*b),
            _mm256_loadu_si256(&*c),
            _mm256_loadu_si256(&*d),
            top,
            lo,
            hi,
        );
        _mm256_storeu_si256(a, va);
        _mm256_storeu_si256(b, vb);
        _mm256_storeu_si256(c, vc);
        _mm256_storeu_si256(d, vd);
    }
    let [c_top, c_lo, c_hi] = coefficients;
    scalar::fused_forward::<F>(t0, t2, c_top);
    scalar::fused_forward::<F>(t1, t3, c_top);
    scalar::fused_forward::<F>(t0, t1, c_lo);
    scalar::fused_forward::<F>(t2, t3, c_hi);
}

/// Radix-4 inverse step over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_inverse_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    tables: [&ScaleTable; 3],
    coefficients: [Elem<F>; 3],
) {
    let [top, lo, hi] = tables;
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_inverse_byte_avx2_step(
            _mm256_loadu_si256(&*a),
            _mm256_loadu_si256(&*b),
            _mm256_loadu_si256(&*c),
            _mm256_loadu_si256(&*d),
            top,
            lo,
            hi,
        );
        _mm256_storeu_si256(a, va);
        _mm256_storeu_si256(b, vb);
        _mm256_storeu_si256(c, vc);
        _mm256_storeu_si256(d, vd);
    }
    let [c_top, c_lo, c_hi] = coefficients;
    scalar::fused_inverse::<F>(t0, t1, c_lo);
    scalar::fused_inverse::<F>(t2, t3, c_hi);
    scalar::fused_inverse::<F>(t0, t2, c_top);
    scalar::fused_inverse::<F>(t1, t3, c_top);
}

/// Out-of-place radix-4 forward step over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_forward_into_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    tables: [&ScaleTable; 3],
    coefficients: [Elem<F>; 3],
) {
    let [top, lo, hi] = tables;
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<32>();
    let (dl1, dt1) = d1.as_chunks_mut::<32>();
    let (dl2, dt2) = d2.as_chunks_mut::<32>();
    let (dl3, dt3) = d3.as_chunks_mut::<32>();
    let (sl0, st0) = s0.as_chunks::<32>();
    let (sl1, st1) = s1.as_chunks::<32>();
    let (sl2, st2) = s2.as_chunks::<32>();
    let (sl3, st3) = s3.as_chunks::<32>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_forward_byte_avx2_step(
            _mm256_loadu_si256(sa),
            _mm256_loadu_si256(sb),
            _mm256_loadu_si256(sc),
            _mm256_loadu_si256(sd),
            top,
            lo,
            hi,
        );
        _mm256_storeu_si256(da, va);
        _mm256_storeu_si256(db, vb);
        _mm256_storeu_si256(dc, vc);
        _mm256_storeu_si256(dd, vd);
    }
    scalar::radix4_forward_into::<F>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

/// Out-of-place radix-4 inverse step over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_inverse_into_avx2<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V3Token,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    tables: [&ScaleTable; 3],
    coefficients: [Elem<F>; 3],
) {
    let [top, lo, hi] = tables;
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<32>();
    let (dl1, dt1) = d1.as_chunks_mut::<32>();
    let (dl2, dt2) = d2.as_chunks_mut::<32>();
    let (dl3, dt3) = d3.as_chunks_mut::<32>();
    let (sl0, st0) = s0.as_chunks::<32>();
    let (sl1, st1) = s1.as_chunks::<32>();
    let (sl2, st2) = s2.as_chunks::<32>();
    let (sl3, st3) = s3.as_chunks::<32>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_inverse_byte_avx2_step(
            _mm256_loadu_si256(sa),
            _mm256_loadu_si256(sb),
            _mm256_loadu_si256(sc),
            _mm256_loadu_si256(sd),
            top,
            lo,
            hi,
        );
        _mm256_storeu_si256(da, va);
        _mm256_storeu_si256(db, vb);
        _mm256_storeu_si256(dc, vc);
        _mm256_storeu_si256(dd, vd);
    }
    scalar::radix4_inverse_into::<F>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

/// Fused forward butterfly over 16-byte SSSE3 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_ssse3<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let scaled = multiply_ssse3(h, table);
        let new_low = _mm_xor_si128(l, scaled);
        let new_high = _mm_xor_si128(h, new_low);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_forward::<F>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 16-byte SSSE3 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_ssse3<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let new_high = _mm_xor_si128(h, l);
        let scaled = multiply_ssse3(new_high, table);
        let new_low = _mm_xor_si128(l, scaled);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_inverse::<F>(low_tail, high_tail, coefficient);
}

/// Out-of-place fused forward butterfly over 16-byte SSSE3 lanes, one-byte.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_into_ssse3<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<16>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<16>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<16>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<16>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm_loadu_si128(sl);
        let h = _mm_loadu_si128(sh);
        let new_low = _mm_xor_si128(l, multiply_ssse3(h, table));
        let new_high = _mm_xor_si128(h, new_low);
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    scalar::fused_forward_into::<F>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

/// Out-of-place fused inverse butterfly over 16-byte SSSE3 lanes, one-byte.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_into_ssse3<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
    coefficient: Elem<F>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<16>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<16>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<16>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<16>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm_loadu_si128(sl);
        let h = _mm_loadu_si128(sh);
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, multiply_ssse3(new_high, table));
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    scalar::fused_inverse_into::<F>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

// ---------------------------------------------------------------------------
// Rijndael16 fused butterflies, AVX2 and SSSE3
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte AVX2 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let scaled = scaled_vector_avx2(h, tables);
        let new_low = _mm256_xor_si256(l, scaled);
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_forward::<Gf16>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 32-byte AVX2 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm256_loadu_si256(&*low_lane);
        let h = _mm256_loadu_si256(&*high_lane);
        let new_high = _mm256_xor_si256(h, l);
        let scaled = scaled_vector_avx2(new_high, tables);
        let new_low = _mm256_xor_si256(l, scaled);
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf16>(low_tail, high_tail, coefficient);
}

/// Out-of-place fused forward butterfly over 32-byte AVX2 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_into_avx2(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<32>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<32>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<32>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<32>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm256_loadu_si256(sl);
        let h = _mm256_loadu_si256(sh);
        let new_low = _mm256_xor_si256(l, scaled_vector_avx2(h, tables));
        let new_high = _mm256_xor_si256(h, new_low);
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    scalar::fused_forward_into::<Gf16>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

/// Out-of-place fused inverse butterfly over 32-byte AVX2 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_into_avx2(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<32>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<32>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<32>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<32>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm256_loadu_si256(sl);
        let h = _mm256_loadu_si256(sh);
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, scaled_vector_avx2(new_high, tables));
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    scalar::fused_inverse_into::<Gf16>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

/// Fused forward butterfly over 16-byte SSSE3 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let scaled = scaled_vector_ssse3(h, tables);
        let new_low = _mm_xor_si128(l, scaled);
        let new_high = _mm_xor_si128(h, new_low);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_forward::<Gf16>(low_tail, high_tail, coefficient);
}

/// Fused inverse butterfly over 16-byte SSSE3 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm_loadu_si128(&*low_lane);
        let h = _mm_loadu_si128(&*high_lane);
        let new_high = _mm_xor_si128(h, l);
        let scaled = scaled_vector_ssse3(new_high, tables);
        let new_low = _mm_xor_si128(l, scaled);
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf16>(low_tail, high_tail, coefficient);
}

/// Out-of-place fused forward butterfly over 16-byte SSSE3 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_into_ssse3(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<16>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<16>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<16>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<16>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm_loadu_si128(sl);
        let h = _mm_loadu_si128(sh);
        let new_low = _mm_xor_si128(l, scaled_vector_ssse3(h, tables));
        let new_high = _mm_xor_si128(h, new_low);
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    scalar::fused_forward_into::<Gf16>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

/// Out-of-place fused inverse butterfly over 16-byte SSSE3 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_into_ssse3(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
    coefficient: Elem<Gf16>,
) {
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<16>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<16>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<16>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<16>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm_loadu_si128(sl);
        let h = _mm_loadu_si128(sh);
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, scaled_vector_ssse3(new_high, tables));
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    scalar::fused_inverse_into::<Gf16>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

// ---------------------------------------------------------------------------
// Precomputed-factor tier entry points (used by TransformPlan walkers)
// ---------------------------------------------------------------------------

pub(super) fn fused_gfni_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
) {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let coeff = aes8_elem(coefficient);
            if INVERSE {
                gfni::gf8_aes_fused_inverse_gfni(token, low, high, raws[node], coeff);
            } else {
                gfni::gf8_aes_fused_forward_gfni(token, low, high, raws[node], coeff);
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if INVERSE {
                gfni::byte_fused_inverse_gfni(token, low, high, maps[node], coefficient);
            } else {
                gfni::byte_fused_forward_gfni(token, low, high, maps[node], coefficient);
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let coeff = rijndael16_elem(coefficient);
            if INVERSE {
                gfni::rijndael16_fused_inverse_gfni(token, low, high, words[node], coeff);
            } else {
                gfni::rijndael16_fused_forward_gfni(token, low, high, words[node], coeff);
            }
        }
        _ => {
            if INVERSE {
                scalar::fused_inverse::<F>(low, high, coefficient);
            } else {
                scalar::fused_forward::<F>(low, high, coefficient);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fused_into_gfni_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
) {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let coeff = aes8_elem(coefficient);
            if INVERSE {
                gfni::gf8_aes_fused_inverse_into_gfni(
                    token, dst_low, dst_high, src_low, src_high, raws[node], coeff,
                );
            } else {
                gfni::gf8_aes_fused_forward_into_gfni(
                    token, dst_low, dst_high, src_low, src_high, raws[node], coeff,
                );
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if INVERSE {
                gfni::byte_fused_inverse_into_gfni(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    maps[node],
                    coefficient,
                );
            } else {
                gfni::byte_fused_forward_into_gfni(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    maps[node],
                    coefficient,
                );
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let coeff = rijndael16_elem(coefficient);
            if INVERSE {
                gfni::rijndael16_fused_inverse_into_gfni(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
                    coeff,
                );
            } else {
                gfni::rijndael16_fused_forward_into_gfni(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
                    coeff,
                );
            }
        }
        _ => {
            if INVERSE {
                scalar::fused_inverse_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            } else {
                scalar::fused_forward_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            }
        }
    }
}

pub(super) fn radix4_gfni_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    quarters: [&mut [u8]; 4],
    prepared: &PreparedX86Factors,
    nodes: [usize; 3],
    coefficients: [Elem<F>; 3],
) -> bool {
    let [q0, q1, q2, q3] = quarters;
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            let c = coefficients.map(aes8_elem);
            if INVERSE {
                gfni::gf8_aes_radix4_inverse_gfni(token, q0, q1, q2, q3, r, c);
            } else {
                gfni::gf8_aes_radix4_forward_gfni(token, q0, q1, q2, q3, r, c);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if INVERSE {
                gfni::byte_radix4_inverse_gfni(token, q0, q1, q2, q3, m, coefficients);
            } else {
                gfni::byte_radix4_forward_gfni(token, q0, q1, q2, q3, m, coefficients);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            let c = coefficients.map(rijndael16_elem);
            if INVERSE {
                gfni::rijndael16_radix4_inverse_gfni(token, q0, q1, q2, q3, w, c);
            } else {
                gfni::rijndael16_radix4_forward_gfni(token, q0, q1, q2, q3, w, c);
            }
            true
        }
        _ => false,
    }
}

pub(super) fn radix4_into_gfni_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    prepared: &PreparedX86Factors,
    nodes: [usize; 3],
    coefficients: [Elem<F>; 3],
) -> bool {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            let c = coefficients.map(aes8_elem);
            if INVERSE {
                gfni::gf8_aes_radix4_inverse_into_gfni(token, dst, src, r, c);
            } else {
                gfni::gf8_aes_radix4_forward_into_gfni(token, dst, src, r, c);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if INVERSE {
                gfni::byte_radix4_inverse_into_gfni(token, dst, src, m, coefficients);
            } else {
                gfni::byte_radix4_forward_into_gfni(token, dst, src, m, coefficients);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            let c = coefficients.map(rijndael16_elem);
            if INVERSE {
                gfni::rijndael16_radix4_inverse_into_gfni(token, dst, src, w, c);
            } else {
                gfni::rijndael16_radix4_forward_into_gfni(token, dst, src, w, c);
            }
            true
        }
        _ => false,
    }
}

pub(super) fn fused_avx2_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
) {
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            if INVERSE {
                byte_fused_inverse_avx2(token, low, high, &tables[node], coefficient);
            } else {
                byte_fused_forward_avx2(token, low, high, &tables[node], coefficient);
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            let coeff = rijndael16_elem(coefficient);
            if INVERSE {
                rijndael16_fused_inverse_avx2(token, low, high, &tables[node], coeff);
            } else {
                rijndael16_fused_forward_avx2(token, low, high, &tables[node], coeff);
            }
        }
        _ => {
            if INVERSE {
                scalar::fused_inverse::<F>(low, high, coefficient);
            } else {
                scalar::fused_forward::<F>(low, high, coefficient);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fused_into_avx2_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
) {
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            if INVERSE {
                byte_fused_inverse_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coefficient,
                );
            } else {
                byte_fused_forward_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coefficient,
                );
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            let coeff = rijndael16_elem(coefficient);
            if INVERSE {
                rijndael16_fused_inverse_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coeff,
                );
            } else {
                rijndael16_fused_forward_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coeff,
                );
            }
        }
        _ => {
            if INVERSE {
                scalar::fused_inverse_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            } else {
                scalar::fused_forward_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            }
        }
    }
}

pub(super) fn radix4_avx2_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3Token,
    quarters: [&mut [u8]; 4],
    prepared: &PreparedX86Factors,
    nodes: [usize; 3],
    coefficients: [Elem<F>; 3],
) -> bool {
    let [q0, q1, q2, q3] = quarters;
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            let t = [&tables[nodes[0]], &tables[nodes[1]], &tables[nodes[2]]];
            if INVERSE {
                byte_radix4_inverse_avx2(token, q0, q1, q2, q3, t, coefficients);
            } else {
                byte_radix4_forward_avx2(token, q0, q1, q2, q3, t, coefficients);
            }
            true
        }
        // Rijndael16 split-nibble radix-4 spills YMM registers; prepared
        // radix-2 stays register-resident and faster.
        _ => false,
    }
}

pub(super) fn radix4_into_avx2_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V3Token,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    prepared: &PreparedX86Factors,
    nodes: [usize; 3],
    coefficients: [Elem<F>; 3],
) -> bool {
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            let t = [&tables[nodes[0]], &tables[nodes[1]], &tables[nodes[2]]];
            if INVERSE {
                byte_radix4_inverse_into_avx2(token, dst, src, t, coefficients);
            } else {
                byte_radix4_forward_into_avx2(token, dst, src, t, coefficients);
            }
            true
        }
        _ => false,
    }
}

pub(super) fn fused_ssse3_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
) {
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            if INVERSE {
                byte_fused_inverse_ssse3(token, low, high, &tables[node], coefficient);
            } else {
                byte_fused_forward_ssse3(token, low, high, &tables[node], coefficient);
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            let coeff = rijndael16_elem(coefficient);
            if INVERSE {
                rijndael16_fused_inverse_ssse3(token, low, high, &tables[node], coeff);
            } else {
                rijndael16_fused_forward_ssse3(token, low, high, &tables[node], coeff);
            }
        }
        _ => {
            if INVERSE {
                scalar::fused_inverse::<F>(low, high, coefficient);
            } else {
                scalar::fused_forward::<F>(low, high, coefficient);
            }
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub(super) fn fused_into_ssse3_prepared<F: BinaryField + FieldBuffer, const INVERSE: bool>(
    token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
) {
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            if INVERSE {
                byte_fused_inverse_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coefficient,
                );
            } else {
                byte_fused_forward_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coefficient,
                );
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            let coeff = rijndael16_elem(coefficient);
            if INVERSE {
                rijndael16_fused_inverse_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coeff,
                );
            } else {
                rijndael16_fused_forward_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                    coeff,
                );
            }
        }
        _ => {
            if INVERSE {
                scalar::fused_inverse_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            } else {
                scalar::fused_forward_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Single-coefficient tier entry points (used by internals & direct tests)
// ---------------------------------------------------------------------------

/// GFNI fused forward butterfly for any binary field with byte lanes.
pub(super) fn fused_forward_gfni<F: BinaryField + FieldBuffer>(
    token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_aes8::<F>() {
        gfni::gf8_aes_fused_forward_gfni(
            token,
            low,
            high,
            aes8_raw(coefficient),
            aes8_elem(coefficient),
        );
    } else if is_byte_field::<F>() {
        gfni::byte_fused_forward_gfni(
            token,
            low,
            high,
            affine_map_byte::<F>(coefficient),
            coefficient,
        );
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        gfni::rijndael16_fused_forward_gfni(token, low, high, words, rijndael16_elem(coefficient));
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
        gfni::gf8_aes_fused_inverse_gfni(
            token,
            low,
            high,
            aes8_raw(coefficient),
            aes8_elem(coefficient),
        );
    } else if is_byte_field::<F>() {
        gfni::byte_fused_inverse_gfni(
            token,
            low,
            high,
            affine_map_byte::<F>(coefficient),
            coefficient,
        );
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        gfni::rijndael16_fused_inverse_gfni(token, low, high, words, rijndael16_elem(coefficient));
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
        let table = scale_table_byte::<F>(coefficient);
        byte_fused_forward_avx2(token, low, high, &table, coefficient);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_forward_avx2(token, low, high, &tables, rijndael16_elem(coefficient));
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
        let table = scale_table_byte::<F>(coefficient);
        byte_fused_inverse_avx2(token, low, high, &table, coefficient);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_inverse_avx2(token, low, high, &tables, rijndael16_elem(coefficient));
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
        let table = scale_table_byte::<F>(coefficient);
        byte_fused_forward_ssse3(token, low, high, &table, coefficient);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_forward_ssse3(token, low, high, &tables, rijndael16_elem(coefficient));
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
        let table = scale_table_byte::<F>(coefficient);
        byte_fused_inverse_ssse3(token, low, high, &table, coefficient);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_inverse_ssse3(token, low, high, &tables, rijndael16_elem(coefficient));
    } else {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}

mod gfni;

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
mod avx512;

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[inline]
pub(super) fn fused_avx512_prepared<F: BinaryField + FieldBuffer>(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
    inverse: bool,
) {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let coeff = aes8_elem(coefficient);
            if inverse {
                avx512::gf8_aes_fused_inverse_avx512(token, low, high, raws[node], coeff);
            } else {
                avx512::gf8_aes_fused_forward_avx512(token, low, high, raws[node], coeff);
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if inverse {
                avx512::byte_fused_inverse_avx512(token, low, high, maps[node], coefficient);
            } else {
                avx512::byte_fused_forward_avx512(token, low, high, maps[node], coefficient);
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let coeff = rijndael16_elem(coefficient);
            if inverse {
                avx512::rijndael16_fused_inverse_avx512(token, low, high, words[node], coeff);
            } else {
                avx512::rijndael16_fused_forward_avx512(token, low, high, words[node], coeff);
            }
        }
        _ => {
            if inverse {
                scalar::fused_inverse::<F>(low, high, coefficient);
            } else {
                scalar::fused_forward::<F>(low, high, coefficient);
            }
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[allow(clippy::too_many_arguments)]
#[inline]
pub(super) fn fused_into_avx512_prepared<F: BinaryField + FieldBuffer>(
    token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    prepared: &PreparedX86Factors,
    node: usize,
    coefficient: Elem<F>,
    inverse: bool,
) {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let coeff = aes8_elem(coefficient);
            if inverse {
                avx512::gf8_aes_fused_inverse_into_avx512(
                    token, dst_low, dst_high, src_low, src_high, raws[node], coeff,
                );
            } else {
                avx512::gf8_aes_fused_forward_into_avx512(
                    token, dst_low, dst_high, src_low, src_high, raws[node], coeff,
                );
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if inverse {
                avx512::byte_fused_inverse_into_avx512(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    maps[node],
                    coefficient,
                );
            } else {
                avx512::byte_fused_forward_into_avx512(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    maps[node],
                    coefficient,
                );
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let coeff = rijndael16_elem(coefficient);
            if inverse {
                avx512::rijndael16_fused_inverse_into_avx512(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
                    coeff,
                );
            } else {
                avx512::rijndael16_fused_forward_into_avx512(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
                    coeff,
                );
            }
        }
        _ => {
            if inverse {
                scalar::fused_inverse_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            } else {
                scalar::fused_forward_into::<F>(dst_low, dst_high, src_low, src_high, coefficient);
            }
        }
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[inline]
pub(super) fn radix4_avx512_prepared<F: BinaryField + FieldBuffer>(
    token: archmage::X64V4xToken,
    quarters: [&mut [u8]; 4],
    prepared: &PreparedX86Factors,
    nodes: [usize; 3],
    coefficients: [Elem<F>; 3],
    inverse: bool,
) -> bool {
    let [q0, q1, q2, q3] = quarters;
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            let c = coefficients.map(aes8_elem);
            if inverse {
                avx512::gf8_aes_radix4_inverse_avx512(token, q0, q1, q2, q3, r, c);
            } else {
                avx512::gf8_aes_radix4_forward_avx512(token, q0, q1, q2, q3, r, c);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if inverse {
                avx512::byte_radix4_inverse_avx512(token, q0, q1, q2, q3, m, coefficients);
            } else {
                avx512::byte_radix4_forward_avx512(token, q0, q1, q2, q3, m, coefficients);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            let c = coefficients.map(rijndael16_elem);
            if inverse {
                avx512::rijndael16_radix4_inverse_avx512(token, q0, q1, q2, q3, w, c);
            } else {
                avx512::rijndael16_radix4_forward_avx512(token, q0, q1, q2, q3, w, c);
            }
            true
        }
        _ => false,
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[inline]
pub(super) fn radix4_into_avx512_prepared<F: BinaryField + FieldBuffer>(
    token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    prepared: &PreparedX86Factors,
    nodes: [usize; 3],
    coefficients: [Elem<F>; 3],
    inverse: bool,
) -> bool {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            let c = coefficients.map(aes8_elem);
            if inverse {
                avx512::gf8_aes_radix4_inverse_into_avx512(token, dst, src, r, c);
            } else {
                avx512::gf8_aes_radix4_forward_into_avx512(token, dst, src, r, c);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if inverse {
                avx512::byte_radix4_inverse_into_avx512(token, dst, src, m, coefficients);
            } else {
                avx512::byte_radix4_forward_into_avx512(token, dst, src, m, coefficients);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            let c = coefficients.map(rijndael16_elem);
            if inverse {
                avx512::rijndael16_radix4_inverse_into_avx512(token, dst, src, w, c);
            } else {
                avx512::rijndael16_radix4_forward_into_avx512(token, dst, src, w, c);
            }
            true
        }
        _ => false,
    }
}

/// AVX-512 (`V4x`) fused forward butterfly for any binary field with byte lanes.
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub(super) fn fused_forward_avx512<F: BinaryField + FieldBuffer>(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_aes8::<F>() {
        avx512::gf8_aes_fused_forward_avx512(
            token,
            low,
            high,
            aes8_raw(coefficient),
            aes8_elem(coefficient),
        );
    } else if is_byte_field::<F>() {
        avx512::byte_fused_forward_avx512(
            token,
            low,
            high,
            affine_map_byte::<F>(coefficient),
            coefficient,
        );
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        avx512::rijndael16_fused_forward_avx512(
            token,
            low,
            high,
            words,
            rijndael16_elem(coefficient),
        );
    } else {
        scalar::fused_forward::<F>(low, high, coefficient);
    }
}

/// AVX-512 (`V4x`) fused inverse butterfly for any binary field with byte lanes.
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub(super) fn fused_inverse_avx512<F: BinaryField + FieldBuffer>(
    token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    if is_aes8::<F>() {
        avx512::gf8_aes_fused_inverse_avx512(
            token,
            low,
            high,
            aes8_raw(coefficient),
            aes8_elem(coefficient),
        );
    } else if is_byte_field::<F>() {
        avx512::byte_fused_inverse_avx512(
            token,
            low,
            high,
            affine_map_byte::<F>(coefficient),
            coefficient,
        );
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        avx512::rijndael16_fused_inverse_avx512(
            token,
            low,
            high,
            words,
            rijndael16_elem(coefficient),
        );
    } else {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}
