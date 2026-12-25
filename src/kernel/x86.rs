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

// Safe packet-sized 128-bit remainder helpers shared by GFNI and ScaleTable
// kernels. Zero-padding inactive bytes in `[0u8; 8]` is exact because zero
// maps to zero under `VGF2P8MULB`, `VGF2P8AFFINEQB(..., 0)`, and split-nibble
// `PSHUFB` tables (`table[0] == 0`), and `SWAP_ADJACENT` isolates 2-byte pairs.
macro_rules! tail_lt16_radix2 {
    ($low:expr, $high:expr, $step:expr) => {{
        let (l8, low) = $low.as_chunks_mut::<8>();
        let (h8, high) = $high.as_chunks_mut::<8>();
        if let (Some(l), Some(h)) = (l8.first_mut(), h8.first_mut()) {
            let (nl, nh) = $step(_mm_loadu_si64(&*l), _mm_loadu_si64(&*h));
            _mm_storeu_si64(l, nl);
            _mm_storeu_si64(h, nh);
        }
        let rem = low.len();
        if rem != 0 {
            let mut lb = [0u8; 8];
            let mut hb = [0u8; 8];
            lb[..rem].copy_from_slice(low);
            hb[..rem].copy_from_slice(high);
            let (nl, nh) = $step(_mm_loadu_si64(&lb), _mm_loadu_si64(&hb));
            _mm_storeu_si64(&mut lb, nl);
            _mm_storeu_si64(&mut hb, nh);
            low.copy_from_slice(&lb[..rem]);
            high.copy_from_slice(&hb[..rem]);
        }
    }};
}

macro_rules! tail_lt32_radix2 {
    ($low:expr, $high:expr, $step:expr) => {{
        debug_assert!($low.len() < 32);
        debug_assert_eq!($low.len(), $high.len());
        let (l16, low) = $low.as_chunks_mut::<16>();
        let (h16, high) = $high.as_chunks_mut::<16>();
        if let (Some(l), Some(h)) = (l16.first_mut(), h16.first_mut()) {
            let (nl, nh) = $step(_mm_loadu_si128(&*l), _mm_loadu_si128(&*h));
            _mm_storeu_si128(l, nl);
            _mm_storeu_si128(h, nh);
        }
        tail_lt16_radix2!(low, high, $step);
    }};
}

macro_rules! tail_lt16_radix2_into {
    ($dst_low:expr, $dst_high:expr, $src_low:expr, $src_high:expr, $step:expr) => {{
        let (dl8, dl) = $dst_low.as_chunks_mut::<8>();
        let (dh8, dh) = $dst_high.as_chunks_mut::<8>();
        let (sl8, sl) = $src_low.as_chunks::<8>();
        let (sh8, sh) = $src_high.as_chunks::<8>();
        if let (Some(dl), Some(dh), Some(sl), Some(sh)) =
            (dl8.first_mut(), dh8.first_mut(), sl8.first(), sh8.first())
        {
            let (nl, nh) = $step(_mm_loadu_si64(sl), _mm_loadu_si64(sh));
            _mm_storeu_si64(dl, nl);
            _mm_storeu_si64(dh, nh);
        }
        let rem = dl.len();
        if rem != 0 {
            let mut lb = [0u8; 8];
            let mut hb = [0u8; 8];
            lb[..rem].copy_from_slice(sl);
            hb[..rem].copy_from_slice(sh);
            let (nl, nh) = $step(_mm_loadu_si64(&lb), _mm_loadu_si64(&hb));
            _mm_storeu_si64(&mut lb, nl);
            _mm_storeu_si64(&mut hb, nh);
            dl.copy_from_slice(&lb[..rem]);
            dh.copy_from_slice(&hb[..rem]);
        }
    }};
}

macro_rules! tail_lt32_radix2_into {
    ($dst_low:expr, $dst_high:expr, $src_low:expr, $src_high:expr, $step:expr) => {{
        debug_assert!($src_low.len() < 32);
        debug_assert_eq!($dst_low.len(), $src_low.len());
        debug_assert_eq!($dst_high.len(), $src_low.len());
        debug_assert_eq!($src_high.len(), $src_low.len());
        let (dl16, dl) = $dst_low.as_chunks_mut::<16>();
        let (dh16, dh) = $dst_high.as_chunks_mut::<16>();
        let (sl16, sl) = $src_low.as_chunks::<16>();
        let (sh16, sh) = $src_high.as_chunks::<16>();
        if let (Some(dl), Some(dh), Some(sl), Some(sh)) = (
            dl16.first_mut(),
            dh16.first_mut(),
            sl16.first(),
            sh16.first(),
        ) {
            let (nl, nh) = $step(_mm_loadu_si128(sl), _mm_loadu_si128(sh));
            _mm_storeu_si128(dl, nl);
            _mm_storeu_si128(dh, nh);
        }
        tail_lt16_radix2_into!(dl, dh, sl, sh, $step);
    }};
}

macro_rules! tail_lt32_radix4 {
    ($q0:expr, $q1:expr, $q2:expr, $q3:expr, $step:expr) => {{
        debug_assert!($q0.len() < 32);
        debug_assert_eq!($q0.len(), $q1.len());
        debug_assert_eq!($q0.len(), $q2.len());
        debug_assert_eq!($q0.len(), $q3.len());
        let (l0, r0) = $q0.as_chunks_mut::<16>();
        let (l1, r1) = $q1.as_chunks_mut::<16>();
        let (l2, r2) = $q2.as_chunks_mut::<16>();
        let (l3, r3) = $q3.as_chunks_mut::<16>();
        if let (Some(a), Some(b), Some(c), Some(d)) = (
            l0.first_mut(),
            l1.first_mut(),
            l2.first_mut(),
            l3.first_mut(),
        ) {
            let (va, vb, vc, vd) = $step(
                _mm_loadu_si128(&*a),
                _mm_loadu_si128(&*b),
                _mm_loadu_si128(&*c),
                _mm_loadu_si128(&*d),
            );
            _mm_storeu_si128(a, va);
            _mm_storeu_si128(b, vb);
            _mm_storeu_si128(c, vc);
            _mm_storeu_si128(d, vd);
        }
        let (l0, r0) = r0.as_chunks_mut::<8>();
        let (l1, r1) = r1.as_chunks_mut::<8>();
        let (l2, r2) = r2.as_chunks_mut::<8>();
        let (l3, r3) = r3.as_chunks_mut::<8>();
        if let (Some(a), Some(b), Some(c), Some(d)) = (
            l0.first_mut(),
            l1.first_mut(),
            l2.first_mut(),
            l3.first_mut(),
        ) {
            let (va, vb, vc, vd) = $step(
                _mm_loadu_si64(&*a),
                _mm_loadu_si64(&*b),
                _mm_loadu_si64(&*c),
                _mm_loadu_si64(&*d),
            );
            _mm_storeu_si64(a, va);
            _mm_storeu_si64(b, vb);
            _mm_storeu_si64(c, vc);
            _mm_storeu_si64(d, vd);
        }
        let rem = r0.len();
        if rem != 0 {
            let mut b0 = [0u8; 8];
            let mut b1 = [0u8; 8];
            let mut b2 = [0u8; 8];
            let mut b3 = [0u8; 8];
            b0[..rem].copy_from_slice(r0);
            b1[..rem].copy_from_slice(r1);
            b2[..rem].copy_from_slice(r2);
            b3[..rem].copy_from_slice(r3);
            let (va, vb, vc, vd) = $step(
                _mm_loadu_si64(&b0),
                _mm_loadu_si64(&b1),
                _mm_loadu_si64(&b2),
                _mm_loadu_si64(&b3),
            );
            _mm_storeu_si64(&mut b0, va);
            _mm_storeu_si64(&mut b1, vb);
            _mm_storeu_si64(&mut b2, vc);
            _mm_storeu_si64(&mut b3, vd);
            r0.copy_from_slice(&b0[..rem]);
            r1.copy_from_slice(&b1[..rem]);
            r2.copy_from_slice(&b2[..rem]);
            r3.copy_from_slice(&b3[..rem]);
        }
    }};
}

macro_rules! tail_lt32_radix4_into {
    ($dst:expr, $src:expr, $step:expr) => {{
        let [d0, d1, d2, d3] = $dst;
        let [s0, s1, s2, s3] = $src;
        debug_assert!(s0.len() < 32);
        debug_assert_eq!(d0.len(), s0.len());
        debug_assert_eq!(d1.len(), s0.len());
        debug_assert_eq!(d2.len(), s0.len());
        debug_assert_eq!(d3.len(), s0.len());
        debug_assert_eq!(s1.len(), s0.len());
        debug_assert_eq!(s2.len(), s0.len());
        debug_assert_eq!(s3.len(), s0.len());
        let (dl0, dr0) = d0.as_chunks_mut::<16>();
        let (dl1, dr1) = d1.as_chunks_mut::<16>();
        let (dl2, dr2) = d2.as_chunks_mut::<16>();
        let (dl3, dr3) = d3.as_chunks_mut::<16>();
        let (sl0, sr0) = s0.as_chunks::<16>();
        let (sl1, sr1) = s1.as_chunks::<16>();
        let (sl2, sr2) = s2.as_chunks::<16>();
        let (sl3, sr3) = s3.as_chunks::<16>();
        if let (Some(da), Some(db), Some(dc), Some(dd), Some(sa), Some(sb), Some(sc), Some(sd)) = (
            dl0.first_mut(),
            dl1.first_mut(),
            dl2.first_mut(),
            dl3.first_mut(),
            sl0.first(),
            sl1.first(),
            sl2.first(),
            sl3.first(),
        ) {
            let (va, vb, vc, vd) = $step(
                _mm_loadu_si128(sa),
                _mm_loadu_si128(sb),
                _mm_loadu_si128(sc),
                _mm_loadu_si128(sd),
            );
            _mm_storeu_si128(da, va);
            _mm_storeu_si128(db, vb);
            _mm_storeu_si128(dc, vc);
            _mm_storeu_si128(dd, vd);
        }
        let (dl0, dr0) = dr0.as_chunks_mut::<8>();
        let (dl1, dr1) = dr1.as_chunks_mut::<8>();
        let (dl2, dr2) = dr2.as_chunks_mut::<8>();
        let (dl3, dr3) = dr3.as_chunks_mut::<8>();
        let (sl0, sr0) = sr0.as_chunks::<8>();
        let (sl1, sr1) = sr1.as_chunks::<8>();
        let (sl2, sr2) = sr2.as_chunks::<8>();
        let (sl3, sr3) = sr3.as_chunks::<8>();
        if let (Some(da), Some(db), Some(dc), Some(dd), Some(sa), Some(sb), Some(sc), Some(sd)) = (
            dl0.first_mut(),
            dl1.first_mut(),
            dl2.first_mut(),
            dl3.first_mut(),
            sl0.first(),
            sl1.first(),
            sl2.first(),
            sl3.first(),
        ) {
            let (va, vb, vc, vd) = $step(
                _mm_loadu_si64(sa),
                _mm_loadu_si64(sb),
                _mm_loadu_si64(sc),
                _mm_loadu_si64(sd),
            );
            _mm_storeu_si64(da, va);
            _mm_storeu_si64(db, vb);
            _mm_storeu_si64(dc, vc);
            _mm_storeu_si64(dd, vd);
        }
        let rem = dr0.len();
        if rem != 0 {
            let mut b0 = [0u8; 8];
            let mut b1 = [0u8; 8];
            let mut b2 = [0u8; 8];
            let mut b3 = [0u8; 8];
            b0[..rem].copy_from_slice(sr0);
            b1[..rem].copy_from_slice(sr1);
            b2[..rem].copy_from_slice(sr2);
            b3[..rem].copy_from_slice(sr3);
            let (va, vb, vc, vd) = $step(
                _mm_loadu_si64(&b0),
                _mm_loadu_si64(&b1),
                _mm_loadu_si64(&b2),
                _mm_loadu_si64(&b3),
            );
            _mm_storeu_si64(&mut b0, va);
            _mm_storeu_si64(&mut b1, vb);
            _mm_storeu_si64(&mut b2, vc);
            _mm_storeu_si64(&mut b3, vd);
            dr0.copy_from_slice(&b0[..rem]);
            dr1.copy_from_slice(&b1[..rem]);
            dr2.copy_from_slice(&b2[..rem]);
            dr3.copy_from_slice(&b3[..rem]);
        }
    }};
}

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
// 128-bit SSSE3 step helpers and shared tail handlers (AVX2 and SSSE3)
// ---------------------------------------------------------------------------

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix2_128_step<const INVERSE: bool>(
    l: __m128i,
    h: __m128i,
    table: &ScaleTable,
) -> (__m128i, __m128i) {
    if INVERSE {
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, multiply_ssse3(new_high, table));
        (new_low, new_high)
    } else {
        let new_low = _mm_xor_si128(l, multiply_ssse3(h, table));
        let new_high = _mm_xor_si128(h, new_low);
        (new_low, new_high)
    }
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix4_128_step<const INVERSE: bool>(
    va: __m128i,
    vb: __m128i,
    vc: __m128i,
    vd: __m128i,
    top: &ScaleTable,
    lo: &ScaleTable,
    hi: &ScaleTable,
) -> (__m128i, __m128i, __m128i, __m128i) {
    if INVERSE {
        let vb = _mm_xor_si128(vb, va);
        let va = _mm_xor_si128(va, multiply_ssse3(vb, lo));
        let vd = _mm_xor_si128(vd, vc);
        let vc = _mm_xor_si128(vc, multiply_ssse3(vd, hi));
        let vc = _mm_xor_si128(vc, va);
        let va = _mm_xor_si128(va, multiply_ssse3(vc, top));
        let vd = _mm_xor_si128(vd, vb);
        let vb = _mm_xor_si128(vb, multiply_ssse3(vd, top));
        (va, vb, vc, vd)
    } else {
        let va = _mm_xor_si128(va, multiply_ssse3(vc, top));
        let vc = _mm_xor_si128(vc, va);
        let vb = _mm_xor_si128(vb, multiply_ssse3(vd, top));
        let vd = _mm_xor_si128(vd, vb);
        let va = _mm_xor_si128(va, multiply_ssse3(vb, lo));
        let vb = _mm_xor_si128(vb, va);
        let vc = _mm_xor_si128(vc, multiply_ssse3(vd, hi));
        let vd = _mm_xor_si128(vd, vc);
        (va, vb, vc, vd)
    }
}

#[archmage::attune(v2, import_intrinsics)]
fn rijndael16_radix2_128_step<const INVERSE: bool>(
    l: __m128i,
    h: __m128i,
    tables: &[ScaleTable; 4],
) -> (__m128i, __m128i) {
    if INVERSE {
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, scaled_vector_ssse3(new_high, tables));
        (new_low, new_high)
    } else {
        let new_low = _mm_xor_si128(l, scaled_vector_ssse3(h, tables));
        let new_high = _mm_xor_si128(h, new_low);
        (new_low, new_high)
    }
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix2_tail_lt16_ssse3<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
) {
    debug_assert!(low.len() < 16);
    debug_assert_eq!(low.len(), high.len());
    tail_lt16_radix2!(low, high, |l, h| byte_radix2_128_step::<INVERSE>(
        l, h, table
    ));
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix2_tail_ssse3<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
) {
    tail_lt32_radix2!(low, high, |l, h| byte_radix2_128_step::<INVERSE>(
        l, h, table
    ));
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix2_into_tail_lt16_ssse3<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
) {
    debug_assert!(src_low.len() < 16);
    debug_assert_eq!(dst_low.len(), src_low.len());
    debug_assert_eq!(dst_high.len(), src_low.len());
    debug_assert_eq!(src_high.len(), src_low.len());
    tail_lt16_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        byte_radix2_128_step::<INVERSE>(l, h, table)
    });
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix2_into_tail_ssse3<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
) {
    tail_lt32_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        byte_radix2_128_step::<INVERSE>(l, h, table)
    });
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix4_tail_ssse3<const INVERSE: bool>(
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    top: &ScaleTable,
    lo: &ScaleTable,
    hi: &ScaleTable,
) {
    tail_lt32_radix4!(q0, q1, q2, q3, |a, b, c, d| {
        byte_radix4_128_step::<INVERSE>(a, b, c, d, top, lo, hi)
    });
}

#[archmage::attune(v2, import_intrinsics)]
fn byte_radix4_into_tail_ssse3<const INVERSE: bool>(
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    top: &ScaleTable,
    lo: &ScaleTable,
    hi: &ScaleTable,
) {
    tail_lt32_radix4_into!(dst, src, |a, b, c, d| {
        byte_radix4_128_step::<INVERSE>(a, b, c, d, top, lo, hi)
    });
}

#[archmage::attune(v2, import_intrinsics)]
fn rijndael16_radix2_tail_lt16_ssse3<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
) {
    debug_assert!(low.len() < 16);
    debug_assert_eq!(low.len(), high.len());
    debug_assert_eq!(low.len() % 2, 0);
    tail_lt16_radix2!(low, high, |l, h| rijndael16_radix2_128_step::<INVERSE>(
        l, h, tables
    ));
}

#[archmage::attune(v2, import_intrinsics)]
fn rijndael16_radix2_tail_ssse3<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
) {
    debug_assert_eq!(low.len() % 2, 0);
    tail_lt32_radix2!(low, high, |l, h| rijndael16_radix2_128_step::<INVERSE>(
        l, h, tables
    ));
}

#[archmage::attune(v2, import_intrinsics)]
fn rijndael16_radix2_into_tail_lt16_ssse3<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
) {
    debug_assert!(src_low.len() < 16);
    debug_assert_eq!(dst_low.len(), src_low.len());
    debug_assert_eq!(dst_high.len(), src_low.len());
    debug_assert_eq!(src_high.len(), src_low.len());
    debug_assert_eq!(src_low.len() % 2, 0);
    tail_lt16_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        rijndael16_radix2_128_step::<INVERSE>(l, h, tables)
    });
}

#[archmage::attune(v2, import_intrinsics)]
fn rijndael16_radix2_into_tail_ssse3<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
) {
    debug_assert_eq!(src_low.len() % 2, 0);
    tail_lt32_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        rijndael16_radix2_128_step::<INVERSE>(l, h, tables)
    });
}

// ---------------------------------------------------------------------------
// Generic one-byte fused butterflies, AVX2 and SSSE3
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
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
    if !low_tail.is_empty() {
        byte_radix2_tail_ssse3::<false>(low_tail, high_tail, table);
    }
}

/// Fused inverse butterfly over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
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
    if !low_tail.is_empty() {
        byte_radix2_tail_ssse3::<true>(low_tail, high_tail, table);
    }
}

/// Out-of-place fused forward butterfly over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_into_avx2(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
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
    if !dl_tail.is_empty() {
        byte_radix2_into_tail_ssse3::<false>(dl_tail, dh_tail, sl_tail, sh_tail, table);
    }
}

/// Out-of-place fused inverse butterfly over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_into_avx2(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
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
    if !dl_tail.is_empty() {
        byte_radix2_into_tail_ssse3::<true>(dl_tail, dh_tail, sl_tail, sh_tail, table);
    }
}

/// Radix-4 forward step over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_forward_avx2(
    _token: archmage::X64V3Token,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    tables: [&ScaleTable; 3],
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
    if !t0.is_empty() {
        byte_radix4_tail_ssse3::<false>(t0, t1, t2, t3, top, lo, hi);
    }
}

/// Radix-4 inverse step over 32-byte AVX2 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_inverse_avx2(
    _token: archmage::X64V3Token,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    tables: [&ScaleTable; 3],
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
    if !t0.is_empty() {
        byte_radix4_tail_ssse3::<true>(t0, t1, t2, t3, top, lo, hi);
    }
}

/// Out-of-place radix-4 forward step over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_forward_into_avx2(
    _token: archmage::X64V3Token,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    tables: [&ScaleTable; 3],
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
    if !dt0.is_empty() {
        byte_radix4_into_tail_ssse3::<false>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            top,
            lo,
            hi,
        );
    }
}

/// Out-of-place radix-4 inverse step over 32-byte AVX2 lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_radix4_inverse_into_avx2(
    _token: archmage::X64V3Token,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    tables: [&ScaleTable; 3],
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
    if !dt0.is_empty() {
        byte_radix4_into_tail_ssse3::<true>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            top,
            lo,
            hi,
        );
    }
}

/// Fused forward butterfly over 16-byte SSSE3 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = byte_radix2_128_step::<false>(
            _mm_loadu_si128(&*low_lane),
            _mm_loadu_si128(&*high_lane),
            table,
        );
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        byte_radix2_tail_lt16_ssse3::<false>(low_tail, high_tail, table);
    }
}

/// Fused inverse butterfly over 16-byte SSSE3 lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    table: &ScaleTable,
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = byte_radix2_128_step::<true>(
            _mm_loadu_si128(&*low_lane),
            _mm_loadu_si128(&*high_lane),
            table,
        );
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        byte_radix2_tail_lt16_ssse3::<true>(low_tail, high_tail, table);
    }
}

/// Out-of-place fused forward butterfly over 16-byte SSSE3 lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_forward_into_ssse3(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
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
        let (new_low, new_high) =
            byte_radix2_128_step::<false>(_mm_loadu_si128(sl), _mm_loadu_si128(sh), table);
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    if !dl_tail.is_empty() {
        byte_radix2_into_tail_lt16_ssse3::<false>(dl_tail, dh_tail, sl_tail, sh_tail, table);
    }
}

/// Out-of-place fused inverse butterfly over 16-byte SSSE3 lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn byte_fused_inverse_into_ssse3(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    table: &ScaleTable,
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
        let (new_low, new_high) =
            byte_radix2_128_step::<true>(_mm_loadu_si128(sl), _mm_loadu_si128(sh), table);
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    if !dl_tail.is_empty() {
        byte_radix2_into_tail_lt16_ssse3::<true>(dl_tail, dh_tail, sl_tail, sh_tail, table);
    }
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
    if !low_tail.is_empty() {
        rijndael16_radix2_tail_ssse3::<false>(low_tail, high_tail, tables);
    }
}

/// Fused inverse butterfly over 32-byte AVX2 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_avx2(
    _token: archmage::X64V3Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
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
    if !low_tail.is_empty() {
        rijndael16_radix2_tail_ssse3::<true>(low_tail, high_tail, tables);
    }
}

/// Out-of-place fused forward butterfly over 32-byte AVX2 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_into_avx2(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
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
    if !dl_tail.is_empty() {
        rijndael16_radix2_into_tail_ssse3::<false>(dl_tail, dh_tail, sl_tail, sh_tail, tables);
    }
}

/// Out-of-place fused inverse butterfly over 32-byte AVX2 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_into_avx2(
    _token: archmage::X64V3Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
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
    if !dl_tail.is_empty() {
        rijndael16_radix2_into_tail_ssse3::<true>(dl_tail, dh_tail, sl_tail, sh_tail, tables);
    }
}

/// Fused forward butterfly over 16-byte SSSE3 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = rijndael16_radix2_128_step::<false>(
            _mm_loadu_si128(&*low_lane),
            _mm_loadu_si128(&*high_lane),
            tables,
        );
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        rijndael16_radix2_tail_lt16_ssse3::<false>(low_tail, high_tail, tables);
    }
}

/// Fused inverse butterfly over 16-byte SSSE3 lanes, `Rijndael16` coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_ssse3(
    _token: archmage::X64V2Token,
    low: &mut [u8],
    high: &mut [u8],
    tables: &[ScaleTable; 4],
) {
    let (low_lanes, low_tail) = low.as_chunks_mut::<16>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<16>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = rijndael16_radix2_128_step::<true>(
            _mm_loadu_si128(&*low_lane),
            _mm_loadu_si128(&*high_lane),
            tables,
        );
        _mm_storeu_si128(low_lane, new_low);
        _mm_storeu_si128(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        rijndael16_radix2_tail_lt16_ssse3::<true>(low_tail, high_tail, tables);
    }
}

/// Out-of-place fused forward butterfly over 16-byte SSSE3 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_forward_into_ssse3(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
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
        let (new_low, new_high) =
            rijndael16_radix2_128_step::<false>(_mm_loadu_si128(sl), _mm_loadu_si128(sh), tables);
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    if !dl_tail.is_empty() {
        rijndael16_radix2_into_tail_lt16_ssse3::<false>(dl_tail, dh_tail, sl_tail, sh_tail, tables);
    }
}

/// Out-of-place fused inverse butterfly over 16-byte SSSE3 lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
fn rijndael16_fused_inverse_into_ssse3(
    _token: archmage::X64V2Token,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    tables: &[ScaleTable; 4],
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
        let (new_low, new_high) =
            rijndael16_radix2_128_step::<true>(_mm_loadu_si128(sl), _mm_loadu_si128(sh), tables);
        _mm_storeu_si128(dl, new_low);
        _mm_storeu_si128(dh, new_high);
    }
    if !dl_tail.is_empty() {
        rijndael16_radix2_into_tail_lt16_ssse3::<true>(dl_tail, dh_tail, sl_tail, sh_tail, tables);
    }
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
            if INVERSE {
                gfni::gf8_aes_fused_inverse_gfni(token, low, high, raws[node]);
            } else {
                gfni::gf8_aes_fused_forward_gfni(token, low, high, raws[node]);
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if INVERSE {
                gfni::byte_fused_inverse_gfni(token, low, high, maps[node]);
            } else {
                gfni::byte_fused_forward_gfni(token, low, high, maps[node]);
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            if INVERSE {
                gfni::rijndael16_fused_inverse_gfni(token, low, high, words[node]);
            } else {
                gfni::rijndael16_fused_forward_gfni(token, low, high, words[node]);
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
            if INVERSE {
                gfni::gf8_aes_fused_inverse_into_gfni(
                    token, dst_low, dst_high, src_low, src_high, raws[node],
                );
            } else {
                gfni::gf8_aes_fused_forward_into_gfni(
                    token, dst_low, dst_high, src_low, src_high, raws[node],
                );
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if INVERSE {
                gfni::byte_fused_inverse_into_gfni(
                    token, dst_low, dst_high, src_low, src_high, maps[node],
                );
            } else {
                gfni::byte_fused_forward_into_gfni(
                    token, dst_low, dst_high, src_low, src_high, maps[node],
                );
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            if INVERSE {
                gfni::rijndael16_fused_inverse_into_gfni(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
                );
            } else {
                gfni::rijndael16_fused_forward_into_gfni(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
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
    _coefficients: [Elem<F>; 3],
) -> bool {
    let [q0, q1, q2, q3] = quarters;
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            if INVERSE {
                gfni::gf8_aes_radix4_inverse_gfni(token, q0, q1, q2, q3, r);
            } else {
                gfni::gf8_aes_radix4_forward_gfni(token, q0, q1, q2, q3, r);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if INVERSE {
                gfni::byte_radix4_inverse_gfni(token, q0, q1, q2, q3, m);
            } else {
                gfni::byte_radix4_forward_gfni(token, q0, q1, q2, q3, m);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            if INVERSE {
                gfni::rijndael16_radix4_inverse_gfni(token, q0, q1, q2, q3, w);
            } else {
                gfni::rijndael16_radix4_forward_gfni(token, q0, q1, q2, q3, w);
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
    _coefficients: [Elem<F>; 3],
) -> bool {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            if INVERSE {
                gfni::gf8_aes_radix4_inverse_into_gfni(token, dst, src, r);
            } else {
                gfni::gf8_aes_radix4_forward_into_gfni(token, dst, src, r);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if INVERSE {
                gfni::byte_radix4_inverse_into_gfni(token, dst, src, m);
            } else {
                gfni::byte_radix4_forward_into_gfni(token, dst, src, m);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            if INVERSE {
                gfni::rijndael16_radix4_inverse_into_gfni(token, dst, src, w);
            } else {
                gfni::rijndael16_radix4_forward_into_gfni(token, dst, src, w);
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
                byte_fused_inverse_avx2(token, low, high, &tables[node]);
            } else {
                byte_fused_forward_avx2(token, low, high, &tables[node]);
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            if INVERSE {
                rijndael16_fused_inverse_avx2(token, low, high, &tables[node]);
            } else {
                rijndael16_fused_forward_avx2(token, low, high, &tables[node]);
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
                );
            } else {
                byte_fused_forward_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                );
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            if INVERSE {
                rijndael16_fused_inverse_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                );
            } else {
                rijndael16_fused_forward_into_avx2(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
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
    _coefficients: [Elem<F>; 3],
) -> bool {
    let [q0, q1, q2, q3] = quarters;
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            let t = [&tables[nodes[0]], &tables[nodes[1]], &tables[nodes[2]]];
            if INVERSE {
                byte_radix4_inverse_avx2(token, q0, q1, q2, q3, t);
            } else {
                byte_radix4_forward_avx2(token, q0, q1, q2, q3, t);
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
    _coefficients: [Elem<F>; 3],
) -> bool {
    match prepared {
        PreparedX86Factors::ByteTables(tables) => {
            let t = [&tables[nodes[0]], &tables[nodes[1]], &tables[nodes[2]]];
            if INVERSE {
                byte_radix4_inverse_into_avx2(token, dst, src, t);
            } else {
                byte_radix4_forward_into_avx2(token, dst, src, t);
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
                byte_fused_inverse_ssse3(token, low, high, &tables[node]);
            } else {
                byte_fused_forward_ssse3(token, low, high, &tables[node]);
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            if INVERSE {
                rijndael16_fused_inverse_ssse3(token, low, high, &tables[node]);
            } else {
                rijndael16_fused_forward_ssse3(token, low, high, &tables[node]);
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
                );
            } else {
                byte_fused_forward_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                );
            }
        }
        PreparedX86Factors::Rijndael16Tables(tables) => {
            if INVERSE {
                rijndael16_fused_inverse_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
                );
            } else {
                rijndael16_fused_forward_into_ssse3(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    &tables[node],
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
        gfni::gf8_aes_fused_forward_gfni(token, low, high, aes8_raw(coefficient));
    } else if is_byte_field::<F>() {
        gfni::byte_fused_forward_gfni(token, low, high, affine_map_byte::<F>(coefficient));
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        gfni::rijndael16_fused_forward_gfni(token, low, high, words);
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
        gfni::gf8_aes_fused_inverse_gfni(token, low, high, aes8_raw(coefficient));
    } else if is_byte_field::<F>() {
        gfni::byte_fused_inverse_gfni(token, low, high, affine_map_byte::<F>(coefficient));
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        gfni::rijndael16_fused_inverse_gfni(token, low, high, words);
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
        byte_fused_forward_avx2(token, low, high, &table);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_forward_avx2(token, low, high, &tables);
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
        byte_fused_inverse_avx2(token, low, high, &table);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_inverse_avx2(token, low, high, &tables);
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
        byte_fused_forward_ssse3(token, low, high, &table);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_forward_ssse3(token, low, high, &tables);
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
        byte_fused_inverse_ssse3(token, low, high, &table);
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let tables = factor_tables(c0, c1, rijndael16_delta());
        rijndael16_fused_inverse_ssse3(token, low, high, &tables);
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
            if inverse {
                avx512::gf8_aes_fused_inverse_avx512(token, low, high, raws[node]);
            } else {
                avx512::gf8_aes_fused_forward_avx512(token, low, high, raws[node]);
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if inverse {
                avx512::byte_fused_inverse_avx512(token, low, high, maps[node]);
            } else {
                avx512::byte_fused_forward_avx512(token, low, high, maps[node]);
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            if inverse {
                avx512::rijndael16_fused_inverse_avx512(token, low, high, words[node]);
            } else {
                avx512::rijndael16_fused_forward_avx512(token, low, high, words[node]);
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
            if inverse {
                avx512::gf8_aes_fused_inverse_into_avx512(
                    token, dst_low, dst_high, src_low, src_high, raws[node],
                );
            } else {
                avx512::gf8_aes_fused_forward_into_avx512(
                    token, dst_low, dst_high, src_low, src_high, raws[node],
                );
            }
        }
        PreparedX86Factors::ByteAffine(maps) => {
            if inverse {
                avx512::byte_fused_inverse_into_avx512(
                    token, dst_low, dst_high, src_low, src_high, maps[node],
                );
            } else {
                avx512::byte_fused_forward_into_avx512(
                    token, dst_low, dst_high, src_low, src_high, maps[node],
                );
            }
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            if inverse {
                avx512::rijndael16_fused_inverse_into_avx512(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
                );
            } else {
                avx512::rijndael16_fused_forward_into_avx512(
                    token,
                    dst_low,
                    dst_high,
                    src_low,
                    src_high,
                    words[node],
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
    _coefficients: [Elem<F>; 3],
    inverse: bool,
) -> bool {
    let [q0, q1, q2, q3] = quarters;
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            if inverse {
                avx512::gf8_aes_radix4_inverse_avx512(token, q0, q1, q2, q3, r);
            } else {
                avx512::gf8_aes_radix4_forward_avx512(token, q0, q1, q2, q3, r);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if inverse {
                avx512::byte_radix4_inverse_avx512(token, q0, q1, q2, q3, m);
            } else {
                avx512::byte_radix4_forward_avx512(token, q0, q1, q2, q3, m);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            if inverse {
                avx512::rijndael16_radix4_inverse_avx512(token, q0, q1, q2, q3, w);
            } else {
                avx512::rijndael16_radix4_forward_avx512(token, q0, q1, q2, q3, w);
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
    _coefficients: [Elem<F>; 3],
    inverse: bool,
) -> bool {
    match prepared {
        PreparedX86Factors::Gf8Aes(raws) => {
            let r = [raws[nodes[0]], raws[nodes[1]], raws[nodes[2]]];
            if inverse {
                avx512::gf8_aes_radix4_inverse_into_avx512(token, dst, src, r);
            } else {
                avx512::gf8_aes_radix4_forward_into_avx512(token, dst, src, r);
            }
            true
        }
        PreparedX86Factors::ByteAffine(maps) => {
            let m = [maps[nodes[0]], maps[nodes[1]], maps[nodes[2]]];
            if inverse {
                avx512::byte_radix4_inverse_into_avx512(token, dst, src, m);
            } else {
                avx512::byte_radix4_forward_into_avx512(token, dst, src, m);
            }
            true
        }
        PreparedX86Factors::Rijndael16Words(words) => {
            let w = [words[nodes[0]], words[nodes[1]], words[nodes[2]]];
            if inverse {
                avx512::rijndael16_radix4_inverse_into_avx512(token, dst, src, w);
            } else {
                avx512::rijndael16_radix4_forward_into_avx512(token, dst, src, w);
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
        avx512::gf8_aes_fused_forward_avx512(token, low, high, aes8_raw(coefficient));
    } else if is_byte_field::<F>() {
        avx512::byte_fused_forward_avx512(token, low, high, affine_map_byte::<F>(coefficient));
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        avx512::rijndael16_fused_forward_avx512(token, low, high, words);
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
        avx512::gf8_aes_fused_inverse_avx512(token, low, high, aes8_raw(coefficient));
    } else if is_byte_field::<F>() {
        avx512::byte_fused_inverse_avx512(token, low, high, affine_map_byte::<F>(coefficient));
    } else if is_rijndael16::<F>() {
        let [c0, c1] = rijndael16_components(coefficient);
        let words = factor_words(c0, c1, rijndael16_delta());
        avx512::rijndael16_fused_inverse_avx512(token, low, high, words);
    } else {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}
