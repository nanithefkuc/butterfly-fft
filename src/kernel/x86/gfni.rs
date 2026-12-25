//! GFNI butterfly kernels for one-byte binary fields and GF(2^16).
//!
//! `GF2P8MULB` multiplies 32 GF(2^8) lanes in the AES polynomial directly;
//! every other one-byte field uses `VGF2P8AFFINEQB` with a precomputed
//! per-coefficient map built from that field's multiplication. GF(2^16) uses
//! the interleaved-component trick over the AES base field.
//!
//! Sub-lane remainders (`1..=31` bytes, shared with AVX-512 tails) cascade
//! through one 16-byte step, one 8-byte step via `_mm_loadu_si64` /
//! `_mm_storeu_si64`, and one zero-padded `[0u8; 8]` staged 128-bit step for
//! `1..=7` bytes. Zero bytes map to zero under `VGF2P8MULB(0, c)` and
//! `VGF2P8AFFINEQB(0, M, 0)`, and `SWAP_ADJACENT` keeps each 2-byte
//! `Rijndael16` pair isolated so padding bytes never mix into live lanes.
//!
//! [`archmage`]: https://docs.rs/archmage

#[cfg(target_arch = "x86")]
use ::core::arch::x86::*;
#[cfg(target_arch = "x86_64")]
use ::core::arch::x86_64::*;

use super::SWAP_ADJACENT;

// ---------------------------------------------------------------------------
// 256-bit GFNI step helpers (shared with AVX-512 32-byte tails)
// ---------------------------------------------------------------------------

/// `source * coefficient` for interleaved GF(2^16) elements, 256-bit GFNI.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn scaled_vector_256(
    source: __m256i,
    same: __m256i,
    cross: __m256i,
    swap_mask: __m256i,
) -> __m256i {
    let swapped = _mm256_shuffle_epi8(source, swap_mask);
    let direct = _mm256_gf2p8mul_epi8(source, same);
    let crossed = _mm256_gf2p8mul_epi8(swapped, cross);
    _mm256_xor_si256(direct, crossed)
}

/// `value * coefficient` per byte via 256-bit `VGF2P8AFFINEQB`.
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn multiply_affine_256(value: __m256i, map: __m256i) -> __m256i {
    _mm256_gf2p8affine_epi64_epi8::<0>(value, map)
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn gf8_aes_radix2_256_step<const INVERSE: bool>(
    l: __m256i,
    h: __m256i,
    coeff: __m256i,
) -> (__m256i, __m256i) {
    if INVERSE {
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, _mm256_gf2p8mul_epi8(new_high, coeff));
        (new_low, new_high)
    } else {
        let new_low = _mm256_xor_si256(l, _mm256_gf2p8mul_epi8(h, coeff));
        let new_high = _mm256_xor_si256(h, new_low);
        (new_low, new_high)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn gf8_aes_radix4_256_step<const INVERSE: bool>(
    va: __m256i,
    vb: __m256i,
    vc: __m256i,
    vd: __m256i,
    top: __m256i,
    lo: __m256i,
    hi: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    if INVERSE {
        let vb = _mm256_xor_si256(vb, va);
        let va = _mm256_xor_si256(va, _mm256_gf2p8mul_epi8(vb, lo));
        let vd = _mm256_xor_si256(vd, vc);
        let vc = _mm256_xor_si256(vc, _mm256_gf2p8mul_epi8(vd, hi));
        let vc = _mm256_xor_si256(vc, va);
        let va = _mm256_xor_si256(va, _mm256_gf2p8mul_epi8(vc, top));
        let vd = _mm256_xor_si256(vd, vb);
        let vb = _mm256_xor_si256(vb, _mm256_gf2p8mul_epi8(vd, top));
        (va, vb, vc, vd)
    } else {
        let va = _mm256_xor_si256(va, _mm256_gf2p8mul_epi8(vc, top));
        let vc = _mm256_xor_si256(vc, va);
        let vb = _mm256_xor_si256(vb, _mm256_gf2p8mul_epi8(vd, top));
        let vd = _mm256_xor_si256(vd, vb);
        let va = _mm256_xor_si256(va, _mm256_gf2p8mul_epi8(vb, lo));
        let vb = _mm256_xor_si256(vb, va);
        let vc = _mm256_xor_si256(vc, _mm256_gf2p8mul_epi8(vd, hi));
        let vd = _mm256_xor_si256(vd, vc);
        (va, vb, vc, vd)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn byte_radix2_256_step<const INVERSE: bool>(
    l: __m256i,
    h: __m256i,
    map: __m256i,
) -> (__m256i, __m256i) {
    if INVERSE {
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, multiply_affine_256(new_high, map));
        (new_low, new_high)
    } else {
        let new_low = _mm256_xor_si256(l, multiply_affine_256(h, map));
        let new_high = _mm256_xor_si256(h, new_low);
        (new_low, new_high)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn byte_radix4_256_step<const INVERSE: bool>(
    va: __m256i,
    vb: __m256i,
    vc: __m256i,
    vd: __m256i,
    top: __m256i,
    lo: __m256i,
    hi: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    if INVERSE {
        let vb = _mm256_xor_si256(vb, va);
        let va = _mm256_xor_si256(va, multiply_affine_256(vb, lo));
        let vd = _mm256_xor_si256(vd, vc);
        let vc = _mm256_xor_si256(vc, multiply_affine_256(vd, hi));
        let vc = _mm256_xor_si256(vc, va);
        let va = _mm256_xor_si256(va, multiply_affine_256(vc, top));
        let vd = _mm256_xor_si256(vd, vb);
        let vb = _mm256_xor_si256(vb, multiply_affine_256(vd, top));
        (va, vb, vc, vd)
    } else {
        let va = _mm256_xor_si256(va, multiply_affine_256(vc, top));
        let vc = _mm256_xor_si256(vc, va);
        let vb = _mm256_xor_si256(vb, multiply_affine_256(vd, top));
        let vd = _mm256_xor_si256(vd, vb);
        let va = _mm256_xor_si256(va, multiply_affine_256(vb, lo));
        let vb = _mm256_xor_si256(vb, va);
        let vc = _mm256_xor_si256(vc, multiply_affine_256(vd, hi));
        let vd = _mm256_xor_si256(vd, vc);
        (va, vb, vc, vd)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn rijndael16_radix2_256_step<const INVERSE: bool>(
    l: __m256i,
    h: __m256i,
    same: __m256i,
    cross: __m256i,
    swap_mask: __m256i,
) -> (__m256i, __m256i) {
    if INVERSE {
        let new_high = _mm256_xor_si256(h, l);
        let new_low = _mm256_xor_si256(l, scaled_vector_256(new_high, same, cross, swap_mask));
        (new_low, new_high)
    } else {
        let new_low = _mm256_xor_si256(l, scaled_vector_256(h, same, cross, swap_mask));
        let new_high = _mm256_xor_si256(h, new_low);
        (new_low, new_high)
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn rijndael16_radix4_256_step<const INVERSE: bool>(
    va: __m256i,
    vb: __m256i,
    vc: __m256i,
    vd: __m256i,
    ts: __m256i,
    tc: __m256i,
    ls: __m256i,
    lc: __m256i,
    hs: __m256i,
    hc: __m256i,
    swap_mask: __m256i,
) -> (__m256i, __m256i, __m256i, __m256i) {
    if INVERSE {
        let vb = _mm256_xor_si256(vb, va);
        let va = _mm256_xor_si256(va, scaled_vector_256(vb, ls, lc, swap_mask));
        let vd = _mm256_xor_si256(vd, vc);
        let vc = _mm256_xor_si256(vc, scaled_vector_256(vd, hs, hc, swap_mask));
        let vc = _mm256_xor_si256(vc, va);
        let va = _mm256_xor_si256(va, scaled_vector_256(vc, ts, tc, swap_mask));
        let vd = _mm256_xor_si256(vd, vb);
        let vb = _mm256_xor_si256(vb, scaled_vector_256(vd, ts, tc, swap_mask));
        (va, vb, vc, vd)
    } else {
        let va = _mm256_xor_si256(va, scaled_vector_256(vc, ts, tc, swap_mask));
        let vc = _mm256_xor_si256(vc, va);
        let vb = _mm256_xor_si256(vb, scaled_vector_256(vd, ts, tc, swap_mask));
        let vd = _mm256_xor_si256(vd, vb);
        let va = _mm256_xor_si256(va, scaled_vector_256(vb, ls, lc, swap_mask));
        let vb = _mm256_xor_si256(vb, va);
        let vc = _mm256_xor_si256(vc, scaled_vector_256(vd, hs, hc, swap_mask));
        let vd = _mm256_xor_si256(vd, vc);
        (va, vb, vc, vd)
    }
}

// ---------------------------------------------------------------------------
// 128-bit GFNI step helpers and shared < 32B tail handlers
// ---------------------------------------------------------------------------

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn scaled_vector_128(
    source: __m128i,
    same: __m128i,
    cross: __m128i,
    swap_mask: __m128i,
) -> __m128i {
    let swapped = _mm_shuffle_epi8(source, swap_mask);
    let direct = _mm_gf2p8mul_epi8(source, same);
    let crossed = _mm_gf2p8mul_epi8(swapped, cross);
    _mm_xor_si128(direct, crossed)
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn multiply_affine_128(value: __m128i, map: __m128i) -> __m128i {
    _mm_gf2p8affine_epi64_epi8::<0>(value, map)
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn gf8_aes_radix2_128_step<const INVERSE: bool>(
    l: __m128i,
    h: __m128i,
    coeff: __m128i,
) -> (__m128i, __m128i) {
    if INVERSE {
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, _mm_gf2p8mul_epi8(new_high, coeff));
        (new_low, new_high)
    } else {
        let new_low = _mm_xor_si128(l, _mm_gf2p8mul_epi8(h, coeff));
        let new_high = _mm_xor_si128(h, new_low);
        (new_low, new_high)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn gf8_aes_radix4_128_step<const INVERSE: bool>(
    va: __m128i,
    vb: __m128i,
    vc: __m128i,
    vd: __m128i,
    top: __m128i,
    lo: __m128i,
    hi: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    if INVERSE {
        let vb = _mm_xor_si128(vb, va);
        let va = _mm_xor_si128(va, _mm_gf2p8mul_epi8(vb, lo));
        let vd = _mm_xor_si128(vd, vc);
        let vc = _mm_xor_si128(vc, _mm_gf2p8mul_epi8(vd, hi));
        let vc = _mm_xor_si128(vc, va);
        let va = _mm_xor_si128(va, _mm_gf2p8mul_epi8(vc, top));
        let vd = _mm_xor_si128(vd, vb);
        let vb = _mm_xor_si128(vb, _mm_gf2p8mul_epi8(vd, top));
        (va, vb, vc, vd)
    } else {
        let va = _mm_xor_si128(va, _mm_gf2p8mul_epi8(vc, top));
        let vc = _mm_xor_si128(vc, va);
        let vb = _mm_xor_si128(vb, _mm_gf2p8mul_epi8(vd, top));
        let vd = _mm_xor_si128(vd, vb);
        let va = _mm_xor_si128(va, _mm_gf2p8mul_epi8(vb, lo));
        let vb = _mm_xor_si128(vb, va);
        let vc = _mm_xor_si128(vc, _mm_gf2p8mul_epi8(vd, hi));
        let vd = _mm_xor_si128(vd, vc);
        (va, vb, vc, vd)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn byte_radix2_128_step<const INVERSE: bool>(
    l: __m128i,
    h: __m128i,
    map: __m128i,
) -> (__m128i, __m128i) {
    if INVERSE {
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, multiply_affine_128(new_high, map));
        (new_low, new_high)
    } else {
        let new_low = _mm_xor_si128(l, multiply_affine_128(h, map));
        let new_high = _mm_xor_si128(h, new_low);
        (new_low, new_high)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn byte_radix4_128_step<const INVERSE: bool>(
    va: __m128i,
    vb: __m128i,
    vc: __m128i,
    vd: __m128i,
    top: __m128i,
    lo: __m128i,
    hi: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    if INVERSE {
        let vb = _mm_xor_si128(vb, va);
        let va = _mm_xor_si128(va, multiply_affine_128(vb, lo));
        let vd = _mm_xor_si128(vd, vc);
        let vc = _mm_xor_si128(vc, multiply_affine_128(vd, hi));
        let vc = _mm_xor_si128(vc, va);
        let va = _mm_xor_si128(va, multiply_affine_128(vc, top));
        let vd = _mm_xor_si128(vd, vb);
        let vb = _mm_xor_si128(vb, multiply_affine_128(vd, top));
        (va, vb, vc, vd)
    } else {
        let va = _mm_xor_si128(va, multiply_affine_128(vc, top));
        let vc = _mm_xor_si128(vc, va);
        let vb = _mm_xor_si128(vb, multiply_affine_128(vd, top));
        let vd = _mm_xor_si128(vd, vb);
        let va = _mm_xor_si128(va, multiply_affine_128(vb, lo));
        let vb = _mm_xor_si128(vb, va);
        let vc = _mm_xor_si128(vc, multiply_affine_128(vd, hi));
        let vd = _mm_xor_si128(vd, vc);
        (va, vb, vc, vd)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn rijndael16_radix2_128_step<const INVERSE: bool>(
    l: __m128i,
    h: __m128i,
    same: __m128i,
    cross: __m128i,
    swap_mask: __m128i,
) -> (__m128i, __m128i) {
    if INVERSE {
        let new_high = _mm_xor_si128(h, l);
        let new_low = _mm_xor_si128(l, scaled_vector_128(new_high, same, cross, swap_mask));
        (new_low, new_high)
    } else {
        let new_low = _mm_xor_si128(l, scaled_vector_128(h, same, cross, swap_mask));
        let new_high = _mm_xor_si128(h, new_low);
        (new_low, new_high)
    }
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
fn rijndael16_radix4_128_step<const INVERSE: bool>(
    va: __m128i,
    vb: __m128i,
    vc: __m128i,
    vd: __m128i,
    ts: __m128i,
    tc: __m128i,
    ls: __m128i,
    lc: __m128i,
    hs: __m128i,
    hc: __m128i,
    swap_mask: __m128i,
) -> (__m128i, __m128i, __m128i, __m128i) {
    if INVERSE {
        let vb = _mm_xor_si128(vb, va);
        let va = _mm_xor_si128(va, scaled_vector_128(vb, ls, lc, swap_mask));
        let vd = _mm_xor_si128(vd, vc);
        let vc = _mm_xor_si128(vc, scaled_vector_128(vd, hs, hc, swap_mask));
        let vc = _mm_xor_si128(vc, va);
        let va = _mm_xor_si128(va, scaled_vector_128(vc, ts, tc, swap_mask));
        let vd = _mm_xor_si128(vd, vb);
        let vb = _mm_xor_si128(vb, scaled_vector_128(vd, ts, tc, swap_mask));
        (va, vb, vc, vd)
    } else {
        let va = _mm_xor_si128(va, scaled_vector_128(vc, ts, tc, swap_mask));
        let vc = _mm_xor_si128(vc, va);
        let vb = _mm_xor_si128(vb, scaled_vector_128(vd, ts, tc, swap_mask));
        let vd = _mm_xor_si128(vd, vb);
        let va = _mm_xor_si128(va, scaled_vector_128(vb, ls, lc, swap_mask));
        let vb = _mm_xor_si128(vb, va);
        let vc = _mm_xor_si128(vc, scaled_vector_128(vd, hs, hc, swap_mask));
        let vd = _mm_xor_si128(vd, vc);
        (va, vb, vc, vd)
    }
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn gf8_aes_radix2_tail_gfni<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    coeff: __m128i,
) {
    tail_lt32_radix2!(low, high, |l, h| gf8_aes_radix2_128_step::<INVERSE>(
        l, h, coeff
    ));
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn gf8_aes_radix2_into_tail_gfni<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    coeff: __m128i,
) {
    tail_lt32_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        gf8_aes_radix2_128_step::<INVERSE>(l, h, coeff)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn gf8_aes_radix4_tail_gfni<const INVERSE: bool>(
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    top: __m128i,
    lo: __m128i,
    hi: __m128i,
) {
    tail_lt32_radix4!(q0, q1, q2, q3, |a, b, c, d| {
        gf8_aes_radix4_128_step::<INVERSE>(a, b, c, d, top, lo, hi)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn gf8_aes_radix4_into_tail_gfni<const INVERSE: bool>(
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    top: __m128i,
    lo: __m128i,
    hi: __m128i,
) {
    tail_lt32_radix4_into!(dst, src, |a, b, c, d| {
        gf8_aes_radix4_128_step::<INVERSE>(a, b, c, d, top, lo, hi)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn byte_radix2_tail_gfni<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    map: __m128i,
) {
    tail_lt32_radix2!(low, high, |l, h| byte_radix2_128_step::<INVERSE>(l, h, map));
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn byte_radix2_into_tail_gfni<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: __m128i,
) {
    tail_lt32_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        byte_radix2_128_step::<INVERSE>(l, h, map)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn byte_radix4_tail_gfni<const INVERSE: bool>(
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    top: __m128i,
    lo: __m128i,
    hi: __m128i,
) {
    tail_lt32_radix4!(q0, q1, q2, q3, |a, b, c, d| {
        byte_radix4_128_step::<INVERSE>(a, b, c, d, top, lo, hi)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn byte_radix4_into_tail_gfni<const INVERSE: bool>(
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    top: __m128i,
    lo: __m128i,
    hi: __m128i,
) {
    tail_lt32_radix4_into!(dst, src, |a, b, c, d| {
        byte_radix4_128_step::<INVERSE>(a, b, c, d, top, lo, hi)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn rijndael16_radix2_tail_gfni<const INVERSE: bool>(
    low: &mut [u8],
    high: &mut [u8],
    same: __m128i,
    cross: __m128i,
    swap_mask: __m128i,
) {
    debug_assert_eq!(low.len() % 2, 0);
    tail_lt32_radix2!(low, high, |l, h| {
        rijndael16_radix2_128_step::<INVERSE>(l, h, same, cross, swap_mask)
    });
}

#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn rijndael16_radix2_into_tail_gfni<const INVERSE: bool>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    same: __m128i,
    cross: __m128i,
    swap_mask: __m128i,
) {
    debug_assert_eq!(src_low.len() % 2, 0);
    tail_lt32_radix2_into!(dst_low, dst_high, src_low, src_high, |l, h| {
        rijndael16_radix2_128_step::<INVERSE>(l, h, same, cross, swap_mask)
    });
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn rijndael16_radix4_tail_gfni<const INVERSE: bool>(
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    ts: __m128i,
    tc: __m128i,
    ls: __m128i,
    lc: __m128i,
    hs: __m128i,
    hc: __m128i,
    swap_mask: __m128i,
) {
    debug_assert_eq!(q0.len() % 2, 0);
    tail_lt32_radix4!(q0, q1, q2, q3, |a, b, c, d| {
        rijndael16_radix4_128_step::<INVERSE>(a, b, c, d, ts, tc, ls, lc, hs, hc, swap_mask)
    });
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(v3_gfni_crypto, import_intrinsics)]
pub(super) fn rijndael16_radix4_into_tail_gfni<const INVERSE: bool>(
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    ts: __m128i,
    tc: __m128i,
    ls: __m128i,
    lc: __m128i,
    hs: __m128i,
    hc: __m128i,
    swap_mask: __m128i,
) {
    debug_assert_eq!(src[0].len() % 2, 0);
    tail_lt32_radix4_into!(dst, src, |a, b, c, d| {
        rijndael16_radix4_128_step::<INVERSE>(a, b, c, d, ts, tc, ls, lc, hs, hc, swap_mask)
    });
}

// ---------------------------------------------------------------------------
// AES-basis GF(2^8), radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    raw: u8,
) {
    let coeff = _mm256_set1_epi8(raw.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = gf8_aes_radix2_256_step::<false>(
            _mm256_loadu_si256(&*low_lane),
            _mm256_loadu_si256(&*high_lane),
            coeff,
        );
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        gf8_aes_radix2_tail_gfni::<false>(low_tail, high_tail, _mm256_castsi256_si128(coeff));
    }
}

/// Fused inverse butterfly over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    raw: u8,
) {
    let coeff = _mm256_set1_epi8(raw.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = gf8_aes_radix2_256_step::<true>(
            _mm256_loadu_si256(&*low_lane),
            _mm256_loadu_si256(&*high_lane),
            coeff,
        );
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        gf8_aes_radix2_tail_gfni::<true>(low_tail, high_tail, _mm256_castsi256_si128(coeff));
    }
}

/// Out-of-place fused forward butterfly over 32-byte GFNI lanes, AES-field.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_forward_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    raw: u8,
) {
    let coeff = _mm256_set1_epi8(raw.cast_signed());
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
        let (new_low, new_high) =
            gf8_aes_radix2_256_step::<false>(_mm256_loadu_si256(sl), _mm256_loadu_si256(sh), coeff);
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    if !dl_tail.is_empty() {
        gf8_aes_radix2_into_tail_gfni::<false>(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            _mm256_castsi256_si128(coeff),
        );
    }
}

/// Out-of-place fused inverse butterfly over 32-byte GFNI lanes, AES-field.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    raw: u8,
) {
    let coeff = _mm256_set1_epi8(raw.cast_signed());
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
        let (new_low, new_high) =
            gf8_aes_radix2_256_step::<true>(_mm256_loadu_si256(sl), _mm256_loadu_si256(sh), coeff);
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    if !dl_tail.is_empty() {
        gf8_aes_radix2_into_tail_gfni::<true>(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            _mm256_castsi256_si128(coeff),
        );
    }
}

/// Radix-4 forward step over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    raws: [u8; 3],
) {
    let top = _mm256_set1_epi8(raws[0].cast_signed());
    let lo = _mm256_set1_epi8(raws[1].cast_signed());
    let hi = _mm256_set1_epi8(raws[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = gf8_aes_radix4_256_step::<false>(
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
        gf8_aes_radix4_tail_gfni::<false>(
            t0,
            t1,
            t2,
            t3,
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

/// Radix-4 inverse step over 32-byte GFNI lanes, AES-field coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    raws: [u8; 3],
) {
    let top = _mm256_set1_epi8(raws[0].cast_signed());
    let lo = _mm256_set1_epi8(raws[1].cast_signed());
    let hi = _mm256_set1_epi8(raws[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = gf8_aes_radix4_256_step::<true>(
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
        gf8_aes_radix4_tail_gfni::<true>(
            t0,
            t1,
            t2,
            t3,
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

/// Out-of-place radix-4 forward step over 32-byte GFNI lanes, AES-field.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_forward_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    raws: [u8; 3],
) {
    let top = _mm256_set1_epi8(raws[0].cast_signed());
    let lo = _mm256_set1_epi8(raws[1].cast_signed());
    let hi = _mm256_set1_epi8(raws[2].cast_signed());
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
        let (va, vb, vc, vd) = gf8_aes_radix4_256_step::<false>(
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
        gf8_aes_radix4_into_tail_gfni::<false>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

/// Out-of-place radix-4 inverse step over 32-byte GFNI lanes, AES-field.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_inverse_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    raws: [u8; 3],
) {
    let top = _mm256_set1_epi8(raws[0].cast_signed());
    let lo = _mm256_set1_epi8(raws[1].cast_signed());
    let hi = _mm256_set1_epi8(raws[2].cast_signed());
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
        let (va, vb, vc, vd) = gf8_aes_radix4_256_step::<true>(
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
        gf8_aes_radix4_into_tail_gfni::<true>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

// ---------------------------------------------------------------------------
// Generic one-byte fields, radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte GFNI lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    map: u64,
) {
    let map = _mm256_set1_epi64x(map.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = byte_radix2_256_step::<false>(
            _mm256_loadu_si256(&*low_lane),
            _mm256_loadu_si256(&*high_lane),
            map,
        );
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        byte_radix2_tail_gfni::<false>(low_tail, high_tail, _mm256_castsi256_si128(map));
    }
}

/// Fused inverse butterfly over 32-byte GFNI lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    map: u64,
) {
    let map = _mm256_set1_epi64x(map.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = byte_radix2_256_step::<true>(
            _mm256_loadu_si256(&*low_lane),
            _mm256_loadu_si256(&*high_lane),
            map,
        );
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        byte_radix2_tail_gfni::<true>(low_tail, high_tail, _mm256_castsi256_si128(map));
    }
}

/// Out-of-place fused forward butterfly over 32-byte GFNI lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_forward_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: u64,
) {
    let map = _mm256_set1_epi64x(map.cast_signed());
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
        let (new_low, new_high) =
            byte_radix2_256_step::<false>(_mm256_loadu_si256(sl), _mm256_loadu_si256(sh), map);
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    if !dl_tail.is_empty() {
        byte_radix2_into_tail_gfni::<false>(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            _mm256_castsi256_si128(map),
        );
    }
}

/// Out-of-place fused inverse butterfly over 32-byte GFNI lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_inverse_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: u64,
) {
    let map = _mm256_set1_epi64x(map.cast_signed());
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
        let (new_low, new_high) =
            byte_radix2_256_step::<true>(_mm256_loadu_si256(sl), _mm256_loadu_si256(sh), map);
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    if !dl_tail.is_empty() {
        byte_radix2_into_tail_gfni::<true>(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            _mm256_castsi256_si128(map),
        );
    }
}

/// Radix-4 forward step over 32-byte GFNI lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    maps: [u64; 3],
) {
    let top = _mm256_set1_epi64x(maps[0].cast_signed());
    let lo = _mm256_set1_epi64x(maps[1].cast_signed());
    let hi = _mm256_set1_epi64x(maps[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = byte_radix4_256_step::<false>(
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
        byte_radix4_tail_gfni::<false>(
            t0,
            t1,
            t2,
            t3,
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

/// Radix-4 inverse step over 32-byte GFNI lanes, one-byte coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    maps: [u64; 3],
) {
    let top = _mm256_set1_epi64x(maps[0].cast_signed());
    let lo = _mm256_set1_epi64x(maps[1].cast_signed());
    let hi = _mm256_set1_epi64x(maps[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = byte_radix4_256_step::<true>(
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
        byte_radix4_tail_gfni::<true>(
            t0,
            t1,
            t2,
            t3,
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

/// Out-of-place radix-4 forward step over 32-byte GFNI lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_forward_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    maps: [u64; 3],
) {
    let top = _mm256_set1_epi64x(maps[0].cast_signed());
    let lo = _mm256_set1_epi64x(maps[1].cast_signed());
    let hi = _mm256_set1_epi64x(maps[2].cast_signed());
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
        let (va, vb, vc, vd) = byte_radix4_256_step::<false>(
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
        byte_radix4_into_tail_gfni::<false>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

/// Out-of-place radix-4 inverse step over 32-byte GFNI lanes, one-byte.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_inverse_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    maps: [u64; 3],
) {
    let top = _mm256_set1_epi64x(maps[0].cast_signed());
    let lo = _mm256_set1_epi64x(maps[1].cast_signed());
    let hi = _mm256_set1_epi64x(maps[2].cast_signed());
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
        let (va, vb, vc, vd) = byte_radix4_256_step::<true>(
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
        byte_radix4_into_tail_gfni::<true>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            _mm256_castsi256_si128(top),
            _mm256_castsi256_si128(lo),
            _mm256_castsi256_si128(hi),
        );
    }
}

// ---------------------------------------------------------------------------
// Rijndael16, radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

/// Fused forward butterfly over 32-byte GFNI lanes, `Rijndael16`
/// coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    words: (i16, i16),
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm256_set1_epi16(words.0);
    let cross = _mm256_set1_epi16(words.1);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = rijndael16_radix2_256_step::<false>(
            _mm256_loadu_si256(&*low_lane),
            _mm256_loadu_si256(&*high_lane),
            same,
            cross,
            swap_mask,
        );
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        rijndael16_radix2_tail_gfni::<false>(
            low_tail,
            high_tail,
            _mm256_castsi256_si128(same),
            _mm256_castsi256_si128(cross),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Fused inverse butterfly over 32-byte GFNI lanes, `Rijndael16`
/// coefficients.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    low: &mut [u8],
    high: &mut [u8],
    words: (i16, i16),
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm256_set1_epi16(words.0);
    let cross = _mm256_set1_epi16(words.1);
    let (low_lanes, low_tail) = low.as_chunks_mut::<32>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<32>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let (new_low, new_high) = rijndael16_radix2_256_step::<true>(
            _mm256_loadu_si256(&*low_lane),
            _mm256_loadu_si256(&*high_lane),
            same,
            cross,
            swap_mask,
        );
        _mm256_storeu_si256(low_lane, new_low);
        _mm256_storeu_si256(high_lane, new_high);
    }
    if !low_tail.is_empty() {
        rijndael16_radix2_tail_gfni::<true>(
            low_tail,
            high_tail,
            _mm256_castsi256_si128(same),
            _mm256_castsi256_si128(cross),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Out-of-place fused forward butterfly over 32-byte GFNI lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_forward_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    words: (i16, i16),
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm256_set1_epi16(words.0);
    let cross = _mm256_set1_epi16(words.1);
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
        let (new_low, new_high) = rijndael16_radix2_256_step::<false>(
            _mm256_loadu_si256(sl),
            _mm256_loadu_si256(sh),
            same,
            cross,
            swap_mask,
        );
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    if !dl_tail.is_empty() {
        rijndael16_radix2_into_tail_gfni::<false>(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            _mm256_castsi256_si128(same),
            _mm256_castsi256_si128(cross),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Out-of-place fused inverse butterfly over 32-byte GFNI lanes, `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    words: (i16, i16),
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm256_set1_epi16(words.0);
    let cross = _mm256_set1_epi16(words.1);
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
        let (new_low, new_high) = rijndael16_radix2_256_step::<true>(
            _mm256_loadu_si256(sl),
            _mm256_loadu_si256(sh),
            same,
            cross,
            swap_mask,
        );
        _mm256_storeu_si256(dl, new_low);
        _mm256_storeu_si256(dh, new_high);
    }
    if !dl_tail.is_empty() {
        rijndael16_radix2_into_tail_gfni::<true>(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            _mm256_castsi256_si128(same),
            _mm256_castsi256_si128(cross),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Radix-4 forward step for `Rijndael16`: the outer butterfly with `top` on
/// `(q0, q2)` and `(q1, q3)`, then the inner butterflies with `lo` on
/// `(q0, q1)` and `hi` on `(q2, q3)`, one load and store per lane.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_forward_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    factors: [(i16, i16); 3],
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm256_set1_epi16(ts), _mm256_set1_epi16(tc));
    let (ls, lc) = (_mm256_set1_epi16(ls), _mm256_set1_epi16(lc));
    let (hs, hc) = (_mm256_set1_epi16(hs), _mm256_set1_epi16(hc));
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = rijndael16_radix4_256_step::<false>(
            _mm256_loadu_si256(&*a),
            _mm256_loadu_si256(&*b),
            _mm256_loadu_si256(&*c),
            _mm256_loadu_si256(&*d),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm256_storeu_si256(a, va);
        _mm256_storeu_si256(b, vb);
        _mm256_storeu_si256(c, vc);
        _mm256_storeu_si256(d, vd);
    }
    if !t0.is_empty() {
        rijndael16_radix4_tail_gfni::<false>(
            t0,
            t1,
            t2,
            t3,
            _mm256_castsi256_si128(ts),
            _mm256_castsi256_si128(tc),
            _mm256_castsi256_si128(ls),
            _mm256_castsi256_si128(lc),
            _mm256_castsi256_si128(hs),
            _mm256_castsi256_si128(hc),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Radix-4 inverse step for `Rijndael16`, undoing
/// [`rijndael16_radix4_forward_gfni`] with the same factors.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_inverse_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    factors: [(i16, i16); 3],
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm256_set1_epi16(ts), _mm256_set1_epi16(tc));
    let (ls, lc) = (_mm256_set1_epi16(ls), _mm256_set1_epi16(lc));
    let (hs, hc) = (_mm256_set1_epi16(hs), _mm256_set1_epi16(hc));
    let (l0, t0) = q0.as_chunks_mut::<32>();
    let (l1, t1) = q1.as_chunks_mut::<32>();
    let (l2, t2) = q2.as_chunks_mut::<32>();
    let (l3, t3) = q3.as_chunks_mut::<32>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = rijndael16_radix4_256_step::<true>(
            _mm256_loadu_si256(&*a),
            _mm256_loadu_si256(&*b),
            _mm256_loadu_si256(&*c),
            _mm256_loadu_si256(&*d),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm256_storeu_si256(a, va);
        _mm256_storeu_si256(b, vb);
        _mm256_storeu_si256(c, vc);
        _mm256_storeu_si256(d, vd);
    }
    if !t0.is_empty() {
        rijndael16_radix4_tail_gfni::<true>(
            t0,
            t1,
            t2,
            t3,
            _mm256_castsi256_si128(ts),
            _mm256_castsi256_si128(tc),
            _mm256_castsi256_si128(ls),
            _mm256_castsi256_si128(lc),
            _mm256_castsi256_si128(hs),
            _mm256_castsi256_si128(hc),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Out-of-place radix-4 forward step for `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_forward_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    factors: [(i16, i16); 3],
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm256_set1_epi16(ts), _mm256_set1_epi16(tc));
    let (ls, lc) = (_mm256_set1_epi16(ls), _mm256_set1_epi16(lc));
    let (hs, hc) = (_mm256_set1_epi16(hs), _mm256_set1_epi16(hc));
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
        let (va, vb, vc, vd) = rijndael16_radix4_256_step::<false>(
            _mm256_loadu_si256(sa),
            _mm256_loadu_si256(sb),
            _mm256_loadu_si256(sc),
            _mm256_loadu_si256(sd),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm256_storeu_si256(da, va);
        _mm256_storeu_si256(db, vb);
        _mm256_storeu_si256(dc, vc);
        _mm256_storeu_si256(dd, vd);
    }
    if !dt0.is_empty() {
        rijndael16_radix4_into_tail_gfni::<false>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            _mm256_castsi256_si128(ts),
            _mm256_castsi256_si128(tc),
            _mm256_castsi256_si128(ls),
            _mm256_castsi256_si128(lc),
            _mm256_castsi256_si128(hs),
            _mm256_castsi256_si128(hc),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}

/// Out-of-place radix-4 inverse step for `Rijndael16`.
#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_inverse_into_gfni(
    _token: archmage::X64V3GfniCryptoToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    factors: [(i16, i16); 3],
) {
    let swap_mask = _mm256_broadcastsi128_si256(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm256_set1_epi16(ts), _mm256_set1_epi16(tc));
    let (ls, lc) = (_mm256_set1_epi16(ls), _mm256_set1_epi16(lc));
    let (hs, hc) = (_mm256_set1_epi16(hs), _mm256_set1_epi16(hc));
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
        let (va, vb, vc, vd) = rijndael16_radix4_256_step::<true>(
            _mm256_loadu_si256(sa),
            _mm256_loadu_si256(sb),
            _mm256_loadu_si256(sc),
            _mm256_loadu_si256(sd),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm256_storeu_si256(da, va);
        _mm256_storeu_si256(db, vb);
        _mm256_storeu_si256(dc, vc);
        _mm256_storeu_si256(dd, vd);
    }
    if !dt0.is_empty() {
        rijndael16_radix4_into_tail_gfni::<true>(
            [dt0, dt1, dt2, dt3],
            [st0, st1, st2, st3],
            _mm256_castsi256_si128(ts),
            _mm256_castsi256_si128(tc),
            _mm256_castsi256_si128(ls),
            _mm256_castsi256_si128(lc),
            _mm256_castsi256_si128(hs),
            _mm256_castsi256_si128(hc),
            _mm256_castsi256_si128(swap_mask),
        );
    }
}
