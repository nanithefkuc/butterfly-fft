//! AVX-512 + GFNI (`V4x`) butterfly kernels for one-byte binary fields and
//! GF(2^16).
//!
//! 64-byte lanes via `VGF2P8MULB` (AES-basis GF(2^8) and `Rijndael16`) and
//! `VGF2P8AFFINEQB` (every other one-byte binary field), using the same
//! precomputed per-node constants as the 32-byte GFNI tier.

use ::core::arch::x86_64::*;

use fgf::binary::BinaryField;
use fgf::{Elem, FieldBuffer};

use super::scalar;
use super::{Gf8Aes, Gf16, SWAP_ADJACENT};

/// `source * coefficient` for interleaved GF(2^16) elements, AVX-512 GFNI form.
#[archmage::attune(v4x, import_intrinsics)]
fn scaled_vector_avx512(
    source: __m512i,
    same: __m512i,
    cross: __m512i,
    swap_mask: __m512i,
) -> __m512i {
    let swapped = _mm512_shuffle_epi8(source, swap_mask);
    let direct = _mm512_gf2p8mul_epi8(source, same);
    let crossed = _mm512_gf2p8mul_epi8(swapped, cross);
    _mm512_xor_si512(direct, crossed)
}

/// `value * coefficient` per byte via 512-bit `VGF2P8AFFINEQB`.
#[archmage::attune(v4x, import_intrinsics)]
fn multiply_affine_avx512(value: __m512i, map: __m512i) -> __m512i {
    _mm512_gf2p8affine_epi64_epi8::<0>(value, map)
}

#[archmage::attune(v4x, import_intrinsics)]
fn radix4_forward_gf8_aes_step(
    va: __m512i,
    vb: __m512i,
    vc: __m512i,
    vd: __m512i,
    top: __m512i,
    lo: __m512i,
    hi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let va = _mm512_xor_si512(va, _mm512_gf2p8mul_epi8(vc, top));
    let vc = _mm512_xor_si512(vc, va);
    let vb = _mm512_xor_si512(vb, _mm512_gf2p8mul_epi8(vd, top));
    let vd = _mm512_xor_si512(vd, vb);
    let va = _mm512_xor_si512(va, _mm512_gf2p8mul_epi8(vb, lo));
    let vb = _mm512_xor_si512(vb, va);
    let vc = _mm512_xor_si512(vc, _mm512_gf2p8mul_epi8(vd, hi));
    let vd = _mm512_xor_si512(vd, vc);
    (va, vb, vc, vd)
}

#[archmage::attune(v4x, import_intrinsics)]
fn radix4_inverse_gf8_aes_step(
    va: __m512i,
    vb: __m512i,
    vc: __m512i,
    vd: __m512i,
    top: __m512i,
    lo: __m512i,
    hi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let vb = _mm512_xor_si512(vb, va);
    let va = _mm512_xor_si512(va, _mm512_gf2p8mul_epi8(vb, lo));
    let vd = _mm512_xor_si512(vd, vc);
    let vc = _mm512_xor_si512(vc, _mm512_gf2p8mul_epi8(vd, hi));
    let vc = _mm512_xor_si512(vc, va);
    let va = _mm512_xor_si512(va, _mm512_gf2p8mul_epi8(vc, top));
    let vd = _mm512_xor_si512(vd, vb);
    let vb = _mm512_xor_si512(vb, _mm512_gf2p8mul_epi8(vd, top));
    (va, vb, vc, vd)
}

#[archmage::attune(v4x, import_intrinsics)]
fn radix4_forward_affine_step(
    va: __m512i,
    vb: __m512i,
    vc: __m512i,
    vd: __m512i,
    top: __m512i,
    lo: __m512i,
    hi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let va = _mm512_xor_si512(va, multiply_affine_avx512(vc, top));
    let vc = _mm512_xor_si512(vc, va);
    let vb = _mm512_xor_si512(vb, multiply_affine_avx512(vd, top));
    let vd = _mm512_xor_si512(vd, vb);
    let va = _mm512_xor_si512(va, multiply_affine_avx512(vb, lo));
    let vb = _mm512_xor_si512(vb, va);
    let vc = _mm512_xor_si512(vc, multiply_affine_avx512(vd, hi));
    let vd = _mm512_xor_si512(vd, vc);
    (va, vb, vc, vd)
}

#[archmage::attune(v4x, import_intrinsics)]
fn radix4_inverse_affine_step(
    va: __m512i,
    vb: __m512i,
    vc: __m512i,
    vd: __m512i,
    top: __m512i,
    lo: __m512i,
    hi: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let vb = _mm512_xor_si512(vb, va);
    let va = _mm512_xor_si512(va, multiply_affine_avx512(vb, lo));
    let vd = _mm512_xor_si512(vd, vc);
    let vc = _mm512_xor_si512(vc, multiply_affine_avx512(vd, hi));
    let vc = _mm512_xor_si512(vc, va);
    let va = _mm512_xor_si512(va, multiply_affine_avx512(vc, top));
    let vd = _mm512_xor_si512(vd, vb);
    let vb = _mm512_xor_si512(vb, multiply_affine_avx512(vd, top));
    (va, vb, vc, vd)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(v4x, import_intrinsics)]
fn radix4_forward_rijndael16_step(
    va: __m512i,
    vb: __m512i,
    vc: __m512i,
    vd: __m512i,
    ts: __m512i,
    tc: __m512i,
    ls: __m512i,
    lc: __m512i,
    hs: __m512i,
    hc: __m512i,
    swap_mask: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let va = _mm512_xor_si512(va, scaled_vector_avx512(vc, ts, tc, swap_mask));
    let vc = _mm512_xor_si512(vc, va);
    let vb = _mm512_xor_si512(vb, scaled_vector_avx512(vd, ts, tc, swap_mask));
    let vd = _mm512_xor_si512(vd, vb);
    let va = _mm512_xor_si512(va, scaled_vector_avx512(vb, ls, lc, swap_mask));
    let vb = _mm512_xor_si512(vb, va);
    let vc = _mm512_xor_si512(vc, scaled_vector_avx512(vd, hs, hc, swap_mask));
    let vd = _mm512_xor_si512(vd, vc);
    (va, vb, vc, vd)
}

#[allow(clippy::too_many_arguments)]
#[archmage::attune(v4x, import_intrinsics)]
fn radix4_inverse_rijndael16_step(
    va: __m512i,
    vb: __m512i,
    vc: __m512i,
    vd: __m512i,
    ts: __m512i,
    tc: __m512i,
    ls: __m512i,
    lc: __m512i,
    hs: __m512i,
    hc: __m512i,
    swap_mask: __m512i,
) -> (__m512i, __m512i, __m512i, __m512i) {
    let vb = _mm512_xor_si512(vb, va);
    let va = _mm512_xor_si512(va, scaled_vector_avx512(vb, ls, lc, swap_mask));
    let vd = _mm512_xor_si512(vd, vc);
    let vc = _mm512_xor_si512(vc, scaled_vector_avx512(vd, hs, hc, swap_mask));
    let vc = _mm512_xor_si512(vc, va);
    let va = _mm512_xor_si512(va, scaled_vector_avx512(vc, ts, tc, swap_mask));
    let vd = _mm512_xor_si512(vd, vb);
    let vb = _mm512_xor_si512(vb, scaled_vector_avx512(vd, ts, tc, swap_mask));
    (va, vb, vc, vd)
}

// ---------------------------------------------------------------------------
// AES-basis GF(2^8), radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_forward_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    raw: u8,
    coefficient: Elem<Gf8Aes>,
) {
    let coeff = _mm512_set1_epi8(raw.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm512_loadu_si512(&*low_lane);
        let h = _mm512_loadu_si512(&*high_lane);
        let new_low = _mm512_xor_si512(l, _mm512_gf2p8mul_epi8(h, coeff));
        let new_high = _mm512_xor_si512(h, new_low);
        _mm512_storeu_si512(low_lane, new_low);
        _mm512_storeu_si512(high_lane, new_high);
    }
    scalar::fused_forward::<Gf8Aes>(low_tail, high_tail, coefficient);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    raw: u8,
    coefficient: Elem<Gf8Aes>,
) {
    let coeff = _mm512_set1_epi8(raw.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm512_loadu_si512(&*low_lane);
        let h = _mm512_loadu_si512(&*high_lane);
        let new_high = _mm512_xor_si512(h, l);
        let new_low = _mm512_xor_si512(l, _mm512_gf2p8mul_epi8(new_high, coeff));
        _mm512_storeu_si512(low_lane, new_low);
        _mm512_storeu_si512(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf8Aes>(low_tail, high_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    raw: u8,
    coefficient: Elem<Gf8Aes>,
) {
    let coeff = _mm512_set1_epi8(raw.cast_signed());
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<64>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<64>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<64>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<64>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm512_loadu_si512(sl);
        let h = _mm512_loadu_si512(sh);
        let new_low = _mm512_xor_si512(l, _mm512_gf2p8mul_epi8(h, coeff));
        let new_high = _mm512_xor_si512(h, new_low);
        _mm512_storeu_si512(dl, new_low);
        _mm512_storeu_si512(dh, new_high);
    }
    scalar::fused_forward_into::<Gf8Aes>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    raw: u8,
    coefficient: Elem<Gf8Aes>,
) {
    let coeff = _mm512_set1_epi8(raw.cast_signed());
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<64>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<64>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<64>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<64>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm512_loadu_si512(sl);
        let h = _mm512_loadu_si512(sh);
        let new_high = _mm512_xor_si512(h, l);
        let new_low = _mm512_xor_si512(l, _mm512_gf2p8mul_epi8(new_high, coeff));
        _mm512_storeu_si512(dl, new_low);
        _mm512_storeu_si512(dh, new_high);
    }
    scalar::fused_inverse_into::<Gf8Aes>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_forward_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    raws: [u8; 3],
    coefficients: [Elem<Gf8Aes>; 3],
) {
    let top = _mm512_set1_epi8(raws[0].cast_signed());
    let lo = _mm512_set1_epi8(raws[1].cast_signed());
    let hi = _mm512_set1_epi8(raws[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<64>();
    let (l1, t1) = q1.as_chunks_mut::<64>();
    let (l2, t2) = q2.as_chunks_mut::<64>();
    let (l3, t3) = q3.as_chunks_mut::<64>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_forward_gf8_aes_step(
            _mm512_loadu_si512(&*a),
            _mm512_loadu_si512(&*b),
            _mm512_loadu_si512(&*c),
            _mm512_loadu_si512(&*d),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(a, va);
        _mm512_storeu_si512(b, vb);
        _mm512_storeu_si512(c, vc);
        _mm512_storeu_si512(d, vd);
    }
    let [c_top, c_lo, c_hi] = coefficients;
    scalar::fused_forward::<Gf8Aes>(t0, t2, c_top);
    scalar::fused_forward::<Gf8Aes>(t1, t3, c_top);
    scalar::fused_forward::<Gf8Aes>(t0, t1, c_lo);
    scalar::fused_forward::<Gf8Aes>(t2, t3, c_hi);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_inverse_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    raws: [u8; 3],
    coefficients: [Elem<Gf8Aes>; 3],
) {
    let top = _mm512_set1_epi8(raws[0].cast_signed());
    let lo = _mm512_set1_epi8(raws[1].cast_signed());
    let hi = _mm512_set1_epi8(raws[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<64>();
    let (l1, t1) = q1.as_chunks_mut::<64>();
    let (l2, t2) = q2.as_chunks_mut::<64>();
    let (l3, t3) = q3.as_chunks_mut::<64>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_inverse_gf8_aes_step(
            _mm512_loadu_si512(&*a),
            _mm512_loadu_si512(&*b),
            _mm512_loadu_si512(&*c),
            _mm512_loadu_si512(&*d),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(a, va);
        _mm512_storeu_si512(b, vb);
        _mm512_storeu_si512(c, vc);
        _mm512_storeu_si512(d, vd);
    }
    let [c_top, c_lo, c_hi] = coefficients;
    scalar::fused_inverse::<Gf8Aes>(t0, t1, c_lo);
    scalar::fused_inverse::<Gf8Aes>(t2, t3, c_hi);
    scalar::fused_inverse::<Gf8Aes>(t0, t2, c_top);
    scalar::fused_inverse::<Gf8Aes>(t1, t3, c_top);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    raws: [u8; 3],
    coefficients: [Elem<Gf8Aes>; 3],
) {
    let top = _mm512_set1_epi8(raws[0].cast_signed());
    let lo = _mm512_set1_epi8(raws[1].cast_signed());
    let hi = _mm512_set1_epi8(raws[2].cast_signed());
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<64>();
    let (dl1, dt1) = d1.as_chunks_mut::<64>();
    let (dl2, dt2) = d2.as_chunks_mut::<64>();
    let (dl3, dt3) = d3.as_chunks_mut::<64>();
    let (sl0, st0) = s0.as_chunks::<64>();
    let (sl1, st1) = s1.as_chunks::<64>();
    let (sl2, st2) = s2.as_chunks::<64>();
    let (sl3, st3) = s3.as_chunks::<64>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_forward_gf8_aes_step(
            _mm512_loadu_si512(sa),
            _mm512_loadu_si512(sb),
            _mm512_loadu_si512(sc),
            _mm512_loadu_si512(sd),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(da, va);
        _mm512_storeu_si512(db, vb);
        _mm512_storeu_si512(dc, vc);
        _mm512_storeu_si512(dd, vd);
    }
    scalar::radix4_forward_into::<Gf8Aes>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    raws: [u8; 3],
    coefficients: [Elem<Gf8Aes>; 3],
) {
    let top = _mm512_set1_epi8(raws[0].cast_signed());
    let lo = _mm512_set1_epi8(raws[1].cast_signed());
    let hi = _mm512_set1_epi8(raws[2].cast_signed());
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<64>();
    let (dl1, dt1) = d1.as_chunks_mut::<64>();
    let (dl2, dt2) = d2.as_chunks_mut::<64>();
    let (dl3, dt3) = d3.as_chunks_mut::<64>();
    let (sl0, st0) = s0.as_chunks::<64>();
    let (sl1, st1) = s1.as_chunks::<64>();
    let (sl2, st2) = s2.as_chunks::<64>();
    let (sl3, st3) = s3.as_chunks::<64>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_inverse_gf8_aes_step(
            _mm512_loadu_si512(sa),
            _mm512_loadu_si512(sb),
            _mm512_loadu_si512(sc),
            _mm512_loadu_si512(sd),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(da, va);
        _mm512_storeu_si512(db, vb);
        _mm512_storeu_si512(dc, vc);
        _mm512_storeu_si512(dd, vd);
    }
    scalar::radix4_inverse_into::<Gf8Aes>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

// ---------------------------------------------------------------------------
// Generic one-byte fields, radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_forward_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    map: u64,
    coefficient: Elem<F>,
) {
    let map = _mm512_set1_epi64(map.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm512_loadu_si512(&*low_lane);
        let h = _mm512_loadu_si512(&*high_lane);
        let new_low = _mm512_xor_si512(l, multiply_affine_avx512(h, map));
        let new_high = _mm512_xor_si512(h, new_low);
        _mm512_storeu_si512(low_lane, new_low);
        _mm512_storeu_si512(high_lane, new_high);
    }
    scalar::fused_forward::<F>(low_tail, high_tail, coefficient);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_inverse_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    map: u64,
    coefficient: Elem<F>,
) {
    let map = _mm512_set1_epi64(map.cast_signed());
    let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm512_loadu_si512(&*low_lane);
        let h = _mm512_loadu_si512(&*high_lane);
        let new_high = _mm512_xor_si512(h, l);
        let new_low = _mm512_xor_si512(l, multiply_affine_avx512(new_high, map));
        _mm512_storeu_si512(low_lane, new_low);
        _mm512_storeu_si512(high_lane, new_high);
    }
    scalar::fused_inverse::<F>(low_tail, high_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_forward_into_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: u64,
    coefficient: Elem<F>,
) {
    let map = _mm512_set1_epi64(map.cast_signed());
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<64>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<64>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<64>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<64>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm512_loadu_si512(sl);
        let h = _mm512_loadu_si512(sh);
        let new_low = _mm512_xor_si512(l, multiply_affine_avx512(h, map));
        let new_high = _mm512_xor_si512(h, new_low);
        _mm512_storeu_si512(dl, new_low);
        _mm512_storeu_si512(dh, new_high);
    }
    scalar::fused_forward_into::<F>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_inverse_into_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: u64,
    coefficient: Elem<F>,
) {
    let map = _mm512_set1_epi64(map.cast_signed());
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<64>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<64>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<64>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<64>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm512_loadu_si512(sl);
        let h = _mm512_loadu_si512(sh);
        let new_high = _mm512_xor_si512(h, l);
        let new_low = _mm512_xor_si512(l, multiply_affine_avx512(new_high, map));
        _mm512_storeu_si512(dl, new_low);
        _mm512_storeu_si512(dh, new_high);
    }
    scalar::fused_inverse_into::<F>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_forward_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    maps: [u64; 3],
    coefficients: [Elem<F>; 3],
) {
    let top = _mm512_set1_epi64(maps[0].cast_signed());
    let lo = _mm512_set1_epi64(maps[1].cast_signed());
    let hi = _mm512_set1_epi64(maps[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<64>();
    let (l1, t1) = q1.as_chunks_mut::<64>();
    let (l2, t2) = q2.as_chunks_mut::<64>();
    let (l3, t3) = q3.as_chunks_mut::<64>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_forward_affine_step(
            _mm512_loadu_si512(&*a),
            _mm512_loadu_si512(&*b),
            _mm512_loadu_si512(&*c),
            _mm512_loadu_si512(&*d),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(a, va);
        _mm512_storeu_si512(b, vb);
        _mm512_storeu_si512(c, vc);
        _mm512_storeu_si512(d, vd);
    }
    let [c_top, c_lo, c_hi] = coefficients;
    scalar::fused_forward::<F>(t0, t2, c_top);
    scalar::fused_forward::<F>(t1, t3, c_top);
    scalar::fused_forward::<F>(t0, t1, c_lo);
    scalar::fused_forward::<F>(t2, t3, c_hi);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_inverse_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    maps: [u64; 3],
    coefficients: [Elem<F>; 3],
) {
    let top = _mm512_set1_epi64(maps[0].cast_signed());
    let lo = _mm512_set1_epi64(maps[1].cast_signed());
    let hi = _mm512_set1_epi64(maps[2].cast_signed());
    let (l0, t0) = q0.as_chunks_mut::<64>();
    let (l1, t1) = q1.as_chunks_mut::<64>();
    let (l2, t2) = q2.as_chunks_mut::<64>();
    let (l3, t3) = q3.as_chunks_mut::<64>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_inverse_affine_step(
            _mm512_loadu_si512(&*a),
            _mm512_loadu_si512(&*b),
            _mm512_loadu_si512(&*c),
            _mm512_loadu_si512(&*d),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(a, va);
        _mm512_storeu_si512(b, vb);
        _mm512_storeu_si512(c, vc);
        _mm512_storeu_si512(d, vd);
    }
    let [c_top, c_lo, c_hi] = coefficients;
    scalar::fused_inverse::<F>(t0, t1, c_lo);
    scalar::fused_inverse::<F>(t2, t3, c_hi);
    scalar::fused_inverse::<F>(t0, t2, c_top);
    scalar::fused_inverse::<F>(t1, t3, c_top);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_forward_into_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    maps: [u64; 3],
    coefficients: [Elem<F>; 3],
) {
    let top = _mm512_set1_epi64(maps[0].cast_signed());
    let lo = _mm512_set1_epi64(maps[1].cast_signed());
    let hi = _mm512_set1_epi64(maps[2].cast_signed());
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<64>();
    let (dl1, dt1) = d1.as_chunks_mut::<64>();
    let (dl2, dt2) = d2.as_chunks_mut::<64>();
    let (dl3, dt3) = d3.as_chunks_mut::<64>();
    let (sl0, st0) = s0.as_chunks::<64>();
    let (sl1, st1) = s1.as_chunks::<64>();
    let (sl2, st2) = s2.as_chunks::<64>();
    let (sl3, st3) = s3.as_chunks::<64>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_forward_affine_step(
            _mm512_loadu_si512(sa),
            _mm512_loadu_si512(sb),
            _mm512_loadu_si512(sc),
            _mm512_loadu_si512(sd),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(da, va);
        _mm512_storeu_si512(db, vb);
        _mm512_storeu_si512(dc, vc);
        _mm512_storeu_si512(dd, vd);
    }
    scalar::radix4_forward_into::<F>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_inverse_into_avx512<F: BinaryField + FieldBuffer>(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    maps: [u64; 3],
    coefficients: [Elem<F>; 3],
) {
    let top = _mm512_set1_epi64(maps[0].cast_signed());
    let lo = _mm512_set1_epi64(maps[1].cast_signed());
    let hi = _mm512_set1_epi64(maps[2].cast_signed());
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<64>();
    let (dl1, dt1) = d1.as_chunks_mut::<64>();
    let (dl2, dt2) = d2.as_chunks_mut::<64>();
    let (dl3, dt3) = d3.as_chunks_mut::<64>();
    let (sl0, st0) = s0.as_chunks::<64>();
    let (sl1, st1) = s1.as_chunks::<64>();
    let (sl2, st2) = s2.as_chunks::<64>();
    let (sl3, st3) = s3.as_chunks::<64>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_inverse_affine_step(
            _mm512_loadu_si512(sa),
            _mm512_loadu_si512(sb),
            _mm512_loadu_si512(sc),
            _mm512_loadu_si512(sd),
            top,
            lo,
            hi,
        );
        _mm512_storeu_si512(da, va);
        _mm512_storeu_si512(db, vb);
        _mm512_storeu_si512(dc, vc);
        _mm512_storeu_si512(dd, vd);
    }
    scalar::radix4_inverse_into::<F>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

// ---------------------------------------------------------------------------
// Rijndael16, radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_forward_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    words: (i16, i16),
    coefficient: Elem<Gf16>,
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm512_set1_epi16(words.0);
    let cross = _mm512_set1_epi16(words.1);
    let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm512_loadu_si512(&*low_lane);
        let h = _mm512_loadu_si512(&*high_lane);
        let scaled = scaled_vector_avx512(h, same, cross, swap_mask);
        let new_low = _mm512_xor_si512(l, scaled);
        let new_high = _mm512_xor_si512(h, new_low);
        _mm512_storeu_si512(low_lane, new_low);
        _mm512_storeu_si512(high_lane, new_high);
    }
    scalar::fused_forward::<Gf16>(low_tail, high_tail, coefficient);
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    words: (i16, i16),
    coefficient: Elem<Gf16>,
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm512_set1_epi16(words.0);
    let cross = _mm512_set1_epi16(words.1);
    let (low_lanes, low_tail) = low.as_chunks_mut::<64>();
    let (high_lanes, high_tail) = high.as_chunks_mut::<64>();
    for (low_lane, high_lane) in low_lanes.iter_mut().zip(high_lanes) {
        let l = _mm512_loadu_si512(&*low_lane);
        let h = _mm512_loadu_si512(&*high_lane);
        let new_high = _mm512_xor_si512(h, l);
        let scaled = scaled_vector_avx512(new_high, same, cross, swap_mask);
        let new_low = _mm512_xor_si512(l, scaled);
        _mm512_storeu_si512(low_lane, new_low);
        _mm512_storeu_si512(high_lane, new_high);
    }
    scalar::fused_inverse::<Gf16>(low_tail, high_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    words: (i16, i16),
    coefficient: Elem<Gf16>,
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm512_set1_epi16(words.0);
    let cross = _mm512_set1_epi16(words.1);
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<64>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<64>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<64>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<64>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm512_loadu_si512(sl);
        let h = _mm512_loadu_si512(sh);
        let scaled = scaled_vector_avx512(h, same, cross, swap_mask);
        let new_low = _mm512_xor_si512(l, scaled);
        let new_high = _mm512_xor_si512(h, new_low);
        _mm512_storeu_si512(dl, new_low);
        _mm512_storeu_si512(dh, new_high);
    }
    scalar::fused_forward_into::<Gf16>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    words: (i16, i16),
    coefficient: Elem<Gf16>,
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let same = _mm512_set1_epi16(words.0);
    let cross = _mm512_set1_epi16(words.1);
    let (dl_lanes, dl_tail) = dst_low.as_chunks_mut::<64>();
    let (dh_lanes, dh_tail) = dst_high.as_chunks_mut::<64>();
    let (sl_lanes, sl_tail) = src_low.as_chunks::<64>();
    let (sh_lanes, sh_tail) = src_high.as_chunks::<64>();
    for (((dl, dh), sl), sh) in dl_lanes
        .iter_mut()
        .zip(dh_lanes)
        .zip(sl_lanes)
        .zip(sh_lanes)
    {
        let l = _mm512_loadu_si512(sl);
        let h = _mm512_loadu_si512(sh);
        let new_high = _mm512_xor_si512(h, l);
        let scaled = scaled_vector_avx512(new_high, same, cross, swap_mask);
        let new_low = _mm512_xor_si512(l, scaled);
        _mm512_storeu_si512(dl, new_low);
        _mm512_storeu_si512(dh, new_high);
    }
    scalar::fused_inverse_into::<Gf16>(dl_tail, dh_tail, sl_tail, sh_tail, coefficient);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_forward_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    factors: [(i16, i16); 3],
    coefficients: [Elem<Gf16>; 3],
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm512_set1_epi16(ts), _mm512_set1_epi16(tc));
    let (ls, lc) = (_mm512_set1_epi16(ls), _mm512_set1_epi16(lc));
    let (hs, hc) = (_mm512_set1_epi16(hs), _mm512_set1_epi16(hc));
    let (l0, t0) = q0.as_chunks_mut::<64>();
    let (l1, t1) = q1.as_chunks_mut::<64>();
    let (l2, t2) = q2.as_chunks_mut::<64>();
    let (l3, t3) = q3.as_chunks_mut::<64>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_forward_rijndael16_step(
            _mm512_loadu_si512(&*a),
            _mm512_loadu_si512(&*b),
            _mm512_loadu_si512(&*c),
            _mm512_loadu_si512(&*d),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm512_storeu_si512(a, va);
        _mm512_storeu_si512(b, vb);
        _mm512_storeu_si512(c, vc);
        _mm512_storeu_si512(d, vd);
    }
    let [top, lo, hi] = coefficients;
    scalar::fused_forward::<Gf16>(t0, t2, top);
    scalar::fused_forward::<Gf16>(t1, t3, top);
    scalar::fused_forward::<Gf16>(t0, t1, lo);
    scalar::fused_forward::<Gf16>(t2, t3, hi);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_inverse_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    factors: [(i16, i16); 3],
    coefficients: [Elem<Gf16>; 3],
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm512_set1_epi16(ts), _mm512_set1_epi16(tc));
    let (ls, lc) = (_mm512_set1_epi16(ls), _mm512_set1_epi16(lc));
    let (hs, hc) = (_mm512_set1_epi16(hs), _mm512_set1_epi16(hc));
    let (l0, t0) = q0.as_chunks_mut::<64>();
    let (l1, t1) = q1.as_chunks_mut::<64>();
    let (l2, t2) = q2.as_chunks_mut::<64>();
    let (l3, t3) = q3.as_chunks_mut::<64>();
    for (((a, b), c), d) in l0.iter_mut().zip(l1).zip(l2).zip(l3) {
        let (va, vb, vc, vd) = radix4_inverse_rijndael16_step(
            _mm512_loadu_si512(&*a),
            _mm512_loadu_si512(&*b),
            _mm512_loadu_si512(&*c),
            _mm512_loadu_si512(&*d),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm512_storeu_si512(a, va);
        _mm512_storeu_si512(b, vb);
        _mm512_storeu_si512(c, vc);
        _mm512_storeu_si512(d, vd);
    }
    let [top, lo, hi] = coefficients;
    scalar::fused_inverse::<Gf16>(t0, t1, lo);
    scalar::fused_inverse::<Gf16>(t2, t3, hi);
    scalar::fused_inverse::<Gf16>(t0, t2, top);
    scalar::fused_inverse::<Gf16>(t1, t3, top);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    factors: [(i16, i16); 3],
    coefficients: [Elem<Gf16>; 3],
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm512_set1_epi16(ts), _mm512_set1_epi16(tc));
    let (ls, lc) = (_mm512_set1_epi16(ls), _mm512_set1_epi16(lc));
    let (hs, hc) = (_mm512_set1_epi16(hs), _mm512_set1_epi16(hc));
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<64>();
    let (dl1, dt1) = d1.as_chunks_mut::<64>();
    let (dl2, dt2) = d2.as_chunks_mut::<64>();
    let (dl3, dt3) = d3.as_chunks_mut::<64>();
    let (sl0, st0) = s0.as_chunks::<64>();
    let (sl1, st1) = s1.as_chunks::<64>();
    let (sl2, st2) = s2.as_chunks::<64>();
    let (sl3, st3) = s3.as_chunks::<64>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_forward_rijndael16_step(
            _mm512_loadu_si512(sa),
            _mm512_loadu_si512(sb),
            _mm512_loadu_si512(sc),
            _mm512_loadu_si512(sd),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm512_storeu_si512(da, va);
        _mm512_storeu_si512(db, vb);
        _mm512_storeu_si512(dc, vc);
        _mm512_storeu_si512(dd, vd);
    }
    scalar::radix4_forward_into::<Gf16>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}

#[allow(clippy::used_underscore_binding, clippy::too_many_arguments)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    factors: [(i16, i16); 3],
    coefficients: [Elem<Gf16>; 3],
) {
    let swap_mask = _mm512_broadcast_i32x4(_mm_loadu_si128(&SWAP_ADJACENT));
    let [(ts, tc), (ls, lc), (hs, hc)] = factors;
    let (ts, tc) = (_mm512_set1_epi16(ts), _mm512_set1_epi16(tc));
    let (ls, lc) = (_mm512_set1_epi16(ls), _mm512_set1_epi16(lc));
    let (hs, hc) = (_mm512_set1_epi16(hs), _mm512_set1_epi16(hc));
    let [d0, d1, d2, d3] = dst;
    let [s0, s1, s2, s3] = src;
    let (dl0, dt0) = d0.as_chunks_mut::<64>();
    let (dl1, dt1) = d1.as_chunks_mut::<64>();
    let (dl2, dt2) = d2.as_chunks_mut::<64>();
    let (dl3, dt3) = d3.as_chunks_mut::<64>();
    let (sl0, st0) = s0.as_chunks::<64>();
    let (sl1, st1) = s1.as_chunks::<64>();
    let (sl2, st2) = s2.as_chunks::<64>();
    let (sl3, st3) = s3.as_chunks::<64>();
    for ((((((da, db), dc), dd), (sa, sb)), sc), sd) in dl0
        .iter_mut()
        .zip(dl1)
        .zip(dl2)
        .zip(dl3)
        .zip(sl0.iter().zip(sl1))
        .zip(sl2)
        .zip(sl3)
    {
        let (va, vb, vc, vd) = radix4_inverse_rijndael16_step(
            _mm512_loadu_si512(sa),
            _mm512_loadu_si512(sb),
            _mm512_loadu_si512(sc),
            _mm512_loadu_si512(sd),
            ts,
            tc,
            ls,
            lc,
            hs,
            hc,
            swap_mask,
        );
        _mm512_storeu_si512(da, va);
        _mm512_storeu_si512(db, vb);
        _mm512_storeu_si512(dc, vc);
        _mm512_storeu_si512(dd, vd);
    }
    scalar::radix4_inverse_into::<Gf16>([dt0, dt1, dt2, dt3], [st0, st1, st2, st3], coefficients);
}
