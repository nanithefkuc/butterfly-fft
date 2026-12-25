//! AVX-512 + GFNI (`V4x`) butterfly kernels for one-byte binary fields and
//! GF(2^16).
//!
//! 64-byte lanes via `VGF2P8MULB` (AES-basis GF(2^8) and `Rijndael16`) and
//! `VGF2P8AFFINEQB` (every other one-byte binary field), using the same
//! precomputed per-node constants as the 32-byte GFNI tier. Sub-lane
//! remainders (`1..=63` bytes) take at most one 256-bit GFNI step and then
//! delegate `1..=31` bytes to the shared 128-bit GFNI tail helpers using
//! zero-cost casts of the already-broadcast constants.

use ::core::arch::x86_64::*;

use super::{SWAP_ADJACENT, gfni};

macro_rules! tail_lt64_radix2 {
    ($low:expr, $high:expr, $step256:expr, $tail128:expr) => {{
        let (l32, low_rem) = $low.as_chunks_mut::<32>();
        let (h32, high_rem) = $high.as_chunks_mut::<32>();
        if let (Some(l), Some(h)) = (l32.first_mut(), h32.first_mut()) {
            let (nl, nh) = $step256(_mm256_loadu_si256(&*l), _mm256_loadu_si256(&*h));
            _mm256_storeu_si256(l, nl);
            _mm256_storeu_si256(h, nh);
        }
        if !low_rem.is_empty() {
            $tail128(low_rem, high_rem);
        }
    }};
}

macro_rules! tail_lt64_radix2_into {
    ($dst_low:expr, $dst_high:expr, $src_low:expr, $src_high:expr, $step256:expr, $tail128:expr) => {{
        let (dl32, dl_rem) = $dst_low.as_chunks_mut::<32>();
        let (dh32, dh_rem) = $dst_high.as_chunks_mut::<32>();
        let (sl32, sl_rem) = $src_low.as_chunks::<32>();
        let (sh32, sh_rem) = $src_high.as_chunks::<32>();
        if let (Some(dl), Some(dh), Some(sl), Some(sh)) = (
            dl32.first_mut(),
            dh32.first_mut(),
            sl32.first(),
            sh32.first(),
        ) {
            let (nl, nh) = $step256(_mm256_loadu_si256(sl), _mm256_loadu_si256(sh));
            _mm256_storeu_si256(dl, nl);
            _mm256_storeu_si256(dh, nh);
        }
        if !dl_rem.is_empty() {
            $tail128(dl_rem, dh_rem, sl_rem, sh_rem);
        }
    }};
}

macro_rules! tail_lt64_radix4 {
    ($t0:expr, $t1:expr, $t2:expr, $t3:expr, $step256:expr, $tail128:expr) => {{
        let (l0, r0) = $t0.as_chunks_mut::<32>();
        let (l1, r1) = $t1.as_chunks_mut::<32>();
        let (l2, r2) = $t2.as_chunks_mut::<32>();
        let (l3, r3) = $t3.as_chunks_mut::<32>();
        if let (Some(a), Some(b), Some(c), Some(d)) = (
            l0.first_mut(),
            l1.first_mut(),
            l2.first_mut(),
            l3.first_mut(),
        ) {
            let (va, vb, vc, vd) = $step256(
                _mm256_loadu_si256(&*a),
                _mm256_loadu_si256(&*b),
                _mm256_loadu_si256(&*c),
                _mm256_loadu_si256(&*d),
            );
            _mm256_storeu_si256(a, va);
            _mm256_storeu_si256(b, vb);
            _mm256_storeu_si256(c, vc);
            _mm256_storeu_si256(d, vd);
        }
        if !r0.is_empty() {
            $tail128(r0, r1, r2, r3);
        }
    }};
}

macro_rules! tail_lt64_radix4_into {
    ($dt0:expr, $dt1:expr, $dt2:expr, $dt3:expr, $st0:expr, $st1:expr, $st2:expr, $st3:expr, $step256:expr, $tail128:expr) => {{
        let (dl0, dr0) = $dt0.as_chunks_mut::<32>();
        let (dl1, dr1) = $dt1.as_chunks_mut::<32>();
        let (dl2, dr2) = $dt2.as_chunks_mut::<32>();
        let (dl3, dr3) = $dt3.as_chunks_mut::<32>();
        let (sl0, sr0) = $st0.as_chunks::<32>();
        let (sl1, sr1) = $st1.as_chunks::<32>();
        let (sl2, sr2) = $st2.as_chunks::<32>();
        let (sl3, sr3) = $st3.as_chunks::<32>();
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
            let (va, vb, vc, vd) = $step256(
                _mm256_loadu_si256(sa),
                _mm256_loadu_si256(sb),
                _mm256_loadu_si256(sc),
                _mm256_loadu_si256(sd),
            );
            _mm256_storeu_si256(da, va);
            _mm256_storeu_si256(db, vb);
            _mm256_storeu_si256(dc, vc);
            _mm256_storeu_si256(dd, vd);
        }
        if !dr0.is_empty() {
            $tail128([dr0, dr1, dr2, dr3], [sr0, sr1, sr2, sr3]);
        }
    }};
}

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
    if !low_tail.is_empty() {
        let c256 = _mm512_castsi512_si256(coeff);
        let c128 = _mm512_castsi512_si128(coeff);
        tail_lt64_radix2!(
            low_tail,
            high_tail,
            |l, h| gfni::gf8_aes_radix2_256_step::<false>(l, h, c256),
            |l, h| gfni::gf8_aes_radix2_tail_gfni::<false>(l, h, c128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    raw: u8,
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
    if !low_tail.is_empty() {
        let c256 = _mm512_castsi512_si256(coeff);
        let c128 = _mm512_castsi512_si128(coeff);
        tail_lt64_radix2!(
            low_tail,
            high_tail,
            |l, h| gfni::gf8_aes_radix2_256_step::<true>(l, h, c256),
            |l, h| gfni::gf8_aes_radix2_tail_gfni::<true>(l, h, c128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    raw: u8,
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
    if !dl_tail.is_empty() {
        let c256 = _mm512_castsi512_si256(coeff);
        let c128 = _mm512_castsi512_si128(coeff);
        tail_lt64_radix2_into!(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            |l, h| gfni::gf8_aes_radix2_256_step::<false>(l, h, c256),
            |dl, dh, sl, sh| gfni::gf8_aes_radix2_into_tail_gfni::<false>(dl, dh, sl, sh, c128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_fused_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    raw: u8,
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
    if !dl_tail.is_empty() {
        let c256 = _mm512_castsi512_si256(coeff);
        let c128 = _mm512_castsi512_si128(coeff);
        tail_lt64_radix2_into!(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            |l, h| gfni::gf8_aes_radix2_256_step::<true>(l, h, c256),
            |dl, dh, sl, sh| gfni::gf8_aes_radix2_into_tail_gfni::<true>(dl, dh, sl, sh, c128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_forward_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    raws: [u8; 3],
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
    if !t0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4!(
            t0,
            t1,
            t2,
            t3,
            |a, b, c, d| gfni::gf8_aes_radix4_256_step::<false>(a, b, c, d, top256, lo256, hi256),
            |a, b, c, d| gfni::gf8_aes_radix4_tail_gfni::<false>(a, b, c, d, top128, lo128, hi128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_inverse_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    raws: [u8; 3],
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
    if !t0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4!(
            t0,
            t1,
            t2,
            t3,
            |a, b, c, d| gfni::gf8_aes_radix4_256_step::<true>(a, b, c, d, top256, lo256, hi256),
            |a, b, c, d| gfni::gf8_aes_radix4_tail_gfni::<true>(a, b, c, d, top128, lo128, hi128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    raws: [u8; 3],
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
    if !dt0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4_into!(
            dt0,
            dt1,
            dt2,
            dt3,
            st0,
            st1,
            st2,
            st3,
            |a, b, c, d| gfni::gf8_aes_radix4_256_step::<false>(a, b, c, d, top256, lo256, hi256),
            |dst, src| gfni::gf8_aes_radix4_into_tail_gfni::<false>(dst, src, top128, lo128, hi128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn gf8_aes_radix4_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    raws: [u8; 3],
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
    if !dt0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4_into!(
            dt0,
            dt1,
            dt2,
            dt3,
            st0,
            st1,
            st2,
            st3,
            |a, b, c, d| gfni::gf8_aes_radix4_256_step::<true>(a, b, c, d, top256, lo256, hi256),
            |dst, src| gfni::gf8_aes_radix4_into_tail_gfni::<true>(dst, src, top128, lo128, hi128)
        );
    }
}

// ---------------------------------------------------------------------------
// Generic one-byte fields, radix-2 and radix-4 (in-place and out-of-place)
// ---------------------------------------------------------------------------

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_forward_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    map: u64,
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
    if !low_tail.is_empty() {
        let m256 = _mm512_castsi512_si256(map);
        let m128 = _mm512_castsi512_si128(map);
        tail_lt64_radix2!(
            low_tail,
            high_tail,
            |l, h| gfni::byte_radix2_256_step::<false>(l, h, m256),
            |l, h| gfni::byte_radix2_tail_gfni::<false>(l, h, m128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_inverse_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    map: u64,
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
    if !low_tail.is_empty() {
        let m256 = _mm512_castsi512_si256(map);
        let m128 = _mm512_castsi512_si128(map);
        tail_lt64_radix2!(
            low_tail,
            high_tail,
            |l, h| gfni::byte_radix2_256_step::<true>(l, h, m256),
            |l, h| gfni::byte_radix2_tail_gfni::<true>(l, h, m128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: u64,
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
    if !dl_tail.is_empty() {
        let m256 = _mm512_castsi512_si256(map);
        let m128 = _mm512_castsi512_si128(map);
        tail_lt64_radix2_into!(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            |l, h| gfni::byte_radix2_256_step::<false>(l, h, m256),
            |dl, dh, sl, sh| gfni::byte_radix2_into_tail_gfni::<false>(dl, dh, sl, sh, m128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_fused_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    map: u64,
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
    if !dl_tail.is_empty() {
        let m256 = _mm512_castsi512_si256(map);
        let m128 = _mm512_castsi512_si128(map);
        tail_lt64_radix2_into!(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            |l, h| gfni::byte_radix2_256_step::<true>(l, h, m256),
            |dl, dh, sl, sh| gfni::byte_radix2_into_tail_gfni::<true>(dl, dh, sl, sh, m128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_forward_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    maps: [u64; 3],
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
    if !t0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4!(
            t0,
            t1,
            t2,
            t3,
            |a, b, c, d| gfni::byte_radix4_256_step::<false>(a, b, c, d, top256, lo256, hi256),
            |a, b, c, d| gfni::byte_radix4_tail_gfni::<false>(a, b, c, d, top128, lo128, hi128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_inverse_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    maps: [u64; 3],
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
    if !t0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4!(
            t0,
            t1,
            t2,
            t3,
            |a, b, c, d| gfni::byte_radix4_256_step::<true>(a, b, c, d, top256, lo256, hi256),
            |a, b, c, d| gfni::byte_radix4_tail_gfni::<true>(a, b, c, d, top128, lo128, hi128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    maps: [u64; 3],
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
    if !dt0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4_into!(
            dt0,
            dt1,
            dt2,
            dt3,
            st0,
            st1,
            st2,
            st3,
            |a, b, c, d| gfni::byte_radix4_256_step::<false>(a, b, c, d, top256, lo256, hi256),
            |dst, src| gfni::byte_radix4_into_tail_gfni::<false>(dst, src, top128, lo128, hi128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn byte_radix4_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    maps: [u64; 3],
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
    if !dt0.is_empty() {
        let (top256, lo256, hi256) = (
            _mm512_castsi512_si256(top),
            _mm512_castsi512_si256(lo),
            _mm512_castsi512_si256(hi),
        );
        let (top128, lo128, hi128) = (
            _mm512_castsi512_si128(top),
            _mm512_castsi512_si128(lo),
            _mm512_castsi512_si128(hi),
        );
        tail_lt64_radix4_into!(
            dt0,
            dt1,
            dt2,
            dt3,
            st0,
            st1,
            st2,
            st3,
            |a, b, c, d| gfni::byte_radix4_256_step::<true>(a, b, c, d, top256, lo256, hi256),
            |dst, src| gfni::byte_radix4_into_tail_gfni::<true>(dst, src, top128, lo128, hi128)
        );
    }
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
    if !low_tail.is_empty() {
        let (s256, c256, sw256) = (
            _mm512_castsi512_si256(same),
            _mm512_castsi512_si256(cross),
            _mm512_castsi512_si256(swap_mask),
        );
        let (s128, c128, sw128) = (
            _mm512_castsi512_si128(same),
            _mm512_castsi512_si128(cross),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix2!(
            low_tail,
            high_tail,
            |l, h| gfni::rijndael16_radix2_256_step::<false>(l, h, s256, c256, sw256),
            |l, h| gfni::rijndael16_radix2_tail_gfni::<false>(l, h, s128, c128, sw128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_avx512(
    _token: archmage::X64V4xToken,
    low: &mut [u8],
    high: &mut [u8],
    words: (i16, i16),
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
    if !low_tail.is_empty() {
        let (s256, c256, sw256) = (
            _mm512_castsi512_si256(same),
            _mm512_castsi512_si256(cross),
            _mm512_castsi512_si256(swap_mask),
        );
        let (s128, c128, sw128) = (
            _mm512_castsi512_si128(same),
            _mm512_castsi512_si128(cross),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix2!(
            low_tail,
            high_tail,
            |l, h| gfni::rijndael16_radix2_256_step::<true>(l, h, s256, c256, sw256),
            |l, h| gfni::rijndael16_radix2_tail_gfni::<true>(l, h, s128, c128, sw128)
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    words: (i16, i16),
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
    if !dl_tail.is_empty() {
        let (s256, c256, sw256) = (
            _mm512_castsi512_si256(same),
            _mm512_castsi512_si256(cross),
            _mm512_castsi512_si256(swap_mask),
        );
        let (s128, c128, sw128) = (
            _mm512_castsi512_si128(same),
            _mm512_castsi512_si128(cross),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix2_into!(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            |l, h| gfni::rijndael16_radix2_256_step::<false>(l, h, s256, c256, sw256),
            |dl, dh, sl, sh| gfni::rijndael16_radix2_into_tail_gfni::<false>(
                dl, dh, sl, sh, s128, c128, sw128
            )
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_fused_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    words: (i16, i16),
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
    if !dl_tail.is_empty() {
        let (s256, c256, sw256) = (
            _mm512_castsi512_si256(same),
            _mm512_castsi512_si256(cross),
            _mm512_castsi512_si256(swap_mask),
        );
        let (s128, c128, sw128) = (
            _mm512_castsi512_si128(same),
            _mm512_castsi512_si128(cross),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix2_into!(
            dl_tail,
            dh_tail,
            sl_tail,
            sh_tail,
            |l, h| gfni::rijndael16_radix2_256_step::<true>(l, h, s256, c256, sw256),
            |dl, dh, sl, sh| gfni::rijndael16_radix2_into_tail_gfni::<true>(
                dl, dh, sl, sh, s128, c128, sw128
            )
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_forward_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    factors: [(i16, i16); 3],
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
    if !t0.is_empty() {
        let (ts256, tc256, ls256, lc256, hs256, hc256, sw256) = (
            _mm512_castsi512_si256(ts),
            _mm512_castsi512_si256(tc),
            _mm512_castsi512_si256(ls),
            _mm512_castsi512_si256(lc),
            _mm512_castsi512_si256(hs),
            _mm512_castsi512_si256(hc),
            _mm512_castsi512_si256(swap_mask),
        );
        let (ts128, tc128, ls128, lc128, hs128, hc128, sw128) = (
            _mm512_castsi512_si128(ts),
            _mm512_castsi512_si128(tc),
            _mm512_castsi512_si128(ls),
            _mm512_castsi512_si128(lc),
            _mm512_castsi512_si128(hs),
            _mm512_castsi512_si128(hc),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix4!(
            t0,
            t1,
            t2,
            t3,
            |a, b, c, d| gfni::rijndael16_radix4_256_step::<false>(
                a, b, c, d, ts256, tc256, ls256, lc256, hs256, hc256, sw256
            ),
            |a, b, c, d| gfni::rijndael16_radix4_tail_gfni::<false>(
                a, b, c, d, ts128, tc128, ls128, lc128, hs128, hc128, sw128
            )
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_inverse_avx512(
    _token: archmage::X64V4xToken,
    q0: &mut [u8],
    q1: &mut [u8],
    q2: &mut [u8],
    q3: &mut [u8],
    factors: [(i16, i16); 3],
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
    if !t0.is_empty() {
        let (ts256, tc256, ls256, lc256, hs256, hc256, sw256) = (
            _mm512_castsi512_si256(ts),
            _mm512_castsi512_si256(tc),
            _mm512_castsi512_si256(ls),
            _mm512_castsi512_si256(lc),
            _mm512_castsi512_si256(hs),
            _mm512_castsi512_si256(hc),
            _mm512_castsi512_si256(swap_mask),
        );
        let (ts128, tc128, ls128, lc128, hs128, hc128, sw128) = (
            _mm512_castsi512_si128(ts),
            _mm512_castsi512_si128(tc),
            _mm512_castsi512_si128(ls),
            _mm512_castsi512_si128(lc),
            _mm512_castsi512_si128(hs),
            _mm512_castsi512_si128(hc),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix4!(
            t0,
            t1,
            t2,
            t3,
            |a, b, c, d| gfni::rijndael16_radix4_256_step::<true>(
                a, b, c, d, ts256, tc256, ls256, lc256, hs256, hc256, sw256
            ),
            |a, b, c, d| gfni::rijndael16_radix4_tail_gfni::<true>(
                a, b, c, d, ts128, tc128, ls128, lc128, hs128, hc128, sw128
            )
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_forward_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    factors: [(i16, i16); 3],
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
    if !dt0.is_empty() {
        let (ts256, tc256, ls256, lc256, hs256, hc256, sw256) = (
            _mm512_castsi512_si256(ts),
            _mm512_castsi512_si256(tc),
            _mm512_castsi512_si256(ls),
            _mm512_castsi512_si256(lc),
            _mm512_castsi512_si256(hs),
            _mm512_castsi512_si256(hc),
            _mm512_castsi512_si256(swap_mask),
        );
        let (ts128, tc128, ls128, lc128, hs128, hc128, sw128) = (
            _mm512_castsi512_si128(ts),
            _mm512_castsi512_si128(tc),
            _mm512_castsi512_si128(ls),
            _mm512_castsi512_si128(lc),
            _mm512_castsi512_si128(hs),
            _mm512_castsi512_si128(hc),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix4_into!(
            dt0,
            dt1,
            dt2,
            dt3,
            st0,
            st1,
            st2,
            st3,
            |a, b, c, d| gfni::rijndael16_radix4_256_step::<false>(
                a, b, c, d, ts256, tc256, ls256, lc256, hs256, hc256, sw256
            ),
            |dst, src| gfni::rijndael16_radix4_into_tail_gfni::<false>(
                dst, src, ts128, tc128, ls128, lc128, hs128, hc128, sw128
            )
        );
    }
}

#[allow(clippy::used_underscore_binding)]
#[archmage::attune(wrap, import_intrinsics)]
pub(super) fn rijndael16_radix4_inverse_into_avx512(
    _token: archmage::X64V4xToken,
    dst: [&mut [u8]; 4],
    src: [&[u8]; 4],
    factors: [(i16, i16); 3],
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
    if !dt0.is_empty() {
        let (ts256, tc256, ls256, lc256, hs256, hc256, sw256) = (
            _mm512_castsi512_si256(ts),
            _mm512_castsi512_si256(tc),
            _mm512_castsi512_si256(ls),
            _mm512_castsi512_si256(lc),
            _mm512_castsi512_si256(hs),
            _mm512_castsi512_si256(hc),
            _mm512_castsi512_si256(swap_mask),
        );
        let (ts128, tc128, ls128, lc128, hs128, hc128, sw128) = (
            _mm512_castsi512_si128(ts),
            _mm512_castsi512_si128(tc),
            _mm512_castsi512_si128(ls),
            _mm512_castsi512_si128(lc),
            _mm512_castsi512_si128(hs),
            _mm512_castsi512_si128(hc),
            _mm512_castsi512_si128(swap_mask),
        );
        tail_lt64_radix4_into!(
            dt0,
            dt1,
            dt2,
            dt3,
            st0,
            st1,
            st2,
            st3,
            |a, b, c, d| gfni::rijndael16_radix4_256_step::<true>(
                a, b, c, d, ts256, tc256, ls256, lc256, hs256, hc256, sw256
            ),
            |dst, src| gfni::rijndael16_radix4_into_tail_gfni::<true>(
                dst, src, ts128, tc128, ls128, lc128, hs128, hc128, sw128
            )
        );
    }
}
