//! Column-blocked additive walk: strip-boundary and production-path checks.
//!
//! The blocked walk gathers one column strip — every row's strip at a column
//! offset, packed contiguously — transforms it with the ordinary walkers, and
//! scatters it back. The strip-boundary tests force widths that straddle the
//! element width and the 32-byte SIMD lane, as a single strip and as several
//! strips plus a partial tail, and check the gathered-strip forward transform
//! against Horner evaluation. The production test exercises
//! `forward_bytes`/`inverse_bytes` end to end over long rows.

mod common;

use butterfly_fft::transform::TransformPlan;
use common::{Gf16, Rng};
use fgf::FieldBuffer;

#[cfg(feature = "internals")]
use butterfly_fft::basis::{conversion_scratch_elements, monomial_to_novel_bytes_scratch};
#[cfg(feature = "internals")]
use butterfly_fft::internals::{
    afft_forward_bytes_blocked_strip, afft_inverse_bytes_blocked_strip,
};
#[cfg(feature = "internals")]
use common::{Gf8B, horner};
#[cfg(feature = "internals")]
use fgf::Elem;
#[cfg(feature = "internals")]
use fgf::binary::BinaryField;

/// Production forward/inverse round trip over rows long enough for the
/// column-blocked walk to apply.
///
/// Each geometry keeps `size * row_len` far above the L1 scratch budget and
/// makes `row_len` a non-multiple of the strip width, so the walk runs several
/// strips and a partial trailing strip. Gf16 lanes are whole bytes, so
/// canonical coefficients round trip byte-exactly.
#[test]
fn production_roundtrip_long_rows() {
    let geometries = [
        (32usize, 8_194usize),
        (64, 4_098),
        (128, 2_050),
        (256, 1_026),
    ];
    for (index, &(size, row_len)) in geometries.iter().enumerate() {
        let plan = TransformPlan::<Gf16>::new(size);
        let mut rng = Rng::new(0x00c0_ffee_0000_0000 + index as u64);
        let lanes = row_len / Gf16::BYTES;
        let mut rows = vec![0u8; size * row_len];
        for point in 0..size {
            for lane in 0..lanes {
                let at = point * row_len + lane * Gf16::BYTES;
                <Gf16 as FieldBuffer>::encode(&mut rows[at..at + Gf16::BYTES], rng.elem::<Gf16>());
            }
        }
        let original = rows.clone();
        plan.forward_bytes(&mut rows, row_len);
        plan.inverse_bytes(&mut rows, row_len);
        assert_eq!(
            rows, original,
            "Gf16 size {size} row_len {row_len} round trip"
        );
    }
}

/// Forward the column-blocked walk at a forced strip width against Horner,
/// then round trip it back to the novel-basis coefficients.
#[cfg(feature = "internals")]
fn check_blocked<F: BinaryField + FieldBuffer>(
    size: usize,
    row_len: usize,
    strip_width: usize,
    seed: u64,
) {
    assert!(row_len >= strip_width, "row_len must cover one strip");
    assert_eq!(row_len % F::BYTES, 0, "row_len must be whole elements");
    assert_eq!(
        strip_width % F::BYTES,
        0,
        "strip width must be whole elements"
    );

    let plan = TransformPlan::<F>::new(size);
    let mut rng = Rng::new(seed);
    let lanes = row_len / F::BYTES;
    let monomial: Vec<Vec<Elem<F>>> = (0..lanes).map(|_| rng.elems::<F>(size)).collect();

    let mut rows = vec![0u8; size * row_len];
    for (point, row) in rows.chunks_exact_mut(row_len).enumerate() {
        for (lane, element) in row.chunks_exact_mut(F::BYTES).enumerate() {
            F::encode(element, monomial[lane][point]);
        }
    }

    let mut conversion = vec![0u8; conversion_scratch_elements(size) * row_len];
    monomial_to_novel_bytes_scratch(&mut rows, row_len, &plan, &mut conversion);
    let novel = rows.clone();

    let mut scratch = vec![0u8; size * strip_width];
    afft_forward_bytes_blocked_strip(&mut rows, row_len, &plan, strip_width, &mut scratch);
    for (point, row) in rows.chunks_exact(row_len).enumerate() {
        for (lane, element) in row.chunks_exact(F::BYTES).enumerate() {
            assert_eq!(
                F::decode(element),
                horner(&monomial[lane], plan.point_element(point)),
                "{} size {size} row_len {row_len} strip {strip_width} lane {lane} point {point}",
                F::NAME,
            );
        }
    }

    afft_inverse_bytes_blocked_strip(&mut rows, row_len, &plan, strip_width, &mut scratch);
    assert_eq!(
        rows,
        novel,
        "{} size {size} row_len {row_len} strip {strip_width} round trip",
        F::NAME,
    );
}

/// Strip widths straddling the element width and the 32-byte SIMD lane, each
/// as one strip and as two strips plus a one-element tail. Gf16 carries
/// two-byte elements, Gf8B one-byte elements.
#[cfg(feature = "internals")]
#[test]
fn blocked_walk_matches_horner_at_strip_boundaries() {
    for &strip_width in &[2usize, 4, 16, 30, 32, 34, 64, 130] {
        check_blocked::<Gf16>(32, strip_width, strip_width, 0x1000 + strip_width as u64);
        check_blocked::<Gf16>(
            32,
            strip_width * 2 + Gf16::BYTES,
            strip_width,
            0x2000 + strip_width as u64,
        );
    }
    for &strip_width in &[1usize, 2, 16, 31, 32, 33, 64, 129] {
        check_blocked::<Gf8B>(32, strip_width, strip_width, 0x3000 + strip_width as u64);
        check_blocked::<Gf8B>(
            32,
            strip_width * 2 + Gf8B::BYTES,
            strip_width,
            0x4000 + strip_width as u64,
        );
    }
    // The fused base-case dimension and one size above it.
    check_blocked::<Gf16>(8, 66, 32, 0x5001);
    check_blocked::<Gf16>(64, 130, 64, 0x5002);
}
