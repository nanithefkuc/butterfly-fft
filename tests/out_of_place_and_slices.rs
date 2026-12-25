//! Behavioral and contract tests for out-of-place and slice-of-slices
//! additive transforms.

mod common;

use butterfly_fft::transform::TransformPlan;
use common::{Gf8B, Gf8D, Gf16};
use fgf::binary::{BinaryField, Polynomial, Rijndael32};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};

type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;
type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;

fn make_bytes(seed: u8, len: usize) -> Vec<u8> {
    let mut out = Vec::with_capacity(len);
    let mut x = seed;
    for _ in 0..len {
        out.push(x);
        x = x.wrapping_mul(37).wrapping_add(0x5b);
    }
    out
}

fn check_field_plan<F: BinaryField + FieldBuffer>(plan: &TransformPlan<F>, row_lens: &[usize]) {
    let size = plan.size();
    for &row_len in row_lens {
        let input = make_bytes((size as u8).wrapping_add(row_len as u8), size * row_len);

        // Reference in-place forward and inverse.
        let mut expected_fwd = input.clone();
        plan.forward_bytes(&mut expected_fwd, row_len);
        let mut expected_inv = input.clone();
        plan.inverse_bytes(&mut expected_inv, row_len);

        // Contiguous out-of-place forward & inverse.
        let mut dst_fwd = vec![0xAA; input.len()];
        plan.forward_bytes_into(&mut dst_fwd, &input, row_len);
        assert_eq!(dst_fwd, expected_fwd);

        let mut dst_inv = vec![0x55; input.len()];
        plan.inverse_bytes_into(&mut dst_inv, &input, row_len);
        assert_eq!(dst_inv, expected_inv);

        // Round-trip out-of-place.
        let mut roundtrip = vec![0xCC; input.len()];
        plan.inverse_bytes_into(&mut roundtrip, &dst_fwd, row_len);
        let mut canonical_in = input.clone();
        if F::DEGREE < F::STORAGE_BITS {
            fgf::ops::canonicalize_assign::<F>(&mut canonical_in);
        }
        assert_eq!(roundtrip, canonical_in);

        // Slice-of-slices in-place forward & inverse.
        let mut slice_bufs_fwd: Vec<Vec<u8>> =
            input.chunks_exact(row_len).map(|c| c.to_vec()).collect();
        let mut slice_refs_fwd: Vec<&mut [u8]> =
            slice_bufs_fwd.iter_mut().map(Vec::as_mut_slice).collect();
        plan.forward_byte_slices(&mut slice_refs_fwd);
        let flat_fwd: Vec<u8> = slice_bufs_fwd.iter().flatten().copied().collect();
        assert_eq!(flat_fwd, expected_fwd);

        let mut slice_bufs_inv: Vec<Vec<u8>> =
            input.chunks_exact(row_len).map(|c| c.to_vec()).collect();
        let mut slice_refs_inv: Vec<&mut [u8]> =
            slice_bufs_inv.iter_mut().map(Vec::as_mut_slice).collect();
        plan.inverse_byte_slices(&mut slice_refs_inv);
        let flat_inv: Vec<u8> = slice_bufs_inv.iter().flatten().copied().collect();
        assert_eq!(flat_inv, expected_inv);

        // Slice-of-slices out-of-place forward & inverse.
        let src_slices: Vec<&[u8]> = input.chunks_exact(row_len).collect();
        let mut dst_slice_bufs_fwd: Vec<Vec<u8>> = vec![vec![0xDD; row_len]; size];
        let mut dst_slice_refs_fwd: Vec<&mut [u8]> = dst_slice_bufs_fwd
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect();
        plan.forward_byte_slices_into(&mut dst_slice_refs_fwd, &src_slices);
        let flat_into_fwd: Vec<u8> = dst_slice_bufs_fwd.iter().flatten().copied().collect();
        assert_eq!(flat_into_fwd, expected_fwd);

        let mut dst_slice_bufs_inv: Vec<Vec<u8>> = vec![vec![0xEE; row_len]; size];
        let mut dst_slice_refs_inv: Vec<&mut [u8]> = dst_slice_bufs_inv
            .iter_mut()
            .map(Vec::as_mut_slice)
            .collect();
        plan.inverse_byte_slices_into(&mut dst_slice_refs_inv, &src_slices);
        let flat_into_inv: Vec<u8> = dst_slice_bufs_inv.iter().flatten().copied().collect();
        assert_eq!(flat_into_inv, expected_inv);

        // Slice-of-slices range forward across representative ranges.
        let ranges = [
            0..0,
            0..size,
            0..1,
            size - 1..size,
            0..(size / 2).max(1),
            (size / 4)..(size * 3 / 4).max((size / 4) + 1).min(size),
        ];
        for range in ranges {
            let mut range_bufs: Vec<Vec<u8>> =
                input.chunks_exact(row_len).map(|c| c.to_vec()).collect();
            let mut range_refs: Vec<&mut [u8]> =
                range_bufs.iter_mut().map(Vec::as_mut_slice).collect();
            plan.forward_byte_slices_range(&mut range_refs, range.clone());
            for row in range {
                assert_eq!(
                    range_bufs[row].as_slice(),
                    &expected_fwd[row * row_len..(row + 1) * row_len],
                );
            }
        }
    }
}

#[test]
fn out_of_place_and_slices_match_in_place_across_fields_and_sizes() {
    for log_size in 0..=5 {
        let size = 1usize << log_size;
        check_field_plan(
            &TransformPlan::<Gf8B>::new(size),
            &[1, 16, 31, 32, 33, 56, 63, 70, 1400],
        );
        check_field_plan(
            &TransformPlan::<Gf8D>::new(size),
            &[1, 16, 31, 32, 33, 56, 63, 70, 1400],
        );
        check_field_plan(
            &TransformPlan::<Gf16>::new(size),
            &[2, 16, 30, 32, 34, 56, 62, 70, 1400],
        );
        check_field_plan(&TransformPlan::<Gf32>::new(size), &[4, 16, 36, 56, 1400]);
    }
    // Shifted coset plans (non-trivial factors everywhere including root).
    for log_size in 1..=4 {
        let size = 1usize << log_size;
        let shift8 = Elem::<Gf8B>::from_index(0xA5).unwrap();
        check_field_plan(
            &TransformPlan::<Gf8B>::new_shifted(size, shift8),
            &[1, 17, 32, 56, 63, 65, 1400],
        );
        let shift16 = Elem::<Gf16>::from_index(0x1357).unwrap();
        check_field_plan(
            &TransformPlan::<Gf16>::new_shifted(size, shift16),
            &[2, 32, 56, 62, 66, 1400],
        );
    }
    // Padded binary field (noncanonical top bits in input).
    for log_size in 0..=3 {
        let size = 1usize << log_size;
        check_field_plan(&TransformPlan::<Gf4>::new(size), &[1, 7, 16]);
    }
}

#[test]
fn validation_failures_preserve_destinations() {
    let plan = TransformPlan::<Gf16>::new(4);

    // Wrong dst length in forward_bytes_into.
    let src = vec![0x11u8; 4 * 4];
    let mut dst = vec![0x99u8; 4 * 4 - 2];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        plan.forward_bytes_into(&mut dst, &src, 4);
    }));
    assert!(res.is_err());
    assert!(dst.iter().all(|&b| b == 0x99));

    // Ragged row lengths in forward_byte_slices.
    let mut r0 = vec![0x22u8; 4];
    let mut r1 = vec![0x22u8; 6];
    let mut r2 = vec![0x22u8; 4];
    let mut r3 = vec![0x22u8; 4];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut refs: [&mut [u8]; 4] = [&mut r0, &mut r1, &mut r2, &mut r3];
        plan.forward_byte_slices(&mut refs);
    }));
    assert!(res.is_err());
    assert!(r0.iter().all(|&b| b == 0x22));

    // Wrong source row count in inverse_byte_slices_into.
    let mut d0 = vec![0x33u8; 4];
    let mut d1 = vec![0x33u8; 4];
    let mut d2 = vec![0x33u8; 4];
    let mut d3 = vec![0x33u8; 4];
    let s0 = vec![0x44u8; 4];
    let s1 = vec![0x44u8; 4];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut drefs: [&mut [u8]; 4] = [&mut d0, &mut d1, &mut d2, &mut d3];
        let srefs: [&[u8]; 2] = [&s0, &s1];
        plan.inverse_byte_slices_into(&mut drefs, &srefs);
    }));
    assert!(res.is_err());
    assert!(d0.iter().all(|&b| b == 0x33));

    // Invalid range in forward_byte_slices_range.
    let mut r0 = vec![0x55u8; 4];
    let mut r1 = vec![0x55u8; 4];
    let mut r2 = vec![0x55u8; 4];
    let mut r3 = vec![0x55u8; 4];
    let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
        let mut refs: [&mut [u8]; 4] = [&mut r0, &mut r1, &mut r2, &mut r3];
        plan.forward_byte_slices_range(&mut refs, 2..5);
    }));
    assert!(res.is_err());
    assert!(r0.iter().all(|&b| b == 0x55));
}
