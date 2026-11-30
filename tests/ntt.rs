//! Multiplicative-transform acceptance: convention, inversion, lane
//! independence, noncanonical ingress, and rejected geometry.
//!
//! Ground truth for the forward direction is an independent `O(n²)` direct
//! DFT written in scalar [`fgf::FieldElem`] arithmetic from the plan's own
//! [`NttPlan::root`]. A round trip alone cannot pin the ordering or the sign
//! convention — bit-reversed output and `ω^-1` both round-trip — so the
//! direct comparison is the load-bearing check here.
//!
//! The crate is `no_std` without default features, so nothing here may reach
//! a `std`-only API: the rejection checks use `core`-free panics only where
//! the harness already links `std` (integration tests always do), and no
//! `std`-gated crate API is called.

use std::panic::{AssertUnwindSafe, catch_unwind};

use butterfly_fft::ntt::{NttPlan, NttScratch};
use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::{Extension, QuadMersenne31};
use fgf::prime::{Goldilocks, Mersenne31};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField, HasGenerator};

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
/// A prime field with no `HasGenerator` implementation, so only
/// [`NttPlan::with_root`] can build a plan over it.
type Prime998 = FiniteField<998_244_353, 1>;

/// Deterministic xorshift, as in this crate's other test suites.
struct Rng(u64);

impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A canonical element: raw bytes are reduced through `add(ZERO)`.
    fn elem<F: FieldBuffer>(&mut self) -> Elem<F> {
        F::decode(&self.next_u64().to_le_bytes()[..F::BYTES]).add(Elem::<F>::ZERO)
    }

    fn elems<F: FieldBuffer>(&mut self, count: usize) -> Vec<Elem<F>> {
        (0..count).map(|_| self.elem::<F>()).collect()
    }
}

// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks_mut`.
#[allow(clippy::chunks_exact_to_as_chunks)]
fn pack<F: FieldBuffer>(values: &[Elem<F>]) -> Vec<u8> {
    let mut bytes = vec![0u8; values.len() * F::BYTES];
    for (slot, &value) in bytes.chunks_exact_mut(F::BYTES).zip(values) {
        F::encode(slot, value);
    }
    bytes
}

// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks`.
#[allow(clippy::chunks_exact_to_as_chunks)]
fn unpack<F: FieldBuffer>(bytes: &[u8]) -> Vec<Elem<F>> {
    bytes.chunks_exact(F::BYTES).map(F::decode).collect()
}

/// Independent direct transform: `Y[k] = Σ_j x[j] · root^(j·k)`.
fn direct_dft<F: FieldBuffer>(input: &[Elem<F>], root: Elem<F>) -> Vec<Elem<F>> {
    let size = input.len();
    (0..size)
        .map(|k| {
            let mut total = Elem::<F>::ZERO;
            for (j, &value) in input.iter().enumerate() {
                let exponent = (j * k) % size;
                total = total.add(value.mul(root.pow(u128::from(exponent as u64))));
            }
            total
        })
        .collect()
}

/// Assert that a caught panic's message contains `fragment` (S2).
fn assert_panic_contains(payload: &Box<dyn std::any::Any + Send>, fragment: &str) {
    let message = payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .expect("panic payload must be a string");
    assert!(
        message.contains(fragment),
        "panic message {message:?} does not contain {fragment:?}"
    );
}

/// Forward matches the direct DFT, and the inverse restores the input.
fn check_size<F: FieldBuffer + HasGenerator>(size: usize, seed: u64) {
    let plan = NttPlan::<F>::new(size);
    assert_eq!(plan.size(), size);

    let mut rng = Rng(seed);
    let input = rng.elems::<F>(size);
    let expected = direct_dft::<F>(&input, plan.root());

    let mut rows = pack::<F>(&input);
    let mut scratch = plan.scratch(F::BYTES);
    plan.forward_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
    assert_eq!(
        unpack::<F>(&rows),
        expected,
        "{} size {size}: forward output disagrees with the direct DFT",
        F::NAME
    );

    plan.inverse_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
    assert_eq!(
        unpack::<F>(&rows),
        input,
        "{} size {size}: inverse did not restore the input",
        F::NAME
    );
}

/// Three lanes per row transform independently and agree with three
/// separate single-lane transforms.
fn check_lanes<F: FieldBuffer + HasGenerator>(size: usize, seed: u64) {
    check_lanes_width::<F>(size, seed, 3);
}

fn check_lanes_width<F: FieldBuffer + HasGenerator>(size: usize, seed: u64, lanes_count: usize) {
    let mut rng = Rng(seed);
    let lanes: Vec<Vec<Elem<F>>> = (0..lanes_count).map(|_| rng.elems::<F>(size)).collect();

    let row_len = lanes_count * F::BYTES;
    let plan = NttPlan::<F>::new(size);
    let mut rows = vec![0u8; size * row_len];
    for point in 0..size {
        for (lane, values) in lanes.iter().enumerate() {
            let at = point * row_len + lane * F::BYTES;
            F::encode(&mut rows[at..at + F::BYTES], values[point]);
        }
    }

    let mut scratch = plan.scratch(row_len);
    plan.forward_bytes_scratch(&mut rows, row_len, &mut scratch);

    for (lane, values) in lanes.iter().enumerate() {
        let mut single = pack::<F>(values);
        let mut narrow = plan.scratch(F::BYTES);
        plan.forward_bytes_scratch(&mut single, F::BYTES, &mut narrow);
        let expected = unpack::<F>(&single);
        let got: Vec<Elem<F>> = (0..size)
            .map(|point| {
                let at = point * row_len + lane * F::BYTES;
                F::decode(&rows[at..at + F::BYTES])
            })
            .collect();
        assert_eq!(got, expected, "{} lane {lane} size {size}", F::NAME);
    }

    plan.inverse_bytes_scratch(&mut rows, row_len, &mut scratch);
    for point in 0..size {
        for (lane, values) in lanes.iter().enumerate() {
            let at = point * row_len + lane * F::BYTES;
            assert_eq!(F::decode(&rows[at..at + F::BYTES]), values[point]);
        }
    }
}

fn forward_of<F: FieldBuffer + HasGenerator>(plan: &NttPlan<F>, raw: &[u8]) -> Vec<Elem<F>> {
    let mut rows = raw.to_vec();
    let mut scratch = plan.scratch(F::BYTES);
    plan.forward_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
    unpack::<F>(&rows)
}

/// Acceptance sizes: the 256-point direct DFT is quadratic and stays out
/// of the miri run, which checks the same contracts at small sizes.
fn sizes() -> &'static [usize] {
    if cfg!(miri) {
        &[1, 2, 4, 8, 32]
    } else {
        &[1, 2, 4, 8, 32, 256]
    }
}

#[test]
fn goldilocks_forward_matches_direct_dft() {
    for &size in sizes() {
        check_size::<Goldilocks>(size, 0x1234_5678_9abc_def1);
    }
}

#[test]
fn quad_mersenne31_forward_matches_direct_dft() {
    for &size in sizes() {
        check_size::<QuadMersenne31>(size, 0x0f0f_1e2d_3c4b_5a69);
    }
}

#[test]
fn goldilocks_lanes_are_independent() {
    for &size in sizes() {
        check_lanes::<Goldilocks>(size, 0xdead_beef_cafe_0001);
    }
}

#[test]
fn quad_mersenne31_lanes_are_independent() {
    for &size in sizes() {
        check_lanes::<QuadMersenne31>(size, 0x0bad_c0de_1357_9bdf);
    }
}

#[test]
fn quad_mersenne31_wide_rows_match_single_lane_transforms() {
    for lanes in [4usize, 16] {
        check_lanes_width::<QuadMersenne31>(32, 0x0def_ec7a_0000_0000 + lanes as u64, lanes);
    }
}

/// Goldilocks rows wider than the packed boundary, including a partial
/// vector tail, agree with the independent direct DFT at one small size and
/// invert exactly.
#[test]
fn goldilocks_wide_rows_match_direct_dft_and_invert() {
    const SIZE: usize = 32;
    const LANES: usize = 17;
    let element = <Goldilocks as FieldBuffer>::BYTES;
    let row_len = LANES * element;
    let plan = NttPlan::<Goldilocks>::new(SIZE);
    let mut rng = Rng(0x0055_aa55_1234_5670);
    let lanes: Vec<Vec<Elem<Goldilocks>>> = (0..LANES).map(|_| rng.elems(SIZE)).collect();

    let mut rows = vec![0u8; SIZE * row_len];
    for point in 0..SIZE {
        for (lane, values) in lanes.iter().enumerate() {
            let at = point * row_len + lane * element;
            <Goldilocks as FieldBuffer>::encode(&mut rows[at..at + element], values[point]);
        }
    }
    let pristine = rows.clone();
    let mut scratch = plan.scratch(row_len);

    plan.forward_bytes_scratch(&mut rows, row_len, &mut scratch);
    for (lane, values) in lanes.iter().enumerate() {
        let expected = direct_dft::<Goldilocks>(values, plan.root());
        for (point, want) in expected.iter().enumerate() {
            let at = point * row_len + lane * element;
            let want_bytes = want.to_raw().to_le_bytes();
            assert_eq!(
                &rows[at..at + element],
                &want_bytes[..element],
                "Goldilocks wide lane {lane} point {point} disagrees with the direct DFT"
            );
        }
    }

    plan.inverse_bytes_scratch(&mut rows, row_len, &mut scratch);
    assert_eq!(
        rows, pristine,
        "Goldilocks wide inverse did not restore the input"
    );
}

#[test]
fn goldilocks_noncanonical_input_matches_canonical() {
    let plan = NttPlan::<Goldilocks>::new(8);
    // `Elem::from_raw` canonicalizes, so the noncanonical lanes are built
    // as raw little-endian bytes: `p`, `p + 1`, `p + 5`, `u64::MAX`.
    let modulus = 0xFFFF_FFFF_0000_0001u64;
    let raw_words = [
        modulus,
        modulus + 1,
        modulus + 5,
        u64::MAX,
        0,
        3,
        modulus,
        modulus + 2,
    ];
    let raw: Vec<u8> = raw_words
        .iter()
        .flat_map(|&word| word.to_le_bytes())
        .collect();
    let canonical_words: Vec<u64> = raw_words
        .iter()
        .map(|&word| Elem::<Goldilocks>::from_raw(word).to_raw())
        .collect();
    let canonical: Vec<u8> = canonical_words
        .iter()
        .flat_map(|&word| word.to_le_bytes())
        .collect();
    assert_ne!(raw, canonical, "fixture must actually be noncanonical");

    assert_eq!(forward_of(&plan, &raw), forward_of(&plan, &canonical));
}

#[test]
fn quad_mersenne31_noncanonical_input_matches_canonical() {
    let plan = NttPlan::<QuadMersenne31>::new(8);
    // `p = 2^31 - 1`; each lane is two little-endian `u32` components.
    let modulus = 0x7FFF_FFFFu32;
    let raw_components = [
        [modulus, modulus],
        [modulus, 4],
        [7, modulus],
        [u32::MAX, u32::MAX],
        [0, 0],
        [modulus, 1],
        [2, 3],
        [modulus, modulus],
    ];
    let raw: Vec<u8> = raw_components
        .iter()
        .flat_map(|&[low, high]| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
        .collect();
    let canonical_words: Vec<[u32; 2]> = raw_components
        .iter()
        .map(|&[low, high]| Elem::<QuadMersenne31>::from_raw([low, high]).to_raw())
        .collect();
    let canonical: Vec<u8> = canonical_words
        .iter()
        .flat_map(|&[low, high]| low.to_le_bytes().into_iter().chain(high.to_le_bytes()))
        .collect();
    assert_ne!(raw, canonical, "fixture must actually be noncanonical");

    assert_eq!(forward_of(&plan, &raw), forward_of(&plan, &canonical));
}

#[test]
fn invalid_sizes_are_rejected() {
    for size in [3usize, 0] {
        let panic =
            catch_unwind(|| NttPlan::<Goldilocks>::new(size)).expect_err("invalid size must panic");
        assert_panic_contains(&panic, "invalid transform size");
    }
    let panic =
        catch_unwind(|| NttPlan::<QuadMersenne31>::new(3)).expect_err("invalid size must panic");
    assert_panic_contains(&panic, "invalid transform size");
}

#[test]
fn oversized_domain_is_rejected() {
    let size = 1usize << 21;
    let panic =
        catch_unwind(|| NttPlan::<Goldilocks>::new(size)).expect_err("oversized domain must panic");
    assert_panic_contains(&panic, "exceeds the maximum");
}

/// `|F| - 1` is odd for the binary fields and `2·(2^30 - 1)` for base
/// Mersenne31, so their radix-two cap is below four; all three still accept
/// the identity transform.
#[test]
fn fields_without_a_domain_reject_size_four() {
    fn reject<F: FieldBuffer + HasGenerator>() {
        let panic = catch_unwind(|| NttPlan::<F>::new(4))
            .expect_err("size four must exceed the field's radix-two domain");
        assert_panic_contains(&panic, "exceeds the maximum");
    }
    reject::<Gf8B>();
    reject::<Gf16>();
    reject::<Mersenne31>();
}

#[test]
fn size_one_is_the_identity_everywhere() {
    fn identity<F: FieldBuffer + HasGenerator>(seed: u64) {
        let plan = NttPlan::<F>::new(1);
        assert_eq!(plan.size(), 1);
        let mut rng = Rng(seed);
        let input = rng.elems::<F>(1);
        let mut rows = pack::<F>(&input);
        let mut scratch = plan.scratch(F::BYTES);
        plan.forward_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
        assert_eq!(unpack::<F>(&rows), input, "{} forward", F::NAME);
        plan.inverse_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
        assert_eq!(unpack::<F>(&rows), input, "{} inverse", F::NAME);
    }
    identity::<Gf8B>(0x9e37_79b9_7f4a_7c15);
    identity::<Gf16>(0x517c_c1b7_2722_0a95);
    identity::<Mersenne31>(0x2545_f491_4f6c_dd1d);
    identity::<Goldilocks>(0x1405_7b7e_f767_814f);
    identity::<QuadMersenne31>(0x0123_4567_89ab_cdef);
}

/// Mersenne31 is the boundary case: `p - 1 = 2·(2^30 - 1)`, so size two is
/// the only nontrivial radix-two domain it has.
#[test]
fn mersenne31_admits_only_size_two() {
    check_size::<Mersenne31>(2, 0x3141_5926_5358_9793);
    let panic = catch_unwind(|| NttPlan::<Mersenne31>::new(8))
        .expect_err("size eight must exceed Mersenne31's radix-two domain");
    assert_panic_contains(&panic, "exceeds the maximum");
}

/// `NttPlan::with_root` builds a plan over any `FieldBuffer`, including a
/// prime field with no `HasGenerator` implementation, from an explicit
/// primitive root.
#[test]
fn with_root_matches_direct_dft_and_roundtrips() {
    for &size in sizes() {
        let root = Elem::<Prime998>::from_raw(3u64)
            .pow((Prime998::ORDER - 1) / u128::try_from(size).expect("size fits u128"));
        let plan = NttPlan::<Prime998>::with_root(size, root).expect("primitive root");
        assert_eq!(plan.size(), size);
        assert_eq!(plan.root(), root);

        let mut rng = Rng(0x0bad_c0de_dead_0000 + size as u64);
        let input = rng.elems::<Prime998>(size);
        let expected = direct_dft::<Prime998>(&input, root);

        let mut rows = pack::<Prime998>(&input);
        let mut scratch = plan.scratch(<Prime998 as FieldBuffer>::BYTES);
        plan.forward_bytes_scratch(&mut rows, <Prime998 as FieldBuffer>::BYTES, &mut scratch);
        assert_eq!(
            unpack::<Prime998>(&rows),
            expected,
            "Prime998 size {size}: forward disagrees with the direct DFT"
        );

        plan.inverse_bytes_scratch(&mut rows, <Prime998 as FieldBuffer>::BYTES, &mut scratch);
        assert_eq!(
            unpack::<Prime998>(&rows),
            input,
            "Prime998 size {size}: inverse did not restore the input"
        );
    }
}

/// `with_root` accepts only a primitive `size`-th root: `size == 1` takes
/// `ONE` alone, and a non-primitive root is `InvalidRootError`.
#[test]
fn with_root_rejects_non_primitive_roots() {
    // `3^((p-1)/2) = -1` has order two, not four.
    let order_two = Elem::<Prime998>::from_raw(3u64).pow((Prime998::ORDER - 1) / 2);
    assert!(
        NttPlan::<Prime998>::with_root(4, order_two).is_err(),
        "an element of order two is not a primitive fourth root"
    );

    // Size one accepts ONE and rejects everything else.
    assert!(NttPlan::<Prime998>::with_root(1, Elem::<Prime998>::ONE).is_ok());
    assert!(
        NttPlan::<Prime998>::with_root(1, Elem::<Prime998>::from_raw(2u64)).is_err(),
        "size one must reject a non-ONE root"
    );

    // A zero root is never primitive.
    assert!(
        NttPlan::<Prime998>::with_root(2, Elem::<Prime998>::ZERO).is_err(),
        "zero is never a primitive root"
    );
}

/// `with_root` still validates the size before the root.
#[test]
fn with_root_rejects_invalid_sizes() {
    for size in [3usize, 0] {
        let panic = catch_unwind(|| NttPlan::<Prime998>::with_root(size, Elem::<Prime998>::ONE))
            .expect_err("invalid size must panic");
        assert_panic_contains(&panic, "invalid transform size");
    }
}

#[test]
fn validation_errors_leave_the_destination_untouched() {
    let plan = NttPlan::<Goldilocks>::new(4);
    let element = <Goldilocks as FieldBuffer>::BYTES;
    let row_len = 2 * element;
    let mut scratch = plan.scratch(row_len);

    let mut rng = Rng(0x7f4a_7c15_9e37_79b9);
    let input = rng.elems::<Goldilocks>(8);
    let pristine = pack::<Goldilocks>(&input);

    // Wrong buffer length.
    let mut rows = pristine.clone();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_scratch(&mut rows[..3 * row_len], row_len, &mut scratch);
    }))
    .expect_err("buffer-length rejection must panic");
    assert_panic_contains(&panic, "expected 64 bytes, got");
    assert_eq!(rows, pristine, "buffer-length rejection mutated the rows");

    // Row length that is not a whole number of elements.
    let ragged = row_len + 1;
    let mut rows = pristine.clone();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_scratch(&mut rows, ragged, &mut scratch);
    }))
    .expect_err("row-length rejection must panic");
    assert_panic_contains(&panic, "not a whole number of 8-byte elements");
    assert_eq!(rows, pristine, "row-length rejection mutated the rows");

    // Scratch built for a shorter row.
    let mut narrow = plan.scratch(element);
    let mut rows = pristine.clone();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_scratch(&mut rows, row_len, &mut narrow);
    }))
    .expect_err("scratch rejection must panic");
    assert_panic_contains(&panic, "scratch too small");
    assert_eq!(rows, pristine, "scratch rejection mutated the rows");

    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.inverse_bytes_scratch(&mut rows, row_len, &mut narrow);
    }))
    .expect_err("inverse scratch rejection must panic");
    assert_panic_contains(&panic, "scratch too small");
    assert_eq!(rows, pristine, "inverse scratch rejection mutated the rows");

    // Plan and scratch survive the rejections: a valid call still runs, and
    // still agrees with the direct DFT lane by lane.
    plan.forward_bytes_scratch(&mut rows, row_len, &mut scratch);
    for lane in 0..2 {
        let lane_input: Vec<_> = (0..4).map(|point| input[point * 2 + lane]).collect();
        let expected = direct_dft::<Goldilocks>(&lane_input, plan.root());
        let got: Vec<_> = (0..4)
            .map(|point| {
                let at = point * row_len + lane * element;
                <Goldilocks as FieldBuffer>::decode(&rows[at..at + element])
            })
            .collect();
        assert_eq!(got, expected);
    }
    plan.inverse_bytes_scratch(&mut rows, row_len, &mut scratch);
    assert_eq!(rows, pristine);
}

#[test]
fn scratch_rejects_a_ragged_row_length() {
    let plan = NttPlan::<Goldilocks>::new(4);
    let panic = catch_unwind(|| plan.scratch(5)).expect_err("ragged row must panic");
    assert_panic_contains(&panic, "row length 5 is zero or not a whole number");
}

#[test]
fn zero_row_length_is_rejected() {
    let plan = NttPlan::<Goldilocks>::new(4);
    let panic = catch_unwind(|| plan.scratch(0)).expect_err("zero row must panic");
    assert_panic_contains(&panic, "row length 0 is zero or not a whole number");

    let mut scratch = plan.scratch(8);
    let mut rows: Vec<u8> = Vec::new();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_scratch(&mut rows, 0, &mut scratch);
    }))
    .expect_err("zero row length must panic");
    assert_panic_contains(&panic, "row length 0 is zero or not a whole number");
    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.inverse_bytes_scratch(&mut rows, 0, &mut scratch);
    }))
    .expect_err("zero row length must panic");
    assert_panic_contains(&panic, "row length 0 is zero or not a whole number");
    assert!(rows.is_empty());
}

/// A scratch carries the element width it was built for, so handing a
/// `QuadMersenne31` plan a `Mersenne31` scratch is rejected even though the
/// row is long enough in bytes.
#[test]
fn scratch_from_a_different_field_is_rejected() {
    let m31 = NttPlan::<Mersenne31>::new(2);
    let mut foreign: NttScratch = m31.scratch(8 * <Mersenne31 as FieldBuffer>::BYTES);

    let plan = NttPlan::<QuadMersenne31>::new(4);
    let element = <QuadMersenne31 as FieldBuffer>::BYTES;
    let mut rows = vec![0u8; 4 * element];
    let pristine = rows.clone();
    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_scratch(&mut rows, element, &mut foreign);
    }))
    .expect_err("foreign scratch must panic");
    assert_panic_contains(&panic, "scratch was built for 4-byte elements");
    assert_eq!(rows, pristine);
}

/// A wide scratch built by a smaller plan passes the row check but cannot
/// hold the plan's widest run batch; both directions reject it before
/// touching the rows.
#[test]
fn wide_scratch_from_a_smaller_plan_is_rejected_both_directions() {
    let small = NttPlan::<Goldilocks>::new(64);
    let mut scratch = small.scratch(128);
    let plan = NttPlan::<Goldilocks>::new(1024);
    let row_len = 128;
    let mut rows = vec![0xa5u8; plan.size() * row_len];
    let pristine = rows.clone();

    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.forward_bytes_scratch(&mut rows, row_len, &mut scratch);
    }))
    .expect_err("smaller-plan scratch must reject the forward transform");
    assert_panic_contains(&panic, "scratch batch too small");
    assert_eq!(rows, pristine, "forward scratch rejection mutated the rows");

    let panic = catch_unwind(AssertUnwindSafe(|| {
        plan.inverse_bytes_scratch(&mut rows, row_len, &mut scratch);
    }))
    .expect_err("smaller-plan scratch must reject the inverse transform");
    assert_panic_contains(&panic, "scratch batch too small");
    assert_eq!(rows, pristine, "inverse scratch rejection mutated the rows");
}

/// A row length whose widest batched half overflows `usize` must not be
/// reported as a geometry overflow: the batch cap keeps the required scratch
/// representable, and only the allocation can fail.
#[test]
fn scratch_allocation_is_not_a_spurious_geometry_overflow() {
    let plan = NttPlan::<Goldilocks>::new(4);
    let row_len = (usize::MAX / 2 + 8) / 8 * 8;
    let panic = catch_unwind(|| plan.scratch(row_len))
        .expect_err("an unrepresentable allocation must panic");
    let message = panic_message(&panic);
    assert!(
        !message.contains("overflowed"),
        "geometry overflow reported instead of allocation failure: {message:?}"
    );
}

/// The panic payload of `catch_unwind` as an owned string.
fn panic_message(payload: &Box<dyn std::any::Any + Send>) -> String {
    payload
        .downcast_ref::<String>()
        .cloned()
        .or_else(|| {
            payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_owned())
        })
        .expect("panic payload must be a string")
}
