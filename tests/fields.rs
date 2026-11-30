//! The reachable `fgf` 4.1.0 field matrix, each family checked against an
//! independent oracle.
//!
//! Additive plans are checked by converting a monomial polynomial into the
//! novel basis and comparing the transform output with Horner evaluation at
//! [`TransformPlan::point_element`](butterfly_fft::transform::TransformPlan).
//! Multiplicative plans are checked against the direct DFT in `common`.
//! Nothing here uses the implementation under test as its own oracle.

mod common;

use butterfly_fft::Backend;
use butterfly_fft::basis::{
    BitBasis, CantorBasis, CoordinateMap, conversion_scratch_elements, evaluate_bytes_scratch,
    interpolate_bytes_scratch, monomial_to_novel, monomial_to_novel_bytes_scratch,
    novel_to_monomial,
};
use butterfly_fft::ntt::NttPlan;
use butterfly_fft::transform::TransformPlan;
#[cfg(feature = "std")]
use common::Gf8B;
use common::{Fp16, Fp32, Fp64, Gf16, Gf32, Gf64, Rng, direct_dft, horner, pack, unpack};
use fgf::binary::{AES, BinaryField, Cantor, FanPaar8, Normal, Polynomial, RS};
use fgf::extension::{Components, Extension, ExtensionSpec, Relation};
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};

// ---------------------------------------------------------------------------
// Additive execution.

/// The formal derivative of a monomial polynomial in characteristic two:
/// `d/dx Σ a_i x^i = Σ_{i odd} a_i x^(i-1)`.
fn formal_derivative<F: Field>(coefficients: &[Elem<F>]) -> Vec<Elem<F>> {
    let mut derivative = vec![Elem::<F>::ZERO; coefficients.len()];
    for (index, &coefficient) in coefficients.iter().enumerate().skip(1) {
        if index % 2 == 1 {
            derivative[index - 1] = coefficient;
        }
    }
    derivative
}

/// Element-domain evaluation, interpolation, and derivative against Horner.
fn check_element_plan<F: BinaryField + FieldBuffer>(plan: &TransformPlan<F>, monomial: &[Elem<F>]) {
    let size = plan.size();
    assert_eq!(monomial.len(), size);

    let mut novel = monomial.to_vec();
    monomial_to_novel(&mut novel, plan);

    let mut evaluations = novel.clone();
    plan.forward(&mut evaluations);
    for (index, &value) in evaluations.iter().enumerate() {
        assert_eq!(
            value,
            horner(monomial, plan.point_element(index)),
            "{} size {size} point {index}",
            F::NAME
        );
    }

    let mut recovered = evaluations.clone();
    plan.inverse(&mut recovered);
    novel_to_monomial(&mut recovered, plan);
    assert_eq!(recovered, monomial, "{} size {size} inverse", F::NAME);

    let formal = formal_derivative(monomial);
    let mut derivative = vec![Elem::<F>::ZERO; size];
    plan.derivative_into(&mut derivative, &novel);
    plan.forward(&mut derivative);
    for (index, &value) in derivative.iter().enumerate() {
        assert_eq!(
            value,
            horner(&formal, plan.point_element(index)),
            "{} size {size} derivative point {index}",
            F::NAME
        );
    }
}

/// Byte-row evaluation, interpolation, and derivative across independent
/// lanes, against Horner. A nonzero `padding_mask` marks padding bits in
/// every byte of the input and requires byte-identical canonical output.
fn check_byte_plan<F: BinaryField + FieldBuffer>(
    plan: &TransformPlan<F>,
    lanes: &[Vec<Elem<F>>],
    padding_mask: Option<u8>,
) {
    let size = plan.size();
    let row_len = lanes.len() * F::BYTES;
    let mut canonical = vec![0u8; size * row_len];
    for point in 0..size {
        for (lane, values) in lanes.iter().enumerate() {
            assert_eq!(values.len(), size);
            let at = point * row_len + lane * F::BYTES;
            F::encode(&mut canonical[at..at + F::BYTES], values[point]);
        }
    }

    let mut rows = canonical.clone();
    if let Some(mask) = padding_mask {
        for byte in &mut rows {
            *byte |= mask;
        }
    }

    let mut scratch = vec![0u8; conversion_scratch_elements(size) * row_len];
    evaluate_bytes_scratch(&mut rows, row_len, plan, &mut scratch);

    if padding_mask.is_some() {
        let mut reference = canonical.clone();
        evaluate_bytes_scratch(&mut reference, row_len, plan, &mut scratch);
        assert_eq!(
            rows,
            reference,
            "{} dirty padding changed the bytes",
            F::NAME
        );
    }

    for point in 0..size {
        for (lane, values) in lanes.iter().enumerate() {
            let at = point * row_len + lane * F::BYTES;
            assert_eq!(
                F::decode(&rows[at..at + F::BYTES]),
                horner(values, plan.point_element(point)),
                "{} size {size} lane {lane} point {point}",
                F::NAME
            );
        }
    }

    let mut interpolated = rows.clone();
    interpolate_bytes_scratch(&mut interpolated, row_len, plan, &mut scratch);
    for point in 0..size {
        for (lane, values) in lanes.iter().enumerate() {
            let at = point * row_len + lane * F::BYTES;
            assert_eq!(
                F::decode(&interpolated[at..at + F::BYTES]),
                values[point],
                "{} size {size} lane {lane} interpolation point {point}",
                F::NAME
            );
        }
    }

    // Derivative: convert the canonical monomial rows into the novel basis,
    // differentiate, then evaluate the derivative over the same points.
    let mut novel_rows = canonical.clone();
    monomial_to_novel_bytes_scratch(&mut novel_rows, row_len, plan, &mut scratch);
    let mut derivative = vec![0u8; size * row_len];
    plan.derivative_into_bytes(&mut derivative, row_len, &novel_rows);
    plan.forward_bytes(&mut derivative, row_len);
    for point in 0..size {
        for (lane, values) in lanes.iter().enumerate() {
            let at = point * row_len + lane * F::BYTES;
            let formal = formal_derivative(values);
            assert_eq!(
                F::decode(&derivative[at..at + F::BYTES]),
                horner(&formal, plan.point_element(point)),
                "{} size {size} lane {lane} derivative point {point}",
                F::NAME
            );
        }
    }
}

/// Both element and multi-lane byte execution over the bit basis and an
/// affine coset.
fn check_binary_field<F: BinaryField + FieldBuffer>(max_log: usize, seed: u64) {
    let mut rng = Rng::new(seed);
    for log_size in 0..=max_log {
        let size = 1usize << log_size;
        let monomial = rng.elems::<F>(size);
        check_element_plan(&TransformPlan::<F>::new(size), &monomial);
        let shift = rng.elem::<F>();
        check_element_plan(&TransformPlan::<F>::new_shifted(size, shift), &monomial);

        let lane_count = if log_size == 0 { 1 } else { 3 };
        let lanes: Vec<Vec<Elem<F>>> = (0..lane_count).map(|_| rng.elems::<F>(size)).collect();
        check_byte_plan(&TransformPlan::<F>::new(size), &lanes, None);
        check_byte_plan(&TransformPlan::<F>::new_shifted(size, shift), &lanes, None);
    }
}

// ---------------------------------------------------------------------------
// Compact sub-byte flat binary fields.

#[test]
fn degree_two_representations_execute() {
    type Poly = FiniteField<2, 2, Polynomial<0x7>>;
    type Norm = FiniteField<2, 2, Normal<0x7, 2>>;
    type Cant = FiniteField<2, 2, Cantor<0x7, 2>>;

    check_binary_field::<Poly>(2, 0x0202_0202_0202_0203);
    check_binary_field::<Norm>(2, 0x0204_0608_0a0c_0e0f);
    check_binary_field::<Cant>(2, 0x0210_1214_1618_1a1b);

    for elements in [
        CantorBasis::<Poly>::build().map(|basis| basis.elements().len()),
        CantorBasis::<Norm>::build().map(|basis| basis.elements().len()),
        CantorBasis::<Cant>::build().map(|basis| basis.elements().len()),
    ] {
        assert_eq!(elements.expect("degree two has a Cantor basis"), 2);
    }
}

#[test]
fn degree_four_representations_execute() {
    type Poly = FiniteField<2, 4, Polynomial<0x13>>;
    type Norm = FiniteField<2, 4, Normal<0x13, 8>>;
    type Cant = FiniteField<2, 4, Cantor<0x13, 8>>;

    check_binary_field::<Poly>(4, 0x0404_0404_0404_0405);
    check_binary_field::<Norm>(4, 0x0408_0c10_1418_1c1d);
    check_binary_field::<Cant>(4, 0x0420_2428_2c30_3435);

    for elements in [
        CantorBasis::<Poly>::build().map(|basis| basis.elements().len()),
        CantorBasis::<Norm>::build().map(|basis| basis.elements().len()),
        CantorBasis::<Cant>::build().map(|basis| basis.elements().len()),
    ] {
        assert_eq!(elements.expect("degree four has a Cantor basis"), 4);
    }
}

// ---------------------------------------------------------------------------
// Non-power-of-two flat binary fields.

#[test]
fn non_power_of_two_degrees_execute() {
    type Gf8 = FiniteField<2, 3, Polynomial<0xB>>;
    type Gf32 = FiniteField<2, 5, Polynomial<0x25>>;
    type Gf64 = FiniteField<2, 6, Polynomial<0x43>>;
    type Gf4096 = FiniteField<2, 12, Polynomial<0x1009>>;

    check_binary_field::<Gf8>(3, 0x0808_0808_0808_0809);
    check_binary_field::<Gf32>(4, 0x2020_2020_2020_2021);
    check_binary_field::<Gf64>(4, 0x4040_4040_4040_4041);
    check_binary_field::<Gf4096>(4, 0x1010_1010_1010_1011);

    assert_eq!(TransformPlan::<Gf8>::MAX_SIZE, 8);
    assert_eq!(TransformPlan::<Gf32>::MAX_SIZE, 32);
    assert_eq!(TransformPlan::<Gf64>::MAX_SIZE, 64);
    assert_eq!(TransformPlan::<Gf4096>::MAX_SIZE, 1 << 12);

    fn no_cantor<F: BinaryField>() {
        let error = CantorBasis::<F>::build().expect_err("degree is not a power of two");
        assert!(matches!(
            error,
            butterfly_fft::basis::NoCantorBasisError { .. }
        ));
    }
    no_cantor::<Gf8>();
    no_cantor::<Gf32>();
    no_cantor::<Gf64>();
    no_cantor::<Gf4096>();
}

// ---------------------------------------------------------------------------
// Every degree-eight representation.

#[test]
fn degree_eight_representations_execute() {
    type PolyAes = FiniteField<2, 8, Polynomial<AES>>;
    type PolyRs = FiniteField<2, 8, Polynomial<RS>>;
    type PolyDm = FiniteField<2, 8, Polynomial<0x12D>>;
    type NormalAes = FiniteField<2, 8, Normal<AES, 0x20>>;
    type CantorAes = FiniteField<2, 8, Cantor<AES, 0x20>>;
    type FanPaar = FiniteField<2, 8, Extension<FanPaar8, 2>>;

    check_binary_field::<PolyAes>(3, 0x0808_0808_0808_0809);
    check_binary_field::<PolyRs>(3, 0x0808_0808_0808_080a);
    check_binary_field::<PolyDm>(3, 0x0808_0808_0808_080b);
    check_binary_field::<NormalAes>(3, 0x0808_0808_0808_080c);
    check_binary_field::<CantorAes>(3, 0x0808_0808_0808_080d);
    check_binary_field::<FanPaar>(3, 0x0808_0808_0808_080e);

    fn backend_and_basis<F: BinaryField + FieldBuffer>() {
        assert_eq!(butterfly_fft::backend_for::<F>(), butterfly_fft::backend());
        assert_eq!(
            CantorBasis::<F>::build()
                .expect("degree eight")
                .elements()
                .len(),
            8
        );
    }
    backend_and_basis::<PolyAes>();
    backend_and_basis::<PolyRs>();
    backend_and_basis::<PolyDm>();
    backend_and_basis::<NormalAes>();
    backend_and_basis::<CantorAes>();
    backend_and_basis::<FanPaar>();

    // Every degree-eight lane is one byte, so the process backend serves all
    // six presentations.
    assert_eq!(
        butterfly_fft::backend_for::<PolyDm>(),
        butterfly_fft::backend()
    );
    assert_eq!(
        butterfly_fft::backend_for::<FanPaar>(),
        butterfly_fft::backend()
    );
}

// ---------------------------------------------------------------------------
// Wide binary fields.

#[test]
fn wide_binary_fields_execute() {
    type Poly17 = FiniteField<2, 17, Polynomial<0x20009>>;

    check_binary_field::<Gf16>(4, 0x1616_1616_1616_1617);
    check_binary_field::<Gf32>(4, 0x3232_3232_3232_3233);
    check_binary_field::<Gf64>(4, 0x6464_6464_6464_6465);
    check_binary_field::<Fp16>(4, 0x1616_1616_1616_1618);
    check_binary_field::<Fp32>(4, 0x3232_3232_3232_3234);
    check_binary_field::<Fp64>(4, 0x6464_6464_6464_6466);
    check_binary_field::<Poly17>(4, 0x1717_1717_1717_1718);

    assert_eq!(
        butterfly_fft::backend_for::<Gf16>(),
        butterfly_fft::backend()
    );
    assert_eq!(butterfly_fft::backend_for::<Fp16>(), Backend::Scalar);
    assert_eq!(butterfly_fft::backend_for::<Gf32>(), Backend::Scalar);
    assert_eq!(butterfly_fft::backend_for::<Gf64>(), Backend::Scalar);
    assert_eq!(butterfly_fft::backend_for::<Fp32>(), Backend::Scalar);
    assert_eq!(butterfly_fft::backend_for::<Fp64>(), Backend::Scalar);
    assert_eq!(butterfly_fft::backend_for::<Poly17>(), Backend::Scalar);

    assert_eq!(TransformPlan::<Gf32>::MAX_LOG_SIZE, 20);
    assert_eq!(TransformPlan::<Gf64>::MAX_LOG_SIZE, 20);
    assert_eq!(TransformPlan::<Fp32>::MAX_LOG_SIZE, 20);
    assert_eq!(TransformPlan::<Fp64>::MAX_LOG_SIZE, 20);
    assert_eq!(TransformPlan::<Gf16>::MAX_LOG_SIZE, 16);
    assert_eq!(TransformPlan::<Poly17>::MAX_LOG_SIZE, 17);
}

// ---------------------------------------------------------------------------
// Custom `Components` binary extension over a degree-three base.

type Gf8Base = FiniteField<2, 3, Polynomial<0xB>>;

/// `GF(2^6)` as `GF(2^3)[t]/(t^2 + t + 1)`, stored as two components.
///
/// `t^2 + t + 1` is irreducible over GF(2^3) because `Tr(1) = 1`.
struct Gf64OverGf8;

impl ExtensionSpec<2> for Gf64OverGf8 {
    type Base = Gf8Base;
    type Storage = Components;
    const NAME: &'static str = "GF(2^6) [Components over GF(2^3)]";
    const RELATION: Relation = Relation::from_binary_words::<Gf8Base>(&[0x1, 0x1]);
}

type Gf64Components = FiniteField<2, 6, Extension<Gf64OverGf8, 2>>;

#[test]
fn components_extension_executes_and_canonicalizes_padding() {
    let mut rng = Rng::new(0x0606_0606_0606_0607);
    for log_size in 0..=4 {
        let size = 1usize << log_size;
        let monomial = rng.elems::<Gf64Components>(size);
        let plan = TransformPlan::<Gf64Components>::new(size);
        check_element_plan(&plan, &monomial);
        let shift = rng.elem::<Gf64Components>();
        check_element_plan(
            &TransformPlan::<Gf64Components>::new_shifted(size, shift),
            &monomial,
        );

        // The base lanes are one byte each with three significant bits; the
        // high five bits of each component byte are padding.
        let lanes: Vec<Vec<Elem<Gf64Components>>> =
            (0..3).map(|_| rng.elems::<Gf64Components>(size)).collect();
        check_byte_plan(&plan, &lanes, Some(0xF8));
        check_byte_plan(
            &TransformPlan::<Gf64Components>::new_shifted(size, shift),
            &lanes,
            Some(0xF8),
        );
    }

    let map = CoordinateMap::<Gf64Components>::from_basis(&BitBasis)
        .expect("the bit basis is independent");
    for value in rng.elems::<Gf64Components>(64) {
        assert_eq!(map.to_element(map.to_coordinates(value)), value);
    }
    let cantor = CantorBasis::<Gf64Components>::build();
    assert!(
        cantor.is_err(),
        "degree six is not a power of two, so no Cantor basis exists"
    );
}

// ---------------------------------------------------------------------------
// Generic prime NTTs through `NttPlan::with_root`.

/// Build the primitive `size`-th root from a generator and check the plan
/// against the direct DFT, the inverse, and lane independence.
fn check_prime_ntt<F: FieldBuffer<Raw = u64>>(
    modulus: u64,
    generator: u64,
    sizes: &[usize],
    seed: u64,
) {
    for &size in sizes {
        let base = Elem::<F>::from_raw(generator);
        assert_eq!(
            base.pow(u128::from(modulus - 1)),
            Elem::<F>::ONE,
            "{}: generator must have full multiplicative order",
            F::NAME
        );
        let root = if size == 1 {
            Elem::<F>::ONE
        } else {
            base.pow(u128::from(modulus - 1) / u128::try_from(size).expect("size fits u128"))
        };
        assert_eq!(
            root.pow(u128::try_from(size).expect("size fits u128")),
            Elem::<F>::ONE
        );
        if size > 1 {
            assert!(
                !root
                    .pow(u128::try_from(size / 2).expect("size fits u128"))
                    .is_one(),
                "{}: root of order {size} is not primitive",
                F::NAME
            );
        }
        let plan = NttPlan::<F>::with_root(size, root).expect("primitive root");

        let mut rng = Rng::new(seed ^ (size as u64));
        let input = rng.elems::<F>(size);
        let expected = direct_dft(&input, root);

        let mut rows = pack::<F>(&input);
        let mut scratch = plan.scratch(F::BYTES);
        plan.forward_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
        assert_eq!(
            unpack::<F>(&rows),
            expected,
            "{} size {size}: forward disagrees with the direct DFT",
            F::NAME
        );

        plan.inverse_bytes_scratch(&mut rows, F::BYTES, &mut scratch);
        assert_eq!(
            unpack::<F>(&rows),
            input,
            "{} size {size}: inverse did not restore the input",
            F::NAME
        );

        // Two lanes per row transform independently.
        let lanes = [rng.elems::<F>(size), rng.elems::<F>(size)];
        let row_len = 2 * F::BYTES;
        let mut row_bytes = vec![0u8; size * row_len];
        for point in 0..size {
            for (lane, values) in lanes.iter().enumerate() {
                let at = point * row_len + lane * F::BYTES;
                F::encode(&mut row_bytes[at..at + F::BYTES], values[point]);
            }
        }
        let mut wide_scratch = plan.scratch(row_len);
        plan.forward_bytes_scratch(&mut row_bytes, row_len, &mut wide_scratch);
        for (lane, values) in lanes.iter().enumerate() {
            let expected = direct_dft(values, root);
            for (point, &expected_value) in expected.iter().enumerate() {
                let at = point * row_len + lane * F::BYTES;
                assert_eq!(
                    F::decode(&row_bytes[at..at + F::BYTES]),
                    expected_value,
                    "{} size {size} lane {lane} point {point}",
                    F::NAME
                );
            }
        }
        plan.inverse_bytes_scratch(&mut row_bytes, row_len, &mut wide_scratch);
        for point in 0..size {
            for (lane, values) in lanes.iter().enumerate() {
                let at = point * row_len + lane * F::BYTES;
                assert_eq!(F::decode(&row_bytes[at..at + F::BYTES]), values[point]);
            }
        }
    }
}

/// Noncanonical raw words reduce to the same transform as canonical lanes.
fn check_noncanonical_prime_ingress<F: FieldBuffer<Raw = u64>>(modulus: u64, generator: u64) {
    let size = 8;
    let plan = NttPlan::<F>::with_root(
        size,
        Elem::<F>::from_raw(generator).pow(u128::from(modulus - 1) / size as u128),
    )
    .expect("primitive root");

    let raw_words = [
        modulus,
        modulus + 2,
        5,
        modulus + 1,
        u64::MAX,
        0,
        modulus,
        3,
    ];
    // A raw word is the lane's little-endian value, so the canonical element
    // reduces that lane, not the zero-extended `u64`.
    let lane_mask = if F::BYTES == 8 {
        u64::MAX
    } else {
        (1u64 << (8 * F::BYTES)) - 1
    };
    let mut raw = vec![0u8; size * F::BYTES];
    let mut canonical = vec![0u8; size * F::BYTES];
    for (index, &word) in raw_words.iter().enumerate() {
        let at = index * F::BYTES;
        raw[at..at + F::BYTES].copy_from_slice(&word.to_le_bytes()[..F::BYTES]);
        F::encode(
            &mut canonical[at..at + F::BYTES],
            Elem::<F>::from_raw(word & lane_mask),
        );
    }
    assert_ne!(raw, canonical, "fixture must actually be noncanonical");

    let mut raw_scratch = plan.scratch(F::BYTES);
    plan.forward_bytes_scratch(&mut raw, F::BYTES, &mut raw_scratch);
    let mut canonical_scratch = plan.scratch(F::BYTES);
    plan.forward_bytes_scratch(&mut canonical, F::BYTES, &mut canonical_scratch);
    assert_eq!(
        raw,
        canonical,
        "{}: noncanonical ingress must match canonical bytes",
        F::NAME
    );
}

#[test]
fn baby_bear_ntt_matches_the_direct_dft() {
    type BabyBear = FiniteField<2_013_265_921, 1>;
    assert_eq!(NttPlan::<BabyBear>::MAX_SIZE, 1 << 20);
    check_prime_ntt::<BabyBear>(2_013_265_921, 31, &[1, 2, 4, 8, 16, 32], 0xb0b0_0001);
    check_noncanonical_prime_ingress::<BabyBear>(2_013_265_921, 31);
}

#[test]
fn ntt_prime_ntt_matches_the_direct_dft() {
    type NttPrime = FiniteField<998_244_353, 1>;
    assert_eq!(NttPlan::<NttPrime>::MAX_SIZE, 1 << 20);
    check_prime_ntt::<NttPrime>(998_244_353, 3, &[1, 2, 4, 8, 16, 32], 0x0998_2443);
    check_noncanonical_prime_ingress::<NttPrime>(998_244_353, 3);
}

#[test]
fn fast_ecc_ntt_matches_the_direct_dft() {
    type FastEcc = FiniteField<0xFFF0_0001, 1>;
    let modulus = 0xFFF0_0001u64;
    assert_eq!(NttPlan::<FastEcc>::MAX_SIZE, 1 << 20);

    // 19 is primitive, and the plan's root has the requested order.
    let generator = Elem::<FastEcc>::from_raw(19);
    assert_eq!(generator.pow(u128::from(modulus - 1)), Elem::<FastEcc>::ONE);
    for size in [2usize, 4, 8, 16, 32, 1 << 20] {
        let root = generator.pow(u128::from(modulus - 1) / size as u128);
        assert_eq!(root.pow(size as u128), Elem::<FastEcc>::ONE);
        if size > 1 {
            assert!(!root.pow((size / 2) as u128).is_one());
        }
    }

    check_prime_ntt::<FastEcc>(modulus, 19, &[1, 2, 4, 8, 16, 32], 0x0ffe_0001);
    check_noncanonical_prime_ingress::<FastEcc>(modulus, 19);
}

#[test]
fn small_prime_ntt_matches_the_direct_dft() {
    type Small = FiniteField<17, 1>;
    assert_eq!(NttPlan::<Small>::MAX_SIZE, 16);
    check_prime_ntt::<Small>(17, 3, &[1, 2, 4, 8, 16], 0x0017_0017);
    check_noncanonical_prime_ingress::<Small>(17, 3);
}

// ---------------------------------------------------------------------------
// Shared caches, which require `std`.

#[cfg(feature = "std")]
#[test]
fn shared_plan_and_cantor_cache_agree_with_direct_construction() {
    let shared = TransformPlan::<Gf8B>::shared(8);
    let direct = TransformPlan::<Gf8B>::new(8);
    assert_eq!(shared.size(), direct.size());
    assert_eq!(shared.basis(), direct.basis());

    let cantor = butterfly_fft::basis::cantor_basis::<Gf8B>().expect("degree eight");
    let built = CantorBasis::<Gf8B>::build().expect("degree eight");
    assert_eq!(cantor.elements(), built.elements());
}
