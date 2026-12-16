//! Backend selection report and requested-tier enforcement.
//!
//! The dispatch layer resolves one backend per process. This integration test
//! prints the resolved additive, binary-field, and prime-field backends to
//! stderr so a coverage shard can report what actually ran, and enforces the
//! shard's requested tier when `BUTTERFLY_FFT_REQUIRE_TIER` is set.
//!
//! The tier check compiles only under `std` + `x86_64`; the report does not
//! read any backend state beyond the portable queries.

use butterfly_fft::{backend, backend_for};
use fgf::FiniteField;
use fgf::binary::{
    AES, FanPaar8 as FanPaar8Polynomial, Polynomial, RS, Rijndael16, Rijndael32, Rijndael64,
};
use fgf::extension::{Extension, QuadMersenne31};
use fgf::prime::Goldilocks;

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf8D = FiniteField<2, 8, Polynomial<RS>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
type FanPaar8 = FiniteField<2, 8, Extension<FanPaar8Polynomial, 2>>;
type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;

#[test]
fn backend_report() {
    use std::io::Write;

    writeln!(
        std::io::stderr().lock(),
        "backend_selection requested={:?} additive={:?} gf8b={:?} gf8d={:?} gf16={:?} fanpaar8={:?} gf32={:?} gf64={:?} fgf={:?} fgf_gf8b={:?} fgf_gf8d={:?} fgf_gf16={:?} fgf_goldilocks={:?} fgf_quad_mersenne31={:?}",
        std::env::var("SIMD_BACKEND").ok(),
        backend(),
        backend_for::<Gf8B>(),
        backend_for::<Gf8D>(),
        backend_for::<Gf16>(),
        backend_for::<FanPaar8>(),
        backend_for::<Gf32>(),
        backend_for::<Gf64>(),
        fgf::backend(),
        fgf::backend_for::<Gf8B>(),
        fgf::backend_for::<Gf8D>(),
        fgf::backend_for::<Gf16>(),
        fgf::backend_for::<Goldilocks>(),
        fgf::backend_for::<QuadMersenne31>(),
    )
    .expect("write backend report");
}

/// The backend a requested tier must resolve to on x86-64.
///
/// With `simd512`, a `v4x` request reaches both the additive butterfly kernels
/// and fgf's binary and prime kernels as `V4x`; without `simd512`, the
/// additive butterfly tiers narrow to `V3GfniCrypto`. The `v3_gfni_crypto`
/// request narrows fgf's prime kernels to `V3` while its binary kernels keep
/// GFNI.
#[cfg(all(feature = "std", target_arch = "x86_64"))]
fn required_backends(
    tier: &str,
) -> (
    butterfly_fft::Backend,
    butterfly_fft::Backend,
    butterfly_fft::Backend,
) {
    use butterfly_fft::Backend;
    match tier {
        "v4x" => {
            #[cfg(feature = "simd512")]
            let additive = Backend::V4x;
            #[cfg(not(feature = "simd512"))]
            let additive = Backend::V3GfniCrypto;
            (additive, Backend::V4x, Backend::V4x)
        }
        "v3_gfni_crypto" => (Backend::V3GfniCrypto, Backend::V3GfniCrypto, Backend::V3),
        "v3" => (Backend::V3, Backend::V3, Backend::V3),
        "v2" => (Backend::V2, Backend::V2, Backend::V2),
        "scalar" => (Backend::Scalar, Backend::Scalar, Backend::Scalar),
        _ => panic!("unknown BUTTERFLY_FFT_REQUIRE_TIER: {tier}"),
    }
}

#[cfg(all(feature = "std", target_arch = "x86_64"))]
#[test]
fn required_tier_executes() {
    use butterfly_fft::Backend;
    let tier = match std::env::var("BUTTERFLY_FFT_REQUIRE_TIER") {
        Ok(tier) => tier,
        Err(std::env::VarError::NotPresent) => return,
        Err(std::env::VarError::NotUnicode(_)) => {
            panic!("BUTTERFLY_FFT_REQUIRE_TIER is not valid Unicode")
        }
    };
    let (additive, fgf_binary, fgf_prime) = required_backends(&tier);
    let check = |field: &'static str, resolved: Backend, expected: Backend| {
        assert_eq!(
            resolved, expected,
            "tier capability missing: required={tier} field={field} resolved={resolved:?}"
        );
    };

    check("Gf8B", backend_for::<Gf8B>(), additive);
    check("Gf8D", backend_for::<Gf8D>(), additive);
    check("Gf16", backend_for::<Gf16>(), additive);
    check("FanPaar8", backend_for::<FanPaar8>(), additive);
    check("Gf32", backend_for::<Gf32>(), Backend::Scalar);
    check("Gf64", backend_for::<Gf64>(), Backend::Scalar);

    check("fgf::Gf8B", fgf::backend_for::<Gf8B>(), fgf_binary);
    check("fgf::Gf8D", fgf::backend_for::<Gf8D>(), fgf_binary);
    check("fgf::Gf16", fgf::backend_for::<Gf16>(), fgf_binary);
    check(
        "fgf::Goldilocks",
        fgf::backend_for::<Goldilocks>(),
        fgf_prime,
    );
    check(
        "fgf::QuadMersenne31",
        fgf::backend_for::<QuadMersenne31>(),
        fgf_prime,
    );
}
