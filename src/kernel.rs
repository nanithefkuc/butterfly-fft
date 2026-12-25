//! Fused butterfly kernels with runtime SIMD dispatch.
//!
//! One-pass fused butterflies over interleaved byte halves
//! (`low' = low ⊕ c·high`, `high' = low' ⊕ high`, and the inverse pairing),
//! with the zero-coefficient XOR-coupling fast path. The backend is selected
//! once per process; every SIMD backend is differentially tested against the
//! portable scalar implementation, which also serves vector tails.
//!
//! # Backends
//!
//! `butterfly-fft` supports a subset of [`Backend`] (a re-export of
//! [`simdispatch::Backend`](https://docs.rs/simdispatch)): the
//! `v3_gfni_crypto` / `v3` / `v2` tiers on x86 for byte fields (degree 8,
//! one-byte lanes) and the quadratic AES tower (`Rijndael16`). WebAssembly
//! and wider fields always report [`Backend::Scalar`]. Detection, ordering,
//! and the downgrade-only override are single-source: `Selection` resolves
//! over [`BUTTERFLY_FFT_TIERS`].
//!
//! The process backend may be downgraded at startup via the one stack-wide
//! `SIMD_BACKEND` environment variable (`v4x`, `v3_gfni_crypto`, `v3`, `v2`,
//! `scalar`), owned by `simdispatch` and shared with fgf. Requests for a
//! backend the host cannot run are ignored: running vector code without the
//! instruction set is undefined behaviour, not a configuration choice.

// Every SIMD kernel is a safe `archmage` capability-token function; the crate
// is `#![deny(unsafe_code)]` and this module owns no unsafe surface.

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
mod x86;

mod scalar;

use ::core::marker::PhantomData;

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
use fgf::binary::{AES, Polynomial};
use fgf::binary::{BinaryField, Rijndael16};
use fgf::extension::Extension;
use fgf::{Elem, FieldBuffer, FieldElem, FiniteField};

// The backend ladder and the downgrade-only override are owned by
// `simdispatch` (Level 0); fgf re-exports the same ladder, so `Backend`
// here and `fgf::Backend` are the same type.
pub use fgf::Backend;

// Only the SIMD resolve path consults the environment: a `simd`-less build
// reports `Scalar`.
#[cfg(feature = "simd")]
use simdispatch::Selection;
// `summon()` is the `SimdToken` trait's capability probe.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
use archmage::SimdToken;

/// The AES-basis GF(2^8) field, the one the GFNI `GF2P8MULB` kernel serves
/// directly.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) type Gf8Aes = FiniteField<2, 8, Polynomial<AES>>;

/// The quadratic AES tower, the widest field with dedicated butterflies.
pub(crate) type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// Whether `F` is the AES-basis GF(2^8) field.
///
/// `Field: 'static` is an fgf guarantee, so the comparison constant-folds
/// after monomorphization and dispatch costs nothing at steady state.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
#[must_use]
pub(crate) fn is_aes8<F: BinaryField + FieldBuffer>() -> bool {
    ::core::any::TypeId::of::<F>() == ::core::any::TypeId::of::<Gf8Aes>()
}

/// Whether `F` is the quadratic AES tower `FiniteField<2, 16,
/// Extension<Rijndael16, 2>>`.
#[inline]
#[must_use]
pub(crate) fn is_rijndael16<F: BinaryField + FieldBuffer>() -> bool {
    ::core::any::TypeId::of::<F>() == ::core::any::TypeId::of::<Gf16>()
}

/// Whether `F` stores one element per byte: a degree-8 row with a one-byte
/// lane. Every such binary field runs the generic byte kernels, whatever its
/// polynomial, normal, Cantor, or Fan-Paar presentation.
///
/// fgf's sealed `BinaryField` invariant makes packed byte encoding GF(2)-linear
/// (`decode(a ^ b) = decode(a) + decode(b)`), so the GFNI affine matrix and the
/// AVX2/SSSE3 nibble tables are exact for every 1-byte degree-8 field.
#[inline]
#[must_use]
pub(crate) fn is_byte_field<F: BinaryField + FieldBuffer>() -> bool {
    F::DEGREE == 8 && F::BYTES == 1
}

/// The butterfly tiers compiled into this build, in detection-preference
/// order. SIMD tiers require `simd` and an x86 target architecture; scalar
/// is always available.
// Unread when `simd` is disabled and `backend()` folds to Scalar.
#[allow(dead_code)]
pub(crate) const BUTTERFLY_FFT_TIERS: &[Backend] = &[
    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    Backend::V4x,
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    Backend::V3GfniCrypto,
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    Backend::V3,
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    Backend::V2,
    Backend::Scalar,
];

/// The backend the butterfly kernels run on, resolved once per process.
///
/// `simdispatch::Selection` over `BUTTERFLY_FFT_TIERS`, adjusted by the one
/// stack-wide `SIMD_BACKEND` downgrade-only override; detected through
/// simdispatch's archmage-rooted probes.
///
/// The `LazyLock` caches the resolve so dispatch never touches the
/// environment per call — a memoized `simdispatch` selection, not a second
/// resolver.
#[inline]
#[must_use]
pub fn backend() -> Backend {
    #[cfg(feature = "simd")]
    {
        *BACKEND
    }
    #[cfg(not(feature = "simd"))]
    {
        Backend::Scalar
    }
}

/// Memoized [`Selection`] over [`BUTTERFLY_FFT_TIERS`].
#[cfg(feature = "simd")]
static BACKEND: ::std::sync::LazyLock<Backend> = ::std::sync::LazyLock::new(|| {
    Selection::new("SIMD_BACKEND")
        .supports(BUTTERFLY_FFT_TIERS)
        .resolve()
});

/// Capability tokens for the x86 butterfly tiers, summoned once per process.
///
/// Host-capability facts, deliberately separate from the policy
/// [`Selection`] in [`BACKEND`]: `SIMD_BACKEND` chooses *which* tier's
/// kernels run, while these prove the host *can* run each tier's kernels —
/// the direct-kernel differential tests exercise tiers the process override
/// does not select. The weaker tokens narrow from the strongest one the host
/// summons, so one probe covers the ladder.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
static X86_TOKENS: ::std::sync::LazyLock<X86Tokens> = ::std::sync::LazyLock::new(X86Tokens::summon);

/// The summoned x86 capability tokens; `None` where the host lacks the tier.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
struct X86Tokens {
    #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
    v4x: Option<archmage::X64V4xToken>,
    v3_gfni_crypto: Option<archmage::X64V3GfniCryptoToken>,
    v3: Option<archmage::X64V3Token>,
    v2: Option<archmage::X64V2Token>,
}

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
impl X86Tokens {
    fn summon() -> Self {
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        let v4x = archmage::X64V4xToken::summon();
        let v3_gfni_crypto = archmage::X64V3GfniCryptoToken::summon();
        let v3 = v3_gfni_crypto
            .map(archmage::X64V3GfniCryptoToken::v3)
            .or_else(archmage::X64V3Token::summon);
        let v2 = v3
            .map(archmage::X64V3Token::v2)
            .or_else(archmage::X64V2Token::summon);
        Self {
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            v4x,
            v3_gfni_crypto,
            v3,
            v2,
        }
    }
}

/// The AVX-512 + GFNI proof for the `V4x` butterfly kernels.
#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
#[inline]
fn v4x_token() -> archmage::X64V4xToken {
    X86_TOKENS
        .v4x
        .expect("AVX-512 butterflies reached on a host without the V4x token")
}

/// The GFNI proof for the GFNI butterfly kernels.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
fn v3_gfni_crypto_token() -> archmage::X64V3GfniCryptoToken {
    X86_TOKENS
        .v3_gfni_crypto
        .expect("GFNI butterflies reached on a host without the GFNI token")
}

/// The AVX2 proof for the AVX2 butterfly kernels.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
fn v3_token() -> archmage::X64V3Token {
    X86_TOKENS
        .v3
        .expect("AVX2 butterflies reached on a host without the V3 token")
}

/// The SSSE3 proof for the SSSE3 butterfly kernels.
#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
#[inline]
fn v2_token() -> archmage::X64V2Token {
    X86_TOKENS
        .v2
        .expect("SSSE3 butterflies reached on a host without the V2 token")
}

/// The backend used for field `F`: the cached process backend ([`backend()`],
/// already resolved and override-adjusted over `BUTTERFLY_FFT_TIERS`) for
/// the fields whose butterflies the SIMD tiers implement — one-byte degree-8
/// fields and `Rijndael16` — and [`Backend::Scalar`] for every other field.
///
/// The narrowing reads the cached backend rather than re-running `Selection`
/// on every call, which would touch the environment inside the
/// steady-state path.
#[inline]
#[must_use]
pub fn backend_for<F: BinaryField + FieldBuffer>() -> Backend {
    if is_byte_field::<F>() || is_rijndael16::<F>() {
        backend()
    } else {
        Backend::Scalar
    }
}

/// Precomputed backend-specific butterfly multiplier constants, owned by
/// `TransformPlan` and built once at plan construction.
#[derive(Clone, Debug)]
pub(crate) struct PreparedButterflyFactors {
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    pub(crate) x86: x86::PreparedX86Factors,
}

impl PreparedButterflyFactors {
    /// Precompute butterfly multiplier constants for `elements` under the
    /// active backend for `F`.
    pub(crate) fn new<F: BinaryField + FieldBuffer>(elements: &[Elem<F>]) -> Self {
        #[cfg(not(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64"))))]
        let _ = elements;
        Self {
            #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
            x86: x86::prepare_x86_factors(elements, backend_for::<F>()),
        }
    }
}

/// Borrowed view of a plan's raw and precomputed butterfly factors.
pub(crate) struct FactorView<'a, F: BinaryField + FieldBuffer> {
    pub(crate) elements: &'a [Elem<F>],
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    pub(crate) x86: &'a x86::PreparedX86Factors,
}

impl<F: BinaryField + FieldBuffer> Copy for FactorView<'_, F> {}

#[allow(clippy::expl_impl_clone_on_copy)]
impl<F: BinaryField + FieldBuffer> Clone for FactorView<'_, F> {
    #[inline]
    fn clone(&self) -> Self {
        *self
    }
}

impl<'a, F: BinaryField + FieldBuffer> FactorView<'a, F> {
    #[inline]
    pub(crate) fn new(elements: &'a [Elem<F>], prepared: &'a PreparedButterflyFactors) -> Self {
        #[cfg(not(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64"))))]
        let _ = prepared;
        Self {
            elements,
            #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
            x86: &prepared.x86,
        }
    }
}

/// A backend tag type: selects which kernel set executes the butterflies.
///
/// The transform walkers are generic over `B: ButterflyBackend<F>`, so the
/// whole recursion monomorphizes onto one backend — dispatch happens once
/// per transform call, never per butterfly. Instantiated only through the
/// `dispatch_butterfly!` macro; the trait methods are static.
pub(crate) trait ButterflyBackend<F: BinaryField + FieldBuffer>: Sized {
    /// `low' = low ⊕ c·high`, `high' = low' ⊕ high` for nonzero `c`.
    fn forward_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>);
    /// `high' = high ⊕ low`, `low' = low ⊕ c·high'` for nonzero `c`.
    fn inverse_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>);

    /// Prepared-factor forward butterfly for nonzero `factors.elements[node]`.
    #[inline]
    fn forward_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        Self::forward_nonzero(low, high, factors.elements[node]);
    }

    /// Prepared-factor inverse butterfly for nonzero `factors.elements[node]`.
    #[inline]
    fn inverse_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        Self::inverse_nonzero(low, high, factors.elements[node]);
    }

    /// Out-of-place prepared-factor forward butterfly.
    #[inline]
    fn forward_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        scalar::fused_forward_into::<F>(
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.elements[node],
        );
    }

    /// Out-of-place prepared-factor inverse butterfly.
    #[inline]
    fn inverse_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        scalar::fused_inverse_into::<F>(
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.elements[node],
        );
    }

    /// Two fused forward layers over four equal-length quarter buffers.
    #[inline]
    fn forward_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let [top, lo, hi] = nodes;
        fused_forward_prepared::<F, Self>(q0, q2, factors, top);
        fused_forward_prepared::<F, Self>(q1, q3, factors, top);
        fused_forward_prepared::<F, Self>(q0, q1, factors, lo);
        fused_forward_prepared::<F, Self>(q2, q3, factors, hi);
    }

    /// Two fused inverse layers over four equal-length quarter buffers.
    #[inline]
    fn inverse_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let [top, lo, hi] = nodes;
        fused_inverse_prepared::<F, Self>(q0, q1, factors, lo);
        fused_inverse_prepared::<F, Self>(q2, q3, factors, hi);
        fused_inverse_prepared::<F, Self>(q0, q2, factors, top);
        fused_inverse_prepared::<F, Self>(q1, q3, factors, top);
    }

    /// Out-of-place two fused forward layers over four quarter buffers.
    #[inline]
    fn forward_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let [s0, s1, s2, s3] = src;
        let [top, lo, hi] = nodes;
        fused_forward_into_prepared::<F, Self>(d0, d2, s0, s2, factors, top);
        fused_forward_into_prepared::<F, Self>(d1, d3, s1, s3, factors, top);
        fused_forward_prepared::<F, Self>(d0, d1, factors, lo);
        fused_forward_prepared::<F, Self>(d2, d3, factors, hi);
    }

    /// Out-of-place two fused inverse layers over four quarter buffers.
    #[inline]
    fn inverse_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let [s0, s1, s2, s3] = src;
        let [top, lo, hi] = nodes;
        fused_inverse_into_prepared::<F, Self>(d0, d1, s0, s1, factors, lo);
        fused_inverse_into_prepared::<F, Self>(d2, d3, s2, s3, factors, hi);
        fused_inverse_prepared::<F, Self>(d0, d2, factors, top);
        fused_inverse_prepared::<F, Self>(d1, d3, factors, top);
    }
}

pub(crate) struct ScalarBackend<F>(PhantomData<fn() -> F>);

impl<F: BinaryField + FieldBuffer> ButterflyBackend<F> for ScalarBackend<F> {
    #[inline]
    fn forward_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        scalar::fused_forward::<F>(low, high, coefficient);
    }

    #[inline]
    fn inverse_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        scalar::fused_inverse::<F>(low, high, coefficient);
    }
}

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
pub(crate) struct Avx512Backend<F>(PhantomData<fn() -> F>);

#[cfg(all(feature = "simd512", target_arch = "x86_64"))]
impl<F: BinaryField + FieldBuffer> ButterflyBackend<F> for Avx512Backend<F> {
    #[inline]
    fn forward_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_forward_avx512(v4x_token(), low, high, coefficient);
    }

    #[inline]
    fn inverse_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_inverse_avx512(v4x_token(), low, high, coefficient);
    }

    #[inline]
    fn forward_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_avx512_prepared::<F>(
            v4x_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
            false,
        );
    }

    #[inline]
    fn inverse_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_avx512_prepared::<F>(
            v4x_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
            true,
        );
    }

    #[inline]
    fn forward_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_avx512_prepared::<F>(
            v4x_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
            false,
        );
    }

    #[inline]
    fn inverse_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_avx512_prepared::<F>(
            v4x_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
            true,
        );
    }

    #[inline]
    fn forward_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_avx512_prepared::<F>(
            v4x_token(),
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors.x86,
            nodes,
            coeffs,
            false,
        ) {
            let [top, lo, hi] = nodes;
            fused_forward_prepared::<F, Self>(q0, q2, factors, top);
            fused_forward_prepared::<F, Self>(q1, q3, factors, top);
            fused_forward_prepared::<F, Self>(q0, q1, factors, lo);
            fused_forward_prepared::<F, Self>(q2, q3, factors, hi);
        }
    }

    #[inline]
    fn inverse_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_avx512_prepared::<F>(
            v4x_token(),
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors.x86,
            nodes,
            coeffs,
            true,
        ) {
            let [top, lo, hi] = nodes;
            fused_inverse_prepared::<F, Self>(q0, q1, factors, lo);
            fused_inverse_prepared::<F, Self>(q2, q3, factors, hi);
            fused_inverse_prepared::<F, Self>(q0, q2, factors, top);
            fused_inverse_prepared::<F, Self>(q1, q3, factors, top);
        }
    }

    #[inline]
    fn forward_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_into_avx512_prepared::<F>(
            v4x_token(),
            [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
            src,
            factors.x86,
            nodes,
            coeffs,
            false,
        ) {
            let [s0, s1, s2, s3] = src;
            let [top, lo, hi] = nodes;
            fused_forward_into_prepared::<F, Self>(d0, d2, s0, s2, factors, top);
            fused_forward_into_prepared::<F, Self>(d1, d3, s1, s3, factors, top);
            fused_forward_prepared::<F, Self>(d0, d1, factors, lo);
            fused_forward_prepared::<F, Self>(d2, d3, factors, hi);
        }
    }

    #[inline]
    fn inverse_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_into_avx512_prepared::<F>(
            v4x_token(),
            [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
            src,
            factors.x86,
            nodes,
            coeffs,
            true,
        ) {
            let [s0, s1, s2, s3] = src;
            let [top, lo, hi] = nodes;
            fused_inverse_into_prepared::<F, Self>(d0, d1, s0, s1, factors, lo);
            fused_inverse_into_prepared::<F, Self>(d2, d3, s2, s3, factors, hi);
            fused_inverse_prepared::<F, Self>(d0, d2, factors, top);
            fused_inverse_prepared::<F, Self>(d1, d3, factors, top);
        }
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) struct GfniBackend<F>(PhantomData<fn() -> F>);

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
impl<F: BinaryField + FieldBuffer> ButterflyBackend<F> for GfniBackend<F> {
    #[inline]
    fn forward_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_forward_gfni(v3_gfni_crypto_token(), low, high, coefficient);
    }

    #[inline]
    fn inverse_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_inverse_gfni(v3_gfni_crypto_token(), low, high, coefficient);
    }

    #[inline]
    fn forward_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_gfni_prepared::<F, false>(
            v3_gfni_crypto_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn inverse_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_gfni_prepared::<F, true>(
            v3_gfni_crypto_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn forward_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_gfni_prepared::<F, false>(
            v3_gfni_crypto_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn inverse_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_gfni_prepared::<F, true>(
            v3_gfni_crypto_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn forward_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_gfni_prepared::<F, false>(
            v3_gfni_crypto_token(),
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [top, lo, hi] = nodes;
            fused_forward_prepared::<F, Self>(q0, q2, factors, top);
            fused_forward_prepared::<F, Self>(q1, q3, factors, top);
            fused_forward_prepared::<F, Self>(q0, q1, factors, lo);
            fused_forward_prepared::<F, Self>(q2, q3, factors, hi);
        }
    }

    #[inline]
    fn inverse_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_gfni_prepared::<F, true>(
            v3_gfni_crypto_token(),
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [top, lo, hi] = nodes;
            fused_inverse_prepared::<F, Self>(q0, q1, factors, lo);
            fused_inverse_prepared::<F, Self>(q2, q3, factors, hi);
            fused_inverse_prepared::<F, Self>(q0, q2, factors, top);
            fused_inverse_prepared::<F, Self>(q1, q3, factors, top);
        }
    }

    #[inline]
    fn forward_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_into_gfni_prepared::<F, false>(
            v3_gfni_crypto_token(),
            [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
            src,
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [s0, s1, s2, s3] = src;
            let [top, lo, hi] = nodes;
            fused_forward_into_prepared::<F, Self>(d0, d2, s0, s2, factors, top);
            fused_forward_into_prepared::<F, Self>(d1, d3, s1, s3, factors, top);
            fused_forward_prepared::<F, Self>(d0, d1, factors, lo);
            fused_forward_prepared::<F, Self>(d2, d3, factors, hi);
        }
    }

    #[inline]
    fn inverse_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_into_gfni_prepared::<F, true>(
            v3_gfni_crypto_token(),
            [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
            src,
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [s0, s1, s2, s3] = src;
            let [top, lo, hi] = nodes;
            fused_inverse_into_prepared::<F, Self>(d0, d1, s0, s1, factors, lo);
            fused_inverse_into_prepared::<F, Self>(d2, d3, s2, s3, factors, hi);
            fused_inverse_prepared::<F, Self>(d0, d2, factors, top);
            fused_inverse_prepared::<F, Self>(d1, d3, factors, top);
        }
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) struct Avx2Backend<F>(PhantomData<fn() -> F>);

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
impl<F: BinaryField + FieldBuffer> ButterflyBackend<F> for Avx2Backend<F> {
    #[inline]
    fn forward_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_forward_avx2(v3_token(), low, high, coefficient);
    }

    #[inline]
    fn inverse_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_inverse_avx2(v3_token(), low, high, coefficient);
    }

    #[inline]
    fn forward_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_avx2_prepared::<F, false>(
            v3_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn inverse_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_avx2_prepared::<F, true>(
            v3_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn forward_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_avx2_prepared::<F, false>(
            v3_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn inverse_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_avx2_prepared::<F, true>(
            v3_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn forward_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_avx2_prepared::<F, false>(
            v3_token(),
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [top, lo, hi] = nodes;
            fused_forward_prepared::<F, Self>(q0, q2, factors, top);
            fused_forward_prepared::<F, Self>(q1, q3, factors, top);
            fused_forward_prepared::<F, Self>(q0, q1, factors, lo);
            fused_forward_prepared::<F, Self>(q2, q3, factors, hi);
        }
    }

    #[inline]
    fn inverse_radix4_prepared(
        quarters: [&mut [u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [q0, q1, q2, q3] = quarters;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_avx2_prepared::<F, true>(
            v3_token(),
            [&mut *q0, &mut *q1, &mut *q2, &mut *q3],
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [top, lo, hi] = nodes;
            fused_inverse_prepared::<F, Self>(q0, q1, factors, lo);
            fused_inverse_prepared::<F, Self>(q2, q3, factors, hi);
            fused_inverse_prepared::<F, Self>(q0, q2, factors, top);
            fused_inverse_prepared::<F, Self>(q1, q3, factors, top);
        }
    }

    #[inline]
    fn forward_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_into_avx2_prepared::<F, false>(
            v3_token(),
            [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
            src,
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [s0, s1, s2, s3] = src;
            let [top, lo, hi] = nodes;
            fused_forward_into_prepared::<F, Self>(d0, d2, s0, s2, factors, top);
            fused_forward_into_prepared::<F, Self>(d1, d3, s1, s3, factors, top);
            fused_forward_prepared::<F, Self>(d0, d1, factors, lo);
            fused_forward_prepared::<F, Self>(d2, d3, factors, hi);
        }
    }

    #[inline]
    fn inverse_radix4_into_prepared(
        dst: [&mut [u8]; 4],
        src: [&[u8]; 4],
        factors: FactorView<'_, F>,
        nodes: [usize; 3],
    ) {
        let [d0, d1, d2, d3] = dst;
        let coeffs = [
            factors.elements[nodes[0]],
            factors.elements[nodes[1]],
            factors.elements[nodes[2]],
        ];
        if !x86::radix4_into_avx2_prepared::<F, true>(
            v3_token(),
            [&mut *d0, &mut *d1, &mut *d2, &mut *d3],
            src,
            factors.x86,
            nodes,
            coeffs,
        ) {
            let [s0, s1, s2, s3] = src;
            let [top, lo, hi] = nodes;
            fused_inverse_into_prepared::<F, Self>(d0, d1, s0, s1, factors, lo);
            fused_inverse_into_prepared::<F, Self>(d2, d3, s2, s3, factors, hi);
            fused_inverse_prepared::<F, Self>(d0, d2, factors, top);
            fused_inverse_prepared::<F, Self>(d1, d3, factors, top);
        }
    }
}

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
pub(crate) struct Ssse3Backend<F>(PhantomData<fn() -> F>);

#[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
impl<F: BinaryField + FieldBuffer> ButterflyBackend<F> for Ssse3Backend<F> {
    #[inline]
    fn forward_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_forward_ssse3(v2_token(), low, high, coefficient);
    }

    #[inline]
    fn inverse_nonzero(low: &mut [u8], high: &mut [u8], coefficient: Elem<F>) {
        x86::fused_inverse_ssse3(v2_token(), low, high, coefficient);
    }

    #[inline]
    fn forward_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_ssse3_prepared::<F, false>(
            v2_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn inverse_prepared(low: &mut [u8], high: &mut [u8], factors: FactorView<'_, F>, node: usize) {
        x86::fused_ssse3_prepared::<F, true>(
            v2_token(),
            low,
            high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn forward_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_ssse3_prepared::<F, false>(
            v2_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }

    #[inline]
    fn inverse_into_prepared(
        dst_low: &mut [u8],
        dst_high: &mut [u8],
        src_low: &[u8],
        src_high: &[u8],
        factors: FactorView<'_, F>,
        node: usize,
    ) {
        x86::fused_into_ssse3_prepared::<F, true>(
            v2_token(),
            dst_low,
            dst_high,
            src_low,
            src_high,
            factors.x86,
            node,
            factors.elements[node],
        );
    }
}

/// Dispatch a kernel-generic walker onto the process backend for field `F`.
///
/// Expands `$function::<F, B>(args…)` with `B` the selected backend tag, so
/// the entire walker monomorphizes onto one backend per call.
macro_rules! dispatch_butterfly {
    ($field:ty, $function:ident ($($argument:expr),* $(,)?)) => {
        match $crate::kernel::backend_for::<$field>() {
            $crate::kernel::Backend::Scalar => {
                $function::<$field, $crate::kernel::ScalarBackend<$field>>($($argument),*)
            }
            #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
            $crate::kernel::Backend::V4x => {
                $function::<$field, $crate::kernel::Avx512Backend<$field>>($($argument),*)
            }
            #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
            $crate::kernel::Backend::V3GfniCrypto => {
                $function::<$field, $crate::kernel::GfniBackend<$field>>($($argument),*)
            }
            #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
            $crate::kernel::Backend::V3 => {
                $function::<$field, $crate::kernel::Avx2Backend<$field>>($($argument),*)
            }
            #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
            $crate::kernel::Backend::V2 => {
                $function::<$field, $crate::kernel::Ssse3Backend<$field>>($($argument),*)
            }
            // backend_for never yields a backend outside the cfg'd set; the
            // wildcard only covers `Backend`'s non-exhaustiveness.
            #[allow(unreachable_patterns)]
            _ => $function::<$field, $crate::kernel::ScalarBackend<$field>>($($argument),*),
        }
    };
}

// Walkers in `transform` call this through the path re-export.
pub(crate) use dispatch_butterfly;

/// Fused forward butterfly on backend `B`, with fast paths for the trivial
/// coefficients: zero couples the halves with one XOR (`high ^= low`, `low`
/// untouched) and one swaps their roles through two XORs (`low' = low ⊕
/// high`, `high' = low`).
#[inline]
pub(crate) fn fused_forward_backend<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    debug_assert_eq!(low.len(), high.len());
    debug_assert_eq!(low.len() % F::BYTES, 0);
    if coefficient.is_zero() {
        fgf::ops::add_assign::<F>(high, low);
    } else if coefficient.is_one() {
        fgf::ops::add_assign::<F>(low, high);
        fgf::ops::add_assign::<F>(high, low);
    } else {
        B::forward_nonzero(low, high, coefficient);
    }
}

/// Fused inverse butterfly on backend `B`, with the same trivial-coefficient
/// fast paths: zero couples the halves with one XOR; under one, `low' = high`
/// and `high' = low ⊕ high`.
#[inline]
pub(crate) fn fused_inverse_backend<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    debug_assert_eq!(low.len(), high.len());
    debug_assert_eq!(low.len() % F::BYTES, 0);
    if coefficient.is_zero() {
        fgf::ops::add_assign::<F>(high, low);
    } else if coefficient.is_one() {
        fgf::ops::add_assign::<F>(high, low);
        fgf::ops::add_assign::<F>(low, high);
    } else {
        B::inverse_nonzero(low, high, coefficient);
    }
}

/// Prepared-factor fused forward butterfly on backend `B`.
#[inline]
pub(crate) fn fused_forward_prepared<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    low: &mut [u8],
    high: &mut [u8],
    factors: FactorView<'_, F>,
    node: usize,
) {
    debug_assert_eq!(low.len(), high.len());
    debug_assert_eq!(low.len() % F::BYTES, 0);
    let coefficient = factors.elements[node];
    if coefficient.is_zero() {
        fgf::ops::add_assign::<F>(high, low);
    } else if coefficient.is_one() {
        fgf::ops::add_assign::<F>(low, high);
        fgf::ops::add_assign::<F>(high, low);
    } else {
        B::forward_prepared(low, high, factors, node);
    }
}

/// Prepared-factor fused inverse butterfly on backend `B`.
#[inline]
pub(crate) fn fused_inverse_prepared<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    low: &mut [u8],
    high: &mut [u8],
    factors: FactorView<'_, F>,
    node: usize,
) {
    debug_assert_eq!(low.len(), high.len());
    debug_assert_eq!(low.len() % F::BYTES, 0);
    let coefficient = factors.elements[node];
    if coefficient.is_zero() {
        fgf::ops::add_assign::<F>(high, low);
    } else if coefficient.is_one() {
        fgf::ops::add_assign::<F>(high, low);
        fgf::ops::add_assign::<F>(low, high);
    } else {
        B::inverse_prepared(low, high, factors, node);
    }
}

/// Prepared-factor out-of-place fused forward butterfly on backend `B`.
#[inline]
pub(crate) fn fused_forward_into_prepared<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    factors: FactorView<'_, F>,
    node: usize,
) {
    debug_assert_eq!(dst_low.len(), dst_high.len());
    debug_assert_eq!(dst_low.len(), src_low.len());
    debug_assert_eq!(dst_low.len(), src_high.len());
    debug_assert_eq!(dst_low.len() % F::BYTES, 0);
    let coefficient = factors.elements[node];
    if coefficient.is_zero() {
        dst_low.copy_from_slice(src_low);
        dst_high.copy_from_slice(src_high);
        if F::DEGREE < F::STORAGE_BITS {
            fgf::ops::canonicalize_assign::<F>(dst_low);
            fgf::ops::canonicalize_assign::<F>(dst_high);
        }
        fgf::ops::add_assign::<F>(dst_high, dst_low);
    } else if coefficient.is_one() {
        dst_low.copy_from_slice(src_high);
        dst_high.copy_from_slice(src_low);
        if F::DEGREE < F::STORAGE_BITS {
            fgf::ops::canonicalize_assign::<F>(dst_low);
            fgf::ops::canonicalize_assign::<F>(dst_high);
        }
        fgf::ops::add_assign::<F>(dst_low, dst_high);
    } else {
        B::forward_into_prepared(dst_low, dst_high, src_low, src_high, factors, node);
    }
}

/// Prepared-factor out-of-place fused inverse butterfly on backend `B`.
#[inline]
pub(crate) fn fused_inverse_into_prepared<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
    dst_low: &mut [u8],
    dst_high: &mut [u8],
    src_low: &[u8],
    src_high: &[u8],
    factors: FactorView<'_, F>,
    node: usize,
) {
    debug_assert_eq!(dst_low.len(), dst_high.len());
    debug_assert_eq!(dst_low.len(), src_low.len());
    debug_assert_eq!(dst_low.len(), src_high.len());
    debug_assert_eq!(dst_low.len() % F::BYTES, 0);
    let coefficient = factors.elements[node];
    if coefficient.is_zero() {
        dst_low.copy_from_slice(src_low);
        dst_high.copy_from_slice(src_high);
        if F::DEGREE < F::STORAGE_BITS {
            fgf::ops::canonicalize_assign::<F>(dst_low);
            fgf::ops::canonicalize_assign::<F>(dst_high);
        }
        fgf::ops::add_assign::<F>(dst_high, dst_low);
    } else if coefficient.is_one() {
        dst_low.copy_from_slice(src_high);
        dst_high.copy_from_slice(src_low);
        if F::DEGREE < F::STORAGE_BITS {
            fgf::ops::canonicalize_assign::<F>(dst_low);
            fgf::ops::canonicalize_assign::<F>(dst_high);
        }
        fgf::ops::add_assign::<F>(dst_high, dst_low);
    } else {
        B::inverse_into_prepared(dst_low, dst_high, src_low, src_high, factors, node);
    }
}

/// Fused forward butterfly over two equal-length interleaved byte halves:
/// `low' = low ⊕ c·high`, `high' = low' ⊕ high`.
///
/// Each half is read and written once. Dispatches to the best backend for
/// `F`; for repeated calls over the same backend (transform walkers), the
/// in-crate `dispatch_butterfly!` hoists dispatch out of the recursion.
///
/// # Panics
/// Panics if `low` and `high` differ in length or hold a partial trailing
/// element.
// Reachable only through the `internals` facade.
#[allow(dead_code)]
#[inline]
pub fn fused_forward<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    assert_eq!(
        low.len(),
        high.len(),
        "fused_forward: butterfly halves must have equal length"
    );
    assert_eq!(
        low.len() % F::BYTES,
        0,
        "fused_forward: partial trailing element"
    );
    crate::kernel::dispatch_butterfly!(F, fused_forward_backend(low, high, coefficient));
}

/// Fused inverse butterfly: `high' = high ⊕ low`, `low' = low ⊕ c·high'`.
///
/// Undoes [`fused_forward`] with the same coefficient.
///
/// # Panics
/// Panics if `low` and `high` differ in length or hold a partial trailing
/// element.
// Reachable only through the `internals` facade.
#[allow(dead_code)]
#[inline]
pub fn fused_inverse<F: BinaryField + FieldBuffer>(
    low: &mut [u8],
    high: &mut [u8],
    coefficient: Elem<F>,
) {
    assert_eq!(
        low.len(),
        high.len(),
        "fused_inverse: butterfly halves must have equal length"
    );
    assert_eq!(
        low.len() % F::BYTES,
        0,
        "fused_inverse: partial trailing element"
    );
    crate::kernel::dispatch_butterfly!(F, fused_inverse_backend(low, high, coefficient));
}

#[cfg(test)]
mod tests {
    use super::*;
    use ::alloc::vec::Vec;
    use fgf::binary::{AES, Cantor, Normal, Polynomial, RS, Rijndael32, Rijndael64};

    // The crate names the AES-basis field only where the SIMD kernels that
    // serve it compile; the scalar reference is exercised in every build.
    type Gf8Aes = FiniteField<2, 8, Polynomial<AES>>;

    type Gf8Rs = FiniteField<2, 8, Polynomial<RS>>;
    type Gf8P12D = FiniteField<2, 8, Polynomial<0x12D>>;
    type Gf8Normal = FiniteField<2, 8, Normal<AES, 0x20>>;
    type Gf8Cantor = FiniteField<2, 8, Cantor<AES, 0x20>>;
    type FanPaar8 = FiniteField<2, 8, Extension<fgf::binary::FanPaar8, 2>>;
    type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
    type FanPaar64 = FiniteField<2, 64, Extension<fgf::binary::FanPaar64, 2>>;

    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    fn direct_kernel_available<F: FieldBuffer>(backend: Backend, available: bool) -> bool {
        use ::std::io::Write;

        // Write directly: libtest captures print macros on passing tests,
        // which would hide unsupported tiers during an ordinary sweep.
        writeln!(
            ::std::io::stderr().lock(),
            "INFO direct kernel check backend={} field={} status={} reason={}",
            backend.name(),
            ::core::any::type_name::<F>(),
            if available { "running" } else { "skipped" },
            if available {
                "host_supported"
            } else {
                "host_unsupported"
            },
        )
        .expect("write direct-kernel capability report");
        available
    }

    #[test]
    // `backend()` and `backend_for` always land on a tier the crate
    // implements (or Scalar), never a backend without kernels.
    fn resolved_backend_is_in_supported_tiers() {
        assert!(BUTTERFLY_FFT_TIERS.contains(&backend()));
        // Byte fields and the AES tower ride the process tier.
        assert!(BUTTERFLY_FFT_TIERS.contains(&backend_for::<Gf8Aes>()));
        assert!(BUTTERFLY_FFT_TIERS.contains(&backend_for::<Gf8Rs>()));
        assert!(BUTTERFLY_FFT_TIERS.contains(&backend_for::<FanPaar8>()));
        assert!(BUTTERFLY_FFT_TIERS.contains(&backend_for::<Gf16>()));
        // Wider fields have no butterfly kernels: always Scalar.
        assert_eq!(backend_for::<Gf32>(), Backend::Scalar);
        assert_eq!(backend_for::<FanPaar64>(), Backend::Scalar);
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    #[test]
    fn x86_gfni_resolution_implies_host_features() {
        // The summon() proof is simdispatch's; here we only sanity-check the
        // self-consistency a resolved GFNI tier implies the host really has
        // AVX2+GFNI (garble guard for the selection wiring).
        if backend() == Backend::V3GfniCrypto {
            assert!(X86_TOKENS.v3_gfni_crypto.is_some());
        }
    }

    /// The elements named by raw coordinate words, for any binary field.
    fn raw_coefficients<F: BinaryField>(values: &[u64]) -> Vec<Elem<F>> {
        values
            .iter()
            .map(|&value| {
                Elem::<F>::from_index(u128::from(value)).expect("coefficient in field range")
            })
            .collect()
    }

    fn pattern(seed: u8, len: usize) -> Vec<u8> {
        let mut bytes = Vec::with_capacity(len);
        let mut x = seed;
        for _ in 0..len {
            bytes.push(x);
            x = x.wrapping_mul(29).wrapping_add(0xa5);
        }
        bytes
    }

    /// Forward then inverse restores every lane's field value, compared as
    /// decoded elements so the check does not depend on byte canonization.
    fn roundtrip_matches_values<F: BinaryField + FieldBuffer>(
        low: &[u8],
        high: &[u8],
        coefficient: Elem<F>,
    ) {
        let original_low = low.to_vec();
        let original_high = high.to_vec();
        let (mut forward_low, mut forward_high) = (original_low.clone(), original_high.clone());
        scalar::fused_forward::<F>(&mut forward_low, &mut forward_high, coefficient);
        scalar::fused_inverse::<F>(&mut forward_low, &mut forward_high, coefficient);
        for ((got, want), (got_high, want_high)) in forward_low
            .chunks_exact(F::BYTES)
            .zip(original_low.chunks_exact(F::BYTES))
            .zip(
                forward_high
                    .chunks_exact(F::BYTES)
                    .zip(original_high.chunks_exact(F::BYTES)),
            )
        {
            assert_eq!(F::decode(got), F::decode(want), "low lane not restored");
            assert_eq!(
                F::decode(got_high),
                F::decode(want_high),
                "high lane not restored"
            );
        }
    }

    /// Byte lengths covering empty, sub-lane, exact-lane, packet, and tailed shapes.
    fn lengths(bytes_per_elem: usize) -> Vec<usize> {
        const BYTE_LENGTHS: &[usize] = &[
            0, 1, 2, 3, 4, 6, 7, 8, 9, 15, 16, 17, 24, 30, 31, 32, 33, 48, 56, 62, 63, 64, 65, 66,
            72, 80, 88, 96, 120, 127, 128, 1344, 1400, 1408,
        ];
        BYTE_LENGTHS
            .iter()
            .copied()
            .filter(|&len| len % bytes_per_elem == 0)
            .collect()
    }

    fn scalar_roundtrip<F: BinaryField + FieldBuffer>(coefficients: &[Elem<F>]) {
        for &coefficient in coefficients {
            for len in lengths(F::BYTES) {
                let low = pattern(0x11, len);
                let high = pattern(0x97, len);
                let (original_low, original_high) = (low.clone(), high.clone());
                let (mut low, mut high) = (low, high);
                scalar::fused_forward::<F>(&mut low, &mut high, coefficient);
                scalar::fused_inverse::<F>(&mut low, &mut high, coefficient);
                assert_eq!(low, original_low, "low not restored at len {len}");
                assert_eq!(high, original_high, "high not restored at len {len}");
            }
        }
    }

    #[test]
    fn scalar_roundtrip_aes8_and_rijndael16() {
        scalar_roundtrip::<Gf8Aes>(&raw_coefficients::<Gf8Aes>(&[
            0x00, 0x01, 0x02, 0x03, 0x53, 0xff,
        ]));
        scalar_roundtrip::<Gf16>(&raw_coefficients::<Gf16>(&[
            0x0000, 0x0001, 0x0108, 0x9b37, 0xffff,
        ]));
    }

    #[test]
    fn scalar_forward_matches_element_math_aes8() {
        for coefficient in raw_coefficients::<Gf8Aes>(&[0x00, 0x01, 0x03, 0xff]) {
            for len in lengths(1) {
                let low = pattern(0x3d, len);
                let high = pattern(0xc2, len);
                let mut expected_low = low.clone();
                let mut expected_high = high.clone();
                for (l, h) in expected_low.iter_mut().zip(&mut expected_high) {
                    let lo = Elem::<Gf8Aes>::from_index(u128::from(*l)).unwrap();
                    let hi = Elem::<Gf8Aes>::from_index(u128::from(*h)).unwrap();
                    let new_low = lo.add(coefficient.mul(hi));
                    *l = u8::try_from(new_low.to_index()).expect("degree-8 index fits u8");
                    *h = u8::try_from(hi.add(new_low).to_index()).expect("degree-8 index fits u8");
                }
                let (mut low, mut high) = (low, high);
                scalar::fused_forward::<Gf8Aes>(&mut low, &mut high, coefficient);
                assert_eq!(low, expected_low);
                assert_eq!(high, expected_high);
            }
        }
    }

    #[test]
    fn scalar_forward_matches_element_math_rijndael16() {
        for coefficient in raw_coefficients::<Gf16>(&[0x0000, 0x0001, 0x0108, 0xbeef]) {
            for len in lengths(2) {
                let low = pattern(0x3d, len);
                let high = pattern(0xc2, len);
                let mut expected_low = low.clone();
                let mut expected_high = high.clone();
                for start in (0..expected_low.len()).step_by(2) {
                    let (l, h) = (
                        &mut expected_low[start..start + 2],
                        &mut expected_high[start..start + 2],
                    );
                    let lo = <Gf16 as FieldBuffer>::decode(l);
                    let hi = <Gf16 as FieldBuffer>::decode(h);
                    let new_low = lo.add(coefficient.mul(hi));
                    <Gf16 as FieldBuffer>::encode(l, new_low);
                    <Gf16 as FieldBuffer>::encode(h, hi.add(new_low));
                }
                let (mut low, mut high) = (low, high);
                scalar::fused_forward::<Gf16>(&mut low, &mut high, coefficient);
                assert_eq!(low, expected_low);
                assert_eq!(high, expected_high);
            }
        }
    }

    #[test]
    fn public_butterflies_roundtrip() {
        fn check<F: BinaryField + FieldBuffer>(coefficients: &[Elem<F>]) {
            for &coefficient in coefficients {
                for len in lengths(F::BYTES) {
                    let low = pattern(0x5b, len);
                    let high = pattern(0xe4, len);
                    let (original_low, original_high) = (low.clone(), high.clone());
                    let (mut low, mut high) = (low, high);
                    fused_forward::<F>(&mut low, &mut high, coefficient);
                    fused_inverse::<F>(&mut low, &mut high, coefficient);
                    assert_eq!(low, original_low);
                    assert_eq!(high, original_high);
                }
            }
        }
        let byte_coefficients: &[u64] = &[0x00, 0x01, 0x53, 0xff];
        check::<Gf8Aes>(&raw_coefficients::<Gf8Aes>(byte_coefficients));
        check::<Gf8Rs>(&raw_coefficients::<Gf8Rs>(byte_coefficients));
        check::<Gf8P12D>(&raw_coefficients::<Gf8P12D>(byte_coefficients));
        check::<Gf8Normal>(&raw_coefficients::<Gf8Normal>(byte_coefficients));
        check::<Gf8Cantor>(&raw_coefficients::<Gf8Cantor>(byte_coefficients));
        check::<FanPaar8>(&raw_coefficients::<FanPaar8>(byte_coefficients));
        check::<Gf16>(&raw_coefficients::<Gf16>(&[0x0000, 0x0001, 0x0108, 0x9b37]));
        // Fields without dedicated butterflies run the portable kernels.
        check::<Gf32>(&raw_coefficients::<Gf32>(&[
            0x0000,
            0x0001,
            0x0100_0100,
            0xffff_ffff,
        ]));
        check::<FanPaar64>(&raw_coefficients::<FanPaar64>(&[
            0,
            1,
            0x070f_870d_cd9c_1d88,
        ]));
    }

    #[test]
    fn public_forward_zero_coefficient_is_xor_coupling() {
        fn check<F: BinaryField + FieldBuffer>() {
            for len in lengths(F::BYTES) {
                let low = pattern(0x77, len);
                let high = pattern(0x08, len);
                let expected_high: Vec<u8> = high.iter().zip(&low).map(|(h, l)| h ^ l).collect();
                let original_low = low.clone();
                let (mut low, mut high) = (low, high);
                fused_forward::<F>(&mut low, &mut high, Elem::<F>::ZERO);
                assert_eq!(low, original_low, "low must be untouched");
                assert_eq!(high, expected_high);
            }
        }
        check::<Gf8Aes>();
        check::<Gf16>();
    }

    /// The unit-coefficient fast paths must equal the general butterfly with
    /// `c = 1`: forward maps `(l, h)` to `(l⊕h, l)`, inverse to `(h, h⊕l)`,
    /// and the pair undoes itself.
    #[test]
    fn one_coefficient_fast_paths_match_xor_semantics() {
        fn check<F: BinaryField + FieldBuffer>() {
            for len in lengths(F::BYTES) {
                let low = pattern(0x5a, len);
                let high = pattern(0xc3, len);
                let expected: Vec<u8> = low.iter().zip(&high).map(|(l, h)| l ^ h).collect();

                let mut forward = (low.clone(), high.clone());
                fused_forward::<F>(&mut forward.0, &mut forward.1, Elem::<F>::ONE);
                assert_eq!(forward.0, expected, "forward-one low");
                assert_eq!(forward.1, low, "forward-one high");

                let mut inverse = (low.clone(), high.clone());
                fused_inverse::<F>(&mut inverse.0, &mut inverse.1, Elem::<F>::ONE);
                assert_eq!(inverse.0, high, "inverse-one low");
                assert_eq!(inverse.1, expected, "inverse-one high");

                // The fast paths must still undo each other.
                fused_inverse::<F>(&mut forward.0, &mut forward.1, Elem::<F>::ONE);
                assert_eq!(forward.0, low);
                assert_eq!(forward.1, high);

                // And agree with the scalar reference at the same coefficient.
                let (mut reference_low, mut reference_high) = (low.clone(), high.clone());
                scalar::fused_forward::<F>(&mut reference_low, &mut reference_high, Elem::<F>::ONE);
                let (mut fast_low, mut fast_high) = (low.clone(), high.clone());
                fused_forward::<F>(&mut fast_low, &mut fast_high, Elem::<F>::ONE);
                assert_eq!(fast_low, reference_low);
                assert_eq!(fast_high, reference_high);
            }
        }
        check::<Gf8Aes>();
        check::<Gf16>();
    }

    /// Compare one concrete SIMD backend against the scalar reference in
    /// both directions independently. A round trip is insufficient because
    /// paired forward/inverse errors can cancel.
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    fn differential_backend<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
        label: &str,
        coefficients: &[Elem<F>],
    ) {
        for &coefficient in coefficients {
            for len in lengths(F::BYTES) {
                let low = pattern(0x2e, len);
                let high = pattern(0xd1, len);

                let mut expected_low = low.clone();
                let mut expected_high = high.clone();
                scalar::fused_forward::<F>(&mut expected_low, &mut expected_high, coefficient);
                let mut actual_low = low.clone();
                let mut actual_high = high.clone();
                fused_forward_backend::<F, B>(&mut actual_low, &mut actual_high, coefficient);
                assert_eq!(
                    actual_low, expected_low,
                    "{label} forward low diverged at len {len}"
                );
                assert_eq!(
                    actual_high, expected_high,
                    "{label} forward high diverged at len {len}"
                );

                let mut expected_low = low.clone();
                let mut expected_high = high.clone();
                scalar::fused_inverse::<F>(&mut expected_low, &mut expected_high, coefficient);
                let mut actual_low = low;
                let mut actual_high = high;
                fused_inverse_backend::<F, B>(&mut actual_low, &mut actual_high, coefficient);
                assert_eq!(
                    actual_low, expected_low,
                    "{label} inverse low diverged at len {len}"
                );
                assert_eq!(
                    actual_high, expected_high,
                    "{label} inverse high diverged at len {len}"
                );
            }
        }
    }

    /// The trivial coefficients must also reach the SIMD kernels past the
    /// public fast paths: `fused_forward_backend` intercepts zero and one
    /// before the backend runs, so the ordinary differential loop never
    /// exercises the kernels with them.
    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    fn differential_backend_trivial_coefficients<
        F: BinaryField + FieldBuffer,
        B: ButterflyBackend<F>,
    >(
        label: &str,
    ) {
        for coefficient in [Elem::<F>::ZERO, Elem::<F>::ONE] {
            for len in lengths(F::BYTES) {
                let low = pattern(0x2e, len);
                let high = pattern(0xd1, len);

                let mut expected_low = low.clone();
                let mut expected_high = high.clone();
                scalar::fused_forward::<F>(&mut expected_low, &mut expected_high, coefficient);
                let mut actual_low = low;
                let mut actual_high = high;
                B::forward_nonzero(&mut actual_low, &mut actual_high, coefficient);
                assert_eq!(
                    actual_low, expected_low,
                    "{label} forward-zero/one low diverged at len {len}"
                );
                assert_eq!(
                    actual_high, expected_high,
                    "{label} forward-zero/one high diverged at len {len}"
                );

                let mut low = pattern(0x2e, len);
                let mut high = pattern(0xd1, len);
                let mut expected_low = low.clone();
                let mut expected_high = high.clone();
                scalar::fused_inverse::<F>(&mut expected_low, &mut expected_high, coefficient);
                B::inverse_nonzero(&mut low, &mut high, coefficient);
                assert_eq!(
                    low, expected_low,
                    "{label} inverse-zero/one low at len {len}"
                );
                assert_eq!(
                    high, expected_high,
                    "{label} inverse-zero/one high at len {len}"
                );
            }
        }
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    fn differential_prepared<F: BinaryField + FieldBuffer, B: ButterflyBackend<F>>(
        backend: Backend,
        coefficients: &[Elem<F>],
    ) {
        let prepared = x86::prepare_x86_factors(coefficients, backend);
        let view = FactorView {
            elements: coefficients,
            x86: &prepared,
        };
        let n = coefficients.len();
        let triples = [[0, 1 % n, 2 % n], [2 % n, 3 % n, 4 % n]];
        for nodes in triples {
            for len in lengths(F::BYTES) {
                let src: [Vec<u8>; 4] = [
                    pattern(0x11, len),
                    pattern(0x37, len),
                    pattern(0x73, len),
                    pattern(0xc9, len),
                ];
                let sref = [
                    src[0].as_slice(),
                    src[1].as_slice(),
                    src[2].as_slice(),
                    src[3].as_slice(),
                ];
                let mut dst_r4 = [
                    vec![0u8; len],
                    vec![0u8; len],
                    vec![0u8; len],
                    vec![0u8; len],
                ];
                let [d0, d1, d2, d3] = &mut dst_r4;
                B::forward_radix4_into_prepared([d0, d1, d2, d3], sref, view, nodes);
                let mut expected = src.clone();
                let [e0, e1, e2, e3] = &mut expected;
                ScalarBackend::<F>::forward_radix4_prepared([e0, e1, e2, e3], view, nodes);
                assert_eq!(
                    dst_r4, expected,
                    "radix4 forward_into diverged for nodes {nodes:?} at len {len}"
                );

                let mut in_place = src.clone();
                let [p0, p1, p2, p3] = &mut in_place;
                B::forward_radix4_prepared([p0, p1, p2, p3], view, nodes);
                assert_eq!(
                    in_place, expected,
                    "radix4 forward diverged for nodes {nodes:?} at len {len}"
                );

                let mut inv_into = [
                    vec![0u8; len],
                    vec![0u8; len],
                    vec![0u8; len],
                    vec![0u8; len],
                ];
                let [i0, i1, i2, i3] = &mut inv_into;
                B::inverse_radix4_into_prepared(
                    [i0, i1, i2, i3],
                    [
                        expected[0].as_slice(),
                        expected[1].as_slice(),
                        expected[2].as_slice(),
                        expected[3].as_slice(),
                    ],
                    view,
                    nodes,
                );
                assert_eq!(
                    inv_into, src,
                    "radix4 inverse_into diverged for nodes {nodes:?} at len {len}"
                );

                let [p0, p1, p2, p3] = &mut in_place;
                B::inverse_radix4_prepared([p0, p1, p2, p3], view, nodes);
                assert_eq!(
                    in_place, src,
                    "radix4 inverse diverged for nodes {nodes:?} at len {len}"
                );

                // Single-node prepared radix-2 in-place and out-of-place.
                let mut expected_l = src[0].clone();
                let mut expected_h = src[1].clone();
                ScalarBackend::<F>::forward_prepared(
                    &mut expected_l,
                    &mut expected_h,
                    view,
                    nodes[0],
                );
                let mut dl = vec![0u8; len];
                let mut dh = vec![0u8; len];
                B::forward_into_prepared(&mut dl, &mut dh, &src[0], &src[1], view, nodes[0]);
                assert_eq!(dl, expected_l);
                assert_eq!(dh, expected_h);
                let mut il = src[0].clone();
                let mut ih = src[1].clone();
                B::forward_prepared(&mut il, &mut ih, view, nodes[0]);
                assert_eq!(il, expected_l);
                assert_eq!(ih, expected_h);
                let mut rl = vec![0u8; len];
                let mut rh = vec![0u8; len];
                B::inverse_into_prepared(&mut rl, &mut rh, &dl, &dh, view, nodes[0]);
                assert_eq!(rl, src[0]);
                assert_eq!(rh, src[1]);
                B::inverse_prepared(&mut il, &mut ih, view, nodes[0]);
                assert_eq!(il, src[0]);
                assert_eq!(ih, src[1]);
            }
        }
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    fn differential_x86<F: BinaryField + FieldBuffer>(coefficients: &[Elem<F>]) {
        #[cfg(all(feature = "simd512", target_arch = "x86_64"))]
        if direct_kernel_available::<F>(Backend::V4x, X86_TOKENS.v4x.is_some()) {
            differential_backend::<F, Avx512Backend<F>>("avx512", coefficients);
            differential_backend_trivial_coefficients::<F, Avx512Backend<F>>("avx512");
            differential_prepared::<F, Avx512Backend<F>>(Backend::V4x, coefficients);
        }
        if direct_kernel_available::<F>(Backend::V3GfniCrypto, X86_TOKENS.v3_gfni_crypto.is_some())
        {
            differential_backend::<F, GfniBackend<F>>("gfni", coefficients);
            differential_backend_trivial_coefficients::<F, GfniBackend<F>>("gfni");
            differential_prepared::<F, GfniBackend<F>>(Backend::V3GfniCrypto, coefficients);
        }
        if direct_kernel_available::<F>(Backend::V3, X86_TOKENS.v3.is_some()) {
            differential_backend::<F, Avx2Backend<F>>("avx2", coefficients);
            differential_backend_trivial_coefficients::<F, Avx2Backend<F>>("avx2");
            differential_prepared::<F, Avx2Backend<F>>(Backend::V3, coefficients);
        }
        if direct_kernel_available::<F>(Backend::V2, X86_TOKENS.v2.is_some()) {
            differential_backend::<F, Ssse3Backend<F>>("ssse3", coefficients);
            differential_backend_trivial_coefficients::<F, Ssse3Backend<F>>("ssse3");
            differential_prepared::<F, Ssse3Backend<F>>(Backend::V2, coefficients);
        }
    }

    #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
    #[test]
    fn x86_backends_match_scalar_in_both_directions() {
        let byte_coefficients: &[u64] = &[0x00, 0x01, 0x02, 0x53, 0xff];
        differential_x86::<Gf8Aes>(&raw_coefficients::<Gf8Aes>(byte_coefficients));
        differential_x86::<Gf8Rs>(&raw_coefficients::<Gf8Rs>(byte_coefficients));
        differential_x86::<Gf8P12D>(&raw_coefficients::<Gf8P12D>(byte_coefficients));
        differential_x86::<Gf8Normal>(&raw_coefficients::<Gf8Normal>(byte_coefficients));
        differential_x86::<Gf8Cantor>(&raw_coefficients::<Gf8Cantor>(byte_coefficients));
        differential_x86::<FanPaar8>(&raw_coefficients::<FanPaar8>(byte_coefficients));
        differential_x86::<Gf16>(&raw_coefficients::<Gf16>(&[
            0x0000, 0x0001, 0x0108, 0x9b37, 0xffff,
        ]));
        differential_x86::<Gf32>(&raw_coefficients::<Gf32>(&[
            0x0000,
            0x0001,
            0x0100_0100,
            0xffff_ffff,
        ]));
    }

    /// The portable scalar kernels stay total over every binary field row,
    /// not only the byte and `Rijndael16` rows with dedicated butterflies:
    /// the butterfly body is generic over the byte encoding and works at
    /// every binary width, including a flat degree-12 polynomial basis.
    #[test]
    fn scalar_kernels_roundtrip_wide_binary_fields() {
        fn check<F: BinaryField + FieldBuffer>(coefficients: &[u64]) {
            for &coefficient in &raw_coefficients::<F>(coefficients) {
                for len in lengths(F::BYTES) {
                    roundtrip_matches_values::<F>(
                        &pattern(0x9d, len),
                        &pattern(0xe1, len),
                        coefficient,
                    );
                }
            }
        }

        type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
        type Gf12 = FiniteField<2, 12, Polynomial<0x1009>>;

        check::<Gf32>(&[0, 1, 0x0100_0100, 0xffff_ffff]);
        check::<Gf64>(&[0, 1, 0x070f_870d_cd9c_1d88, u64::MAX]);
        check::<FanPaar64>(&[0, 1, 0x070f_870d_cd9c_1d88, u64::MAX]);
        check::<Gf12>(&[0, 1, 0x9b3, 0xfff]);
    }

    /// Degree markers stay in sync with the fields the kernels serve.
    #[test]
    fn field_identities_are_degree_eight_byte_lanes() {
        fn check<F: BinaryField + FieldBuffer>() {
            assert_eq!(F::DEGREE, 8);
            assert_eq!(F::BYTES, 1);
            assert!(is_byte_field::<F>());
        }
        check::<Gf8Aes>();
        check::<Gf8Rs>();
        check::<Gf8P12D>();
        check::<Gf8Normal>();
        check::<Gf8Cantor>();
        check::<FanPaar8>();
        #[cfg(all(feature = "simd", any(target_arch = "x86", target_arch = "x86_64")))]
        {
            assert!(is_aes8::<Gf8Aes>());
            assert!(!is_aes8::<Gf8Rs>());
        }
        assert!(is_rijndael16::<Gf16>());
        assert!(!is_rijndael16::<Gf8Aes>());
    }
}
