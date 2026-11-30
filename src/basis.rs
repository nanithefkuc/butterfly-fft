//! Ordered field bases and coefficient-basis conversion.
//!
//! Two different things are called a "basis" here, and the module names
//! them apart deliberately.
//!
//! An ordered basis `β = (β_0, …, β_{m-1})` over GF(2) fixes both the
//! transform's evaluation points (point `i` is the XOR of the `β_j` at the
//! set bits of `i`) and its subspace polynomials. Two providers ship:
//!
//! - [`BitBasis`] — `β_i` is the element with bit pattern `1 << i`. Point
//!   order is bit-pattern order; this is the default, and the layout every
//!   byte-row consumer expects.
//! - [`CantorBasis`] — `v_0 = 1` and `v_i² + v_i = v_{i-1}` (Cantor 1989),
//!   the basis of the LCH fast-FFT literature. Every normalizer is one and
//!   the coefficients of `W_k` are row `k` of Pascal's triangle modulo two.
//!   Thus `W_k = Σ_j C(k,j)·x^(2^j)`; it is the binomial
//!   `x^(2^k) + x` only when `k` is a power of two.
//!
//! [`CoordinateMap`] is the change of basis between the two views: an
//! element's bit pattern *is* its bit-basis coordinate vector, so converting
//! to any other ordered basis is one GF(2) matrix apply.
//!
//! A transform plan consumes coefficients in the novel basis:
//! `X_i(x) = ∏_j W̄_j(x)^{bit_j(i)}`. Interpolation-side consumers (GS
//! weighted-degree bookkeeping, Hasse derivatives) work in the monomial
//! basis. [`monomial_to_novel`] and [`novel_to_monomial`] convert between
//! them in `O(n log² n)`.

mod cantor;
mod convert;
mod coordinates;
mod gf2;

pub use crate::error::{DependentBasisError, NoCantorBasisError};
pub use cantor::CantorBasis;
#[cfg(feature = "std")]
pub use cantor::cantor_basis;
pub use convert::{
    conversion_scratch_elements, evaluate_bytes_scratch, interpolate_bytes_scratch,
    monomial_to_novel, monomial_to_novel_bytes_scratch, monomial_to_novel_scratch,
    novel_to_monomial, novel_to_monomial_bytes_scratch, novel_to_monomial_scratch,
};
pub use coordinates::{BitBasis, CoordinateMap, OrderedBasis, point_of};
pub(crate) use gf2::independent;
