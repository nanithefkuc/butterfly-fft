//! Additive-FFT plans and in-place execution models.
//!
//! A [`TransformPlan`] evaluates polynomials over a power-of-two additive
//! domain of a binary field and interpolates them back. Forward execution
//! maps novel-basis coefficients to evaluations; inverse execution recovers
//! those coefficients. The novel basis is
//! `X_i(x) = ∏_j W̄_j(x)^{bit_j(i)}`; [`crate::basis`] converts between
//! it and the monomial basis. Evaluation points are enumerated in basis
//! order: point `i` is the coset shift plus the XOR of the basis elements
//! at the set bits of `i` ([`TransformPlan::point_element`]). Under the
//! default bit basis, point `i` is the field element whose little-endian
//! bytes hold the value `i`.
//!
//! # Layout
//!
//! Element methods operate on `size` field elements. Byte-row methods
//! operate on `size` rows of `row_len` bytes: one row per transform point,
//! each row a vector of packed little-endian field elements whose lanes
//! undergo the same transform independently. Plans own their twiddle and
//! derivative tables; execution borrows caller-owned buffers and allocates
//! nothing. Invalid buffer or scratch lengths, byte-row geometry, selections,
//! ranges, and active prefixes panic before any destination or scratch is
//! mutated. Byte rows must be nonempty, contain whole elements, and have a
//! total length representable by [`usize`]. Restricted selected, range, and
//! truncated models define only their documented output rows; the remaining
//! rows hold undefined intermediate values.
//!
//! ```
//! use butterfly_fft::transform::TransformPlan;
//! use fgf::{Elem, FieldElem, FiniteField};
//! use fgf::binary::Rijndael16;
//! use fgf::extension::Extension;
//!
//! type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
//!
//! let plan = TransformPlan::<Gf16>::new(4);
//! let mut values = [
//!     Elem::<Gf16>::from_raw(0x1234),
//!     Elem::<Gf16>::from_raw(0xabcd),
//!     Elem::<Gf16>::from_raw(0x0108),
//!     Elem::<Gf16>::from_raw(0xffff),
//! ];
//! let original = values;
//! plan.forward(&mut values);
//! plan.inverse(&mut values);
//! assert_eq!(values, original);
//! ```

pub(crate) mod factors;
mod plan;
mod walk;

pub(crate) use plan::{MAX_LOG_SIZE, canonicalize_padded_binary};
pub use plan::{PlanCache, TransformPlan};
