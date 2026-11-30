//! Multiplicative (number-theoretic) transforms.
//!
//! Radix-two Cooley–Tukey transforms over the multiplicative group of a
//! field that contains a primitive `size`-th root of unity — the second
//! transform family over the same field objects, beside the additive
//! subspaces the rest of this crate evaluates over. Field arithmetic
//! comes from [`fgf`]; nothing here re-implements a field loop.
//!
//! For a plan of size `n` with root `ω` ([`NttPlan::root`]), the forward
//! transform maps input `x` to
//!
//! ```text
//! Y[k] = Σ_{j=0}^{n-1} x[j] · ω^(j·k),   k = 0 … n-1
//! ```
//!
//! Input is consumed in natural order and output is produced in natural
//! order: the bit-reversal permutation runs first, then
//! decimation-in-time butterflies. The inverse runs the same loop with
//! `ω^-1` and finishes by scaling every lane by `n^-1`. `size == 1` is
//! the identity.
//!
//! A plan exists exactly when `size` divides the order of the
//! multiplicative group, `|F| - 1`, and `size <= 1 << MAX_LOG_SIZE`.
//! Goldilocks (`2^32 | p - 1`) and `QuadMersenne31` (`2^32 | p² - 1`)
//! admit every size up to the cap. Base `Mersenne31`'s group has a single
//! factor of two, so size `2` is its largest radix-two transform — which
//! is why convolution over `Mersenne31` embeds into `QuadMersenne31`.
//! The binary fields have odd group order, so only the identity
//! `size == 1` is accepted; the divisibility rule says so with no special
//! case in the code.
//!
//! # Layout
//!
//! `rows` holds `size` contiguous rows of `row_len` bytes, and a row is a
//! vector of independent lanes that all undergo the same transform; one
//! lane per row is the scalar case. The plan owns every twiddle and the
//! `n^-1` scale, prepared once at construction, so
//! [`NttPlan::forward_bytes_scratch`] and [`NttPlan::inverse_bytes_scratch`]
//! allocate nothing and prepare nothing. Consumers own padding and
//! truncation: a plan transforms exactly `size` points, and choosing a
//! transform length large enough that a cyclic convolution does not wrap
//! is the caller's responsibility.
//!
//! # Totality and canonicalization
//!
//! Execution canonicalizes every input lane before the first butterfly.
//! Padded binary fields and prime fields rewrite each lane into its unique
//! representative, so different raw encodings of one field value transform
//! to the same result; full-width binary fields already have a unique
//! representative per value and skip the pass. Identities hold in field
//! values: `inverse(forward(x))` equals `x` in every lane, and the encoded
//! bytes return unchanged whenever the input lanes were canonical.

mod plan;

pub use crate::error::InvalidRootError;
pub use plan::{NttPlan, NttScratch};
