//! Unstable implementation APIs for experimentation and downstream tuning.
//!
//! Exempt from this crate's compatibility guarantees; anything here may
//! change or vanish in any release.

pub use crate::kernel::{fused_forward, fused_inverse};
pub use crate::schedules::{
    afft_forward_bytes_blocked_strip, afft_inverse_bytes_blocked_strip,
    derivative_into_bytes_gather, derivative_into_bytes_overwrite, derivative_into_bytes_sweep,
    ntt_forward_batched, ntt_forward_fused, ntt_forward_packed, plan_table,
};
pub use crate::transform::factors::FactorTable;
