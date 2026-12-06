//! Internal execution-schedule controls for benchmark measurements.
//!
//! Each function bypasses production crossover selection to drive one exact
//! schedule directly. Execution arguments are destination, row geometry,
//! plan, then sources or scratch. Reachable only through the `internals`
//! facade; nothing here is a compatibility promise.

use fgf::FieldBuffer;
use fgf::binary::BinaryField;

use crate::ntt::{NttPlan, NttScratch};
use crate::transform::TransformPlan;
use crate::transform::factors::FactorTable;

/// The plan's twiddle and derivative tables.
///
/// This unstable inspection API carries no compatibility guarantee.
// Reachable only through the `internals` facade.
#[allow(dead_code)]
#[must_use]
pub fn plan_table<F: BinaryField + FieldBuffer>(plan: &TransformPlan<F>) -> &FactorTable<F> {
    plan.table()
}

/// Exact derivative using the source-oriented lowbit sweep.
///
/// This bypasses production crossover selection for benchmark controls. It
/// has the same output and geometry contract as
/// [`TransformPlan::derivative_into_bytes`] and allocates nothing.
///
/// # Panics
/// As [`TransformPlan::derivative_into_bytes`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn derivative_into_bytes_sweep<F: BinaryField + FieldBuffer>(
    derivative: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    coefficients: &[u8],
) {
    plan.derivative_into_bytes_sweep(derivative, row_len, coefficients);
}

/// Exact derivative using one multi-source gather per output row.
///
/// This exposes an alternative execution schedule for benchmark crossover
/// measurements. It has the same output and geometry contract as
/// [`TransformPlan::derivative_into_bytes`] and allocates nothing.
///
/// # Panics
/// As [`TransformPlan::derivative_into_bytes`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn derivative_into_bytes_gather<F: BinaryField + FieldBuffer>(
    derivative: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    coefficients: &[u8],
) {
    plan.derivative_into_bytes_gather(derivative, row_len, coefficients);
}

/// Exact derivative initialized from first contributions.
///
/// This exposes an alternative execution schedule for benchmark crossover
/// measurements. It has the same output and geometry contract as
/// [`TransformPlan::derivative_into_bytes`] and allocates nothing.
///
/// # Panics
/// As [`TransformPlan::derivative_into_bytes`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn derivative_into_bytes_overwrite<F: BinaryField + FieldBuffer>(
    derivative: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    coefficients: &[u8],
) {
    plan.derivative_into_bytes_overwrite(derivative, row_len, coefficients);
}

/// Forward NTT forced through the fused register butterflies.
///
/// This bypasses production schedule selection for benchmark controls. It
/// has the same output and geometry contract as
/// [`NttPlan::forward_bytes_scratch`] and allocates nothing.
///
/// # Panics
/// As [`NttPlan::forward_bytes_scratch`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn ntt_forward_fused<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &NttPlan<F>,
    scratch: &mut NttScratch,
) {
    plan.forward_fused(rows, row_len, scratch);
}

/// Forward NTT forced through the packed op-call butterflies.
///
/// This exposes the alternative execution schedule for benchmark crossover
/// measurements. It has the same output and geometry contract as
/// [`NttPlan::forward_bytes_scratch`] and allocates nothing.
///
/// # Panics
/// As [`NttPlan::forward_bytes_scratch`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn ntt_forward_packed<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &NttPlan<F>,
    scratch: &mut NttScratch,
) {
    plan.forward_packed(rows, row_len, scratch);
}

/// Forward NTT forced through the batched region-pass butterflies.
///
/// This exposes the alternative execution schedule for benchmark crossover
/// measurements. It has the same output and geometry contract as
/// [`NttPlan::forward_bytes_scratch`], except that the scratch must carry
/// batch regions the plan's widest stage fills.
///
/// # Panics
/// As [`NttPlan::forward_bytes_scratch`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn ntt_forward_batched<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &NttPlan<F>,
    scratch: &mut NttScratch,
) {
    plan.forward_batched(rows, row_len, scratch);
}

/// Column-blocked additive forward walk at a forced strip width.
///
/// Exposes the column-blocked execution schedule for benchmark measurements.
/// The output and geometry contract is the same as
/// [`TransformPlan::forward_bytes`]; `scratch` must hold at least
/// `plan.size() * strip_width` bytes.
///
/// # Panics
/// As [`TransformPlan::forward_bytes`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn afft_forward_bytes_blocked_strip<F: BinaryField + FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    strip_width: usize,
    scratch: &mut [u8],
) {
    plan.forward_bytes_blocked_strip(rows, row_len, strip_width, scratch);
}

/// Column-blocked additive inverse walk at a forced strip width.
///
/// Exposes the column-blocked execution schedule for benchmark measurements.
/// The output and geometry contract is the same as
/// [`TransformPlan::inverse_bytes`]; `scratch` must hold at least
/// `plan.size() * strip_width` bytes.
///
/// # Panics
/// As [`TransformPlan::inverse_bytes`].
// Reachable only through the `internals` facade.
#[allow(dead_code)]
pub fn afft_inverse_bytes_blocked_strip<F: BinaryField + FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    plan: &TransformPlan<F>,
    strip_width: usize,
    scratch: &mut [u8],
) {
    plan.inverse_bytes_blocked_strip(rows, row_len, strip_width, scratch);
}
