//! Multiplicative-plan construction and in-place execution models.

use ::alloc::vec::Vec;

use fgf::ops::{self, Coeff};
use fgf::{Backend, Elem, Field, FieldBuffer, FieldElem, HasGenerator};

use crate::error::InvalidRootError;
use crate::transform::MAX_LOG_SIZE as TABLE_LOG_CAP;

/// Row-length boundary selecting the lane-tiled batched schedule below and
/// the packed schedule at or above. Forced packed execution at shorter rows
/// keeps the per-pair control path.
const BATCHED_ROW_MAX: usize = 128;

/// Region bytes — twiddles and row products — that one batch of the
/// batched or packed run schedule may occupy; a wider single row is a batch
/// on its own. Both run schedules bound their regions by this value; the
/// `BENCHMARKS.md` Method table records the measurement protocol.
const BATCH_BYTES: usize = 64 * 1024;

/// Reusable row temporary for [`NttPlan::forward_bytes_scratch`] and
/// [`NttPlan::inverse_bytes_scratch`].
///
/// Holds one row and two batch-region buffers: lane-tiled twiddles for the
/// batched schedule, and the row product shared by the batched and packed
/// run schedules. Each region covers the widest batch for this plan at any
/// row length up to the built capacity and never exceeds
/// `max(BATCH_BYTES, row_len)` bytes. Execution rejects a different element
/// width, a longer row, or insufficient batch storage.
#[derive(Clone, Debug)]
pub struct NttScratch {
    /// One row of butterfly temporaries, `row_len` bytes.
    row: Vec<u8>,
    /// Row product over one batch of the batched or packed run schedule.
    batch_temp: Vec<u8>,
    /// Lane-tiled twiddles over one batch of the batched schedule.
    batch_twiddles: Vec<u8>,
    /// Element width of the field this scratch was built for.
    element_bytes: usize,
    /// Row length this scratch was built for, in bytes.
    row_len: usize,
}

/// Reusable radix-two multiplicative transform over a power-of-two domain.
///
/// Construction resolves the root of unity, the bit-reversal permutation,
/// every stage's twiddle powers in both directions, and the `n^-1` inverse
/// scale. Execution performs butterflies without allocation or coefficient
/// preparation.
///
/// See the [module documentation][crate::ntt] for the transform convention and
/// the fields that admit a domain.
#[derive(Clone, Debug)]
pub struct NttPlan<F: FieldBuffer> {
    /// Number of transform points.
    size: usize,
    /// Primitive `size`-th root of unity used by the forward transform.
    root: Elem<F>,
    /// `permutation[i]` is `i` with its `log_size` low bits reversed.
    permutation: Vec<usize>,
    /// Start of each stage's twiddle run inside the flat tables.
    stage_offsets: Vec<usize>,
    /// Flat `size - 1` powers of `root`, stage by stage.
    forward_twiddles: Vec<Coeff<F>>,
    /// The same table built from `root^-1`.
    inverse_twiddles: Vec<Coeff<F>>,
    /// Prepared `size^-1`, applied by the inverse transform.
    inverse_scale: Coeff<F>,
}

/// Embed the integer `value` into `F` by double-and-add of `ONE`.
///
/// A raw byte encoding is not an integer embedding in an extension field,
/// so the characteristic-agnostic route is the only correct one.
fn embed<F: Field>(value: u64) -> Elem<F> {
    let mut remaining = value;
    let mut term = Elem::<F>::ONE;
    let mut total = Elem::<F>::ZERO;
    while remaining != 0 {
        if remaining & 1 != 0 {
            total = total.add(term);
        }
        term = term.add(term);
        remaining >>= 1;
    }
    total
}

/// Reserve `additional` slots, panicking with the operation and buffer kind.
fn reserve<T>(target: &mut Vec<T>, additional: usize, operation: &str, kind: &str) {
    target
        .try_reserve_exact(additional)
        .unwrap_or_else(|_| panic!("{operation}: {kind} allocation failed"));
}

/// Validate a radix-two size, returning its base-two logarithm.
fn validate_size<F: FieldBuffer>(operation: &str, size: usize) -> usize {
    assert!(
        size != 0 && size.is_power_of_two(),
        "{operation}: invalid transform size {size}: not a power of two"
    );
    assert!(
        size <= NttPlan::<F>::MAX_SIZE,
        "{operation}: transform size {size} exceeds the maximum {} for {}",
        NttPlan::<F>::MAX_SIZE,
        F::NAME
    );
    size.trailing_zeros() as usize
}

impl NttScratch {
    fn new<F: FieldBuffer>(row_len: usize, batch_half: usize) -> Self {
        assert!(
            row_len != 0 && row_len.is_multiple_of(F::BYTES),
            "NttPlan::scratch: row length {row_len} is zero or not a whole number of {}-byte elements",
            F::BYTES
        );
        // `batch_rows` is a sawtooth in `row_len`, so a scratch built for
        // one row length must cover the widest batch every shorter row
        // length over this plan can ask for: the whole widest half capped
        // by one batch.
        // `batch_run` is capped at `BATCH_BYTES.max(row_len)` immediately
        // below, so a mathematical minimum beyond `usize` still resolves to
        // that cap; saturate instead of rejecting a representable scratch.
        let widest_half = batch_half.saturating_mul(row_len);
        let batch_run = widest_half.min(BATCH_BYTES.max(row_len));
        let mut row = Vec::new();
        reserve(&mut row, row_len, "NttPlan::scratch", "buffer");
        row.resize(row_len, 0);
        let mut batch_temp = Vec::new();
        reserve(&mut batch_temp, batch_run, "NttPlan::scratch", "buffer");
        batch_temp.resize(batch_run, 0);
        let mut batch_twiddles = Vec::new();
        reserve(&mut batch_twiddles, batch_run, "NttPlan::scratch", "buffer");
        batch_twiddles.resize(batch_run, 0);
        Self {
            row,
            batch_temp,
            batch_twiddles,
            element_bytes: F::BYTES,
            row_len,
        }
    }
}

fn validate_scratch<F: FieldBuffer>(
    operation: &str,
    size: usize,
    buffer_bytes: usize,
    row_len: usize,
    scratch: &NttScratch,
    batch_half: usize,
) {
    assert!(
        row_len != 0 && row_len.is_multiple_of(F::BYTES),
        "{operation}: row length {row_len} is zero or not a whole number of {}-byte elements",
        F::BYTES
    );
    let expected = size
        .checked_mul(row_len)
        .unwrap_or_else(|| panic!("{operation}: buffer length overflowed"));
    assert_eq!(
        buffer_bytes, expected,
        "{operation}: rows length mismatch: expected {expected} bytes, got {buffer_bytes}"
    );
    assert_eq!(
        scratch.element_bytes,
        F::BYTES,
        "{operation}: scratch was built for {}-byte elements, but this plan transforms {}-byte elements",
        scratch.element_bytes,
        F::BYTES
    );
    assert!(
        scratch.row_len >= row_len,
        "{operation}: scratch too small: need {row_len} row bytes, have {}",
        scratch.row_len
    );
    // The run schedules' region buffers must cover this plan's widest
    // batch: scratch reused from a smaller plan passes the row check above
    // but cannot hold the run.
    let needed = batch_rows(row_len, batch_half)
        .checked_mul(row_len)
        .unwrap_or_else(|| panic!("{operation}: scratch batch length overflowed"));
    assert!(
        scratch.batch_temp.len() >= needed,
        "{operation}: scratch batch too small: need {needed} bytes, have {}",
        scratch.batch_temp.len()
    );
}

impl<F: FieldBuffer> NttPlan<F> {
    /// Largest admissible radix-two transform dimension (`log2(MAX_SIZE)`)
    /// for this field.
    pub const MAX_LOG_SIZE: usize = {
        let two_adicity = (F::ORDER - 1).trailing_zeros() as usize;
        if two_adicity < TABLE_LOG_CAP {
            two_adicity
        } else {
            TABLE_LOG_CAP
        }
    };

    /// Largest admissible radix-two transform size for this field
    /// (`1 << MAX_LOG_SIZE`).
    pub const MAX_SIZE: usize = 1usize << Self::MAX_LOG_SIZE;

    /// Construct a plan for a power-of-two `size` over `F`.
    ///
    /// The root is `GENERATOR^((|F| - 1) / size)`, verified to have order
    /// exactly `size` before any table is built.
    ///
    /// # Panics
    /// Panics for a zero, non-power-of-two, or oversized `size`, or when the
    /// field has no primitive `size`-th root of unity.
    pub fn new(size: usize) -> Self
    where
        F: HasGenerator,
    {
        let log_size = validate_size::<F>("NttPlan::new", size);
        let root = if size == 1 {
            Elem::<F>::ONE
        } else {
            Elem::<F>::GENERATOR.pow((F::ORDER - 1) / size as u128)
        };
        assert!(
            size == 1 || root.pow(size as u128).is_one(),
            "NttPlan::new: field {} has no primitive root of unity of order {size}",
            F::NAME
        );
        assert!(
            size == 1 || !root.pow((size / 2) as u128).is_one(),
            "NttPlan::new: root of unity of order {size} is not primitive in {}",
            F::NAME
        );
        Self::from_root(size, log_size, root, "NttPlan::new")
    }

    /// Construct a plan from a caller-supplied primitive `size`-th root of
    /// unity.
    ///
    /// The root must have order exactly `size`; `size == 1` accepts only
    /// [`FieldElem::ONE`]. No generator is needed, so fields without a
    /// `HasGenerator` implementation can build a plan.
    ///
    /// # Errors
    /// Returns [`InvalidRootError`] when `root` does not have order exactly
    /// `size`.
    ///
    /// # Panics
    /// Panics for a zero, non-power-of-two, or oversized `size`.
    pub fn with_root(size: usize, root: Elem<F>) -> Result<Self, InvalidRootError> {
        let log_size = validate_size::<F>("NttPlan::with_root", size);
        if size == 1 {
            if !root.is_one() {
                return Err(InvalidRootError {});
            }
        } else if !root.pow(size as u128).is_one() || root.pow((size / 2) as u128).is_one() {
            return Err(InvalidRootError {});
        }
        Ok(Self::from_root(size, log_size, root, "NttPlan::with_root"))
    }

    fn from_root(size: usize, log_size: usize, root: Elem<F>, operation: &str) -> Self {
        let size_u64 = u64::try_from(size)
            .unwrap_or_else(|_| panic!("{operation}: transform size does not fit u64"));
        let embedded = embed::<F>(size_u64);
        assert!(
            !embedded.is_zero(),
            "{operation}: transform size {size} is not invertible in {}",
            F::NAME
        );

        let permutation = bit_reversal(size, log_size, operation);
        let stage_offsets = stage_offsets(log_size, operation);
        let twiddle_count = size - 1;
        let forward_twiddles = twiddle_table::<F>(size, log_size, root, twiddle_count, operation);
        let inverse_twiddles =
            twiddle_table::<F>(size, log_size, root.inv(), twiddle_count, operation);
        let inverse_scale = Coeff::new(embedded.inv());

        Self {
            size,
            root,
            permutation,
            stage_offsets,
            forward_twiddles,
            inverse_twiddles,
            inverse_scale,
        }
    }

    /// Number of transform points.
    #[inline]
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// The primitive `size`-th root of unity this plan transforms with.
    ///
    /// Output index `k` is `Σ_j x[j] · root^(j·k)`.
    #[inline]
    #[must_use]
    pub fn root(&self) -> Elem<F> {
        self.root
    }

    /// Allocate the row temporary and run-schedule region buffers for rows
    /// of `row_len` bytes.
    ///
    /// Reusable over a field of the same element width at any row length
    /// up to `row_len`. Execution rejects insufficient batch storage when
    /// scratch is reused with a larger plan.
    ///
    /// # Panics
    /// Panics if `row_len` is zero or not a whole number of elements.
    pub fn scratch(&self, row_len: usize) -> NttScratch {
        NttScratch::new::<F>(row_len, self.size >> 1)
    }

    /// Forward transform, in place, over `size` rows of `row_len` bytes.
    ///
    /// Lanes within a row are independent; every lane sees the same
    /// transform. Input is natural order, output is natural order. Nothing
    /// is written unless every structural check below passes.
    ///
    /// # Panics
    /// Panics for a zero or partial-element row length, a wrong buffer
    /// length, scratch built for a different element width, a row capacity
    /// below `row_len`, insufficient batch storage, or a total length that
    /// does not fit [`usize`]. Nothing is written before every check passes.
    pub fn forward_bytes_scratch(&self, rows: &mut [u8], row_len: usize, scratch: &mut NttScratch) {
        self.validate(
            "NttPlan::forward_bytes_scratch",
            rows.len(),
            row_len,
            scratch,
        );
        ops::canonicalize_assign::<F>(rows);
        self.butterflies(rows, row_len, &self.forward_twiddles, scratch);
    }

    /// Inverse transform, in place, over `size` rows of `row_len` bytes.
    ///
    /// Runs the forward loop with `root^-1` and then scales every lane by
    /// `size^-1`, so it inverts [`NttPlan::forward_bytes_scratch`] exactly.
    ///
    /// # Panics
    /// As [`NttPlan::forward_bytes_scratch`].
    pub fn inverse_bytes_scratch(&self, rows: &mut [u8], row_len: usize, scratch: &mut NttScratch) {
        self.validate(
            "NttPlan::inverse_bytes_scratch",
            rows.len(),
            row_len,
            scratch,
        );
        ops::canonicalize_assign::<F>(rows);
        self.butterflies(rows, row_len, &self.inverse_twiddles, scratch);
        ops::mul_assign_with(rows, &self.inverse_scale);
    }

    /// Check every dimension before any mutation happens.
    fn validate(&self, operation: &str, buffer_bytes: usize, row_len: usize, scratch: &NttScratch) {
        validate_scratch::<F>(
            operation,
            self.size,
            buffer_bytes,
            row_len,
            scratch,
            self.size >> 1,
        );
    }

    /// Bit-reversal permutation followed by `log_size` butterfly stages
    /// through the selected schedule.
    ///
    /// `row_len` is nonzero and a whole number of elements, `rows` is
    /// `size * row_len` bytes, and `scratch` holds at least one row: all
    /// established by [`NttPlan::validate`].
    fn butterflies(
        &self,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Coeff<F>],
        scratch: &mut NttScratch,
    ) {
        self.permute(rows, row_len);
        // The schedule is a pure function of the row geometry and the
        // resolved backend. Scalar backends run the fused register form at
        // every row width. Vector backends run the lane-tiled batched
        // schedule below `BATCHED_ROW_MAX` and the packed schedule at or
        // above it; packed wide rows use the row-run form over the same
        // batch regions.
        if fgf::backend_for::<F>() == Backend::Scalar {
            self.butterflies_fused(rows, row_len, twiddles);
        } else if row_len < BATCHED_ROW_MAX {
            self.butterflies_batched(rows, row_len, twiddles, scratch);
        } else {
            self.butterflies_packed(rows, row_len, twiddles, scratch);
        }
    }

    /// Swap rows into bit-reversed order, in place.
    fn permute(&self, rows: &mut [u8], row_len: usize) {
        for (index, &target) in self.permutation.iter().enumerate() {
            if index < target {
                let (head, tail) = rows.split_at_mut(target * row_len);
                head[index * row_len..(index + 1) * row_len].swap_with_slice(&mut tail[..row_len]);
            }
        }
    }

    /// `log_size` butterfly stages with each element pair held in registers.
    ///
    /// Every butterfly computes `low' = low + t·high` and
    /// `high' = low − t·high` one element at a time: no scratch row, no
    /// whole-row copy, and one backend-independent walk per stage. Operand
    /// bytes are canonical before the first stage, and every store writes a
    /// canonical element, so the invariant holds stage after stage. Geometry
    /// is established by [`NttPlan::validate`].
    fn butterflies_fused(&self, rows: &mut [u8], row_len: usize, twiddles: &[Coeff<F>]) {
        for (stage, &base) in self.stage_offsets.iter().enumerate() {
            let half = 1usize << stage;
            butterfly_stage_fused::<F>(rows, row_len, half, &twiddles[base..base + half]);
        }
    }

    /// The packed op-call butterfly form. The narrow forced-packed branch
    /// preserves the per-pair control: one prepared multiply, one row copy,
    /// and packed add and subtract per pair through `scratch.row`. At or
    /// above [`BATCHED_ROW_MAX`] with a multi-row batch, each half splits
    /// into row runs with [`batch_rows`]; a run fills its slice of
    /// `scratch.batch_temp` with one broadcast multiply per high row, then
    /// copies, adds, and subtracts the whole run. Also exposed as a tuning
    /// control through the internals facade.
    fn butterflies_packed(
        &self,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Coeff<F>],
        scratch: &mut NttScratch,
    ) {
        for (stage, &base) in self.stage_offsets.iter().enumerate() {
            let half = 1usize << stage;
            let stage_twiddles = &twiddles[base..base + half];
            let run_rows = batch_rows(row_len, half);
            // Narrow forced-packed calls and single-row batches keep the
            // per-pair control path and its row temporary.
            if row_len < BATCHED_ROW_MAX || run_rows == 1 {
                butterfly_stage_packed::<F>(
                    rows,
                    row_len,
                    half,
                    stage_twiddles,
                    &mut scratch.row[..row_len],
                );
            } else {
                butterfly_stage_packed_runs::<F>(
                    rows,
                    row_len,
                    half,
                    run_rows,
                    stage_twiddles,
                    &mut scratch.batch_temp,
                );
            }
        }
    }

    /// The batched region-pass schedule: the same stages, pairs, and
    /// twiddles as [`NttPlan::butterflies_packed`]. Stages whose block half
    /// reaches [`batched_region_min_bytes`] tile a row run's twiddles
    /// across its lanes in `batch_twiddles`, form the run product in
    /// `batch_temp` — written fully before the subtract and add passes read
    /// it — and apply the packed copy, subtract, and add to the whole run;
    /// narrower stages run the in-register fused butterfly. Runs never
    /// cross a block: the low and high regions of one block are contiguous,
    /// those of consecutive blocks are not. Both this schedule and the wide
    /// packed row-run schedule bound their regions by [`BATCH_BYTES`].
    /// Geometry is established by [`NttPlan::validate`], and the batch
    /// regions by [`NttPlan::forward_batched`].
    // `as_chunks_mut::<F::BYTES>()` would need a const generic argument
    // depending on `F`, which stable Rust does not accept.
    #[allow(clippy::chunks_exact_to_as_chunks)]
    fn butterflies_batched(
        &self,
        rows: &mut [u8],
        row_len: usize,
        twiddles: &[Coeff<F>],
        scratch: &mut NttScratch,
    ) {
        for (stage, &base) in self.stage_offsets.iter().enumerate() {
            let half = 1usize << stage;
            let half_bytes = half * row_len;
            if half_bytes < batched_region_min_bytes::<F>() {
                butterfly_stage_fused::<F>(rows, row_len, half, &twiddles[base..base + half]);
                continue;
            }
            let run_rows = batch_rows(row_len, half);
            let run_bytes = run_rows * row_len;
            for block in rows.chunks_exact_mut(half_bytes * 2) {
                let (lows, highs) = block.split_at_mut(half_bytes);
                let NttScratch {
                    batch_temp,
                    batch_twiddles,
                    ..
                } = scratch;
                let temp = &mut batch_temp[..run_bytes];
                let expanded = &mut batch_twiddles[..run_bytes];
                let runs = lows
                    .chunks_exact_mut(run_bytes)
                    .zip(highs.chunks_exact_mut(run_bytes));
                for (run, (low_run, high_run)) in runs.enumerate() {
                    for (r, tw_row) in expanded.chunks_exact_mut(row_len).enumerate() {
                        let twiddle = twiddles[base + run * run_rows + r].value();
                        for slot in tw_row.chunks_exact_mut(F::BYTES) {
                            F::encode(slot, twiddle);
                        }
                    }
                    ops::mul_elementwise_into::<F>(temp, expanded, high_run);
                    high_run.copy_from_slice(low_run);
                    ops::sub_assign::<F>(high_run, temp);
                    ops::add_assign::<F>(low_run, temp);
                }
            }
        }
    }
}

impl<F: FieldBuffer> NttPlan<F> {
    /// Tuning-only forward transform forced through
    /// [`NttPlan::butterflies_fused`]. Same contract as
    /// [`NttPlan::forward_bytes_scratch`]; reachable through the
    /// `internals` facade only.
    pub(crate) fn forward_fused(&self, rows: &mut [u8], row_len: usize, scratch: &mut NttScratch) {
        self.validate("NttPlan::forward_fused", rows.len(), row_len, scratch);
        ops::canonicalize_assign::<F>(rows);
        self.permute(rows, row_len);
        self.butterflies_fused(rows, row_len, &self.forward_twiddles);
    }

    /// Tuning-only forward transform forced through
    /// [`NttPlan::butterflies_packed`]. Same contract as
    /// [`NttPlan::forward_bytes_scratch`]; reachable through the
    /// `internals` facade only.
    pub(crate) fn forward_packed(&self, rows: &mut [u8], row_len: usize, scratch: &mut NttScratch) {
        self.validate("NttPlan::forward_packed", rows.len(), row_len, scratch);
        ops::canonicalize_assign::<F>(rows);
        self.permute(rows, row_len);
        self.butterflies_packed(rows, row_len, &self.forward_twiddles, scratch);
    }

    /// Tuning-only forward transform forced through
    /// [`NttPlan::butterflies_batched`]. Same contract as
    /// [`NttPlan::forward_bytes_scratch`], except the scratch must carry
    /// batch regions this plan's widest stage fills — any scratch this
    /// plan builds does; reachable through the `internals` facade only.
    pub(crate) fn forward_batched(
        &self,
        rows: &mut [u8],
        row_len: usize,
        scratch: &mut NttScratch,
    ) {
        self.validate("NttPlan::forward_batched", rows.len(), row_len, scratch);
        let needed = batch_rows(row_len, self.size >> 1) * row_len;
        assert!(
            scratch.batch_temp.len() >= needed,
            "NttPlan::forward_batched: scratch batch too small: need {needed} bytes, have {}",
            scratch.batch_temp.len()
        );
        ops::canonicalize_assign::<F>(rows);
        self.permute(rows, row_len);
        self.butterflies_batched(rows, row_len, &self.forward_twiddles, scratch);
    }
}

/// `permutation[i]` is `i` with its low `log_size` bits reversed, built by
/// incrementing a reversed counter so no width-dependent shift is needed.
fn bit_reversal(size: usize, log_size: usize, operation: &str) -> Vec<usize> {
    let mut permutation = Vec::new();
    reserve(&mut permutation, size, operation, "table");
    debug_assert_eq!(size, 1usize << log_size);
    let mut reversed = 0usize;
    for _ in 0..size {
        permutation.push(reversed);
        let mut bit = size >> 1;
        while bit != 0 && reversed & bit != 0 {
            reversed ^= bit;
            bit >>= 1;
        }
        reversed |= bit;
    }
    permutation
}

/// Start of each stage's run in the flat twiddle table: stage `s` holds
/// `2^s` entries, so it begins at `2^s - 1`.
fn stage_offsets(log_size: usize, operation: &str) -> Vec<usize> {
    let mut offsets = Vec::new();
    reserve(&mut offsets, log_size, operation, "table");
    let mut offset = 0usize;
    for stage in 0..log_size {
        offsets.push(offset);
        let count = 1usize
            .checked_shl(u32::try_from(stage).expect("stage fits u32"))
            .expect("stage twiddle count fits usize");
        offset = offset
            .checked_add(count)
            .expect("twiddle table offset fits usize");
    }
    offsets
}

/// Rows per batch shared by the batched and packed run schedules: the
/// largest power of two that divides `half` and keeps one batch's regions
/// within [`BATCH_BYTES`], or one row when a row alone exceeds the cap.
fn batch_rows(row_len: usize, half: usize) -> usize {
    let cap = (BATCH_BYTES / row_len).max(1);
    half.min(1 << cap.ilog2())
}

/// One butterfly stage with each element pair held in registers.
///
/// `rows` holds blocks of `half` low rows followed by `half` high rows,
/// each row `row_len` bytes; `stage_twiddles` holds one twiddle per row
/// pair. Every butterfly computes `low' = low + t·high` and
/// `high' = low − t·high` one element at a time, with no scratch row and
/// no whole-row copy. Geometry is established by [`NttPlan::validate`].
fn butterfly_stage_fused<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    stage_twiddles: &[Coeff<F>],
) {
    let lanes = row_len / F::BYTES;
    let half_bytes = half * row_len;
    for block in rows.chunks_exact_mut(half_bytes * 2) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        let pairs = lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len));
        for (offset, (low, high)) in pairs.enumerate() {
            let twiddle = stage_twiddles[offset].value();
            for lane in 0..lanes {
                let at = lane * F::BYTES;
                let u = F::decode(&low[at..at + F::BYTES]);
                let v = F::decode(&high[at..at + F::BYTES]);
                let w = if twiddle == Elem::<F>::ONE {
                    v
                } else {
                    v.mul(twiddle)
                };
                F::encode(&mut low[at..at + F::BYTES], u.add(w));
                F::encode(&mut high[at..at + F::BYTES], u.sub(w));
            }
        }
    }
}

/// One packed stage with one multiply, copy, add, and subtract per pair.
///
/// `rows` holds blocks of `half` low rows followed by `half` high rows,
/// each row `row_len` bytes; `stage_twiddles` holds one twiddle per pair.
/// `temp` is a row-length workspace. Every butterfly multiplies the high
/// row into `temp`, copies the low row over the high row, then accumulates
/// the addition into the low row and the subtraction into the high row.
fn butterfly_stage_packed<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    stage_twiddles: &[Coeff<F>],
    temp: &mut [u8],
) {
    let half_bytes = half * row_len;
    for block in rows.chunks_exact_mut(half_bytes * 2) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        let pairs = lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len));
        for (offset, (low, high)) in pairs.enumerate() {
            ops::mul_into_with(&mut *temp, &stage_twiddles[offset], high);
            high.copy_from_slice(low);
            ops::add_assign::<F>(low, temp);
            ops::sub_assign::<F>(high, temp);
        }
    }
}

/// One packed stage over row runs.
///
/// `rows` holds the same blocks as [`butterfly_stage_packed`]; `run_rows`
/// divides `half`, and `batch_temp` holds at least `run_rows * row_len`
/// bytes. A run fills its slice of `batch_temp` with one broadcast multiply
/// per high row, then copies the low run over the high run, adds the
/// product into the low run, and subtracts it from the high run.
fn butterfly_stage_packed_runs<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    run_rows: usize,
    stage_twiddles: &[Coeff<F>],
    batch_temp: &mut [u8],
) {
    let half_bytes = half * row_len;
    let run_bytes = run_rows * row_len;
    let temp = &mut batch_temp[..run_bytes];
    for block in rows.chunks_exact_mut(half_bytes * 2) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        let runs = lows
            .chunks_exact_mut(run_bytes)
            .zip(highs.chunks_exact_mut(run_bytes));
        for (run, (low_run, high_run)) in runs.enumerate() {
            for (r, high_row) in high_run.chunks_exact_mut(row_len).enumerate() {
                let at = r * row_len;
                let twiddle = &stage_twiddles[run * run_rows + r];
                ops::mul_into_with(&mut temp[at..at + row_len], twiddle, high_row);
            }
            high_run.copy_from_slice(low_run);
            ops::add_assign::<F>(low_run, temp);
            ops::sub_assign::<F>(high_run, temp);
        }
    }
}

/// Minimum block-half byte width at which the batched schedule runs region
/// passes instead of the fused stage butterfly.
#[inline]
fn batched_region_min_bytes<F: FieldBuffer>() -> usize {
    32usize.max(F::BYTES * 2)
}

/// Flat per-stage powers of `root`, prepared for the host backend.
///
/// Stage `s` (transform length `2^(s+1)`) stores `w^0 … w^(2^s - 1)` for
/// `w = root^(size / 2^(s+1))`, so the whole table is `size - 1` entries.
fn twiddle_table<F: FieldBuffer>(
    size: usize,
    log_size: usize,
    root: Elem<F>,
    capacity: usize,
    operation: &str,
) -> Vec<Coeff<F>> {
    let mut table = Vec::new();
    reserve(&mut table, capacity, operation, "table");
    for stage in 0..log_size {
        let half = 1usize << stage;
        let step = root.pow(u128::from(
            u64::try_from(size / (half * 2)).expect("twiddle step fits u64"),
        ));
        let mut power = Elem::<F>::ONE;
        for _ in 0..half {
            table.push(Coeff::new(power));
            power = power.mul(step);
        }
    }
    table
}

#[cfg(test)]
mod tests {
    //! Butterfly schedules must agree byte for byte at straddling
    //! geometries. The fused forward transform is also checked against an
    //! independent direct DFT, so agreement is not the only check of the
    //! transform's natural-order convention.
    use super::*;
    use ::alloc::vec;
    use fgf::FiniteField;
    use fgf::binary::Rijndael16;
    use fgf::extension::Extension;
    use fgf::extension::QuadMersenne31;
    use fgf::prime::Goldilocks;

    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    /// Deterministic xorshift, matching the integration suites.
    struct Rng(u64);

    impl Rng {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn bytes(&mut self, target: &mut [u8]) {
            let (slots, _) = target.as_chunks_mut::<8>();
            for slot in slots {
                slot.copy_from_slice(&self.next().to_le_bytes());
            }
        }
    }

    /// Independent direct transform: `Y[k] = Σ_j x[j] · root^(j·k)`, the
    /// same formulation `tests/ntt.rs` uses as its ground truth.
    fn direct_dft_lane<F: FieldBuffer>(input: &[Elem<F>], root: Elem<F>) -> Vec<Elem<F>> {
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

    fn check_schedules_agree<F: FieldBuffer + HasGenerator>(size: usize, lanes: usize, seed: u64) {
        let row_len = lanes * F::BYTES;
        let plan = NttPlan::<F>::new(size);
        let mut rng = Rng(seed);
        let mut fused = vec![0u8; size * row_len];
        rng.bytes(&mut fused);
        let mut packed = fused.clone();
        let mut scratch = plan.scratch(row_len);

        plan.forward_fused(&mut fused, row_len, &mut scratch);
        plan.forward_packed(&mut packed, row_len, &mut scratch);
        assert_eq!(
            fused,
            packed,
            "{} size {size} lanes {lanes}: schedules disagree",
            F::NAME
        );
    }

    fn check_fused_matches_direct_dft<F: FieldBuffer + HasGenerator>(
        size: usize,
        lanes: usize,
        seed: u64,
    ) {
        let row_len = lanes * F::BYTES;
        let plan = NttPlan::<F>::new(size);
        let mut rng = Rng(seed);
        let mut rows = vec![0u8; size * row_len];
        rng.bytes(&mut rows);
        let original = rows.clone();
        let mut scratch = plan.scratch(row_len);

        plan.forward_fused(&mut rows, row_len, &mut scratch);
        for lane in 0..lanes {
            let input: Vec<Elem<F>> = (0..size)
                .map(|point| {
                    let at = point * row_len + lane * F::BYTES;
                    F::decode(&original[at..at + F::BYTES])
                })
                .collect();
            let expected = direct_dft_lane::<F>(&input, plan.root());
            for (point, want) in expected.iter().enumerate() {
                let at = point * row_len + lane * F::BYTES;
                assert_eq!(
                    F::decode(&rows[at..at + F::BYTES]),
                    *want,
                    "{} size {size} lane {lane}: fused forward disagrees with the direct DFT",
                    F::NAME
                );
            }
        }
    }

    /// Geometry lists shrink under miri: the schedules and the oracle are
    /// the same code at every size, and the quadratic direct DFT has no
    /// business running there.
    fn agreement_sizes() -> &'static [usize] {
        if cfg!(miri) {
            &[1, 2, 4, 8]
        } else {
            &[1, 2, 4, 8, 16, 32, 64, 256, 1024]
        }
    }

    fn dft_sizes() -> &'static [usize] {
        if cfg!(miri) { &[8, 32] } else { &[256, 1024] }
    }

    fn lane_widths() -> &'static [usize] {
        if cfg!(miri) {
            &[1, 2, 4]
        } else {
            &[1, 2, 4, 16]
        }
    }

    #[test]
    fn goldilocks_schedules_agree() {
        for &size in agreement_sizes() {
            for &lanes in lane_widths() {
                check_schedules_agree::<Goldilocks>(
                    size,
                    lanes,
                    0x0f0f_1e2d ^ (size as u64) << 32 ^ lanes as u64,
                );
            }
        }
    }

    #[test]
    fn goldilocks_fused_matches_direct_dft_at_wide_geometries() {
        for &size in dft_sizes() {
            for &lanes in lane_widths() {
                check_fused_matches_direct_dft::<Goldilocks>(
                    size,
                    lanes,
                    0x5eed_1234 ^ (size as u64) << 32 ^ lanes as u64,
                );
            }
        }
    }

    #[test]
    fn quad_mersenne31_schedules_agree() {
        for &size in agreement_sizes() {
            for &lanes in lane_widths() {
                check_schedules_agree::<QuadMersenne31>(
                    size,
                    lanes,
                    0x0bad_c0de ^ (size as u64) << 32 ^ lanes as u64,
                );
            }
        }
    }

    /// The batched schedule applies the packed operations to runs of
    /// pairs, so it must reproduce the fused schedule byte for byte at
    /// every geometry the fixed fgf kernels serve.
    fn check_batched_agrees_with_fused<F: FieldBuffer + HasGenerator>(
        size: usize,
        lanes: usize,
        seed: u64,
    ) {
        let row_len = lanes * F::BYTES;
        let plan = NttPlan::<F>::new(size);
        let mut rng = Rng(seed);
        let mut fused = vec![0u8; size * row_len];
        rng.bytes(&mut fused);
        let mut batched = fused.clone();
        let mut scratch = plan.scratch(row_len);

        plan.forward_fused(&mut fused, row_len, &mut scratch);
        plan.forward_batched(&mut batched, row_len, &mut scratch);
        assert_eq!(
            fused,
            batched,
            "{} size {size} lanes {lanes}: batched disagrees with fused",
            F::NAME
        );
    }

    /// Geometries whose widest block halves exceed the batch cap, so the
    /// last stages split each block across several batches. The fused
    /// walk over a buffer this size keeps them out of miri.
    fn batch_split_geometries() -> &'static [(usize, usize)] {
        if cfg!(miri) { &[] } else { &[(8192, 16)] }
    }

    #[test]
    fn goldilocks_batched_agrees_with_fused() {
        for &size in agreement_sizes() {
            for &lanes in lane_widths() {
                check_batched_agrees_with_fused::<Goldilocks>(
                    size,
                    lanes,
                    0x1eaf_1f2e ^ (size as u64) << 32 ^ lanes as u64,
                );
            }
        }
    }

    #[test]
    fn quad_mersenne31_batched_agrees_with_fused() {
        for &size in agreement_sizes() {
            for &lanes in lane_widths() {
                check_batched_agrees_with_fused::<QuadMersenne31>(
                    size,
                    lanes,
                    0xdec0_ded0 ^ (size as u64) << 32 ^ lanes as u64,
                );
            }
        }
    }

    #[test]
    fn batched_agrees_when_blocks_split_into_batches() {
        for &(size, lanes) in batch_split_geometries() {
            check_batched_agrees_with_fused::<Goldilocks>(size, lanes, 0x8bad_f00d);
            check_batched_agrees_with_fused::<QuadMersenne31>(size, lanes, 0xfeed_face);
        }
    }

    /// Wide packed blocks split into several row runs per stage; the run
    /// pass must match the fused schedule byte for byte, including a
    /// seventeen-lane row that leaves a partial vector tail.
    fn packed_batch_split_geometries() -> &'static [(usize, usize)] {
        if cfg!(miri) {
            &[]
        } else {
            &[(8192, 16), (8192, 24), (1024, 17)]
        }
    }

    #[test]
    fn packed_agrees_with_fused_across_batch_splits() {
        for &(size, lanes) in packed_batch_split_geometries() {
            check_schedules_agree::<Goldilocks>(size, lanes, 0xc2b2_ae35);
            check_schedules_agree::<QuadMersenne31>(size, lanes, 0x27d4_eb2f);
        }
    }

    /// The packed run schedule must also invert exactly: the forward pass,
    /// followed by the packed schedule over the inverse table and the
    /// inverse scale, restores canonical input bytes.
    fn check_packed_roundtrip<F: FieldBuffer + HasGenerator>(size: usize, lanes: usize, seed: u64) {
        let row_len = lanes * F::BYTES;
        let plan = NttPlan::<F>::new(size);
        let mut rng = Rng(seed);
        let mut original = vec![0u8; size * row_len];
        rng.bytes(&mut original);
        ops::canonicalize_assign::<F>(&mut original);
        let mut rows = original.clone();
        let mut scratch = plan.scratch(row_len);

        plan.forward_packed(&mut rows, row_len, &mut scratch);
        ops::canonicalize_assign::<F>(&mut rows);
        plan.permute(&mut rows, row_len);
        plan.butterflies_packed(&mut rows, row_len, &plan.inverse_twiddles, &mut scratch);
        ops::mul_assign_with(&mut rows, &plan.inverse_scale);
        assert_eq!(
            rows,
            original,
            "{} size {size} lanes {lanes}: packed round trip is not exact",
            F::NAME
        );
    }

    #[test]
    fn packed_roundtrip_is_exact_across_batch_splits() {
        for &(size, lanes) in packed_batch_split_geometries() {
            check_packed_roundtrip::<Goldilocks>(size, lanes, 0x1656_67b1);
            check_packed_roundtrip::<QuadMersenne31>(size, lanes, 0x3c6e_f373);
        }
    }

    /// The binary fields admit only the identity transform, where both
    /// schedules reduce to the unpermuted no-op.
    #[test]
    fn gf16_batched_identity_agrees_with_fused() {
        let row_len = 8 * Gf16::BYTES;
        let plan = NttPlan::<Gf16>::new(1);
        let mut rng = Rng(0x9f31_7777);
        let mut fused = vec![0u8; row_len];
        rng.bytes(&mut fused);
        let mut batched = fused.clone();
        let mut scratch = plan.scratch(row_len);

        plan.forward_fused(&mut fused, row_len, &mut scratch);
        plan.forward_batched(&mut batched, row_len, &mut scratch);
        assert_eq!(fused, batched);
    }

    /// A scratch whose batch regions were sized by a smaller plan is
    /// rejected before anything is written, mirroring the row-capacity
    /// rejection of the production entries.
    #[cfg(feature = "std")]
    #[test]
    fn batched_rejects_scratch_from_a_smaller_plan() {
        let small = NttPlan::<Goldilocks>::new(64);
        let mut scratch = small.scratch(8);
        let plan = NttPlan::<Goldilocks>::new(1024);
        let mut rows = vec![0xa5u8; 1024 * 8];
        let pristine = rows.clone();
        let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
            plan.forward_batched(&mut rows, 8, &mut scratch);
        }));
        assert!(result.is_err(), "smaller-plan scratch must panic");
        assert_eq!(rows, pristine, "batch rejection mutated the rows");
    }

    /// Rejected geometry validates before any write, scratch included: every
    /// scratch region is byte-identical after the rejection. The integration
    /// suites cover the destination side; these are the regions themselves.
    #[cfg(feature = "std")]
    #[test]
    fn rejected_geometry_preserves_scratch_regions() {
        type NttSchedule = fn(&NttPlan<QuadMersenne31>, &mut [u8], usize, &mut NttScratch);

        let plan = NttPlan::<QuadMersenne31>::new(16);
        let mut scratch = plan.scratch(8);
        scratch.row.fill(0x5a);
        scratch.batch_temp.fill(0x6b);
        scratch.batch_twiddles.fill(0x7c);
        let row_before = scratch.row.clone();
        let temp_before = scratch.batch_temp.clone();
        let twiddles_before = scratch.batch_twiddles.clone();
        // Size 16 at 8-byte rows needs 128 bytes; 120 fails validation.
        let mut rows = vec![0xa5u8; 15 * 8];
        let schedules: [(NttSchedule, &str); 3] = [
            (NttPlan::forward_fused, "NttPlan::forward_fused"),
            (NttPlan::forward_packed, "NttPlan::forward_packed"),
            (NttPlan::forward_batched, "NttPlan::forward_batched"),
        ];
        for (schedule, fragment) in schedules {
            let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
                schedule(&plan, &mut rows, 8, &mut scratch);
            }));
            let payload = result.expect_err("invalid geometry must panic");
            let message = payload
                .downcast_ref::<&str>()
                .copied()
                .or_else(|| {
                    payload
                        .downcast_ref::<::alloc::string::String>()
                        .map(::alloc::string::String::as_str)
                })
                .unwrap_or("");
            assert!(
                message.contains(fragment),
                "expected panic naming `{fragment}`, got `{message}`"
            );
            assert_eq!(scratch.row, row_before, "row region mutated");
            assert_eq!(scratch.batch_temp, temp_before, "batch region mutated");
            assert_eq!(
                scratch.batch_twiddles, twiddles_before,
                "twiddle region mutated"
            );
        }
    }
}
