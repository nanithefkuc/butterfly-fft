//! Multiplicative-plan construction and in-place execution models.

use ::alloc::vec::Vec;

use fgf::ops::{self, Coeff, CoeffVec, CoeffVecRef};
use fgf::{Backend, Elem, Field, FieldBuffer, FieldElem, HasGenerator};

use crate::error::InvalidRootError;
use crate::transform::MAX_LOG_SIZE as TABLE_LOG_CAP;

/// Minimum row length in bytes for routing the cache-blocked schedule
/// through `fgf::ops::butterfly_dit_stage_with` instead of the scalar
/// in-register stage loops on non-scalar backends.
const VECTOR_STAGE_MIN_BYTES: usize = 32;

/// Working-set byte budget for one leaf of the cache-blocked recursive
/// schedule. Blocks wider than this split recursively so each leaf's
/// stages remain cache-resident and each merge stage runs right after its
/// child halves finish.
const CACHE_BLOCK_BYTES: usize = 32 * 1024;

/// Region bytes that one batch scratch allocation covers; a wider single
/// row is a batch on its own. Retained so [`NttScratch`] keeps its batch
/// capacity contract for callers reusing scratch across plans.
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
    /// Flat `size - 1` powers of `root`, stage by stage, prepared once for
    /// the host backend.
    forward_twiddles: CoeffVec<F>,
    /// The same table for `root^-1`, derived from the largest forward stage.
    inverse_twiddles: CoeffVec<F>,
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
        scratch.row_len >= row_len && scratch.row.len() >= row_len,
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
        scratch.batch_temp.len() >= needed && scratch.batch_twiddles.len() >= needed,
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
        let (forward_twiddles, inverse_twiddles) =
            build_twiddle_tables::<F>(size, log_size, root, operation);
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
        if self.size == 1 {
            ops::canonicalize_assign::<F>(rows);
            return;
        }
        self.butterflies(rows, row_len, self.forward_twiddles.as_ref(), scratch);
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
        if self.size == 1 {
            ops::canonicalize_assign::<F>(rows);
            return;
        }
        self.butterflies(rows, row_len, self.inverse_twiddles.as_ref(), scratch);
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
    /// through the cache-blocked fused schedule.
    ///
    /// `row_len` is nonzero and a whole number of elements, `rows` is
    /// `size * row_len` bytes, and `size > 1`: all established by
    /// [`NttPlan::validate`] and the identity early return in the callers.
    /// Every stage kernel guarantees canonical output lanes from any raw
    /// decodable input, so no separate canonicalization pre-pass runs.
    fn butterflies(
        &self,
        rows: &mut [u8],
        row_len: usize,
        twiddles: CoeffVecRef<'_, F>,
        scratch: &mut NttScratch,
    ) {
        self.permute(rows, row_len);
        self.butterflies_batched(rows, row_len, twiddles, scratch);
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
    /// `high' = low − t·high` one element at a time, skipping the multiply
    /// when `t == 1`: no scratch row, no whole-row copy, and one
    /// backend-independent walk per stage. Every store writes a canonical
    /// element regardless of raw input encoding. Geometry is established by
    /// [`NttPlan::validate`].
    fn butterflies_fused(&self, rows: &mut [u8], row_len: usize, twiddles: CoeffVecRef<'_, F>) {
        for (stage, &base) in self.stage_offsets.iter().enumerate() {
            let half = 1usize << stage;
            let stage_twiddles = twiddles
                .slice(base..base + half)
                .expect("stage twiddles in bounds");
            butterfly_stage_fused::<F>(rows, row_len, half, stage_twiddles);
        }
    }

    /// Straight iterative fused stage schedule using
    /// [`ops::butterfly_dit_stage_with`].
    ///
    /// Runs every stage in ascending order over the whole buffer with the
    /// plan's prepared twiddle table, avoiding repeated coefficient
    /// preparation and multi-pass row temporaries. Exposed as a tuning
    /// control through the internals facade.
    fn butterflies_packed(&self, rows: &mut [u8], row_len: usize, twiddles: CoeffVecRef<'_, F>) {
        for (stage, &base) in self.stage_offsets.iter().enumerate() {
            let half = 1usize << stage;
            let stage_twiddles = twiddles
                .slice(base..base + half)
                .expect("stage twiddles in bounds");
            ops::butterfly_dit_stage_with::<F>(rows, row_len, stage_twiddles);
        }
    }

    /// Cache-blocked recursive butterfly schedule.
    ///
    /// Computes the exact same `log_size` stages as
    /// [`NttPlan::butterflies_packed`], but splits blocks larger than
    /// [`CACHE_BLOCK_BYTES`] recursively so leaf stages stay cache-resident
    /// and each merge stage executes immediately after its children finish.
    /// Backends with fused vector stage kernels at `row_len` run
    /// [`ops::butterfly_dit_stage_with`]; non-scalar backends without fused
    /// stage kernels at `row_len` run SIMD elementwise stages with pre-encoded
    /// twiddles; scalar backends run paired in-register radix-4 stages with
    /// unit-twiddle skips. Geometry is established by [`NttPlan::validate`].
    fn butterflies_batched(
        &self,
        rows: &mut [u8],
        row_len: usize,
        twiddles: CoeffVecRef<'_, F>,
        scratch: &mut NttScratch,
    ) {
        let log_size = self.stage_offsets.len();
        let block_rows_cap = (CACHE_BLOCK_BYTES / row_len).max(2);
        let base_log = block_rows_cap.ilog2() as usize;
        if fgf::backend_for::<F>() == Backend::Scalar {
            butterflies_blocked_scalar::<F>(
                rows,
                row_len,
                log_size,
                base_log,
                &self.stage_offsets,
                twiddles,
            );
        } else if has_fused_vector_stage::<F>(row_len) {
            butterflies_blocked_vector::<F>(
                rows,
                row_len,
                log_size,
                base_log,
                &self.stage_offsets,
                twiddles,
            );
        } else {
            butterflies_blocked_narrow_vector::<F>(
                rows,
                row_len,
                log_size,
                &self.stage_offsets,
                twiddles,
                scratch,
            );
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
        if self.size == 1 {
            ops::canonicalize_assign::<F>(rows);
            return;
        }
        self.permute(rows, row_len);
        self.butterflies_fused(rows, row_len, self.forward_twiddles.as_ref());
    }

    /// Tuning-only forward transform forced through
    /// [`NttPlan::butterflies_packed`]. Same contract as
    /// [`NttPlan::forward_bytes_scratch`]; reachable through the
    /// `internals` facade only.
    pub(crate) fn forward_packed(&self, rows: &mut [u8], row_len: usize, scratch: &mut NttScratch) {
        self.validate("NttPlan::forward_packed", rows.len(), row_len, scratch);
        if self.size == 1 {
            ops::canonicalize_assign::<F>(rows);
            return;
        }
        self.permute(rows, row_len);
        self.butterflies_packed(rows, row_len, self.forward_twiddles.as_ref());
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
        if self.size == 1 {
            ops::canonicalize_assign::<F>(rows);
            return;
        }
        self.permute(rows, row_len);
        self.butterflies_batched(rows, row_len, self.forward_twiddles.as_ref(), scratch);
    }
}

/// Whether `fgf::ops::butterfly_dit_stage_with` dispatches to a fused vector
/// kernel for field `F` at `row_len` bytes.
fn has_fused_vector_stage<F: FieldBuffer>(row_len: usize) -> bool {
    row_len >= VECTOR_STAGE_MIN_BYTES
        && matches!(
            fgf::backend_for::<F>(),
            Backend::V3 | Backend::V3GfniCrypto | Backend::V4 | Backend::V4x
        )
}

/// `permutation[i]` is `i` with its low `log_size` bits reversed, computed
/// from the half-index recurrence without a bit-scanning inner loop.
fn bit_reversal(size: usize, log_size: usize, operation: &str) -> Vec<usize> {
    let mut permutation = Vec::new();
    reserve(&mut permutation, size, operation, "table");
    debug_assert_eq!(size, 1usize << log_size);
    if log_size == 0 {
        permutation.push(0);
    } else {
        let high_bit = 1usize << (log_size - 1);
        permutation.push(0);
        for i in 1..size {
            let rev = (permutation[i >> 1] >> 1) | ((i & 1) * high_bit);
            permutation.push(rev);
        }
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

/// Cache-blocked recursive traversal calling [`ops::butterfly_dit_stage_with`].
fn butterflies_blocked_vector<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    log_block: usize,
    base_log: usize,
    stage_offsets: &[usize],
    twiddles: CoeffVecRef<'_, F>,
) {
    if log_block <= base_log || log_block <= 1 {
        for (stage, &base) in stage_offsets[..log_block].iter().enumerate() {
            let half = 1usize << stage;
            let stage_twiddles = twiddles
                .slice(base..base + half)
                .expect("stage twiddles in bounds");
            ops::butterfly_dit_stage_with::<F>(rows, row_len, stage_twiddles);
        }
        return;
    }
    let mid = rows.len() / 2;
    let (left, right) = rows.split_at_mut(mid);
    let child_log = log_block - 1;
    butterflies_blocked_vector::<F>(left, row_len, child_log, base_log, stage_offsets, twiddles);
    butterflies_blocked_vector::<F>(right, row_len, child_log, base_log, stage_offsets, twiddles);
    let half = 1usize << child_log;
    let base = stage_offsets[child_log];
    let stage_twiddles = twiddles
        .slice(base..base + half)
        .expect("stage twiddles in bounds");
    ops::butterfly_dit_stage_with::<F>(rows, row_len, stage_twiddles);
}

/// Encode `stage_twiddles` across `row_len`-byte rows into `dst`.
fn encode_stage_twiddles<F: FieldBuffer>(
    dst: &mut [u8],
    stage_twiddles: CoeffVecRef<'_, F>,
    row_len: usize,
) {
    debug_assert_eq!(dst.len(), stage_twiddles.len() * row_len);
    if row_len == F::BYTES {
        for (slot, tw) in dst.chunks_exact_mut(F::BYTES).zip(stage_twiddles.values()) {
            F::encode(slot, tw);
        }
    } else {
        for (tw_row, tw) in dst.chunks_exact_mut(row_len).zip(stage_twiddles.values()) {
            F::encode(&mut tw_row[..F::BYTES], tw);
            let mut filled = F::BYTES;
            while filled < row_len {
                let copy_len = filled.min(row_len - filled);
                tw_row.copy_within(..copy_len, filled);
                filled += copy_len;
            }
        }
    }
}

/// Execute stages `0..stage_limit` via paired in-register radix-4 steps and
/// any odd trailing radix-2 stage.
fn run_scalar_stages<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    stage_limit: usize,
    stage_offsets: &[usize],
    twiddles: CoeffVecRef<'_, F>,
) {
    let mut stage = 0usize;
    while stage + 1 < stage_limit {
        run_radix4_stage::<F>(rows, row_len, stage, stage_offsets, twiddles);
        stage += 2;
    }
    if stage < stage_limit {
        let half = 1usize << stage;
        let base = stage_offsets[stage];
        let stage_twiddles = twiddles
            .slice(base..base + half)
            .expect("stage twiddles in bounds");
        butterfly_stage_fused::<F>(rows, row_len, half, stage_twiddles);
    }
}

/// Apply one SIMD elementwise butterfly stage over a single block of
/// `2 * half` rows, splitting into power-of-two row runs bounded by
/// `tw_buf` and `temp_buf`.
fn narrow_vector_merge_stage<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    stage_twiddles: CoeffVecRef<'_, F>,
    tw_buf: &mut [u8],
    temp_buf: &mut [u8],
) {
    let cap = (tw_buf.len().min(temp_buf.len()) / row_len).max(1);
    let run_rows = half.min(1usize << cap.ilog2());
    let run_bytes = run_rows * row_len;
    let half_bytes = half * row_len;
    let temp = &mut temp_buf[..run_bytes];
    let expanded = &mut tw_buf[..run_bytes];
    let (lows, highs) = rows.split_at_mut(half_bytes);
    let runs = lows
        .chunks_exact_mut(run_bytes)
        .zip(highs.chunks_exact_mut(run_bytes));
    for (run, (low_run, high_run)) in runs.enumerate() {
        let start = run * run_rows;
        let tw_slice = stage_twiddles
            .slice(start..start + run_rows)
            .expect("merge run twiddles in bounds");
        encode_stage_twiddles::<F>(expanded, tw_slice, row_len);
        ops::mul_elementwise_into::<F>(temp, expanded, high_run);
        high_run.copy_from_slice(low_run);
        ops::sub_assign::<F>(high_run, temp);
        ops::add_assign::<F>(low_run, temp);
    }
}

/// Shared read-only parameters for the cache-blocked narrow-vector schedule.
struct NarrowVectorSpec<'a, F: FieldBuffer> {
    row_len: usize,
    base_log: usize,
    first_vec_stage: usize,
    leaf_tw_start: usize,
    stage_offsets: &'a [usize],
    twiddles: CoeffVecRef<'a, F>,
}

/// Execute leaf stages `0..leaf_log`, reading pre-encoded twiddles for
/// `first_vec_stage..leaf_log` from `leaf_tw_buf`.
fn narrow_vector_leaf_preencoded<F: FieldBuffer>(
    rows: &mut [u8],
    leaf_log: usize,
    spec: &NarrowVectorSpec<'_, F>,
    leaf_tw_buf: &[u8],
    temp_buf: &mut [u8],
) {
    run_scalar_stages::<F>(
        rows,
        spec.row_len,
        spec.first_vec_stage.min(leaf_log),
        spec.stage_offsets,
        spec.twiddles,
    );
    for (stage, &base) in spec
        .stage_offsets
        .iter()
        .enumerate()
        .take(leaf_log)
        .skip(spec.first_vec_stage)
    {
        let half = 1usize << stage;
        let half_bytes = half * spec.row_len;
        let tw_off = (base - spec.leaf_tw_start) * spec.row_len;
        let expanded = &leaf_tw_buf[tw_off..tw_off + half_bytes];
        let temp = &mut temp_buf[..half_bytes];
        for block in rows.chunks_exact_mut(half_bytes * 2) {
            let (low_run, high_run) = block.split_at_mut(half_bytes);
            ops::mul_elementwise_into::<F>(temp, expanded, high_run);
            high_run.copy_from_slice(low_run);
            ops::sub_assign::<F>(high_run, temp);
            ops::add_assign::<F>(low_run, temp);
        }
    }
}

/// Execute leaf stages `0..leaf_log`, encoding each vector stage once into
/// `tw_buf` before looping over the leaf's blocks.
fn narrow_vector_leaf_direct<F: FieldBuffer>(
    rows: &mut [u8],
    leaf_log: usize,
    spec: &NarrowVectorSpec<'_, F>,
    tw_buf: &mut [u8],
    temp_buf: &mut [u8],
) {
    run_scalar_stages::<F>(
        rows,
        spec.row_len,
        spec.first_vec_stage.min(leaf_log),
        spec.stage_offsets,
        spec.twiddles,
    );
    for (stage, &base) in spec
        .stage_offsets
        .iter()
        .enumerate()
        .take(leaf_log)
        .skip(spec.first_vec_stage)
    {
        let half = 1usize << stage;
        let half_bytes = half * spec.row_len;
        let stage_twiddles = spec
            .twiddles
            .slice(base..base + half)
            .expect("stage twiddles in bounds");
        let expanded = &mut tw_buf[..half_bytes];
        encode_stage_twiddles::<F>(expanded, stage_twiddles, spec.row_len);
        let temp = &mut temp_buf[..half_bytes];
        for block in rows.chunks_exact_mut(half_bytes * 2) {
            let (low_run, high_run) = block.split_at_mut(half_bytes);
            ops::mul_elementwise_into::<F>(temp, expanded, high_run);
            high_run.copy_from_slice(low_run);
            ops::sub_assign::<F>(high_run, temp);
            ops::add_assign::<F>(low_run, temp);
        }
    }
}

/// Recursive cache-blocked DFS using pre-encoded leaf twiddles.
fn butterflies_blocked_narrow_vector_preencoded<F: FieldBuffer>(
    rows: &mut [u8],
    log_block: usize,
    spec: &NarrowVectorSpec<'_, F>,
    leaf_tw_buf: &[u8],
    merge_tw_buf: &mut [u8],
    temp_buf: &mut [u8],
) {
    if log_block <= spec.base_log || log_block <= 1 {
        narrow_vector_leaf_preencoded::<F>(rows, log_block, spec, leaf_tw_buf, temp_buf);
        return;
    }
    let mid = rows.len() / 2;
    let (left, right) = rows.split_at_mut(mid);
    let child_log = log_block - 1;
    butterflies_blocked_narrow_vector_preencoded::<F>(
        left,
        child_log,
        spec,
        leaf_tw_buf,
        merge_tw_buf,
        temp_buf,
    );
    butterflies_blocked_narrow_vector_preencoded::<F>(
        right,
        child_log,
        spec,
        leaf_tw_buf,
        merge_tw_buf,
        temp_buf,
    );
    let half = 1usize << child_log;
    let base = spec.stage_offsets[child_log];
    let stage_twiddles = spec
        .twiddles
        .slice(base..base + half)
        .expect("stage twiddles in bounds");
    narrow_vector_merge_stage::<F>(
        rows,
        spec.row_len,
        half,
        stage_twiddles,
        merge_tw_buf,
        temp_buf,
    );
}

/// Recursive cache-blocked DFS encoding each leaf's vector stages directly.
fn butterflies_blocked_narrow_vector_direct<F: FieldBuffer>(
    rows: &mut [u8],
    log_block: usize,
    spec: &NarrowVectorSpec<'_, F>,
    tw_buf: &mut [u8],
    temp_buf: &mut [u8],
) {
    if log_block <= spec.base_log || log_block <= 1 {
        narrow_vector_leaf_direct::<F>(rows, log_block, spec, tw_buf, temp_buf);
        return;
    }
    let mid = rows.len() / 2;
    let (left, right) = rows.split_at_mut(mid);
    let child_log = log_block - 1;
    butterflies_blocked_narrow_vector_direct::<F>(left, child_log, spec, tw_buf, temp_buf);
    butterflies_blocked_narrow_vector_direct::<F>(right, child_log, spec, tw_buf, temp_buf);
    let half = 1usize << child_log;
    let base = spec.stage_offsets[child_log];
    let stage_twiddles = spec
        .twiddles
        .slice(base..base + half)
        .expect("stage twiddles in bounds");
    narrow_vector_merge_stage::<F>(rows, spec.row_len, half, stage_twiddles, tw_buf, temp_buf);
}

/// Pre-encode leaf vector stages `spec.first_vec_stage..spec.base_log` once
/// into `leaf_tw_buf`.
fn preencode_leaf_twiddles<F: FieldBuffer>(leaf_tw_buf: &mut [u8], spec: &NarrowVectorSpec<'_, F>) {
    for (stage, &base) in spec
        .stage_offsets
        .iter()
        .enumerate()
        .take(spec.base_log)
        .skip(spec.first_vec_stage)
    {
        let half = 1usize << stage;
        let tw_off = (base - spec.leaf_tw_start) * spec.row_len;
        let stage_twiddles = spec
            .twiddles
            .slice(base..base + half)
            .expect("stage twiddles in bounds");
        encode_stage_twiddles::<F>(
            &mut leaf_tw_buf[tw_off..tw_off + half * spec.row_len],
            stage_twiddles,
            spec.row_len,
        );
    }
}

/// Cache-blocked SIMD schedule for non-scalar backends without fused stage
/// kernels at `row_len` (narrow rows on AVX2/AVX-512, or any row on SSE4.2).
///
/// Tiny early stages below `max(32, 2 * F::BYTES)` bytes use paired scalar
/// radix-4 / unit-twiddle butterflies; wider stages run packed
/// `ops::mul_elementwise_into`, `sub_assign`, and `add_assign` with leaf
/// twiddles pre-encoded once into `scratch.batch_twiddles` whenever space
/// permits.
fn butterflies_blocked_narrow_vector<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    log_size: usize,
    stage_offsets: &[usize],
    twiddles: CoeffVecRef<'_, F>,
    scratch: &mut NttScratch,
) {
    let min_vec_bytes = 32usize.max(F::BYTES * 2);
    let first_vec_stage = (0..log_size)
        .find(|&stage| (1usize << stage) * row_len >= min_vec_bytes)
        .unwrap_or(log_size);
    let base_log = ((CACHE_BLOCK_BYTES / row_len).max(2).ilog2() as usize).min(log_size);
    let leaf_tw_start = if first_vec_stage < base_log {
        stage_offsets[first_vec_stage]
    } else {
        (1usize << base_log) - 1
    };
    let spec = NarrowVectorSpec {
        row_len,
        base_log,
        first_vec_stage,
        leaf_tw_start,
        stage_offsets,
        twiddles,
    };
    if log_size <= base_log {
        narrow_vector_leaf_direct::<F>(
            rows,
            log_size,
            &spec,
            &mut scratch.batch_twiddles,
            &mut scratch.batch_temp,
        );
        return;
    }
    let leaf_tw_bytes = (((1usize << base_log) - 1) - leaf_tw_start) * row_len;
    if leaf_tw_bytes > 0 && scratch.batch_twiddles.len() >= leaf_tw_bytes + row_len {
        let (leaf_tw_buf, merge_tw_buf) = scratch.batch_twiddles.split_at_mut(leaf_tw_bytes);
        preencode_leaf_twiddles::<F>(leaf_tw_buf, &spec);
        if log_size == base_log + 1 {
            let (left, right) = rows.split_at_mut(rows.len() / 2);
            narrow_vector_leaf_preencoded::<F>(
                left,
                base_log,
                &spec,
                leaf_tw_buf,
                &mut scratch.batch_temp,
            );
            narrow_vector_leaf_preencoded::<F>(
                right,
                base_log,
                &spec,
                leaf_tw_buf,
                &mut scratch.batch_temp,
            );
            let half = 1usize << base_log;
            let base = stage_offsets[base_log];
            let stage_twiddles = twiddles
                .slice(base..base + half)
                .expect("stage twiddles in bounds");
            narrow_vector_merge_stage::<F>(
                rows,
                row_len,
                half,
                stage_twiddles,
                &mut scratch.batch_twiddles,
                &mut scratch.batch_temp,
            );
        } else {
            butterflies_blocked_narrow_vector_preencoded::<F>(
                rows,
                log_size,
                &spec,
                leaf_tw_buf,
                merge_tw_buf,
                &mut scratch.batch_temp,
            );
        }
    } else {
        butterflies_blocked_narrow_vector_direct::<F>(
            rows,
            log_size,
            &spec,
            &mut scratch.batch_twiddles,
            &mut scratch.batch_temp,
        );
    }
}

/// Cache-blocked recursive traversal using paired in-register radix-4 stages
/// with unit-twiddle skips for scalar backends.
fn butterflies_blocked_scalar<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    log_block: usize,
    base_log: usize,
    stage_offsets: &[usize],
    twiddles: CoeffVecRef<'_, F>,
) {
    if log_block <= base_log || log_block <= 1 {
        run_scalar_stages::<F>(rows, row_len, log_block, stage_offsets, twiddles);
        return;
    }
    if log_block >= base_log + 2 {
        let quarter = rows.len() / 4;
        let child_log = log_block - 2;
        let (first_half, second_half) = rows.split_at_mut(2 * quarter);
        let (q0, q1) = first_half.split_at_mut(quarter);
        let (q2, q3) = second_half.split_at_mut(quarter);
        butterflies_blocked_scalar::<F>(q0, row_len, child_log, base_log, stage_offsets, twiddles);
        butterflies_blocked_scalar::<F>(q1, row_len, child_log, base_log, stage_offsets, twiddles);
        butterflies_blocked_scalar::<F>(q2, row_len, child_log, base_log, stage_offsets, twiddles);
        butterflies_blocked_scalar::<F>(q3, row_len, child_log, base_log, stage_offsets, twiddles);
        run_radix4_stage::<F>(rows, row_len, child_log, stage_offsets, twiddles);
    } else {
        let mid = rows.len() / 2;
        let (left, right) = rows.split_at_mut(mid);
        let child_log = log_block - 1;
        butterflies_blocked_scalar::<F>(
            left,
            row_len,
            child_log,
            base_log,
            stage_offsets,
            twiddles,
        );
        butterflies_blocked_scalar::<F>(
            right,
            row_len,
            child_log,
            base_log,
            stage_offsets,
            twiddles,
        );
        let half = 1usize << child_log;
        let base = stage_offsets[child_log];
        let stage_twiddles = twiddles
            .slice(base..base + half)
            .expect("stage twiddles in bounds");
        butterfly_stage_fused::<F>(rows, row_len, half, stage_twiddles);
    }
}

/// Fused in-register pair of consecutive radix-2 DIT stages (`stage` and
/// `stage + 1`), cutting row loads and stores in half across the pair and
/// skipping multiplications for unit twiddles.
fn run_radix4_stage<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    stage: usize,
    stage_offsets: &[usize],
    twiddles: CoeffVecRef<'_, F>,
) {
    let quarter = 1usize << stage;
    let base0 = stage_offsets[stage];
    let base1 = stage_offsets[stage + 1];
    let tw0 = twiddles
        .slice(base0..base0 + quarter)
        .expect("stage twiddles in bounds");
    let tw1_lo = twiddles
        .slice(base1..base1 + quarter)
        .expect("next stage low twiddles in bounds");
    let tw1_hi = twiddles
        .slice(base1 + quarter..base1 + 2 * quarter)
        .expect("next stage high twiddles in bounds");
    let lanes = row_len / F::BYTES;
    let quarter_bytes = quarter * row_len;
    for block in rows.chunks_exact_mut(4 * quarter_bytes) {
        let (first_half, second_half) = block.split_at_mut(2 * quarter_bytes);
        let (q0, q1) = first_half.split_at_mut(quarter_bytes);
        let (q2, q3) = second_half.split_at_mut(quarter_bytes);
        let quads = q0
            .chunks_exact_mut(row_len)
            .zip(q1.chunks_exact_mut(row_len))
            .zip(q2.chunks_exact_mut(row_len))
            .zip(q3.chunks_exact_mut(row_len));
        let tws = tw0.values().zip(tw1_lo.values()).zip(tw1_hi.values());
        for ((((r0, r1), r2), r3), ((t0, t1), t2)) in quads.zip(tws) {
            let t0_one = t0.is_one();
            let t1_one = t1.is_one();
            for lane in 0..lanes {
                let at = lane * F::BYTES;
                let end = at + F::BYTES;
                let x0 = F::decode(&r0[at..end]);
                let x1 = F::decode(&r1[at..end]);
                let x2 = F::decode(&r2[at..end]);
                let x3 = F::decode(&r3[at..end]);
                let a = if t0_one { x1 } else { x1.mul(t0) };
                let b = if t0_one { x3 } else { x3.mul(t0) };
                let u0 = x0.add(a);
                let u1 = x0.sub(a);
                let u2 = x2.add(b);
                let u3 = x2.sub(b);
                let c = if t1_one { u2 } else { u2.mul(t1) };
                let d = u3.mul(t2);
                F::encode(&mut r0[at..end], u0.add(c));
                F::encode(&mut r2[at..end], u0.sub(c));
                F::encode(&mut r1[at..end], u1.add(d));
                F::encode(&mut r3[at..end], u1.sub(d));
            }
        }
    }
}

/// One butterfly stage with each element pair held in registers.
///
/// `rows` holds blocks of `half` low rows followed by `half` high rows,
/// each row `row_len` bytes; `stage_twiddles` holds one twiddle per row
/// pair. Every butterfly computes `low' = low + t·high` and
/// `high' = low − t·high` one element at a time, skipping the multiply
/// when `t == 1`, with no scratch row and no whole-row copy. Geometry is
/// established by [`NttPlan::validate`].
fn butterfly_stage_fused<F: FieldBuffer>(
    rows: &mut [u8],
    row_len: usize,
    half: usize,
    stage_twiddles: CoeffVecRef<'_, F>,
) {
    let lanes = row_len / F::BYTES;
    let half_bytes = half * row_len;
    for block in rows.chunks_exact_mut(half_bytes * 2) {
        let (lows, highs) = block.split_at_mut(half_bytes);
        let pairs = lows
            .chunks_exact_mut(row_len)
            .zip(highs.chunks_exact_mut(row_len))
            .zip(stage_twiddles.values());
        for ((low, high), twiddle) in pairs {
            let is_unit = twiddle.is_one();
            for lane in 0..lanes {
                let at = lane * F::BYTES;
                let end = at + F::BYTES;
                let u = F::decode(&low[at..end]);
                let v = F::decode(&high[at..end]);
                let w = if is_unit { v } else { v.mul(twiddle) };
                F::encode(&mut low[at..end], u.add(w));
                F::encode(&mut high[at..end], u.sub(w));
            }
        }
    }
}

/// Build both forward and inverse flat twiddle tables from `root`.
///
/// Only the largest forward stage (`half = size / 2`) multiplies by `root`
/// repeatedly (`half - 1` field multiplications total). Every earlier stage
/// strides through that final stage, and the largest inverse stage reverses
/// and negates entries `1..half` using `root^(size / 2) = -1` (since `root`
/// has exact order `size`, and `size >= 2` occurs only in odd
/// characteristic).
fn build_twiddle_tables<F: FieldBuffer>(
    size: usize,
    log_size: usize,
    root: Elem<F>,
    operation: &str,
) -> (CoeffVec<F>, CoeffVec<F>) {
    if log_size == 0 {
        return (CoeffVec::new(&[]), CoeffVec::new(&[]));
    }
    let twiddle_count = size - 1;
    let half = size >> 1;
    let last_base = half - 1;
    let mut elems = Vec::new();
    reserve(&mut elems, twiddle_count, operation, "table");
    elems.resize(twiddle_count, Elem::<F>::ONE);

    let dst = &mut elems[last_base + 1..twiddle_count];
    let r2 = root.mul(root);
    let r4 = r2.mul(r2);
    let mut p0 = root;
    let mut p1 = r2;
    let mut p2 = r2.mul(root);
    let mut p3 = r4;
    let (chunks, remainder) = dst.as_chunks_mut::<4>();
    for chunk in chunks {
        chunk[0] = p0;
        chunk[1] = p1;
        chunk[2] = p2;
        chunk[3] = p3;
        p0 = p0.mul(r4);
        p1 = p1.mul(r4);
        p2 = p2.mul(r4);
        p3 = p3.mul(r4);
    }
    for (slot, val) in remainder.iter_mut().zip([p0, p1, p2, p3]) {
        *slot = val;
    }
    fill_earlier_stages(&mut elems, log_size);
    let forward = CoeffVec::new(&elems);

    let mid = half >> 1;
    for j in 1..mid {
        let hi = half - j;
        let a = elems[last_base + j].neg();
        let b = elems[last_base + hi].neg();
        elems[last_base + j] = b;
        elems[last_base + hi] = a;
    }
    if mid != 0 {
        elems[last_base + mid] = elems[last_base + mid].neg();
    }
    fill_earlier_stages(&mut elems, log_size);
    let inverse = CoeffVec::new(&elems);

    (forward, inverse)
}

/// Populate stages `0..log_size - 1` top-down by taking even entries from
/// the immediately following stage for L1 locality.
fn fill_earlier_stages<F: FieldBuffer>(elems: &mut [Elem<F>], log_size: usize) {
    for stage in (0..log_size - 1).rev() {
        let stage_half = 1usize << stage;
        let base = stage_half - 1;
        let next_base = (stage_half << 1) - 1;
        for j in 0..stage_half {
            elems[base + j] = elems[next_base + 2 * j];
        }
    }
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
    fn cache_blocked_scalar_matches_fused_across_recursion_shapes() {
        if cfg!(miri) {
            return;
        }
        // `row_len = 8` puts `base_log` at 12 (4096 rows): size 8192 hits
        // the single-stage split (`log_block == base_log + 1`), and size
        // 16384 hits the four-way radix-4 split (`log_block >= base_log + 2`).
        for &(size, lanes) in &[(8192, 1), (16384, 1), (4096, 2), (1024, 3)] {
            check_batched_agrees_with_fused::<Goldilocks>(
                size,
                lanes,
                0x3141_5926 ^ (size as u64) << 16 ^ lanes as u64,
            );
            check_batched_agrees_with_fused::<QuadMersenne31>(
                size,
                lanes,
                0x2718_2818 ^ (size as u64) << 16 ^ lanes as u64,
            );
        }
    }

    #[test]
    fn narrow_vector_matches_fused_across_leaf_and_merge_shapes() {
        if cfg!(miri) {
            return;
        }
        // Covers single-leaf (`<= 4096`), 2-leaf (`8192`), and multi-leaf DFS
        // (`16384`) at `lanes = 1`, plus multi-lane narrow rows (`lanes = 2, 3`).
        for &(size, lanes) in &[
            (64, 1),
            (256, 1),
            (1024, 1),
            (4096, 1),
            (8192, 1),
            (16384, 1),
            (64, 2),
            (256, 2),
            (1024, 2),
            (4096, 2),
            (8192, 2),
            (64, 3),
            (256, 3),
            (1024, 3),
            (4096, 3),
        ] {
            check_batched_agrees_with_fused::<Goldilocks>(
                size,
                lanes,
                0x9e37_79b9 ^ (size as u64) << 16 ^ lanes as u64,
            );
            check_batched_agrees_with_fused::<QuadMersenne31>(
                size,
                lanes,
                0x517c_c1b7 ^ (size as u64) << 16 ^ lanes as u64,
            );
        }
    }

    #[test]
    fn narrow_vector_direct_and_blocked_scalar_match_fused() {
        let row_len = Goldilocks::BYTES;
        for &(size, base_log) in &[(8usize, 2usize), (16usize, 2usize)] {
            let plan = NttPlan::<Goldilocks>::new(size);
            let log_size = size.trailing_zeros() as usize;
            let mut rng = Rng(0xa5a5_5a5a ^ size as u64);
            let mut fused = vec![0u8; size * row_len];
            rng.bytes(&mut fused);
            let mut direct = fused.clone();
            let mut blocked_scalar = fused.clone();
            let mut scratch = plan.scratch(row_len);

            plan.forward_fused(&mut fused, row_len, &mut scratch);

            let spec = NarrowVectorSpec {
                row_len,
                base_log,
                first_vec_stage: 2,
                leaf_tw_start: plan.stage_offsets[2],
                stage_offsets: &plan.stage_offsets,
                twiddles: plan.forward_twiddles.as_ref(),
            };
            plan.permute(&mut direct, row_len);
            butterflies_blocked_narrow_vector_direct::<Goldilocks>(
                &mut direct,
                log_size,
                &spec,
                &mut scratch.batch_twiddles,
                &mut scratch.batch_temp,
            );
            assert_eq!(fused, direct, "direct DFS mismatch at size {size}");

            plan.permute(&mut blocked_scalar, row_len);
            butterflies_blocked_scalar::<Goldilocks>(
                &mut blocked_scalar,
                row_len,
                log_size,
                base_log,
                &plan.stage_offsets,
                plan.forward_twiddles.as_ref(),
            );
            assert_eq!(
                fused, blocked_scalar,
                "blocked scalar mismatch at size {size}"
            );
        }
        // Also cover the `first_vec_stage == base_log` leaf path directly.
        let plan = NttPlan::<Goldilocks>::new(16);
        let mut rng = Rng(0xc3c3_3c3c);
        let mut fused = vec![0u8; 16 * row_len];
        rng.bytes(&mut fused);
        let mut direct = fused.clone();
        let mut scratch = plan.scratch(row_len);
        plan.forward_fused(&mut fused, row_len, &mut scratch);
        let spec = NarrowVectorSpec {
            row_len,
            base_log: 2,
            first_vec_stage: 1,
            leaf_tw_start: plan.stage_offsets[1],
            stage_offsets: &plan.stage_offsets,
            twiddles: plan.forward_twiddles.as_ref(),
        };
        plan.permute(&mut direct, row_len);
        butterflies_blocked_narrow_vector_direct::<Goldilocks>(
            &mut direct,
            4,
            &spec,
            &mut scratch.batch_twiddles,
            &mut scratch.batch_temp,
        );
        assert_eq!(fused, direct);
    }

    #[test]
    fn twiddle_tables_match_direct_powers() {
        type Prime998 = FiniteField<998_244_353, 1>;

        fn check<F: FieldBuffer>(plan: &NttPlan<F>) {
            let size = plan.size();
            let root = plan.root();
            let inv_root = root.inv();
            for (stage, &base) in plan.stage_offsets.iter().enumerate() {
                let half = 1usize << stage;
                let step = u64::try_from(size / (half * 2)).expect("step fits u64");
                let fwd_step = root.pow(u128::from(step));
                let inv_step = inv_root.pow(u128::from(step));
                let fwd_stage = plan
                    .forward_twiddles
                    .as_ref()
                    .slice(base..base + half)
                    .expect("forward stage slice");
                let inv_stage = plan
                    .inverse_twiddles
                    .as_ref()
                    .slice(base..base + half)
                    .expect("inverse stage slice");
                for (j, (got_fwd, got_inv)) in
                    fwd_stage.values().zip(inv_stage.values()).enumerate()
                {
                    let exp = u128::from(u64::try_from(j).expect("j fits u64"));
                    assert_eq!(
                        got_fwd,
                        fwd_step.pow(exp),
                        "{} fwd s={stage} j={j}",
                        F::NAME
                    );
                    assert_eq!(
                        got_inv,
                        inv_step.pow(exp),
                        "{} inv s={stage} j={j}",
                        F::NAME
                    );
                }
            }
        }

        let sizes = if cfg!(miri) {
            &[1usize, 2, 4, 8][..]
        } else {
            &[1usize, 2, 4, 8, 16, 64][..]
        };
        for &size in sizes {
            check(&NttPlan::<Goldilocks>::new(size));
            check(&NttPlan::<QuadMersenne31>::new(size));
            let root = Elem::<Prime998>::from_raw(3u64)
                .pow((Prime998::ORDER - 1) / u128::try_from(size).expect("size fits u128"));
            check(&NttPlan::<Prime998>::with_root(size, root).expect("primitive root"));
        }
    }

    #[test]
    fn prime998_schedules_agree_past_unprepared_twiddle_cap() {
        type Prime998 = FiniteField<998_244_353, 1>;
        let sizes = if cfg!(miri) {
            &[4usize, 8][..]
        } else {
            &[1usize, 2, 64, 1024][..]
        };
        let lanes_list = if cfg!(miri) {
            &[1usize, 4][..]
        } else {
            &[1usize, 8, 17][..]
        };
        for &size in sizes {
            let root = Elem::<Prime998>::from_raw(3u64)
                .pow((Prime998::ORDER - 1) / u128::try_from(size).expect("size fits u128"));
            let plan = NttPlan::<Prime998>::with_root(size, root).expect("primitive root");
            for &lanes in lanes_list {
                let row_len = lanes * <Prime998 as FieldBuffer>::BYTES;
                let mut rng = Rng(0x7369_676d ^ (size as u64) << 16 ^ lanes as u64);
                let mut fused = vec![0u8; size * row_len];
                let (chunks, _) = fused.as_chunks_mut::<4>();
                for chunk in chunks {
                    let [b0, b1, b2, b3, ..] = rng.next().to_le_bytes();
                    *chunk = [b0, b1, b2, b3];
                }
                let mut packed = fused.clone();
                let mut batched = fused.clone();
                let mut scratch = plan.scratch(row_len);
                plan.forward_fused(&mut fused, row_len, &mut scratch);
                plan.forward_packed(&mut packed, row_len, &mut scratch);
                plan.forward_batched(&mut batched, row_len, &mut scratch);
                assert_eq!(fused, packed, "Prime998 size {size} lanes {lanes} packed");
                assert_eq!(fused, batched, "Prime998 size {size} lanes {lanes} batched");
            }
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
        plan.butterflies_packed(&mut rows, row_len, plan.inverse_twiddles.as_ref());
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
