//! Additive-plan construction and in-place execution models.

use ::alloc::{sync::Arc, vec::Vec};
use ::core::ops::Range;

use fgf::binary::BinaryField;
use fgf::ops::{self, Coeff};
use fgf::{Backend, Elem, FieldBuffer, FieldElem};

use super::factors::{self, FactorTable};
use super::walk::{
    derivative_into_bytes_overwrite_node, forward_byte_slices_into_node, forward_byte_slices_node,
    forward_byte_slices_range_node, forward_bytes_into_node, forward_bytes_node,
    forward_bytes_range_node, forward_bytes_selected_node, forward_bytes_truncated_range_node,
    forward_node, inverse_byte_slices_into_node, inverse_byte_slices_node, inverse_bytes_into_node,
    inverse_bytes_node, inverse_bytes_truncated_node, inverse_node,
};
use crate::error::DependentBasisError;
use crate::kernel::{FactorView, PreparedButterflyFactors};

/// Largest supported transform dimension: `2^MAX_LOG_SIZE` points.
///
/// Conservative cap keeping a factor table to a few megabytes per field;
/// the field's own extension degree caps smaller fields further.
pub(crate) const MAX_LOG_SIZE: usize = 20;

const _: () = assert!(MAX_LOG_SIZE < usize::BITS as usize);

/// Prepared conversion factors for one subspace-polynomial dimension.
///
/// The byte-row basis-conversion nodes multiply by the same small
/// coefficient set on every row, so the plan resolves each dimension's
/// normalized polynomial once instead of re-preparing per row multiply.
#[derive(Clone, Debug)]
pub(crate) struct PreparedConversionFactors<F: BinaryField + FieldBuffer> {
    /// `normalized_subspace_polynomial(dimension)` in backend form.
    pub(crate) terms: Vec<Coeff<F>>,
    /// Inverse of the polynomial's leading coefficient, in backend form.
    pub(crate) leading_inverse: Coeff<F>,
}

/// Row-length floor for selecting the overwrite-first derivative schedule.
/// Public derivative measurements are recorded in `BENCHMARKS.md` under
/// "GF(2^16) derivative family"; internal schedule timings are not published there.
const DERIVATIVE_OVERWRITE_ROW_MIN: usize = 1 << 10;

/// Row-length floor for selecting GFNI's register-blocked gather schedule.
/// Public derivative measurements are recorded in `BENCHMARKS.md` under
/// "GF(2^16) derivative family"; internal schedule timings are not published there.
const DERIVATIVE_GATHER_ROW_MIN: usize = 1 << 16;

/// Reusable additive-FFT plan for a power-of-two number of field elements.
///
/// Construction precomputes one normalized subspace-polynomial value per
/// recursive node (the twiddle table) and prepares the formal-derivative
/// factors for fgf's selected backend. Forward and inverse execution each take
/// `N·log2(N)` field butterflies and allocate no memory.
///
/// Evaluation points are enumerated in basis order: point `i` is the XOR of
/// the basis elements at the set bits of `i` (see
/// [`TransformPlan::point_element`]). Under the default bit basis, point `i`
/// is the field element whose little-endian bytes hold the value `i`.
#[derive(Clone, Debug)]
pub struct TransformPlan<F: BinaryField + FieldBuffer> {
    size: usize,
    log_size: usize,
    /// Binary-heap node layout; root is index one.
    table: FactorTable<F>,
    /// Backend-specific precomputed butterfly multiplier constants.
    prepared_butterfly_factors: PreparedButterflyFactors,
    /// Derivative factors resolved once into fgf's selected backend form.
    prepared_derivative_factors: Vec<Coeff<F>>,
    /// Per-dimension conversion factors for the byte-row basis-conversion
    /// nodes, resolved into fgf's selected backend form. Entry `dimension`
    /// holds `normalized_subspace_polynomial(dimension)` as prepared
    /// coefficients alongside its leading inverse. Under `std` they are
    /// prepared on first use; without `std`, at construction.
    #[cfg(feature = "std")]
    conversion_factors: ::std::sync::OnceLock<Vec<PreparedConversionFactors<F>>>,
    #[cfg(not(feature = "std"))]
    prepared_conversion_factors: Vec<PreparedConversionFactors<F>>,
    /// Whether every derivative factor is zero or one, letting the byte
    /// derivative sweep run on plain XORs (true for the Cantor basis).
    derivative_factors_trivial: bool,
    /// The ordered-basis prefix `β_0 … β_{log_size-1}` defining the domain.
    basis: Vec<Elem<F>>,
    /// Coset shift `α`: zero for a plain subspace, nonzero for an affine
    /// coset `α + span(basis)`. Only the twiddle table and the vanishing
    /// polynomial's constant term depend on it.
    shift: Elem<F>,
}

/// Canonicalize padded binary byte lanes (`F::DEGREE < F::STORAGE_BITS`).
///
/// The butterfly kernels treat field lanes as byte strings and cannot clear
/// padding bits, so a noncanonical ingress byte pattern would leak into every
/// output lane. Constant-folds away for full-byte binary fields (such as
/// degree 8, 16, 32, and 64 fields). Must run only after all geometry
/// validation passes.
#[inline]
pub(crate) fn canonicalize_padded_binary<F: BinaryField + FieldBuffer>(bytes: &mut [u8]) {
    if F::DEGREE < F::STORAGE_BITS {
        ops::canonicalize_assign::<F>(bytes);
    }
}

/// Validate a requested transform size, returning its base-two logarithm.
pub(crate) fn validate_size<F: BinaryField>(operation: &str, size: usize) -> usize {
    assert!(
        size != 0 && size.is_power_of_two(),
        "{operation}: invalid transform size {size}: not a power of two"
    );
    let log_size = size.trailing_zeros() as usize;
    let cap = (F::DEGREE as usize).min(MAX_LOG_SIZE);
    assert!(
        log_size <= cap,
        "{operation}: transform size {size} exceeds the maximum {} for {}",
        1usize << cap,
        F::NAME
    );
    log_size
}

impl<F: BinaryField + FieldBuffer> TransformPlan<F> {
    /// Largest supported transform dimension (`log2(MAX_SIZE)`) for this field.
    pub const MAX_LOG_SIZE: usize = if (F::DEGREE as usize) < MAX_LOG_SIZE {
        F::DEGREE as usize
    } else {
        MAX_LOG_SIZE
    };

    /// Largest supported transform size for this field (`1 << MAX_LOG_SIZE`).
    pub const MAX_SIZE: usize = 1usize << Self::MAX_LOG_SIZE;

    /// Construct a plan for a power-of-two size in `1..=2^min(DEGREE,
    /// MAX_LOG_SIZE)` over the default bit basis (`β_i` = element with bit
    /// pattern `1 << i`).
    ///
    /// # Panics
    /// Panics for a zero, non-power-of-two, or oversized `size`.
    pub fn new(size: usize) -> Self {
        let log_size = validate_size::<F>("TransformPlan::new", size);
        Self::construct(
            size,
            log_size,
            factors::bit_basis::<F>(log_size),
            Elem::<F>::ZERO,
        )
    }

    /// Construct a plan whose domain is the affine coset
    /// `shift + span(basis[..log2(size)])` over the default bit basis.
    ///
    /// # Panics
    /// As [`TransformPlan::new`].
    pub fn new_shifted(size: usize, shift: Elem<F>) -> Self {
        let log_size = validate_size::<F>("TransformPlan::new_shifted", size);
        Self::construct(size, log_size, factors::bit_basis::<F>(log_size), shift)
    }

    /// Construct a plan over a custom ordered basis.
    ///
    /// `basis` must hold at least `log2(size)` elements; the prefix
    /// `basis[..log2(size)]` defines the domain.
    ///
    /// # Errors
    /// Returns [`DependentBasisError`] when the basis prefix is linearly
    /// dependent over GF(2).
    ///
    /// # Panics
    /// Panics for an invalid or oversized `size`, or if `basis` is shorter
    /// than `log2(size)`.
    pub fn with_basis(size: usize, basis: &[Elem<F>]) -> Result<Self, DependentBasisError> {
        let log_size = validate_size::<F>("TransformPlan::with_basis", size);
        assert!(
            basis.len() >= log_size,
            "TransformPlan::with_basis: basis too short: need {log_size} elements, got {}",
            basis.len()
        );
        if !crate::basis::independent::<F>(&basis[..log_size]) {
            return Err(DependentBasisError {});
        }
        Ok(Self::construct(
            size,
            log_size,
            basis[..log_size].to_vec(),
            Elem::<F>::ZERO,
        ))
    }

    /// Construct a plan whose domain is the affine coset
    /// `shift + span(basis[..log2(size)])`.
    ///
    /// The twiddle table has the same shape as a subspace plan's; only the
    /// root coset shift changes, so every execution model — truncated and
    /// selected variants included — runs unmodified over the coset.
    /// Coset plans are not cached by `TransformPlan::shared`, which covers
    /// the unshifted bit-basis plans every consumer shares; a consumer
    /// working one coset across many payloads should hold its plan.
    ///
    /// # Errors
    /// As [`TransformPlan::with_basis`].
    ///
    /// # Panics
    /// As [`TransformPlan::with_basis`].
    pub fn with_basis_and_shift(
        size: usize,
        basis: &[Elem<F>],
        shift: Elem<F>,
    ) -> Result<Self, DependentBasisError> {
        let log_size = validate_size::<F>("TransformPlan::with_basis_and_shift", size);
        assert!(
            basis.len() >= log_size,
            "TransformPlan::with_basis_and_shift: basis too short: need {log_size} elements, got {}",
            basis.len()
        );
        if !crate::basis::independent::<F>(&basis[..log_size]) {
            return Err(DependentBasisError {});
        }
        Ok(Self::construct(
            size,
            log_size,
            basis[..log_size].to_vec(),
            shift,
        ))
    }

    fn construct(size: usize, log_size: usize, basis: Vec<Elem<F>>, shift: Elem<F>) -> Self {
        let table = FactorTable::build(log_size, &basis, shift)
            .expect("TransformPlan::construct: basis prefix must be independent");
        Self::from_parts(size, log_size, table, basis, shift)
    }

    /// Resolve the per-dimension conversion factors from the factor table.
    fn build_conversion_factors(
        table: &FactorTable<F>,
    ) -> ::alloc::vec::Vec<PreparedConversionFactors<F>> {
        table
            .polynomials
            .iter()
            .map(|polynomial| {
                let leading = polynomial.normalized_coefficients
                    [polynomial.normalized_coefficients.len() - 1];
                PreparedConversionFactors {
                    terms: polynomial
                        .normalized_coefficients
                        .iter()
                        .copied()
                        .map(Coeff::<F>::new)
                        .collect(),
                    leading_inverse: Coeff::<F>::new(leading.inv()),
                }
            })
            .collect()
    }
    fn from_parts(
        size: usize,
        log_size: usize,
        table: FactorTable<F>,
        basis: Vec<Elem<F>>,
        shift: Elem<F>,
    ) -> Self {
        let prepared_derivative_factors: ::alloc::vec::Vec<Coeff<F>> = table
            .derivative_factors
            .iter()
            .copied()
            .map(Coeff::<F>::new)
            .collect();
        let derivative_factors_trivial = prepared_derivative_factors
            .iter()
            .all(|factor| factor.value().is_zero() || factor.value().is_one());
        #[cfg(not(feature = "std"))]
        let prepared_conversion_factors = Self::build_conversion_factors(&table);
        let prepared_butterfly_factors = PreparedButterflyFactors::new::<F>(&table.factors);
        Self {
            size,
            log_size,
            table,
            prepared_butterfly_factors,
            prepared_derivative_factors,
            #[cfg(feature = "std")]
            conversion_factors: ::std::sync::OnceLock::new(),
            #[cfg(not(feature = "std"))]
            prepared_conversion_factors,
            derivative_factors_trivial,
            basis,
            shift,
        }
    }

    /// The shared plan for this size and field, building it on first use.
    /// Plans are immutable and thread-safe; repeated encoders/decoders over
    /// the same domain should share one table rather than rebuild it.
    ///
    /// # Panics
    /// As [`TransformPlan::new`].
    #[cfg(feature = "std")]
    pub fn shared(size: usize) -> Arc<Self> {
        let log_size = validate_size::<F>("TransformPlan::shared", size);
        let key = (::core::any::TypeId::of::<F>(), log_size);
        {
            let cache = SHARED_PLANS
                .read()
                .unwrap_or_else(::std::sync::PoisonError::into_inner);
            if let Some(plan) = cache
                .get(&key)
                .and_then(|erased| erased.clone().downcast::<Self>().ok())
            {
                return plan;
            }
        }
        let fresh = Arc::new(Self::new(size));
        let erased: Arc<dyn ::core::any::Any + Send + Sync> = fresh.clone();
        let mut cache = SHARED_PLANS
            .write()
            .unwrap_or_else(::std::sync::PoisonError::into_inner);
        let stored = cache.entry(key).or_insert(erased).clone();
        // The key includes F's TypeId, so the downcast cannot fail; fall
        // back to the freshly built plan to keep this path panic-free.
        stored.downcast::<Self>().unwrap_or(fresh)
    }

    /// Number of transform points.
    #[must_use]
    pub const fn size(&self) -> usize {
        self.size
    }

    /// Base-two logarithm of [`TransformPlan::size`].
    #[must_use]
    pub const fn log_size(&self) -> usize {
        self.log_size
    }

    /// The ordered-basis prefix `β_0 … β_{log_size-1}` defining the domain.
    #[must_use]
    pub fn basis(&self) -> &[Elem<F>] {
        &self.basis
    }
    /// Coefficients of `W̄_dimension`, low Frobenius exponent first.
    pub(crate) fn normalized_subspace_polynomial(&self, dimension: usize) -> &[Elem<F>] {
        &self.table.polynomials[dimension].normalized_coefficients
    }

    /// Prepared conversion factors for one subspace-polynomial dimension.
    ///
    /// Under `std` the factors are prepared on first use; without `std` they
    /// are prepared at construction. Either way a plan that never runs a
    /// conversion transform never pays for them, and a prepared plan never
    /// re-prepares them.
    pub(crate) fn prepared_conversion_factors(
        &self,
        dimension: usize,
    ) -> &PreparedConversionFactors<F> {
        #[cfg(feature = "std")]
        {
            &self
                .conversion_factors
                .get_or_init(|| Self::build_conversion_factors(&self.table))[dimension]
        }
        #[cfg(not(feature = "std"))]
        {
            &self.prepared_conversion_factors[dimension]
        }
    }

    /// The plan's twiddle and derivative tables.
    ///
    /// Crate-private: exposed to the schedule module, reachable externally
    /// only through the `internals` facade.
    // Reachable only through the `internals` facade.
    #[allow(dead_code)]
    #[must_use]
    pub(crate) const fn table(&self) -> &FactorTable<F> {
        &self.table
    }

    /// The field element of transform point `index`: the coset shift plus
    /// the XOR of the basis elements at the set bits of `index`.
    ///
    /// # Panics
    /// Panics if `index >= size`: the basis lookup runs past the domain's
    /// basis prefix.
    #[must_use]
    pub fn point_element(&self, index: usize) -> Elem<F> {
        assert!(
            index < self.size,
            "TransformPlan::point_element: index {index} out of range for size {}",
            self.size
        );
        let mut element = self.shift;
        let mut remaining = index;
        while remaining != 0 {
            let bit = remaining.trailing_zeros() as usize;
            element = element.add(self.basis[bit]);
            remaining &= remaining - 1;
        }
        element
    }

    /// Every evaluation point of the domain, in transform order.
    ///
    /// Allocates `size` elements.
    #[must_use]
    pub fn points(&self) -> Vec<Elem<F>> {
        (0..self.size)
            .map(|index| self.point_element(index))
            .collect()
    }

    /// The coset shift `α` of this plan's domain.
    ///
    /// Zero for a plain additive subspace; nonzero for an affine coset
    /// `α + span(basis)`.
    #[must_use]
    pub const fn shift(&self) -> Elem<F> {
        self.shift
    }

    /// Dense monomial coefficients of the domain vanishing polynomial
    /// `G(X) = ∏_{α ∈ domain}(X − α)`, low-to-high (length `size + 1`).
    ///
    /// For a subspace plan (`shift == 0`) this is the monic subspace
    /// polynomial `W_L(X)`, whose only nonzero terms are at Frobenius
    /// degrees `X^(2^j)`. For an affine-coset plan it is the translate
    /// `W_L(X) + W_L(shift)`, identical except for a nonzero constant term.
    /// The result is always monic of degree `size`.
    ///
    /// Allocates `size + 1` elements.
    #[must_use]
    pub fn vanishing_polynomial(&self) -> Vec<Elem<F>> {
        let sparse = factors::monic_subspace_polynomial(&self.basis);
        let mut dense = ::alloc::vec![Elem::<F>::ZERO; self.size + 1];
        for (exponent, &coefficient) in sparse.iter().enumerate() {
            dense[1 << exponent] = coefficient;
        }
        // Affine coset: G(X) = W_L(X + shift) = W_L(X) + W_L(shift), using
        // the linearity of the linearized W_L. The subspace case (shift 0)
        // leaves the constant term zero, since W_L vanishes at the origin.
        if !self.shift.is_zero() {
            dense[0] = factors::evaluate_linearized(&sparse, self.shift);
        }
        dense
    }

    /// Evaluate novel-basis coefficients at the plan's points, in place.
    ///
    /// # Panics
    /// Panics unless `values.len() == size`.
    pub fn forward(&self, values: &mut [Elem<F>]) {
        self.check_len("TransformPlan::forward", values.len());
        if self.log_size != 0 {
            forward_node(values, &self.table.factors, 1, self.log_size);
        }
    }

    /// Convert evaluations at the plan's points back to novel-basis
    /// coefficients, in place.
    ///
    /// # Panics
    /// Panics unless `values.len() == size`.
    pub fn inverse(&self, values: &mut [Elem<F>]) {
        self.check_len("TransformPlan::inverse", values.len());
        if self.log_size != 0 {
            inverse_node(values, &self.table.factors, 1, self.log_size);
        }
    }

    #[inline]
    fn factor_view(&self) -> FactorView<'_, F> {
        FactorView::new(&self.table.factors, &self.prepared_butterfly_factors)
    }

    /// Evaluate novel-basis coefficient rows at the plan's points in place.
    ///
    /// Each row contains independent packed little-endian field-element lanes.
    /// Row `i` starts as coefficient `i` and ends as evaluation `i`.
    ///
    /// # Panics
    /// Panics unless `rows.len() == size * row_len`, `row_len` is nonzero and
    /// a multiple of the element width, and the total byte length fits in
    /// [`usize`]. Nothing is mutated before every check passes.
    pub fn forward_bytes(&self, rows: &mut [u8], row_len: usize) {
        self.check_len_bytes("TransformPlan::forward_bytes", rows.len(), row_len);
        canonicalize_padded_binary::<F>(rows);
        if self.log_size != 0 {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_bytes_node(rows, factors, 1, self.log_size)
            );
        }
    }

    /// Inverse transform over interleaved byte rows.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes`].
    pub fn inverse_bytes(&self, rows: &mut [u8], row_len: usize) {
        self.check_len_bytes("TransformPlan::inverse_bytes", rows.len(), row_len);
        canonicalize_padded_binary::<F>(rows);
        if self.log_size != 0 {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                inverse_bytes_node(rows, factors, 1, self.log_size)
            );
        }
    }

    /// Evaluate novel-basis coefficient rows from `src` into `dst`.
    ///
    /// `dst` is write-only on entry: the first butterfly pass reads directly
    /// from `src` and writes into `dst`, avoiding a separate staging copy.
    /// Each row contains independent packed little-endian field-element lanes.
    ///
    /// # Panics
    /// Panics unless both `dst` and `src` have length `size * row_len`,
    /// `row_len` is nonzero and a multiple of the element width, and the total
    /// byte length fits in [`usize`]. Nothing is mutated before every check
    /// passes.
    pub fn forward_bytes_into(&self, dst: &mut [u8], src: &[u8], row_len: usize) {
        self.check_len_bytes("TransformPlan::forward_bytes_into: dst", dst.len(), row_len);
        self.check_len_bytes("TransformPlan::forward_bytes_into: src", src.len(), row_len);
        if self.log_size == 0 {
            dst.copy_from_slice(src);
            canonicalize_padded_binary::<F>(dst);
        } else {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_bytes_into_node(dst, src, factors, 1, self.log_size)
            );
        }
    }

    /// Inverse transform over interleaved byte rows from `src` into `dst`.
    ///
    /// `dst` is write-only on entry: the leaf butterfly pass reads directly
    /// from `src` and writes into `dst`, avoiding a separate staging copy.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes_into`].
    pub fn inverse_bytes_into(&self, dst: &mut [u8], src: &[u8], row_len: usize) {
        self.check_len_bytes("TransformPlan::inverse_bytes_into: dst", dst.len(), row_len);
        self.check_len_bytes("TransformPlan::inverse_bytes_into: src", src.len(), row_len);
        if self.log_size == 0 {
            dst.copy_from_slice(src);
            canonicalize_padded_binary::<F>(dst);
        } else {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                inverse_bytes_into_node(dst, src, factors, 1, self.log_size)
            );
        }
    }

    /// Evaluate novel-basis coefficient rows held as separate slices, in place.
    ///
    /// Row `i` (`rows[i]`) starts as coefficient `i` and ends as evaluation `i`.
    /// Every row must have the same nonzero byte length, a whole number of
    /// elements.
    ///
    /// # Panics
    /// Panics unless `rows.len() == size`, every row has the same nonzero
    /// length divisible by the element width, and `size * row_len` fits in
    /// [`usize`]. Nothing is mutated before every check passes.
    pub fn forward_byte_slices(&self, rows: &mut [&mut [u8]]) {
        self.check_byte_slices("TransformPlan::forward_byte_slices", rows);
        for row in rows.iter_mut() {
            canonicalize_padded_binary::<F>(row);
        }
        if self.log_size != 0 {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_byte_slices_node(rows, factors, 1, self.log_size)
            );
        }
    }

    /// Inverse transform over separate row slices, in place.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_byte_slices`].
    pub fn inverse_byte_slices(&self, rows: &mut [&mut [u8]]) {
        self.check_byte_slices("TransformPlan::inverse_byte_slices", rows);
        for row in rows.iter_mut() {
            canonicalize_padded_binary::<F>(row);
        }
        if self.log_size != 0 {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                inverse_byte_slices_node(rows, factors, 1, self.log_size)
            );
        }
    }

    /// Evaluate novel-basis coefficient row slices `src` into separate
    /// destination row slices `dst`.
    ///
    /// `dst` is write-only on entry: the first butterfly pass reads directly
    /// from `src` and writes into `dst`, requiring no staging buffer.
    ///
    /// # Panics
    /// Panics unless `dst.len() == size` and `src.len() == size`, every row
    /// across both `dst` and `src` has the same nonzero length divisible by
    /// the element width, and `size * row_len` fits in [`usize`]. Nothing is
    /// mutated before every check passes.
    pub fn forward_byte_slices_into(&self, dst: &mut [&mut [u8]], src: &[&[u8]]) {
        self.check_byte_slices_into("TransformPlan::forward_byte_slices_into", dst, src);
        if self.log_size == 0 {
            dst[0].copy_from_slice(src[0]);
            canonicalize_padded_binary::<F>(dst[0]);
        } else {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_byte_slices_into_node(dst, src, factors, 1, self.log_size)
            );
        }
    }

    /// Inverse transform from separate row slices `src` into `dst`.
    ///
    /// `dst` is write-only on entry: the leaf butterfly pass reads directly
    /// from `src` and writes into `dst`, requiring no staging buffer.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_byte_slices_into`].
    pub fn inverse_byte_slices_into(&self, dst: &mut [&mut [u8]], src: &[&[u8]]) {
        self.check_byte_slices_into("TransformPlan::inverse_byte_slices_into", dst, src);
        if self.log_size == 0 {
            dst[0].copy_from_slice(src[0]);
            canonicalize_padded_binary::<F>(dst[0]);
        } else {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                inverse_byte_slices_into_node(dst, src, factors, 1, self.log_size)
            );
        }
    }

    /// Forward transform over separate row slices restricted to the contiguous
    /// output `range` of rows; other rows are left holding intermediate values.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_byte_slices`], and unless
    /// `range.start <= range.end <= size`. Nothing is mutated before every
    /// check passes.
    pub fn forward_byte_slices_range(&self, rows: &mut [&mut [u8]], range: Range<usize>) {
        self.check_byte_slices("TransformPlan::forward_byte_slices_range", rows);
        Self::validate_range(
            "TransformPlan::forward_byte_slices_range",
            &range,
            self.size,
        );
        if !range.is_empty() {
            for row in rows.iter_mut() {
                canonicalize_padded_binary::<F>(row);
            }
        }
        if self.log_size != 0 && !range.is_empty() {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_byte_slices_range_node(
                    rows,
                    factors,
                    1,
                    self.log_size,
                    range.start,
                    range.end,
                )
            );
        }
    }

    /// Formal derivative of the novel-basis coefficient vector, out of
    /// place: `X_i'(x) = Σ_{j ∈ bits(i)} W̄_j'·X_{i ^ 2^j}(x)`.
    ///
    /// `derivative` is write-only: its prior contents are ignored.
    ///
    /// # Panics
    /// Panics unless both slices hold `size` elements.
    pub fn derivative_into(&self, derivative: &mut [Elem<F>], coefficients: &[Elem<F>]) {
        self.check_len(
            "TransformPlan::derivative_into: derivative",
            derivative.len(),
        );
        self.check_len(
            "TransformPlan::derivative_into: coefficients",
            coefficients.len(),
        );
        derivative.fill(Elem::<F>::ZERO);
        // The index is the data: its set bits drive the scatter into
        // `derivative`, so an iterator over coefficients cannot replace it.
        #[expect(clippy::needless_range_loop)]
        for index in 1..self.size {
            let source = coefficients[index];
            let mut remaining = index;
            while remaining != 0 {
                let bit = remaining.trailing_zeros() as usize;
                let destination = index ^ (1 << bit);
                derivative[destination] =
                    derivative[destination].add(self.table.derivative_factors[bit].mul(source));
                remaining &= remaining - 1;
            }
        }
    }

    /// Formal derivative over interleaved byte rows, out of place.
    ///
    /// `derivative` is write-only and must not overlap `coefficients`.
    ///
    /// # Panics
    /// Panics unless both buffers hold `size` rows of `row_len` bytes, or for
    /// the invalid row geometry described by
    /// [`TransformPlan::forward_bytes`]. Nothing is mutated before every
    /// check passes.
    pub fn derivative_into_bytes(
        &self,
        derivative: &mut [u8],
        row_len: usize,
        coefficients: &[u8],
    ) {
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes: coefficients",
            coefficients.len(),
            row_len,
        );
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes: derivative",
            derivative.len(),
            row_len,
        );
        // Every derivative schedule calls `fgf::ops` directly, not the
        // additive butterfly kernels, so the schedule crossover follows the
        // arithmetic backend rather than this crate's butterfly tiers.
        let selected = fgf::backend_for::<F>();
        let high_tier = matches!(selected, Backend::V4x | Backend::V3GfniCrypto);
        let measured = high_tier || selected == Backend::Scalar;
        if high_tier
            && (row_len >= DERIVATIVE_GATHER_ROW_MIN
                || (F::BYTES == 1 && row_len >= DERIVATIVE_OVERWRITE_ROW_MIN))
        {
            self.derivative_into_bytes_gather(derivative, row_len, coefficients);
        } else if measured && F::BYTES <= 2 && row_len >= DERIVATIVE_OVERWRITE_ROW_MIN {
            self.derivative_into_bytes_overwrite(derivative, row_len, coefficients);
        } else {
            self.derivative_into_bytes_sweep(derivative, row_len, coefficients);
        }
    }

    fn derivative_into_bytes_sweep_unchecked(
        &self,
        derivative: &mut [u8],
        row_len: usize,
        coefficients: &[u8],
    ) {
        let factors = &self.prepared_derivative_factors;
        derivative.fill(0);
        for index in 1..self.size {
            let width = index & index.wrapping_neg();
            let level = width.trailing_zeros() as usize;
            let factor = &factors[level];
            if factor.value().is_zero() {
                continue;
            }
            let span = width * row_len;
            let source_start = index * row_len;
            // The destination block sits just below the source block; both
            // stay within the validated buffer geometry.
            let destination = &mut derivative[source_start - span..source_start];
            let source = &coefficients[source_start..source_start + span];
            debug_assert!(!factor.value().is_zero());
            if self.derivative_factors_trivial {
                ops::add_assign::<F>(destination, source);
            } else {
                ops::mul_add_with::<F>(destination, factor, source);
            }
        }
        canonicalize_padded_binary::<F>(derivative);
    }

    /// Tuning-only exact derivative using the source-oriented lowbit sweep.
    ///
    /// This bypasses production crossover selection for benchmark controls.
    /// It has the same output and geometry contract as
    /// [`TransformPlan::derivative_into_bytes`] and allocates nothing.
    ///
    /// # Panics
    /// As [`TransformPlan::derivative_into_bytes`].
    pub(crate) fn derivative_into_bytes_sweep(
        &self,
        derivative: &mut [u8],
        row_len: usize,
        coefficients: &[u8],
    ) {
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes_sweep",
            coefficients.len(),
            row_len,
        );
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes_sweep",
            derivative.len(),
            row_len,
        );
        self.derivative_into_bytes_sweep_unchecked(derivative, row_len, coefficients);
    }

    /// Add the formal derivative to its coefficients in place: `c <- c + D(c)`.
    ///
    /// This augmented derivative is useful when the rows are subsequently
    /// evaluated only at roots of the represented polynomial: at any root
    /// `x`, `c(x) + D(c)(x) = D(c)(x)`. It is not the coefficient vector of
    /// the exact formal derivative; use [`TransformPlan::derivative_into_bytes`]
    /// when every derivative coefficient is required.
    ///
    /// The ascending sweep is safe in place because each source block lies
    /// above its destination and is unmodified when it is read.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes`].
    pub fn derivative_plus_identity_bytes(&self, rows: &mut [u8], row_len: usize) {
        self.check_len_bytes(
            "TransformPlan::derivative_plus_identity_bytes",
            rows.len(),
            row_len,
        );
        canonicalize_padded_binary::<F>(rows);
        let factors = &self.prepared_derivative_factors;
        for index in 1..self.size {
            let width = index & index.wrapping_neg();
            let level = width.trailing_zeros() as usize;
            let factor = &factors[level];
            if factor.value().is_zero() {
                continue;
            }
            let span = width * row_len;
            let source_start = index * row_len;
            let (below, source_and_above) = rows.split_at_mut(source_start);
            let destination = &mut below[source_start - span..];
            let source = &source_and_above[..span];
            if self.derivative_factors_trivial {
                ops::add_assign::<F>(destination, source);
            } else {
                ops::mul_add_with::<F>(destination, factor, source);
            }
        }
    }

    /// Tuning-only exact derivative using one multi-source gather per output row.
    ///
    /// This exposes an alternative execution schedule for benchmark crossover
    /// measurements. It has the same output and geometry contract as
    /// [`TransformPlan::derivative_into_bytes`] and allocates nothing.
    ///
    /// # Panics
    /// As [`TransformPlan::derivative_into_bytes`].
    pub(crate) fn derivative_into_bytes_gather(
        &self,
        derivative: &mut [u8],
        row_len: usize,
        coefficients: &[u8],
    ) {
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes_gather",
            coefficients.len(),
            row_len,
        );
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes_gather",
            derivative.len(),
            row_len,
        );

        self.derivative_into_bytes_gather_unchecked(derivative, row_len, coefficients);
    }

    fn derivative_into_bytes_gather_unchecked(
        &self,
        derivative: &mut [u8],
        row_len: usize,
        coefficients: &[u8],
    ) {
        let mut levels = [0usize; MAX_LOG_SIZE];
        let mut values = [Elem::<F>::ZERO; MAX_LOG_SIZE];
        let mut sources: [&[u8]; MAX_LOG_SIZE] = [&[]; MAX_LOG_SIZE];
        for destination in 0..self.size {
            let start = destination * row_len;
            let output = &mut derivative[start..start + row_len];

            let mut count = 0;
            for (level, &factor) in self.table.derivative_factors.iter().enumerate() {
                let bit = 1 << level;
                if destination & bit != 0 || factor.is_zero() {
                    continue;
                }
                let source_start = (destination | bit) * row_len;
                levels[count] = level;
                values[count] = factor;
                sources[count] = &coefficients[source_start..source_start + row_len];
                count += 1;
            }
            if count == 0 {
                output.fill(0);
            } else if self.derivative_factors_trivial {
                output.copy_from_slice(sources[0]);
                if count > 1 {
                    ops::add_gather::<F>(output, &sources[1..count]);
                }
            } else if count == 1 {
                ops::mul_into_with::<F>(
                    output,
                    &self.prepared_derivative_factors[levels[0]],
                    sources[0],
                );
            } else if F::BYTES == 1 {
                ops::mul_into_gather::<F>(output, &values[..count], &sources[..count]);
            } else if count == 2 {
                ops::mul_into_with::<F>(
                    output,
                    &self.prepared_derivative_factors[levels[0]],
                    sources[0],
                );
                ops::mul_add_with::<F>(
                    output,
                    &self.prepared_derivative_factors[levels[1]],
                    sources[1],
                );
            } else {
                // `fgf` 4.5.0 does not specialize `mul_into_gather` for wider
                // binary towers (it falls back to single-source `mul_into` plus
                // `mul_add` passes over `output`), whereas `mul_add_gather` uses
                // its register-blocked multi-source gather.
                output.fill(0);
                ops::mul_add_gather::<F>(output, &values[..count], &sources[..count]);
            }
        }
        canonicalize_padded_binary::<F>(derivative);
    }

    /// Tuning-only exact derivative initialized from first contributions.
    ///
    /// This exposes an alternative execution schedule for benchmark crossover
    /// measurements. It has the same output and geometry contract as
    /// [`TransformPlan::derivative_into_bytes`] and allocates nothing.
    ///
    /// # Panics
    /// As [`TransformPlan::derivative_into_bytes`].
    pub(crate) fn derivative_into_bytes_overwrite(
        &self,
        derivative: &mut [u8],
        row_len: usize,
        coefficients: &[u8],
    ) {
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes_overwrite",
            coefficients.len(),
            row_len,
        );
        self.check_len_bytes(
            "TransformPlan::derivative_into_bytes_overwrite",
            derivative.len(),
            row_len,
        );
        derivative_into_bytes_overwrite_node::<F>(
            derivative,
            coefficients,
            &self.prepared_derivative_factors,
            self.log_size,
        );
        canonicalize_padded_binary::<F>(derivative);
    }

    /// Forward transform that evaluates only the rows in `selected`
    /// (sorted, unique, in range).
    ///
    /// Only selected rows are final outputs. Every other row may hold an
    /// undefined intermediate value after the call. Used by decoders to
    /// evaluate repairs or missing points without paying for the full domain.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes`], and if `selected` is not strictly
    /// increasing or contains an index `>= size`. Nothing is mutated before
    /// every check passes.
    pub fn forward_bytes_selected(&self, rows: &mut [u8], row_len: usize, selected: &[usize]) {
        self.check_len_bytes("TransformPlan::forward_bytes_selected", rows.len(), row_len);
        assert!(
            selected.iter().all(|&index| index < self.size)
                && selected.windows(2).all(|pair| pair[0] < pair[1]),
            "TransformPlan::forward_bytes_selected: selected rows must be in range, sorted, and unique"
        );
        if !selected.is_empty() {
            canonicalize_padded_binary::<F>(rows);
        }
        if self.log_size != 0 && !selected.is_empty() {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_bytes_selected_node(rows, row_len, factors, 1, self.log_size, 0, selected,)
            );
        }
    }

    /// Forward transform restricted to the contiguous output `range` of
    /// rows; other rows are left holding intermediate values.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes`], and unless
    /// `range.start <= range.end <= size`. Nothing is mutated before every
    /// check passes.
    pub fn forward_bytes_range(&self, rows: &mut [u8], row_len: usize, range: Range<usize>) {
        self.check_len_bytes("TransformPlan::forward_bytes_range", rows.len(), row_len);
        Self::validate_range("TransformPlan::forward_bytes_range", &range, self.size);
        if !range.is_empty() {
            canonicalize_padded_binary::<F>(rows);
        }
        if self.log_size != 0 && !range.is_empty() {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_bytes_range_node(
                    rows,
                    row_len,
                    factors,
                    1,
                    self.log_size,
                    range.start,
                    range.end,
                )
            );
        }
    }

    /// Truncated forward transform: exploits a leading-`active` nonzero
    /// coefficient prefix and restricts output to `range`.
    ///
    /// For `active > 0`, rows `active..size` are treated as implicit zero
    /// coefficients and are not read as inputs; on the requested rows the
    /// result is identical to a full forward transform of the zero-padded
    /// active prefix. Rows in `range` and intermediate rows outside it may be
    /// overwritten during execution. For `active == 0`, no butterflies run:
    /// the requested rows in `range` are canonicalized in place and no row
    /// outside `range` is read or written.
    ///
    /// Butterflies whose entire high coefficient half lies in the zero
    /// region reduce to a copy with no field multiply, so the padding
    /// between the message dimension and the power-of-two domain costs no
    /// arithmetic.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes`], and unless `active <= size` and
    /// `range.start <= range.end <= size`. Nothing is mutated before every
    /// check passes.
    pub fn forward_bytes_truncated_range(
        &self,
        rows: &mut [u8],
        row_len: usize,
        active: usize,
        range: Range<usize>,
    ) {
        self.check_len_bytes(
            "TransformPlan::forward_bytes_truncated_range",
            rows.len(),
            row_len,
        );
        assert!(
            active <= self.size,
            "TransformPlan::forward_bytes_truncated_range: active prefix {active} is invalid for size {}",
            self.size
        );
        Self::validate_range(
            "TransformPlan::forward_bytes_truncated_range",
            &range,
            self.size,
        );
        if !range.is_empty() {
            if active != 0 {
                canonicalize_padded_binary::<F>(&mut rows[..active * row_len]);
            } else {
                canonicalize_padded_binary::<F>(
                    &mut rows[range.start * row_len..range.end * row_len],
                );
            }
        }
        if self.log_size != 0 && !range.is_empty() && active != 0 {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_bytes_truncated_range_node(
                    rows,
                    row_len,
                    factors,
                    1,
                    self.log_size,
                    active,
                    range,
                )
            );
        }
    }

    /// Evaluate `size / 2` novel-basis coefficients at the high coset.
    ///
    /// `rows` holds the half-domain coefficient vector. Only rows in `range`
    /// are final outputs; output row `i` is the evaluation at plan point
    /// `size / 2 + i`. Other rows may hold intermediate values. This operation
    /// uses the high child of the transform root without a full-domain buffer.
    ///
    /// # Panics
    /// Panics if `size < 2`, unless `rows.len() == (size / 2) * row_len`, or
    /// unless `range.start <= range.end <= size / 2`. Invalid row geometry is
    /// rejected as in [`TransformPlan::forward_bytes`], using the half-domain
    /// total byte length. Nothing is mutated before every check passes.
    pub fn forward_bytes_high_coset_range(
        &self,
        rows: &mut [u8],
        row_len: usize,
        range: Range<usize>,
    ) {
        assert!(
            self.log_size >= 1,
            "TransformPlan::forward_bytes_high_coset_range: plan size {} is unsupported: need at least 2",
            self.size
        );
        let half = self.size / 2;
        Self::validate_row_len("TransformPlan::forward_bytes_high_coset_range", row_len);
        let expected = half.checked_mul(row_len).unwrap_or_else(|| {
            panic!("TransformPlan::forward_bytes_high_coset_range: buffer length overflowed")
        });
        assert_eq!(
            rows.len(),
            expected,
            "TransformPlan::forward_bytes_high_coset_range: expected {expected} bytes, got {}",
            rows.len()
        );
        Self::validate_range(
            "TransformPlan::forward_bytes_high_coset_range",
            &range,
            half,
        );
        if !range.is_empty() {
            canonicalize_padded_binary::<F>(rows);
        }
        if !range.is_empty() && self.log_size > 1 {
            // A one-coefficient high coset (`size == 2`) is already an
            // evaluation: the root butterfly's high output is the copy of
            // coefficient 0 at point 1.
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                forward_bytes_range_node(
                    rows,
                    row_len,
                    factors,
                    3,
                    self.log_size - 1,
                    range.start,
                    range.end,
                )
            );
        }
    }

    /// Temporary rows required by
    /// [`TransformPlan::inverse_bytes_truncated_scratch`]
    /// for the given active coefficient prefix.
    ///
    /// # Panics
    /// Panics unless `1 <= active <= size`.
    pub fn inverse_bytes_truncated_scratch_rows(&self, active: usize) -> usize {
        assert!(
            active != 0 && active <= self.size,
            "TransformPlan::inverse_bytes_truncated_scratch_rows: active prefix {active} is invalid for size {}",
            self.size
        );
        let mut row_count = self.size;
        while active < row_count {
            let half_rows = row_count / 2;
            if active > half_rows {
                return half_rows;
            }
            row_count = half_rows;
        }
        0
    }

    /// Truncated inverse transform: recovers the lowest `active` novel-
    /// basis coefficients from the evaluations in `rows`, using `scratch`
    /// as workspace.
    ///
    /// Rows `0..active` hold the recovered coefficients on return; rows
    /// `active..size` are neither read nor modified. Identical to a full
    /// inverse when `active == size` (no scratch needed then).
    ///
    /// The evaluations in `rows` must be the forward transform of a
    /// polynomial whose novel-basis coefficients `active..size` are zero —
    /// the counterpart of the zero padding
    /// [`TransformPlan::forward_bytes_truncated_range`] requires. The premise is
    /// a property of the represented polynomial and cannot be validated
    /// from the buffer; arbitrary evaluations produce wrong coefficients
    /// without any diagnostic.
    ///
    /// # Panics
    /// As [`TransformPlan::forward_bytes`], and unless `1 <= active <= size`,
    /// `scratch` holds at least
    /// [`Self::inverse_bytes_truncated_scratch_rows`]`(active)` rows, or the
    /// scratch byte length is representable by [`usize`]. Nothing is mutated
    /// before every check passes.
    pub fn inverse_bytes_truncated_scratch(
        &self,
        rows: &mut [u8],
        row_len: usize,
        active: usize,
        scratch: &mut [u8],
    ) {
        self.check_len_bytes(
            "TransformPlan::inverse_bytes_truncated_scratch",
            rows.len(),
            row_len,
        );
        assert!(
            active != 0 && active <= self.size,
            "TransformPlan::inverse_bytes_truncated_scratch: active prefix {active} is invalid for size {}",
            self.size
        );
        let scratch_rows = self.inverse_bytes_truncated_scratch_rows(active);
        let required = scratch_rows.checked_mul(row_len).unwrap_or_else(|| {
            panic!("TransformPlan::inverse_bytes_truncated_scratch: scratch length overflowed")
        });
        assert!(
            scratch.len() >= required,
            "TransformPlan::inverse_bytes_truncated_scratch: scratch too small: need {required} bytes, have {}",
            scratch.len()
        );
        // Only the subtree prefix the walker reads holds evaluations that
        // affect the output; canonicalize exactly that prefix.
        canonicalize_padded_binary::<F>(&mut rows[..active * row_len]);
        if self.log_size != 0 {
            let factors = self.factor_view();
            crate::kernel::dispatch_butterfly!(
                F,
                inverse_bytes_truncated_node(
                    rows,
                    row_len,
                    factors,
                    1,
                    self.log_size,
                    active,
                    scratch,
                )
            );
        }
    }

    fn check_len(&self, operation: &str, got: usize) {
        assert_eq!(
            got, self.size,
            "{operation}: expected {} elements, got {got}",
            self.size
        );
    }

    fn check_len_bytes(&self, operation: &str, got: usize, row_len: usize) {
        Self::validate_row_len(operation, row_len);
        let expected = self
            .size
            .checked_mul(row_len)
            .unwrap_or_else(|| panic!("{operation}: buffer length overflowed"));
        assert_eq!(
            got, expected,
            "{operation}: rows length mismatch: expected {expected} bytes, got {got}"
        );
    }

    fn validate_row_len(operation: &str, row_len: usize) {
        assert!(
            row_len != 0 && row_len.is_multiple_of(F::BYTES),
            "{operation}: row length {row_len} is zero or not a whole number of {}-byte elements",
            F::BYTES
        );
    }

    fn validate_range(operation: &str, range: &Range<usize>, size: usize) {
        assert!(
            range.start <= range.end && range.end <= size,
            "{operation}: range {}..{} is invalid for {size} rows",
            range.start,
            range.end
        );
    }

    fn check_byte_slices(&self, operation: &str, rows: &[&mut [u8]]) -> usize {
        assert_eq!(
            rows.len(),
            self.size,
            "{operation}: expected {} rows, got {}",
            self.size,
            rows.len()
        );
        let row_len = rows[0].len();
        Self::validate_row_len(operation, row_len);
        let _ = self
            .size
            .checked_mul(row_len)
            .unwrap_or_else(|| panic!("{operation}: buffer length overflowed"));
        for (index, row) in rows.iter().enumerate() {
            assert_eq!(
                row.len(),
                row_len,
                "{operation}: row {index} length mismatch: expected {row_len} bytes, got {}",
                row.len()
            );
        }
        row_len
    }

    fn check_byte_slices_into(&self, operation: &str, dst: &[&mut [u8]], src: &[&[u8]]) -> usize {
        let row_len = self.check_byte_slices(operation, dst);
        assert_eq!(
            src.len(),
            self.size,
            "{operation}: expected {} source rows, got {}",
            self.size,
            src.len()
        );
        for (index, row) in src.iter().enumerate() {
            assert_eq!(
                row.len(),
                row_len,
                "{operation}: source row {index} length mismatch: expected {row_len} bytes, got {}",
                row.len()
            );
        }
        row_len
    }
}

/// Process-wide shared plan cache, keyed by field and log size.
#[cfg(feature = "std")]
type SharedPlans = ::std::sync::LazyLock<
    ::std::sync::RwLock<
        ::std::collections::HashMap<
            (::core::any::TypeId, usize),
            Arc<dyn ::core::any::Any + Send + Sync>,
        >,
    >,
>;

#[cfg(feature = "std")]
static SHARED_PLANS: SharedPlans =
    ::std::sync::LazyLock::new(|| ::std::sync::RwLock::new(::std::collections::HashMap::new()));

/// An explicit, instance-level plan cache.
///
/// Unlike the process-wide `TransformPlan::shared`, a `PlanCache` is owned
/// and droppable, which suits long-lived services that rebuild their codec
/// configuration or want deterministic teardown.
#[derive(Clone, Debug)]
pub struct PlanCache<F: BinaryField + FieldBuffer> {
    /// Sparse by log size: `plans[log_size]` is the plan for `1 << log_size`.
    plans: Vec<Option<Arc<TransformPlan<F>>>>,
}

impl<F: BinaryField + FieldBuffer> Default for PlanCache<F> {
    fn default() -> Self {
        Self { plans: Vec::new() }
    }
}

impl<F: BinaryField + FieldBuffer> PlanCache<F> {
    /// An empty cache.
    #[must_use]
    pub fn new() -> Self {
        Self::default()
    }

    /// The plan for `size`, building and caching it on first use.
    ///
    /// # Panics
    /// As [`TransformPlan::new`].
    pub fn shared(&mut self, size: usize) -> Arc<TransformPlan<F>> {
        let log_size = validate_size::<F>("PlanCache::shared", size);
        if self.plans.len() <= log_size {
            self.plans.resize_with(log_size + 1, || None);
        }
        let slot = &mut self.plans[log_size];
        if let Some(plan) = slot {
            return plan.clone();
        }
        let plan = Arc::new(TransformPlan::new(size));
        *slot = Some(plan.clone());
        plan
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::transform::factors::{
        NormalizedSubspacePolynomial, bit_basis, element_from_index, subspace_polynomials,
    };
    use ::alloc::vec;
    use fgf::FiniteField;
    use fgf::binary::{AES, Polynomial, RS, Rijndael16};
    use fgf::extension::Extension;

    type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
    type Gf8D = FiniteField<2, 8, Polynomial<RS>>;
    type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

    fn lcg(state: &mut u32) -> u32 {
        *state = state.wrapping_mul(1_664_525).wrapping_add(1_013_904_223);
        *state
    }

    fn random_elements<F: FieldBuffer>(state: &mut u32, count: usize) -> Vec<Elem<F>> {
        (0..count)
            .map(|_| {
                let mut bytes = [0u8; 8];
                for byte in &mut bytes[..F::BYTES] {
                    *byte = lcg(state).to_le_bytes()[1];
                }
                F::decode(&bytes[..F::BYTES])
            })
            .collect()
    }

    fn random_element<F: FieldBuffer>(state: &mut u32) -> Elem<F> {
        random_elements::<F>(state, 1)[0]
    }

    /// Naive `O(n²)` novel-basis evaluation: `f(x) = Σ_j a_j·X_j(x)` with
    /// `X_j(x) = Π_{b ∈ bits(j)} W̄_b(x)`.
    fn direct_evaluate<F: BinaryField + FieldBuffer>(
        polynomials: &[NormalizedSubspacePolynomial<Elem<F>>],
        coefficients: &[Elem<F>],
        point: Elem<F>,
    ) -> Elem<F> {
        let normalized: Vec<Elem<F>> = polynomials
            .iter()
            .map(|polynomial| polynomial.evaluate(point))
            .collect();
        let mut result = Elem::<F>::ZERO;
        for (index, &coefficient) in coefficients.iter().enumerate() {
            let mut basis_value = Elem::<F>::ONE;
            for (bit, &value) in normalized.iter().enumerate() {
                if index & (1 << bit) != 0 {
                    basis_value = basis_value.mul(value);
                }
            }
            result = result.add(coefficient.mul(basis_value));
        }
        result
    }

    /// Sweep ceiling for size-based tests: the exhaustive checks are
    /// superlinear in the size, so the miri run exercises the same
    /// recursion and boundary classes at smaller powers of two.
    fn log_cap(default: usize) -> usize {
        if cfg!(miri) { default.min(4) } else { default }
    }

    // ------------------------------------------------------------------
    // Construction contracts (E1–E4)
    // ------------------------------------------------------------------

    #[test]
    fn max_size_is_the_field_degree_cap() {
        fn check<F: BinaryField + FieldBuffer>(degree: u32) {
            let expected_log = (degree as usize).min(MAX_LOG_SIZE);
            assert_eq!(TransformPlan::<F>::MAX_LOG_SIZE, expected_log);
            assert_eq!(TransformPlan::<F>::MAX_SIZE, 1 << expected_log);
            // The largest advertised size is constructible; one beyond is
            // not (checked by the `#[should_panic]` tests below).
            let plan = TransformPlan::<F>::new(TransformPlan::<F>::MAX_SIZE);
            assert_eq!(plan.size(), TransformPlan::<F>::MAX_SIZE);
            assert_eq!(plan.log_size(), expected_log);
        }
        check::<Gf8B>(8);
        check::<Gf8D>(8);
        check::<Gf16>(16);
    }

    #[test]
    #[should_panic(expected = "TransformPlan::new: invalid transform size 0")]
    fn new_rejects_zero_size() {
        let _ = TransformPlan::<Gf16>::new(0);
    }

    #[test]
    #[should_panic(expected = "TransformPlan::new: invalid transform size 3")]
    fn new_rejects_non_power_of_two_size() {
        let _ = TransformPlan::<Gf16>::new(3);
    }

    #[test]
    #[should_panic(expected = "TransformPlan::new: transform size 512 exceeds the maximum 256")]
    fn new_rejects_oversized_size() {
        let _ = TransformPlan::<Gf8B>::new(512);
    }

    #[test]
    #[should_panic(expected = "TransformPlan::new_shifted: invalid transform size 5")]
    fn new_shifted_shares_size_validation() {
        let _ = TransformPlan::<Gf16>::new_shifted(5, Elem::<Gf16>::ZERO);
    }

    #[test]
    #[should_panic(expected = "TransformPlan::with_basis: basis too short: need 4 elements, got 2")]
    fn with_basis_rejects_short_basis() {
        let basis = bit_basis::<Gf8B>(2);
        let _ = TransformPlan::<Gf8B>::with_basis(16, &basis);
    }

    #[test]
    #[should_panic(
        expected = "TransformPlan::with_basis_and_shift: basis too short: need 4 elements, got 2"
    )]
    fn with_basis_and_shift_rejects_short_basis() {
        let basis = bit_basis::<Gf8B>(2);
        let _ = TransformPlan::<Gf8B>::with_basis_and_shift(16, &basis, Elem::<Gf8B>::ZERO);
    }

    #[test]
    fn with_basis_reports_dependent_prefix() {
        let element = element_from_index::<Gf8B>(1);
        assert_eq!(
            TransformPlan::<Gf8B>::with_basis(4, &[element, element]).unwrap_err(),
            DependentBasisError {}
        );
        assert_eq!(
            TransformPlan::<Gf8B>::with_basis_and_shift(4, &[element, element], Elem::<Gf8B>::ZERO)
                .unwrap_err(),
            DependentBasisError {}
        );
    }

    #[test]
    #[should_panic(expected = "TransformPlan::forward: expected 8 elements, got 4")]
    fn forward_rejects_mismatched_length() {
        let plan = TransformPlan::<Gf16>::new(8);
        let mut values = random_elements::<Gf16>(&mut 7, 4);
        plan.forward(&mut values);
    }

    #[test]
    #[should_panic(expected = "TransformPlan::point_element: index 8 out of range for size 8")]
    fn point_element_rejects_out_of_range_index() {
        let plan = TransformPlan::<Gf16>::new(8);
        let _ = plan.point_element(8);
    }

    #[test]
    #[should_panic(
        expected = "TransformPlan::with_basis_and_shift: transform size 512 exceeds the maximum 256"
    )]
    fn with_basis_and_shift_shares_size_validation() {
        let _ = TransformPlan::<Gf8B>::with_basis_and_shift(512, &[], Elem::<Gf8B>::ZERO);
    }

    // ------------------------------------------------------------------
    // Plan semantics against independent oracles
    // ------------------------------------------------------------------

    #[test]
    fn transform_matches_direct_novel_basis_evaluation() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 0..=log_cap(5) {
                let size = 1 << log_size;
                let coefficients = random_elements::<F>(state, size);
                let basis = bit_basis::<F>(log_size);
                let polynomials = subspace_polynomials(&basis).unwrap();
                let expected: Vec<Elem<F>> = (0..size)
                    .map(|point| {
                        direct_evaluate::<F>(
                            &polynomials,
                            &coefficients,
                            element_from_index::<F>(point),
                        )
                    })
                    .collect();
                let mut actual = coefficients;
                TransformPlan::<F>::new(size).forward(&mut actual);
                assert_eq!(actual, expected, "forward diverged at size {size}");
            }
        }
        check::<Gf8B>(&mut 0x1234_5678);
        check::<Gf16>(&mut 0x9abc_def0);
    }

    #[test]
    fn forward_inverse_roundtrips() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32, max_log: usize) {
            for log_size in 0..=max_log {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let mut values = random_elements::<F>(state, size);
                let expected = values.clone();
                plan.forward(&mut values);
                plan.inverse(&mut values);
                assert_eq!(values, expected, "roundtrip failed at size {size}");
            }
        }
        check::<Gf8B>(&mut 11, log_cap(8));
        check::<Gf16>(&mut 13, log_cap(10));
    }

    /// Byte-domain transform must match the element-domain transform lane
    /// by lane: byte lane `l` of every row transforms together.
    #[test]
    fn bytes_match_element_domain_per_lane() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            const LANES: usize = 3;
            let row_len = LANES * F::BYTES;
            for log_size in 1..=log_cap(6) {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let lanes: Vec<Vec<Elem<F>>> = (0..LANES)
                    .map(|_| random_elements::<F>(state, size))
                    .collect();
                let mut rows = ::alloc::vec![0u8; size * row_len];
                for (lane, elements) in lanes.iter().enumerate() {
                    for (row, &element) in elements.iter().enumerate() {
                        let start = row * row_len + lane * F::BYTES;
                        F::encode(&mut rows[start..start + F::BYTES], element);
                    }
                }
                let original = rows.clone();
                plan.forward_bytes(&mut rows, row_len);
                for (lane, elements) in lanes.iter().enumerate() {
                    let mut expected = elements.clone();
                    plan.forward(&mut expected);
                    for (row, &element) in expected.iter().enumerate() {
                        let start = row * row_len + lane * F::BYTES;
                        let mut packed = [0u8; 8];
                        F::encode(&mut packed[..F::BYTES], element);
                        assert_eq!(
                            &rows[start..start + F::BYTES],
                            &packed[..F::BYTES],
                            "lane {lane} row {row} diverged at size {size}"
                        );
                    }
                }
                plan.inverse_bytes(&mut rows, row_len);
                assert_eq!(rows, original, "byte roundtrip failed at size {size}");
            }
        }
        check::<Gf8B>(&mut 17);
        check::<Gf16>(&mut 19);
    }

    #[test]
    fn derivative_matches_unit_basis_formula() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 1..=log_cap(5) {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let basis_index = (lcg(state) as usize % (size - 1)) + 1;
                let mut coefficients = ::alloc::vec![Elem::<F>::ZERO; size];
                coefficients[basis_index] = random_elements::<F>(state, 1)[0];
                let mut expected = ::alloc::vec![Elem::<F>::ZERO; size];
                let mut remaining = basis_index;
                while remaining != 0 {
                    let bit = remaining.trailing_zeros() as usize;
                    expected[basis_index ^ (1 << bit)] = expected[basis_index ^ (1 << bit)]
                        .add(plan.table.derivative_factors[bit].mul(coefficients[basis_index]));
                    remaining &= remaining - 1;
                }
                let mut derivative = ::alloc::vec![Elem::<F>::ZERO; size];
                plan.derivative_into(&mut derivative, &coefficients);
                assert_eq!(derivative, expected, "derivative diverged at size {size}");
            }
        }
        check::<Gf8B>(&mut 23);
        check::<Gf16>(&mut 29);
    }

    /// A constant polynomial (only `X_0` nonzero) has zero derivative.
    #[test]
    fn derivative_annihilates_constants() {
        fn check<F: BinaryField + FieldBuffer>() {
            let plan = TransformPlan::<F>::new(16);
            let mut coefficients = ::alloc::vec![Elem::<F>::ZERO; 16];
            coefficients[0] = Elem::<F>::ONE;
            let mut derivative = ::alloc::vec![Elem::<F>::ONE; 16];
            plan.derivative_into(&mut derivative, &coefficients);
            assert!(derivative.iter().all(|element| element.is_zero()));
        }
        check::<Gf8B>();
        check::<Gf16>();
    }

    #[test]
    fn derivative_bytes_match_element_domain() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            let size = 16;
            let plan = TransformPlan::<F>::new(size);
            let coefficients = random_elements::<F>(state, size);
            let row_len = 2 * F::BYTES;
            let mut coefficient_rows = ::alloc::vec![0u8; size * row_len];
            for (row, &element) in coefficients.iter().enumerate() {
                F::encode(
                    &mut coefficient_rows[row * row_len..row * row_len + F::BYTES],
                    element,
                );
            }
            let mut derivative_rows = ::alloc::vec![0u8; size * row_len];
            plan.derivative_into_bytes(&mut derivative_rows, row_len, &coefficient_rows);
            let mut expected = ::alloc::vec![Elem::<F>::ZERO; size];
            plan.derivative_into(&mut expected, &coefficients);
            for (row, &element) in expected.iter().enumerate() {
                let mut packed = [0u8; 8];
                F::encode(&mut packed[..F::BYTES], element);
                assert_eq!(
                    &derivative_rows[row * row_len..row * row_len + F::BYTES],
                    &packed[..F::BYTES],
                    "byte derivative row {row} diverged"
                );
            }
        }
        check::<Gf8B>(&mut 31);
        check::<Gf16>(&mut 37);
    }

    #[test]
    fn byte_derivative_paths_match_monomial_differentiation() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32, row_len: usize) {
            let size = 8;
            let plan = TransformPlan::<F>::new(size);
            let coefficients = random_elements::<F>(state, size);

            let mut monomial = coefficients.clone();
            crate::basis::novel_to_monomial(&mut monomial, &plan);
            let mut expected = vec![Elem::<F>::ZERO; size];
            for degree in (1..size).step_by(2) {
                expected[degree - 1] = monomial[degree];
            }
            crate::basis::monomial_to_novel(&mut expected, &plan);

            let mut coefficient_rows = vec![0u8; size * row_len];
            for (row, &coefficient) in coefficient_rows
                .chunks_exact_mut(row_len)
                .zip(&coefficients)
            {
                for element in row.chunks_mut(F::BYTES) {
                    F::encode(element, coefficient);
                }
            }

            let mut derivative_rows = vec![0xA5; coefficient_rows.len()];
            plan.derivative_into_bytes(&mut derivative_rows, row_len, &coefficient_rows);
            let mut augmented_rows = coefficient_rows.clone();
            plan.derivative_plus_identity_bytes(&mut augmented_rows, row_len);

            for row in 0..size {
                let expected_derivative = expected[row];
                let expected_augmented = coefficients[row].add(expected_derivative);
                for element in derivative_rows[row * row_len..][..row_len].chunks(F::BYTES) {
                    assert_eq!(F::decode(element), expected_derivative);
                }
                for element in augmented_rows[row * row_len..][..row_len].chunks(F::BYTES) {
                    assert_eq!(F::decode(element), expected_augmented);
                }
            }
        }

        // Exercise overwrite-first with nontrivial factors on every measured
        // backend, and GFNI gather at its wide-row crossover.
        check::<Gf8B>(&mut 101, DERIVATIVE_OVERWRITE_ROW_MIN);
        check::<Gf16>(&mut 103, DERIVATIVE_OVERWRITE_ROW_MIN);
        check::<Gf16>(&mut 107, DERIVATIVE_GATHER_ROW_MIN);
    }

    /// The byte-derivative sweep must match the straightforward
    /// one-direction-at-a-time schedule (kept here as an independent oracle),
    /// over both the default basis (generic scaled steps) and the Cantor
    /// basis (trivial factors, plain-XOR steps), for even and odd dimension
    /// counts, several row lengths, and arbitrary prior destination contents.
    #[test]
    fn derivative_bytes_sweep_matches_per_direction_schedule() {
        fn reference<F: BinaryField + FieldBuffer>(
            plan: &TransformPlan<F>,
            coefficients: &[u8],
            row_len: usize,
            derivative: &mut [u8],
        ) {
            derivative.fill(0);
            for (bit, factor) in plan.prepared_derivative_factors.iter().enumerate() {
                let half_len = (1 << bit) * row_len;
                let block_len = half_len * 2;
                for (source_block, destination_block) in coefficients
                    .chunks_exact(block_len)
                    .zip(derivative.chunks_exact_mut(block_len))
                {
                    ops::mul_add_with::<F>(
                        &mut destination_block[..half_len],
                        factor,
                        &source_block[half_len..],
                    );
                }
            }
        }
        fn check_plan<F: BinaryField + FieldBuffer>(
            state: &mut u32,
            label: &str,
            plan_for: impl Fn(usize) -> TransformPlan<F>,
        ) {
            for log_size in 0..=log_cap(usize::min(9, F::DEGREE as usize)) {
                let size = 1 << log_size;
                let plan = plan_for(size);
                for lane_count in [1usize, 3, 7] {
                    let row_len = lane_count * F::BYTES;
                    let coefficients: Vec<u8> = (0..size * row_len)
                        .map(|_| lcg(state).to_le_bytes()[1])
                        .collect();
                    // Garbage-prefilled destinations catch missing
                    // initialization; a zeroed one catches double adds.
                    for preset in [0xA5u8, 0x00] {
                        let mut actual = vec![preset; size * row_len];
                        plan.derivative_into_bytes(&mut actual, row_len, &coefficients);
                        let mut expected = vec![preset; size * row_len];
                        reference(&plan, &coefficients, row_len, &mut expected);
                        assert_eq!(
                            actual, expected,
                            "{label} derivative diverged at log {log_size} lanes {lane_count} preset {preset:#x}"
                        );

                        let mut augmented = coefficients.clone();
                        plan.derivative_plus_identity_bytes(&mut augmented, row_len);
                        let expected_augmented: Vec<u8> = coefficients
                            .iter()
                            .zip(&expected)
                            .map(|(&coefficient, &derivative)| coefficient ^ derivative)
                            .collect();
                        assert_eq!(
                            augmented, expected_augmented,
                            "{label} augmented derivative diverged at log {log_size} lanes {lane_count} preset {preset:#x}"
                        );
                    }
                }
            }
        }
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            check_plan(state, "bit", |size| TransformPlan::<F>::new(size));
            #[cfg(feature = "std")]
            check_plan(state, "cantor", |size| {
                let basis = crate::basis::cantor_basis::<F>().unwrap();
                let log = size.ilog2() as usize;
                TransformPlan::<F>::with_basis(size, &basis.elements()[..log]).unwrap()
            });
        }
        check::<Gf8B>(&mut 41);
        check::<Gf16>(&mut 43);
    }

    #[cfg(feature = "std")]
    #[test]
    fn derivative_production_crossovers_match_cantor_oracle() {
        fn check<F: BinaryField + FieldBuffer>() {
            let size = 8;
            let basis = crate::basis::cantor_basis::<F>().unwrap();
            let plan =
                TransformPlan::<F>::with_basis(size, &basis.elements()[..size.ilog2() as usize])
                    .unwrap();
            for row_len in [DERIVATIVE_OVERWRITE_ROW_MIN, DERIVATIVE_GATHER_ROW_MIN] {
                let coefficients: Vec<u8> = (0..size * row_len)
                    .map(|index| index.to_le_bytes()[0].wrapping_mul(73).wrapping_add(19))
                    .collect();
                let mut expected = vec![0u8; coefficients.len()];
                for source in 1..size {
                    let mut bits = source;
                    while bits != 0 {
                        let bit = bits.trailing_zeros() as usize;
                        let destination = source ^ (1 << bit);
                        let source_start = source * row_len;
                        let destination_start = destination * row_len;
                        for offset in 0..row_len {
                            expected[destination_start + offset] ^=
                                coefficients[source_start + offset];
                        }
                        bits &= bits - 1;
                    }
                }

                let mut actual = vec![0xA5; coefficients.len()];
                plan.derivative_into_bytes(&mut actual, row_len, &coefficients);
                assert_eq!(actual, expected, "{} row length {row_len}", F::NAME);
            }
        }

        check::<Gf8B>();
        check::<Gf16>();
    }

    #[test]
    fn with_basis_constructs_and_roundtrips() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            // Reversed independent prefix: different domain ordering, still
            // a valid transform.
            let mut basis = bit_basis::<F>(4);
            basis.reverse();
            let plan = TransformPlan::<F>::with_basis(16, &basis).unwrap();
            let mut values = random_elements::<F>(state, 16);
            let expected = values.clone();
            plan.forward(&mut values);
            plan.inverse(&mut values);
            assert_eq!(values, expected);
            // Point 2^j is the basis element itself.
            for (j, &element) in basis.iter().enumerate() {
                assert_eq!(plan.point_element(1 << j), element);
            }
        }
        check::<Gf8B>(&mut 41);
        check::<Gf8D>(&mut 43);
        check::<Gf16>(&mut 43);
    }

    #[test]
    fn with_basis_and_shift_places_the_coset() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            let basis = bit_basis::<F>(3);
            let shift = random_element::<F>(state);
            let plan = TransformPlan::<F>::with_basis_and_shift(8, &basis, shift).unwrap();
            assert_eq!(plan.shift(), shift);
            assert_eq!(plan.basis(), &basis[..]);
            for index in 0..8 {
                assert_eq!(
                    plan.point_element(index),
                    shift.add(element_from_index::<F>(index)),
                    "{} point {index}",
                    F::NAME
                );
            }
            let mut values = random_elements::<F>(state, 8);
            let expected = values.clone();
            plan.forward(&mut values);
            plan.inverse(&mut values);
            assert_eq!(values, expected);
        }
        check::<Gf8B>(&mut 0x51f7_0a3c);
        check::<Gf16>(&mut 0x1e57_c0de);
    }

    /// `new_shifted` is the bit-basis specialization of
    /// `with_basis_and_shift`: same points, same basis, same transform.
    #[test]
    fn new_shifted_matches_bit_basis_coset_plan() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 0..=log_cap(5) {
                let size = 1 << log_size;
                let shift = random_element::<F>(state);
                let shifted = TransformPlan::<F>::new_shifted(size, shift);
                let composed = TransformPlan::<F>::with_basis_and_shift(
                    size,
                    &bit_basis::<F>(log_size),
                    shift,
                )
                .unwrap();
                assert_eq!(shifted.shift(), shift);
                assert_eq!(shifted.shift(), composed.shift());
                assert_eq!(shifted.basis(), composed.basis());
                for index in 0..size {
                    assert_eq!(
                        shifted.point_element(index),
                        composed.point_element(index),
                        "{} size {size} point {index}",
                        F::NAME
                    );
                }
                let mut a = random_elements::<F>(state, size);
                let mut b = a.clone();
                let original = a.clone();
                shifted.forward(&mut a);
                composed.forward(&mut b);
                assert_eq!(a, b, "{} size {size} forward", F::NAME);
                shifted.inverse(&mut a);
                composed.inverse(&mut b);
                assert_eq!(a, original, "{} size {size} inverse", F::NAME);
                assert_eq!(a, b, "{} size {size} inverse agreement", F::NAME);
            }
        }
        check::<Gf8B>(&mut 0x0bad_c0de);
        check::<Gf16>(&mut 0x0f1e_2d3c);
    }

    #[test]
    fn point_element_matches_bit_pattern() {
        fn check<F: BinaryField + FieldBuffer>() {
            let plan = TransformPlan::<F>::new(32);
            for index in 0..32 {
                assert_eq!(plan.point_element(index), element_from_index::<F>(index));
            }
        }
        check::<Gf8B>();
        check::<Gf16>();
    }

    #[cfg(feature = "std")]
    #[test]
    fn shared_plans_are_actually_shared() {
        fn check<F: BinaryField + FieldBuffer>() {
            let first = TransformPlan::<F>::shared(64);
            let second = TransformPlan::<F>::shared(64);
            assert!(Arc::ptr_eq(&first, &second));
            let mut cache = PlanCache::<F>::new();
            let a = cache.shared(64);
            let b = cache.shared(64);
            assert!(Arc::ptr_eq(&a, &b));
        }
        check::<Gf8B>();
        check::<Gf8D>();
        check::<Gf16>();
    }

    // ------------------------------------------------------------------
    // P3 execution variants
    // ------------------------------------------------------------------

    fn pack_elements<F: FieldBuffer>(elements: &[Elem<F>]) -> Vec<u8> {
        let mut rows = ::alloc::vec![0u8; elements.len() * F::BYTES];
        for (row, &element) in elements.iter().enumerate() {
            F::encode(&mut rows[row * F::BYTES..(row + 1) * F::BYTES], element);
        }
        rows
    }

    fn unpack_row<F: FieldBuffer>(rows: &[u8], index: usize) -> Elem<F> {
        F::decode(&rows[index * F::BYTES..(index + 1) * F::BYTES])
    }

    #[test]
    fn forward_selected_matches_full() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 1..=log_cap(6) {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let coefficients = random_elements::<F>(state, size);
                let mut reference = coefficients.clone();
                plan.forward(&mut reference);
                let mut subsets: Vec<Vec<usize>> = ::alloc::vec![
                    ::alloc::vec![],
                    ::alloc::vec![0],
                    ::alloc::vec![size - 1],
                    (0..size).step_by(3).collect(),
                    (0..size).collect(),
                ];
                if size >= 4 {
                    subsets.push(::alloc::vec![1, size / 2, size - 1]);
                }
                for selected in &subsets {
                    let mut rows = pack_elements::<F>(&coefficients);
                    plan.forward_bytes_selected(&mut rows, F::BYTES, selected);
                    for &index in selected {
                        assert_eq!(
                            unpack_row::<F>(&rows, index),
                            reference[index],
                            "selected row {index} diverged at size {size}"
                        );
                    }
                }
            }
        }
        check::<Gf8B>(&mut 47);
        check::<Gf16>(&mut 53);
    }

    #[test]
    fn forward_range_matches_full() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 1..=log_cap(6) {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let coefficients = random_elements::<F>(state, size);
                let mut reference = coefficients.clone();
                plan.forward(&mut reference);
                let ranges = [
                    0..size,
                    0..1,
                    size - 1..size,
                    size / 4..size / 2,
                    size / 2..size,
                ];
                for range in ranges {
                    let mut rows = pack_elements::<F>(&coefficients);
                    plan.forward_bytes_range(&mut rows, F::BYTES, range.clone());
                    for index in range {
                        assert_eq!(
                            unpack_row::<F>(&rows, index),
                            reference[index],
                            "range row {index} diverged at size {size}"
                        );
                    }
                }
            }
        }
        check::<Gf8B>(&mut 59);
        check::<Gf16>(&mut 61);
    }

    #[test]
    fn trunc_range_matches_padded_full() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 2..=log_cap(6) {
                let size = 1 << log_size;
                let half = size / 2;
                let plan = TransformPlan::<F>::new(size);
                for active in [1, 3, half - 1, half, half + 1, size - 1, size] {
                    let mut coefficients = random_elements::<F>(state, active);
                    coefficients.resize(size, Elem::<F>::ZERO);
                    let mut reference = coefficients.clone();
                    plan.forward(&mut reference);
                    let ranges = [0..size, 0..active.min(size), half..size];
                    for range in ranges {
                        let mut rows = pack_elements::<F>(&coefficients);
                        plan.forward_bytes_truncated_range(
                            &mut rows,
                            F::BYTES,
                            active,
                            range.clone(),
                        );
                        for index in range {
                            assert_eq!(
                                unpack_row::<F>(&rows, index),
                                reference[index],
                                "trunc row {index} diverged at size {size} active {active}"
                            );
                        }
                    }
                }
            }
        }
        check::<Gf8B>(&mut 67);
        check::<Gf16>(&mut 71);
    }

    #[test]
    fn high_coset_matches_padded_full() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 2..=log_cap(7) {
                let size = 1 << log_size;
                let half = size / 2;
                let plan = TransformPlan::<F>::new(size);
                let mut coefficients = random_elements::<F>(state, half);
                coefficients.resize(size, Elem::<F>::ZERO);
                // High-coset input: the original half-length coefficients.
                let mut rows = pack_elements::<F>(&coefficients[..half]);
                let mut reference = coefficients;
                plan.forward(&mut reference);
                plan.forward_bytes_high_coset_range(&mut rows, F::BYTES, 0..half);
                for index in 0..half {
                    assert_eq!(
                        unpack_row::<F>(&rows, index),
                        reference[half + index],
                        "high-coset row {index} diverged at size {size}"
                    );
                }
            }
            // A one-point high coset (`size == 2`) is the identity on the
            // single coefficient row.
            let coefficient = random_elements::<F>(state, 1);
            let expected = coefficient[0];
            let mut rows = pack_elements::<F>(&coefficient);
            TransformPlan::<F>::new(2).forward_bytes_high_coset_range(&mut rows, F::BYTES, 0..1);
            assert_eq!(unpack_row::<F>(&rows, 0), expected);
        }
        check::<Gf8B>(&mut 73);
        check::<Gf16>(&mut 79);
    }

    #[test]
    #[should_panic(expected = "plan size 1 is unsupported: need at least 2")]
    fn high_coset_rejects_a_singleton_plan() {
        let plan = TransformPlan::<Gf16>::new(1);
        let mut row = [0u8; 2];
        plan.forward_bytes_high_coset_range(&mut row, 2, 0..1);
    }

    #[test]
    fn inverse_truncated_recovers_active_prefix() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 1..=log_cap(7) {
                let size = 1 << log_size;
                let half = size / 2;
                let plan = TransformPlan::<F>::new(size);
                for active in [1, half.max(1), (half + 1).min(size), size] {
                    let mut coefficients = random_elements::<F>(state, active);
                    coefficients.resize(size, Elem::<F>::ZERO);
                    let mut evaluations = coefficients.clone();
                    plan.forward(&mut evaluations);
                    let mut rows = pack_elements::<F>(&evaluations);
                    let scratch_rows = plan.inverse_bytes_truncated_scratch_rows(active);
                    let mut scratch = ::alloc::vec![0u8; scratch_rows * F::BYTES];
                    plan.inverse_bytes_truncated_scratch(&mut rows, F::BYTES, active, &mut scratch);
                    for (index, &coefficient) in coefficients.iter().enumerate().take(active) {
                        assert_eq!(
                            unpack_row::<F>(&rows, index),
                            coefficient,
                            "truncated inverse row {index} diverged at size {size} active {active}"
                        );
                    }
                }
            }
        }
        check::<Gf8B>(&mut 83);
        check::<Gf16>(&mut 89);
    }

    #[cfg(feature = "std")]
    #[test]
    fn inverse_truncated_scratch_rows_rejects_zero_active() {
        let plan = TransformPlan::<Gf16>::new(8);
        let result = ::std::panic::catch_unwind(::std::panic::AssertUnwindSafe(|| {
            plan.inverse_bytes_truncated_scratch_rows(0)
        }));
        assert!(result.is_err(), "zero active prefix must panic");
    }

    /// E3: every rejected geometry panics before mutating the destination
    /// or the scratch workspace, so a caller may retry after fixing the
    /// arguments.
    #[cfg(feature = "std")]
    #[test]
    fn rejected_geometry_leaves_buffers_unchanged() {
        use ::std::panic::{AssertUnwindSafe, catch_unwind};
        use ::std::string::String;

        fn expect_panic(fragment: &str, run: impl FnOnce()) {
            let payload = catch_unwind(AssertUnwindSafe(run)).expect_err("expected a panic");
            let message = payload
                .downcast_ref::<&str>()
                .map(|text| (*text).to_string())
                .or_else(|| payload.downcast_ref::<String>().cloned())
                .unwrap_or_default();
            assert!(
                message.contains(fragment),
                "panic message {message:?} lacks {fragment:?}"
            );
        }

        let plan = TransformPlan::<Gf16>::new(8);
        let mut rows = [0x5au8; 16];
        expect_panic("selected rows must be in range", || {
            plan.forward_bytes_selected(&mut rows, 2, &[5, 2]);
        });
        assert_eq!(rows, [0x5a; 16]);

        expect_panic("range 0..9 is invalid for 8 rows", || {
            plan.forward_bytes_range(&mut rows, 2, 0..9);
        });
        assert_eq!(rows, [0x5a; 16]);

        expect_panic("row length 0 is zero", || {
            plan.forward_bytes(&mut rows, 0);
        });
        assert_eq!(rows, [0x5a; 16]);

        expect_panic(
            "TransformPlan::forward_bytes: buffer length overflowed",
            || {
                plan.forward_bytes(&mut rows, usize::MAX - 1);
            },
        );
        assert_eq!(rows, [0x5a; 16]);

        expect_panic("active prefix 9 is invalid for size 8", || {
            plan.forward_bytes_truncated_range(&mut rows, 2, 9, 0..8);
        });
        assert_eq!(rows, [0x5a; 16]);

        let mut scratch = [0xA5u8; 6];
        expect_panic("scratch too small", || {
            plan.inverse_bytes_truncated_scratch(&mut rows, 2, 5, &mut scratch);
        });
        assert_eq!(rows, [0x5a; 16]);
        assert_eq!(scratch, [0xA5; 6]);

        let coefficients = [0x3cu8; 16];
        let mut derivative = [0x5au8; 16];
        expect_panic("expected 16 bytes, got 8", || {
            plan.derivative_into_bytes(&mut derivative[..8], 2, &coefficients);
        });
        assert_eq!(derivative, [0x5a; 16]);

        let singleton = TransformPlan::<Gf16>::new(1);
        let mut row = [0x5au8; 2];
        expect_panic("plan size 1 is unsupported: need at least 2", || {
            singleton.forward_bytes_high_coset_range(&mut row, 2, 0..1);
        });
        assert_eq!(row, [0x5a; 2]);
    }

    // ------------------------------------------------------------------
    // Vanishing polynomials
    // ------------------------------------------------------------------

    /// Schoolbook polynomial product over dense monomial coefficients.
    fn poly_mul<F: BinaryField + FieldBuffer>(a: &[Elem<F>], b: &[Elem<F>]) -> Vec<Elem<F>> {
        let mut result = vec![Elem::<F>::ZERO; a.len() + b.len() - 1];
        for (i, &ai) in a.iter().enumerate() {
            for (j, &bj) in b.iter().enumerate() {
                result[i + j] = result[i + j].add(ai.mul(bj));
            }
        }
        result
    }

    /// Horner evaluation, independent of the transform.
    fn horner_eval<F: BinaryField + FieldBuffer>(
        coefficients: &[Elem<F>],
        point: Elem<F>,
    ) -> Elem<F> {
        coefficients
            .iter()
            .rev()
            .fold(Elem::<F>::ZERO, |acc, &c| acc.mul(point).add(c))
    }

    /// Incremental `∏(X + point)` — independent oracle for the vanishing
    /// polynomial.
    fn product_vanishing<F: BinaryField + FieldBuffer>(points: &[Elem<F>]) -> Vec<Elem<F>> {
        let mut product = vec![Elem::<F>::ONE];
        for &point in points {
            let factor = [point, Elem::<F>::ONE];
            product = poly_mul::<F>(&product, &factor);
        }
        product
    }

    #[test]
    fn vanishing_polynomial_vanishes_on_subspace_and_matches_product() {
        fn check<F: BinaryField + FieldBuffer>(_state: &mut u32) {
            for log_size in 1..=log_cap(6) {
                let size = 1 << log_size;
                let plan = TransformPlan::<F>::new(size);
                let g = plan.vanishing_polynomial();
                assert_eq!(g.len(), size + 1, "degree mismatch at size {size}");
                assert_eq!(g[size], Elem::<F>::ONE, "not monic at size {size}");
                for index in 0..size {
                    assert_eq!(
                        horner_eval::<F>(&g, plan.point_element(index)),
                        Elem::<F>::ZERO,
                        "G nonzero at point {index} size {size}"
                    );
                }
                let points: Vec<Elem<F>> = (0..size).map(|i| plan.point_element(i)).collect();
                assert_eq!(
                    g,
                    product_vanishing::<F>(&points),
                    "subspace G mismatch size {size}"
                );
            }
        }
        check::<Gf8B>(&mut 11);
        check::<Gf16>(&mut 13);
    }

    #[test]
    fn vanishing_polynomial_vanishes_on_affine_coset_and_matches_product() {
        fn check<F: BinaryField + FieldBuffer>(_state: &mut u32) {
            for log_size in 1..=log_cap(6) {
                let size = 1 << log_size;
                // A shift outside span(β_0..β_{log_size-1}): the next bit-basis
                // element, so the coset is distinct from the subspace.
                let mut shift_bytes = [0u8; 8];
                shift_bytes[0] = 1 << log_size;
                let shift = F::decode(&shift_bytes[..F::BYTES]);
                let basis = factors::bit_basis::<F>(log_size);
                let plan = TransformPlan::<F>::with_basis_and_shift(size, &basis, shift).unwrap();
                let g = plan.vanishing_polynomial();
                assert_eq!(g.len(), size + 1);
                assert_eq!(g[size], Elem::<F>::ONE, "not monic at size {size}");
                // Affine coset has a nonzero constant term.
                assert!(!g[0].is_zero(), "affine G has zero constant at size {size}");
                for index in 0..size {
                    assert_eq!(
                        horner_eval::<F>(&g, plan.point_element(index)),
                        Elem::<F>::ZERO,
                        "affine G nonzero at point {index} size {size}"
                    );
                }
                let points: Vec<Elem<F>> = (0..size).map(|i| plan.point_element(i)).collect();
                assert_eq!(
                    g,
                    product_vanishing::<F>(&points),
                    "affine G mismatch size {size}"
                );
            }
        }
        check::<Gf8B>(&mut 17);
        check::<Gf16>(&mut 19);
    }

    // ------------------------------------------------------------------
    // Coset shifts
    // ------------------------------------------------------------------

    /// A plan over the bit basis with a coset shift at the root built.
    fn bit_shifted_plan<F: BinaryField + FieldBuffer>(
        size: usize,
        shift: Elem<F>,
        state: &mut u32,
    ) -> TransformPlan<F> {
        let log_size = size.trailing_zeros() as usize;
        let basis = factors::bit_basis::<F>(log_size);
        let _ = lcg(state);
        TransformPlan::<F>::with_basis_and_shift(size, &basis, shift).unwrap()
    }

    fn shifted_random<F: FieldBuffer>(
        state: &mut u32,
        shift_seed: u32,
        size: usize,
    ) -> (Elem<F>, Vec<Elem<F>>) {
        *state = state.wrapping_mul(shift_seed).wrapping_add(1);
        (
            random_elements::<F>(state, 1)[0],
            random_elements::<F>(state, size),
        )
    }

    /// Contract: shifted forward row `i` is the polynomial's value at
    /// `α ⊕ element(i)`. Anchored on the monomial form so the check is
    /// independent of the novel-basis machinery.
    #[test]
    fn shifted_forward_evaluates_at_coset_points() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 0..=log_cap(7) {
                let size = 1 << log_size;
                let (shift, novel) = shifted_random::<F>(state, 3, size);
                let plan = bit_shifted_plan::<F>(size, shift, state);

                let mut monomial = novel.clone();
                crate::basis::novel_to_monomial(&mut monomial, &plan);

                let mut values = novel;
                plan.forward(&mut values);
                for (index, &value) in values.iter().enumerate() {
                    assert_eq!(
                        value,
                        horner_eval::<F>(&monomial, plan.point_element(index)),
                        "{} size {size} point {index}",
                        F::NAME
                    );
                }
            }
        }
        check::<Gf8B>(&mut 0x1122_3344);
        check::<Gf16>(&mut 0x5566_7788);
    }

    #[test]
    fn shifted_round_trips() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 0..=log_cap(8) {
                let size = 1 << log_size;
                let (shift, original) = shifted_random::<F>(state, 5, size);
                let plan = bit_shifted_plan::<F>(size, shift, state);
                let mut values = original.clone();
                plan.forward(&mut values);
                plan.inverse(&mut values);
                assert_eq!(values, original, "{} size {size}", F::NAME);

                let row_len = 3 * F::BYTES;
                let bytes: Vec<u8> = (0..size * row_len)
                    .map(|_| lcg(state).to_le_bytes()[1])
                    .collect();
                let mut rows = bytes.clone();
                plan.forward_bytes(&mut rows, row_len);
                plan.inverse_bytes(&mut rows, row_len);
                assert_eq!(rows, bytes, "{} byte rows size {size}", F::NAME);
            }
        }
        check::<Gf8B>(&mut 0xaaaa_5555);
        check::<Gf16>(&mut 0x5555_aaaa);
    }

    /// Coset decomposition: an unshifted transform of dimension `k` is the
    /// concatenation of two dimension-`(k-1)` transforms over the cosets
    /// `0 + V_{k-1}` and `β_{k-1} + V_{k-1}`, applied to the novel-basis
    /// halves. This is the identity the encoder's high-coset shortcut rests
    /// on, generalized off node 3.
    #[test]
    fn coset_halves_reconstruct_the_full_transform() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            for log_size in 1..=log_cap(7) {
                let size = 1 << log_size;
                let half = size / 2;
                let full = TransformPlan::<F>::new(size);
                let coefficients = random_elements::<F>(state, size);
                let mut expected = coefficients.clone();
                full.forward(&mut expected);

                let direction = &full.basis()[..log_size - 1];
                let split = full.basis()[log_size - 1];
                let low =
                    TransformPlan::<F>::with_basis_and_shift(half, direction, Elem::<F>::ZERO)
                        .unwrap();
                let high =
                    TransformPlan::<F>::with_basis_and_shift(half, direction, split).unwrap();

                // f = f_lo + W̄_{k-1}·f_hi; over the low coset W̄ evaluates
                // to the node factor, so each half is the same novel
                // coefficient vector seen through its own coset table.
                let mut low_values = coefficients[..half].to_vec();
                let mut high_values = coefficients[..half].to_vec();
                let tail = &coefficients[half..];
                low.forward(&mut low_values);
                high.forward(&mut high_values);

                let mut tail_low = tail.to_vec();
                let mut tail_high = tail.to_vec();
                low.forward(&mut tail_low);
                high.forward(&mut tail_high);

                for index in 0..half {
                    // W̄_{k-1} at the low coset point, then the high one.
                    let w_low =
                        normalized_top::<F>(full.basis(), log_size, low.point_element(index));
                    let w_high =
                        normalized_top::<F>(full.basis(), log_size, high.point_element(index));
                    assert_eq!(
                        low_values[index].add(w_low.mul(tail_low[index])),
                        expected[index],
                        "{} low coset {index} size {size}",
                        F::NAME
                    );
                    assert_eq!(
                        high_values[index].add(w_high.mul(tail_high[index])),
                        expected[half + index],
                        "{} high coset {index} size {size}",
                        F::NAME
                    );
                }
            }
        }
        check::<Gf8B>(&mut 0x0f0f_f0f0);
        check::<Gf16>(&mut 0xf0f0_0f0f);
    }

    /// `W̄_{log_size-1}` evaluated at `point`, straight from the polynomial
    /// chain rather than through any table.
    fn normalized_top<F: BinaryField + FieldBuffer>(
        basis: &[Elem<F>],
        log_size: usize,
        point: Elem<F>,
    ) -> Elem<F> {
        factors::subspace_polynomials(&basis[..log_size]).expect("plan basis is independent")
            [log_size - 1]
            .evaluate(point)
    }

    #[cfg(feature = "std")]
    #[test]
    fn shifted_plans_over_a_cantor_basis() {
        let cantor = crate::basis::cantor_basis::<Gf16>().unwrap();
        let mut state = 0xbeef_cafeu32;
        let _ = lcg(&mut state);
        let (shift, original) = shifted_random::<Gf16>(&mut state, 7, 64);
        let plan = TransformPlan::<Gf16>::with_basis_and_shift(64, &cantor.elements()[..6], shift)
            .unwrap();
        assert_eq!(plan.point_element(0), shift);
        assert_eq!(plan.basis(), &cantor.elements()[..6]);

        let mut values = original.clone();
        plan.forward(&mut values);
        plan.inverse(&mut values);
        assert_eq!(values, original);
    }

    #[test]
    fn zero_shift_matches_the_unshifted_plan() {
        let mut state = 0x1357_9bdfu32;
        let (.., original) = shifted_random::<Gf16>(&mut state, 11, 128);
        let plan = bit_shifted_plan::<Gf16>(128, Elem::<Gf16>::ZERO, &mut state);
        let unshifted = TransformPlan::<Gf16>::new(128);
        let mut shifted_values = original.clone();
        let mut plain_values = original;
        plan.forward(&mut shifted_values);
        unshifted.forward(&mut plain_values);
        assert_eq!(shifted_values, plain_values);
        for index in 0..128 {
            assert_eq!(plan.point_element(index), unshifted.point_element(index));
        }
    }

    /// The derivative is a coefficient-basis operation: the same plan with
    /// and without a coset shift produces the same derivative bytes.
    #[test]
    fn derivative_is_shift_independent() {
        let mut state = 0x2468_ace0u32;
        let (shift, coefficients) = shifted_random::<Gf16>(&mut state, 13, 16);
        let row_len = Gf16::BYTES;
        let mut coefficient_rows = vec![0u8; 16 * row_len];
        for (row, &coefficient) in coefficients.iter().enumerate() {
            Gf16::encode(
                &mut coefficient_rows[row * row_len..][..row_len],
                coefficient,
            );
        }
        let shifted = bit_shifted_plan::<Gf16>(16, shift, &mut state);
        let plain = TransformPlan::<Gf16>::new(16);
        let mut shifted_rows = vec![0u8; coefficient_rows.len()];
        let mut plain_rows = vec![0u8; coefficient_rows.len()];
        shifted.derivative_into_bytes(&mut shifted_rows, row_len, &coefficient_rows);
        plain.derivative_into_bytes(&mut plain_rows, row_len, &coefficient_rows);
        assert_eq!(shifted_rows, plain_rows);
    }

    // ------------------------------------------------------------------
    // Padded binary canonicalization and derivative schedule regressions
    // ------------------------------------------------------------------

    type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;

    /// OR the padding bits above `F::DEGREE` into every lane.
    fn dirty_padded<F: FieldBuffer>(canonical: &[u8]) -> Vec<u8> {
        assert!(F::DEGREE < F::STORAGE_BITS);
        let mask = ((1u64 << (F::STORAGE_BITS - F::DEGREE)) - 1) << F::DEGREE;
        let mut dirty = canonical.to_vec();
        for lane in dirty.chunks_exact_mut(F::BYTES) {
            for (byte, slot) in lane.iter_mut().enumerate() {
                *slot |= u8::try_from(mask >> (8 * byte)).unwrap_or(0);
            }
        }
        dirty
    }

    fn packed_lanes<F: FieldBuffer>(values: &[Elem<F>], lanes: usize) -> Vec<u8> {
        let row_len = lanes * F::BYTES;
        let mut rows = vec![0u8; values.len() * row_len];
        for (row, &value) in rows.chunks_exact_mut(row_len).zip(values) {
            for lane in row.chunks_exact_mut(F::BYTES) {
                F::encode(lane, value);
            }
        }
        rows
    }

    #[test]
    fn derivative_schedules_canonicalize_padded_lanes() {
        fn check<F: BinaryField + FieldBuffer>(state: &mut u32) {
            let size = 8;
            let lanes = 3;
            let row_len = lanes * F::BYTES;
            let plan = TransformPlan::<F>::new(size);
            let coefficients = random_elements::<F>(state, size);

            let mut expected_elements = vec![Elem::<F>::ZERO; size];
            plan.derivative_into(&mut expected_elements, &coefficients);
            let expected = packed_lanes::<F>(&expected_elements, lanes);
            let coefficient_rows = dirty_padded::<F>(&packed_lanes::<F>(&coefficients, lanes));

            let mut sweep = vec![0xA5u8; size * row_len];
            plan.derivative_into_bytes_sweep(&mut sweep, row_len, &coefficient_rows);
            assert_eq!(sweep, expected, "sweep diverged for {}", F::NAME);

            let mut gather = vec![0xA5u8; size * row_len];
            plan.derivative_into_bytes_gather(&mut gather, row_len, &coefficient_rows);
            assert_eq!(gather, expected, "gather diverged for {}", F::NAME);

            let mut overwrite = vec![0xA5u8; size * row_len];
            plan.derivative_into_bytes_overwrite(&mut overwrite, row_len, &coefficient_rows);
            assert_eq!(overwrite, expected, "overwrite diverged for {}", F::NAME);
        }
        type Gf12 = FiniteField<2, 12, Polynomial<0x1009>>;
        check::<Gf4>(&mut 0x5eed_1234);
        check::<Gf12>(&mut 0x5eed_5678);
    }

    /// The Cantor basis makes every derivative factor zero or one, so the
    /// augmented derivative must run the plain-XOR fast path over canonical
    /// padded lanes.
    #[cfg(feature = "std")]
    #[test]
    fn augmented_derivative_trivial_factors_canonicalize_padded_lanes() {
        type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;
        for size in [2usize, 4, 8] {
            let basis = crate::basis::cantor_basis::<Gf4>().unwrap();
            let log = size.ilog2() as usize;
            let plan = TransformPlan::<Gf4>::with_basis(size, &basis.elements()[..log]).unwrap();
            assert!(plan.derivative_factors_trivial);
            for lanes in [1usize, 3] {
                let row_len = lanes * Gf4::BYTES;
                let values = random_elements::<Gf4>(&mut 0x5a5a_5a5a, size);
                let canonical = packed_lanes::<Gf4>(&values, lanes);
                let dirty = dirty_padded::<Gf4>(&canonical);
                let mut reference = canonical;
                plan.derivative_plus_identity_bytes(&mut reference, row_len);
                let mut augmented = dirty;
                plan.derivative_plus_identity_bytes(&mut augmented, row_len);
                assert_eq!(augmented, reference, "size {size} lanes {lanes}");
            }
        }
    }

    /// Every derivative dispatch path must equal element-domain arithmetic at
    /// row lengths on both sides of the schedule crossovers.
    #[test]
    fn fan_paar_derivative_dispatch_matches_element_domain() {
        use fgf::binary::FanPaar8 as FanPaar8Spec;

        type FanPaar8 = FiniteField<2, 8, Extension<FanPaar8Spec, 2>>;
        let size = 8;
        let plan = TransformPlan::<FanPaar8>::new(size);
        let coefficients = random_elements::<FanPaar8>(&mut 0x0dd_ba11, size);
        let mut expected_elements = vec![Elem::<FanPaar8>::ZERO; size];
        plan.derivative_into(&mut expected_elements, &coefficients);

        for row_len in [64, DERIVATIVE_OVERWRITE_ROW_MIN, DERIVATIVE_GATHER_ROW_MIN] {
            let lanes = row_len / FanPaar8::BYTES;
            let coefficient_rows = packed_lanes::<FanPaar8>(&coefficients, lanes);
            let expected = packed_lanes::<FanPaar8>(&expected_elements, lanes);
            let mut derivative = vec![0xA5u8; size * row_len];
            plan.derivative_into_bytes(&mut derivative, row_len, &coefficient_rows);
            assert_eq!(
                derivative, expected,
                "derivative diverged at row_len {row_len}"
            );
        }
    }
}
