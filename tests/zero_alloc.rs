//! Execution must allocate nothing.
//!
//! Plans own every table they need; forward, inverse and derivative walk them
//! in place. This is a hard contract for codec hot paths, so it is checked
//! with a counting global allocator rather than by inspection.

mod common;

use std::alloc::{GlobalAlloc, Layout, System};
use std::cell::Cell;

use butterfly_fft::basis::{
    conversion_scratch_elements, evaluate_bytes_scratch, interpolate_bytes_scratch,
    monomial_to_novel_bytes_scratch, monomial_to_novel_scratch, novel_to_monomial_bytes_scratch,
    novel_to_monomial_scratch,
};
use butterfly_fft::transform::TransformPlan;
use common::{Gf8B, Gf16};
use fgf::{Elem, FieldBuffer, FiniteField, HasGenerator, binary::Polynomial};

type Gf4 = FiniteField<2, 4, Polynomial<0x13>>;

/// A global allocator that counts calls to `alloc` on the current thread.
struct CountingAllocator;

thread_local! {
    // Per-thread tally: libtest runs each `#[test]` on its own worker thread,
    // so a process-global counter would also see the harness thread's
    // allocations and flake. A const initializer keeps this off the lazy-init
    // path, so touching it inside the allocator hook never re-enters `alloc`.
    static ALLOCATIONS: Cell<usize> = const { Cell::new(0) };
}

/// The current thread's allocation tally since process start.
fn alloc_count() -> usize {
    ALLOCATIONS.with(Cell::get)
}

// SAFETY:
// ALLOCATION CONTRACT
// SINCE: allocation and deallocation forward unchanged layouts and pointers to
//        `System`, and the default zeroed/reallocation methods use those hooks.
// THUS: returned storage and its release obey the `GlobalAlloc` contract.
// THREAD SAFETY
// SINCE: the counter is thread-local and `System` supports concurrent calls.
// THUS: allocator calls do not race on shared mutable state.
// UNWINDING
// SINCE: the const `Cell` has no destructor, `try_with` handles unavailable TLS,
//        and the counter uses wrapping arithmetic.
// THUS: bookkeeping cannot unwind from an allocator callback.
#[allow(unsafe_code)]
unsafe impl GlobalAlloc for CountingAllocator {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        let _ = ALLOCATIONS.try_with(|n| n.set(n.get().wrapping_add(1)));
        // SAFETY:
        // ALLOCATION CONTRACT
        // SINCE: the `GlobalAlloc::alloc` caller supplies a nonzero valid layout.
        // THUS: forwarding that layout satisfies `System.alloc`'s requirements.
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        // SAFETY:
        // MEMORY VALIDITY
        // SINCE: the `GlobalAlloc::dealloc` caller supplies a live pointer returned
        //        by this allocator, whose storage comes exclusively from `System`.
        // THUS: `System.dealloc` receives a pointer it owns and may release.
        // ALIGNMENT
        // SINCE: the caller supplies the original allocation layout unchanged.
        // THUS: the size and alignment match the allocation being released.
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static GLOBAL: CountingAllocator = CountingAllocator;

/// Run `body` with allocation counting armed, returning the count.
fn count_allocations(body: impl FnOnce()) -> usize {
    ALLOCATIONS.with(|n| n.set(0));
    body();
    alloc_count()
}

fn check_field<F: fgf::binary::BinaryField + FieldBuffer>(log_size: usize, row_len: usize) {
    let plan = TransformPlan::<F>::new(1 << log_size);
    let mut rows = vec![0x5Au8; plan.size() * row_len];
    let mut dst_rows = vec![0u8; rows.len()];
    let mut slice_bufs: Vec<Vec<u8>> = (0..plan.size()).map(|_| vec![0x5Au8; row_len]).collect();
    let src_slice_bufs: Vec<Vec<u8>> = (0..plan.size()).map(|_| vec![0x3Cu8; row_len]).collect();
    let src_slice_refs: Vec<&[u8]> = src_slice_bufs.iter().map(Vec::as_slice).collect();
    let mut derivative = vec![0u8; rows.len()];
    let mut values = vec![Elem::<F>::default(); plan.size()];
    let mut element_derivative = vec![Elem::<F>::default(); plan.size()];
    let mut conversion_scratch =
        vec![Elem::<F>::default(); conversion_scratch_elements(plan.size())];
    let mut conversion_byte_scratch = vec![0u8; conversion_scratch_elements(plan.size()) * row_len];

    // Warm the process-wide backend detection and any lazy state before
    // arming, so what is measured is the transform itself.
    plan.forward_bytes(&mut rows, row_len);
    plan.inverse_bytes(&mut rows, row_len);
    novel_to_monomial_scratch(&mut values, &plan, &mut conversion_scratch);
    monomial_to_novel_scratch(&mut values, &plan, &mut conversion_scratch);
    novel_to_monomial_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_byte_scratch);
    monomial_to_novel_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_byte_scratch);
    evaluate_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_byte_scratch);

    let mut slice_refs: Vec<&mut [u8]> = slice_bufs.iter_mut().map(Vec::as_mut_slice).collect();

    let allocations = count_allocations(|| {
        plan.forward_bytes(&mut rows, row_len);
        plan.inverse_bytes(&mut rows, row_len);
        plan.forward_bytes_into(&mut dst_rows, &rows, row_len);
        plan.inverse_bytes_into(&mut dst_rows, &rows, row_len);
        plan.forward_byte_slices(&mut slice_refs);
        plan.inverse_byte_slices(&mut slice_refs);
        plan.forward_byte_slices_into(&mut slice_refs, &src_slice_refs);
        plan.inverse_byte_slices_into(&mut slice_refs, &src_slice_refs);
        plan.forward_byte_slices_range(&mut slice_refs, 0..plan.size().min(3));
        plan.derivative_into_bytes(&mut derivative, row_len, &rows);
        plan.derivative_plus_identity_bytes(&mut derivative, row_len);
        plan.forward(&mut values);
        plan.inverse(&mut values);
        plan.derivative_into(&mut element_derivative, &values);
        novel_to_monomial_scratch(&mut values, &plan, &mut conversion_scratch);
        monomial_to_novel_scratch(&mut values, &plan, &mut conversion_scratch);
        novel_to_monomial_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_byte_scratch);
        monomial_to_novel_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_byte_scratch);
        evaluate_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_byte_scratch);
    });

    assert_eq!(
        allocations,
        0,
        "{} log_size {log_size} allocated during execution",
        F::NAME
    );
}

fn check_ntt<F: FieldBuffer + HasGenerator>(size: usize, lanes: usize) {
    let plan = butterfly_fft::ntt::NttPlan::<F>::new(size);
    let rooted = butterfly_fft::ntt::NttPlan::<F>::with_root(size, plan.root())
        .expect("the generator-derived root is primitive");
    let row_len = lanes * F::BYTES;
    let mut rows = vec![0x5Au8; size * row_len];
    let mut scratch = plan.scratch(row_len);
    let mut rooted_scratch = rooted.scratch(row_len);
    // Warm backend resolution and the plan's lazy state.
    plan.forward_bytes_scratch(&mut rows, row_len, &mut scratch);

    let allocations = count_allocations(|| {
        plan.forward_bytes_scratch(&mut rows, row_len, &mut scratch);
        plan.inverse_bytes_scratch(&mut rows, row_len, &mut scratch);
        rooted.forward_bytes_scratch(&mut rows, row_len, &mut rooted_scratch);
        rooted.inverse_bytes_scratch(&mut rows, row_len, &mut rooted_scratch);
    });

    assert_eq!(
        allocations,
        0,
        "{} NTT size {size} lanes {lanes} allocated during execution",
        F::NAME
    );
}

fn check_restricted<F: fgf::binary::BinaryField + FieldBuffer>(size: usize, row_len: usize) {
    let plan = TransformPlan::<F>::new(size);
    let active = size / 2 + 1;
    let mut coefficients = vec![0x5au8; size * row_len];
    coefficients[active * row_len..].fill(0);
    let mut evaluations = coefficients.clone();
    plan.forward_bytes(&mut evaluations, row_len);
    let mut rows = coefficients.clone();
    let mut half_rows = coefficients[..size / 2 * row_len].to_vec();
    let mut inverse_scratch =
        vec![0u8; plan.inverse_bytes_truncated_scratch_rows(active) * row_len];
    let mut conversion_scratch = vec![0u8; conversion_scratch_elements(size) * row_len];
    interpolate_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_scratch);
    let selected = [0, size / 2, size - 1];

    let allocations = count_allocations(|| {
        plan.forward_bytes_selected(&mut rows, row_len, &selected);
        rows.copy_from_slice(&coefficients);
        plan.forward_bytes_range(&mut rows, row_len, 1..size - 1);
        rows.copy_from_slice(&coefficients);
        plan.forward_bytes_truncated_range(&mut rows, row_len, active, 1..size);
        plan.forward_bytes_high_coset_range(&mut half_rows, row_len, 0..size / 2);
        rows.copy_from_slice(&evaluations);
        plan.inverse_bytes_truncated_scratch(&mut rows, row_len, active, &mut inverse_scratch);
        rows.copy_from_slice(&evaluations);
        interpolate_bytes_scratch(&mut rows, row_len, &plan, &mut conversion_scratch);
    });
    assert_eq!(allocations, 0, "{} restricted execution allocated", F::NAME);
}

/// One test per binary: the thread-local tally is reset per measured section,
/// but the checks run in order so the global allocator hook never observes a
/// concurrently measured thread from this binary.
#[test]
fn execution_allocates_nothing() {
    check_restricted::<Gf16>(8, 6);
    check_restricted::<Gf8B>(8, 33);
    check_field::<Gf16>(10, 64);
    check_field::<Gf16>(3, 1_024);
    check_field::<Gf16>(1, 2);
    check_field::<Gf8B>(8, 33);
    check_field::<Gf8B>(3, 65_536);
    check_field::<Gf8B>(0, 1);
    check_field::<Gf4>(4, 9);
    check_field::<Gf4>(2, 8_192);
    check_ntt::<fgf::prime::Goldilocks>(64, 1);
    check_ntt::<fgf::prime::Goldilocks>(64, 16);
    check_ntt::<fgf::prime::Goldilocks>(1024, 16);
    check_ntt::<fgf::prime::Goldilocks>(16384, 1);
    check_ntt::<fgf::extension::QuadMersenne31>(64, 4);
}
