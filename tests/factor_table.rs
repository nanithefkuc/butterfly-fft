//! The `internals` surface: factor-table inspection and the tuning-only
//! derivative schedules, checked against the public derivative as oracle.
//!
//! Every tuning entry point returns `()` and panics on invalid geometry, so
//! the rejection checks use `catch_unwind` and assert the operation-specific
//! message fragment (S2).

mod common;

use std::panic::{AssertUnwindSafe, catch_unwind};

use butterfly_fft::basis::{CantorBasis, OrderedBasis};
use butterfly_fft::internals::{self, FactorTable};
use butterfly_fft::ntt::{NttPlan, NttScratch};
use butterfly_fft::transform::TransformPlan;
use common::assert_panic_contains;
use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::{Extension, QuadMersenne31};
use fgf::{FieldBuffer, FiniteField};

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

type Schedule<F> = fn(&mut [u8], usize, &TransformPlan<F>, &[u8]);
type NttSchedule = fn(&mut [u8], usize, &NttPlan<QuadMersenne31>, &mut NttScratch);

/// Deterministic per-test element stream, as in the crate's other suites.
struct Rng(u64);
impl Rng {
    fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    fn bytes(&mut self, len: usize) -> Vec<u8> {
        (0..len).map(|_| self.next_u64().to_le_bytes()[1]).collect()
    }
}

/// Run `body`, which must panic with a message containing `fragment` (S2).
/// Buffer preservation stays with the caller: after this returns, compare
/// the buffer `body` actually mutated against its pristine contents.
fn assert_panics(fragment: &str, body: impl FnOnce()) {
    let panic = catch_unwind(AssertUnwindSafe(body));
    let payload = panic.expect_err("operation must panic on invalid geometry");
    assert_panic_contains(&payload, fragment);
}

#[test]
fn factor_table_surface_is_read_only() {
    let plan = TransformPlan::<Gf16>::new(64);
    let table: &FactorTable<Gf16> = internals::plan_table(&plan);
    assert_eq!(table.factors().len(), plan.size());
    assert_eq!(table.derivative_factors().len(), plan.log_size());
}

/// Every tuning schedule must agree with the production derivative, whose
/// crossover selection picks among these very schedules.
#[test]
fn tuning_derivative_schedules_match_production() {
    fn check<F: fgf::binary::BinaryField + FieldBuffer>(
        plan: &TransformPlan<F>,
        row_len: usize,
        rng: &mut Rng,
    ) {
        let schedules: [Schedule<F>; 3] = [
            internals::derivative_into_bytes_sweep::<F>,
            internals::derivative_into_bytes_gather::<F>,
            internals::derivative_into_bytes_overwrite::<F>,
        ];
        let coefficients = rng.bytes(plan.size() * row_len);
        let mut expected = vec![0u8; coefficients.len()];
        plan.derivative_into_bytes(&mut expected, row_len, &coefficients);

        for schedule in schedules {
            // A garbage preset catches missing initialization.
            let mut actual = vec![0xA5u8; coefficients.len()];
            schedule(&mut actual, row_len, plan, &coefficients);
            assert_eq!(
                actual,
                expected,
                "schedule diverged for {} at size {} row length {row_len}",
                F::NAME,
                plan.size()
            );
        }
    }

    let mut rng = Rng(0x0123_4567_89ab_cdef);
    for (size, row_len) in [(16usize, 2usize), (64, 8), (256, 3 * 2)] {
        check(&TransformPlan::<Gf16>::new(size), row_len, &mut rng);
    }
    for (size, row_len) in [(1usize, 1usize), (16, 1), (64, 33), (16, 1024)] {
        check(&TransformPlan::<Gf8B>::new(size), row_len, &mut rng);
    }
    let cantor = CantorBasis::<Gf16>::build().unwrap();
    for (size, row_len) in [(16usize, 2usize), (64, 6)] {
        let log_size = size.trailing_zeros() as usize;
        let plan = TransformPlan::<Gf16>::with_basis(size, &cantor.prefix(log_size)).unwrap();
        check(&plan, row_len, &mut rng);
    }
}

/// The tuning entry points validate geometry exactly like the public form:
/// they panic, name the operation, and leave the destination untouched.
#[test]
fn tuning_schedules_reject_bad_geometry() {
    let plan = TransformPlan::<Gf8B>::new(16);
    let coefficients = vec![0x3cu8; 16];
    let pristine = vec![0xa5u8; 15];
    let schedules: [Schedule<Gf8B>; 3] = [
        internals::derivative_into_bytes_sweep::<Gf8B>,
        internals::derivative_into_bytes_gather::<Gf8B>,
        internals::derivative_into_bytes_overwrite::<Gf8B>,
    ];
    for schedule in schedules {
        let mut destination = pristine.clone();
        assert_panics("TransformPlan::derivative_into_bytes", || {
            schedule(&mut destination, 1, &plan, &coefficients)
        });
        assert_eq!(destination, pristine, "destination mutated");
    }
}

/// Every NTT tuning schedule must agree with the public forward transform,
/// whose selector picks between these very schedules.
#[test]
fn tuning_ntt_schedules_match_production() {
    let mut rng = Rng(0x4552_7f4a_9e37_79b9);
    for (size, lanes) in [(16usize, 1usize), (64, 4), (256, 3)] {
        let row_len = lanes * <QuadMersenne31 as FieldBuffer>::BYTES;
        let plan = NttPlan::<QuadMersenne31>::new(size);
        let mut scratch: NttScratch = plan.scratch(row_len);
        let rows = rng.bytes(size * row_len);

        let mut expected = rows.clone();
        plan.forward_bytes_scratch(&mut expected, row_len, &mut scratch);
        for schedule in [
            internals::ntt_forward_fused::<QuadMersenne31>,
            internals::ntt_forward_packed::<QuadMersenne31>,
            internals::ntt_forward_batched::<QuadMersenne31>,
        ] {
            // A garbage preset catches missing initialization.
            let mut actual = vec![0xA5u8; rows.len()];
            actual.copy_from_slice(&rows);
            schedule(&mut actual, row_len, &plan, &mut scratch);
            assert_eq!(
                actual, expected,
                "schedule diverged at size {size} lanes {lanes}"
            );
        }
    }
}

/// The NTT tuning entry points validate geometry exactly like the public
/// form: they panic, name the operation, and leave the rows buffer
/// untouched. Scratch-region preservation under rejection is asserted
/// against the scratch regions themselves in the crate-local suite.
#[test]
fn tuning_ntt_schedules_reject_bad_geometry() {
    let plan = NttPlan::<QuadMersenne31>::new(16);
    let pristine = vec![0xa5u8; 15 * 8];
    let schedules: [(NttSchedule, &str); 3] = [
        (
            internals::ntt_forward_fused::<QuadMersenne31>,
            "NttPlan::forward_fused",
        ),
        (
            internals::ntt_forward_packed::<QuadMersenne31>,
            "NttPlan::forward_packed",
        ),
        (
            internals::ntt_forward_batched::<QuadMersenne31>,
            "NttPlan::forward_batched",
        ),
    ];
    for (schedule, fragment) in schedules {
        let mut rows = pristine.clone();
        // A fresh workspace per rejection: no schedule carries state over,
        // and none may survive the rejected call itself.
        let mut scratch = plan.scratch(8);
        assert_panics(fragment, || schedule(&mut rows, 8, &plan, &mut scratch));
        assert_eq!(rows, pristine, "rows mutated");
    }
}
