//! Same-field multiplicative-NTT comparison: `butterfly-fft`'s prepared
//! `NttPlan` against FastECC's MFA NTT, both over GF(0xFFF00001).
//!
//! Both arms transform 32-bit lanes of the same prime field. Every geometry
//! is validated against the peer arm exactly, forward and inverse
//! independently, with a reset before each operation.
//!
//! The native adapter contract is `FastEccNttBuffer::{new, set_input,
//! forward_into, inverse_normalized_into}`: `set_input` copies the fixture
//! and resets the native logical pointers, and the `_into` calls materialize
//! the logical natural-order output in a preallocated native-endian `u32`
//! slice, the inverse scaling fused with the output write. This file holds
//! no unsafe.
//!
//! Both arms use the same `Instant::now`/`elapsed` pair per operation.
//! Timing excludes the input reset. The result is black-boxed before
//! stopping the timer; fixture conversion and oracle checks are untimed.
//!
//! `BUTTERFLY_FFT_BENCH_FASTECC_FIRST=1` reverses the two arms'
//! registration order at every geometry, so an external manager can sweep
//! ABBAAB session orders without a branch inside the timed loop.
//!
//! Run one smoke pass with `-- --test`.

use std::env;
use std::hint::black_box;
use std::time::{Duration, Instant};

use butterfly_fft::ntt::{NttPlan, NttScratch};
use butterfly_fft_bench::FastEccNttBuffer;
use criterion::{Criterion, Throughput, criterion_group, criterion_main};
use fgf::{Elem, FieldBuffer, FiniteField, backend_for};

const SIZES: [usize; 6] = [64, 256, 1024, 4096, 16384, 65536];
const LANES: [usize; 4] = [1, 4, 16, 32];

/// FastECC's default prime field, the modulus both arms serve.
const MODULUS: u64 = 0xFFF0_0001;

/// The same prime field, width asserted at construction.
type F = FiniteField<MODULUS, 1>;

/// Fixed-seed LCG word, for the deterministic fixture.
fn next_word(state: &mut u64) -> u32 {
    *state = state
        .wrapping_mul(6_364_136_223_846_793_005)
        .wrapping_add(1_442_695_040_888_963_407);
    let word = (*state >> 32) as u32;
    // Canonical: every lane is a residue of the characteristic.
    word % (MODULUS as u32)
}

/// One canonical pseudo-random fixture shared verbatim by both arms, with
/// the leading lanes replaced by field-boundary values.
fn fixture(count: usize) -> Vec<u32> {
    let mut values = Vec::with_capacity(count);
    let mut state = 0x243F_6A88_85A3_08D3;
    while values.len() < count {
        values.push(next_word(&mut state));
    }
    values[0] = 0;
    values[1] = 1;
    values[2] = 2;
    values[3] = (MODULUS - 1) as u32;
    values
}

/// The fixture packed little endian into the byte rows `butterfly-fft`
/// reads and writes: lane `l` of row `p` starts at offset
/// `p * row_len + 4 * l`.
fn fixture_bytes(values: &[u32]) -> Vec<u8> {
    values
        .iter()
        .flat_map(|value| value.to_le_bytes())
        .collect()
}

/// The butterfly arm's byte rows read back as native `u32` lanes.
fn to_lanes(bytes: &[u8]) -> Vec<u32> {
    bytes
        .as_chunks::<4>()
        .0
        .iter()
        .map(|lane| u32::from_le_bytes(*lane))
        .collect()
}

/// Validate both arms at one geometry, each direction against the peer
/// independently, with a reset before each operation. Runs entirely before
/// any timing.
fn validate(
    plan: &NttPlan<F>,
    scratch: &mut NttScratch,
    row_len: usize,
    input_bytes: &[u8],
    input_lanes: &[u32],
    native_out: &mut [u32],
) {
    let points = input_bytes.len() / row_len;

    // Forward: butterfly first, then FastECC from a reset, exactly equal.
    let mut rows = input_bytes.to_vec();
    plan.forward_bytes_scratch(&mut rows, row_len, scratch);
    let butterfly_forward = to_lanes(&rows);

    let mut fastecc = FastEccNttBuffer::new(points, row_len / 4, 0x243F_6A88);
    fastecc.set_input(input_lanes);
    fastecc.forward_into(native_out);
    assert_eq!(
        native_out,
        &butterfly_forward[..],
        "forward outputs diverged at {points} points"
    );

    // Inverse: the same fixture, reset before each, normalized on both
    // sides, exactly equal.
    let mut rows = input_bytes.to_vec();
    plan.inverse_bytes_scratch(&mut rows, row_len, scratch);
    let butterfly_inverse = to_lanes(&rows);

    fastecc.set_input(input_lanes);
    fastecc.inverse_normalized_into(native_out);
    assert_eq!(
        native_out,
        &butterfly_inverse[..],
        "inverse outputs diverged at {points} points"
    );
}

fn comparison(criterion: &mut Criterion) {
    assert_eq!(
        <F as FieldBuffer>::BYTES,
        4,
        "the compared field packs 32-bit lanes"
    );
    eprintln!(
        "ntt_same_field: resolved fgf::backend_for::<F>() = {}",
        backend_for::<F>().name()
    );

    let fastecc_first =
        env::var("BUTTERFLY_FFT_BENCH_FASTECC_FIRST").is_ok_and(|value| value == "1");

    for &points in SIZES.iter() {
        for &lanes in LANES.iter() {
            let row_len = lanes * 4;

            // Plan, scratch, fixtures, and native output live outside every
            // timed region and are reused across the whole geometry.
            let root = Elem::<F>::from_raw(19).pow(((MODULUS - 1) / points as u64) as u128);
            let plan = NttPlan::<F>::with_root(points, root)
                .expect("19 generates GF(0xFFF00001), so the point-count root is primitive");
            let mut scratch = plan.scratch(row_len);
            let input_lanes = fixture(points * lanes);
            let input_bytes = fixture_bytes(&input_lanes);
            let mut native_out = vec![0u32; points * lanes];

            validate(
                &plan,
                &mut scratch,
                row_len,
                &input_bytes,
                &input_lanes,
                &mut native_out,
            );
            let mut rows = vec![0u8; points * row_len];
            let mut fastecc = FastEccNttBuffer::new(points, lanes, 0x243F_6A88);

            let case = format!("p{points}_l{lanes}");
            for direction in ["forward", "inverse"] {
                let mut group = criterion.benchmark_group(format!("ntt_same_field/{direction}"));
                group.throughput(Throughput::Elements((points * lanes) as u64));
                group.sample_size(20);
                group.warm_up_time(Duration::from_secs(1));
                group.measurement_time(Duration::from_secs(3));

                let bench_butterfly = |bencher: &mut criterion::Bencher| {
                    bencher.iter_custom(|iters| {
                        let mut total = Duration::ZERO;
                        for _ in 0..iters {
                            // Untimed reset to the reusable working buffer.
                            rows.copy_from_slice(black_box(&input_bytes));
                            let start = Instant::now();
                            if direction == "forward" {
                                plan.forward_bytes_scratch(
                                    black_box(&mut rows),
                                    row_len,
                                    black_box(&mut scratch),
                                );
                            } else {
                                plan.inverse_bytes_scratch(
                                    black_box(&mut rows),
                                    row_len,
                                    black_box(&mut scratch),
                                );
                            }
                            black_box(&rows);
                            total += start.elapsed();
                        }
                        total
                    });
                };
                let bench_fastecc = |bencher: &mut criterion::Bencher| {
                    bencher.iter_custom(|iters| {
                        let mut total = Duration::ZERO;
                        for _ in 0..iters {
                            // Untimed reset: copy the fixture and reset the
                            // native logical pointers.
                            fastecc.set_input(black_box(&input_lanes));
                            let start = Instant::now();
                            if direction == "forward" {
                                fastecc.forward_into(black_box(&mut native_out));
                            } else {
                                fastecc.inverse_normalized_into(black_box(&mut native_out));
                            }
                            black_box(&native_out);
                            total += start.elapsed();
                        }
                        total
                    });
                };

                if fastecc_first {
                    group.bench_function(format!("fastecc/{case}"), bench_fastecc);
                    group.bench_function(format!("butterfly-fft/{case}"), bench_butterfly);
                } else {
                    group.bench_function(format!("butterfly-fft/{case}"), bench_butterfly);
                    group.bench_function(format!("fastecc/{case}"), bench_fastecc);
                }
                group.finish();
            }
        }
    }
}

criterion_group!(benches, comparison);
criterion_main!(benches);
