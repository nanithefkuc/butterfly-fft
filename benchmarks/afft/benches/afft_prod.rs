//! Production additive-transform measurement for the column-blocked A/B.
//!
//! Measures `forward_bytes`/`inverse_bytes` over the long-row geometries on
//! the Cantor basis, matching the `raw_afft` grid. This bench depends only on
//! `butterfly-fft`, so the same source builds against the pristine base and
//! the candidate for a same-session paired A/B.
//!
//! Run: `cargo bench --bench afft_prod` (add `-- --test` for a smoke pass).

use std::hint::black_box;
use std::time::Duration;

use butterfly_fft::basis::cantor_basis;
use butterfly_fft::transform::TransformPlan;
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput};
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::FiniteField;

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

/// (points, row_len) cells: the A/B grid plus the L1-resident control.
const CELLS: &[(usize, usize)] = &[
    (32, 65_536),
    (64, 65_536),
    (128, 65_536),
    (256, 65_536),
    (32, 1_024),
];

fn input_bytes(len: usize) -> Vec<u8> {
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    (0..len)
        .map(|_| {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state as u8
        })
        .collect()
}

fn cantor_plan(points: usize) -> TransformPlan<Gf16> {
    let log = points.ilog2() as usize;
    let elements = cantor_basis::<Gf16>()
        .expect("Cantor basis for Gf16")
        .elements()
        .to_vec();
    TransformPlan::<Gf16>::with_basis(points, &elements[..log]).expect("valid Cantor plan")
}

fn main() {
    let mut criterion = Criterion::default().configure_from_args();
    let mut group = criterion.benchmark_group("gf16/blocked_production");
    group.sample_size(20);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
    for &(points, row_len) in CELLS {
        let plan = cantor_plan(points);
        let bytes = points * row_len;
        group.throughput(Throughput::Bytes(bytes as u64));
        let input = input_bytes(bytes);
        let id = format!("p{}_r{}", points, row_len);
        group.bench_with_input(BenchmarkId::new("forward", &id), &input, |b, input| {
            b.iter_batched(
                || input.clone(),
                |mut rows| {
                    plan.forward_bytes(black_box(&mut rows), row_len);
                    black_box(rows)
                },
                BatchSize::LargeInput,
            );
        });
        group.bench_with_input(BenchmarkId::new("inverse", &id), &input, |b, input| {
            b.iter_batched(
                || input.clone(),
                |mut rows| {
                    plan.inverse_bytes(black_box(&mut rows), row_len);
                    black_box(rows)
                },
                BatchSize::LargeInput,
            );
        });
    }
    group.finish();
    criterion.final_summary();
}