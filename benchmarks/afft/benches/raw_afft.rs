//! Raw AFFT control measurements across butterfly-fft and the pinned comparison panel.
//!
//! The timed closures contain only transform work. Input restoration where
//! required, allocation, initialization, and semantic checks happen outside
//! timing; data-independent derivative operations reuse persistent buffers.
//!
//! Run one smoke case:
//!
//! `cargo bench --manifest-path benchmarks/afft/Cargo.toml --bench raw_afft -- p32_r64 --test`
//!
//! Limit the full matrix by setting `BUTTERFLY_FFT_BENCH_MAX_BYTES` to the
//! largest payload buffer permitted per case. The default is 256 MiB.

use std::env;
use std::hint::black_box;
use std::time::Duration;

use additive_fft_reed_solomon::Gf2p8_11d;
use additive_fft_reed_solomon::kernel::Kernel;
use additive_fft_reed_solomon::kernel::gfni_kernel::GfniKernel;
use additive_fft_reed_solomon::kernel::lut_kernel::LutKernel;
use additive_fft_reed_solomon::poly_11d_lut::CantorBasisLut11d;
use butterfly_fft::backend as butterfly_fft_backend;
use butterfly_fft::basis::cantor_basis;
use butterfly_fft::internals;
use butterfly_fft::transform::TransformPlan;
use butterfly_fft_bench::{LeopardBuffer, NanorsBuffer, leopard_backend, nanors_backend};
use criterion::{BatchSize, BenchmarkId, Criterion, Throughput, criterion_group, criterion_main};
use fgf::FiniteField;
use fgf::binary::{AES, Polynomial, Rijndael16};
use fgf::extension::Extension;

type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

const GF16_POINT_COUNTS: &[usize] = &[32, 128, 512, 2_048, 8_192, 32_768];
const GF8_POINT_COUNTS: &[usize] = &[32, 64, 128, 256];
const ROW_LENGTHS: &[usize] = &[64, 1_024, 65_536];
const PACKET_GF8_POINT_COUNTS: &[usize] = &[64, 256];
const PACKET_GF16_POINT_COUNTS: &[usize] = &[128, 512, 2_048];
const PACKET_ROW_LENGTHS: &[usize] = &[1_024, 1_344, 1_400, 1_408];
const DEFAULT_MAX_BYTES: usize = 256 * 1024 * 1024;

#[derive(Clone, Copy)]
struct Case {
    points: usize,
    row_len: usize,
    bytes: usize,
}

impl Case {
    fn id(self) -> String {
        format!("p{}_r{}", self.points, self.row_len)
    }
}

fn max_bytes() -> usize {
    env::var("BUTTERFLY_FFT_BENCH_MAX_BYTES")
        .ok()
        .map(|value| {
            value
                .parse::<usize>()
                .expect("BUTTERFLY_FFT_BENCH_MAX_BYTES must be a byte count")
        })
        .unwrap_or(DEFAULT_MAX_BYTES)
}

fn cases_for(point_counts: &[usize], row_lengths: &[usize]) -> Vec<Case> {
    let max_bytes = max_bytes();
    point_counts
        .iter()
        .flat_map(|&points| {
            row_lengths.iter().filter_map(move |&row_len| {
                let bytes = points.checked_mul(row_len)?;
                (bytes <= max_bytes).then_some(Case {
                    points,
                    row_len,
                    bytes,
                })
            })
        })
        .collect()
}

fn cases(point_counts: &[usize]) -> Vec<Case> {
    cases_for(point_counts, ROW_LENGTHS)
}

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

fn configure_group(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    bytes: usize,
) {
    group.throughput(Throughput::Bytes(bytes as u64));
    group.sample_size(20);
    group.warm_up_time(Duration::from_secs(1));
    group.measurement_time(Duration::from_secs(3));
}

fn raw_gf16(c: &mut Criterion) {
    // Cantor basis, like leopard's FF16 and the GF8 panel: its unit
    // derivative factors are what make the head-to-head meaningful.
    let butterfly_fft_name = format!("butterfly-fft-cantor-{}", butterfly_fft_backend().name());
    let leopard_name = format!("leopard-{}", leopard_backend());
    let nanors_name = format!("nanors-{}", nanors_backend());
    let cantor16 = cantor_basis::<Gf16>().expect("GF16 Cantor basis");

    for case in cases(GF16_POINT_COUNTS) {
        let log_points = case.points.ilog2() as usize;
        let butterfly_fft =
            TransformPlan::<Gf16>::with_basis(case.points, &cantor16.elements()[..log_points])
                .expect("valid butterfly-fft GF16 Cantor plan");
        let input = input_bytes(case.bytes);

        let mut butterfly_fft_forward = input.clone();
        butterfly_fft.forward_bytes(&mut butterfly_fft_forward, case.row_len);

        let mut butterfly_fft_roundtrip = butterfly_fft_forward.clone();
        butterfly_fft.inverse_bytes(&mut butterfly_fft_roundtrip, case.row_len);
        assert_eq!(
            butterfly_fft_roundtrip,
            input,
            "butterfly-fft round trip for {}",
            case.id()
        );

        let mut leopard_roundtrip = LeopardBuffer::new(input.clone(), case.points);
        leopard_roundtrip.forward();
        leopard_roundtrip.inverse();
        assert_eq!(
            leopard_roundtrip.as_bytes(),
            input,
            "Leopard round trip for {}",
            case.id()
        );

        let mut nanors_roundtrip = NanorsBuffer::new(input.clone(), case.points);
        nanors_roundtrip.forward();
        nanors_roundtrip.inverse();
        assert_eq!(
            nanors_roundtrip.as_bytes(),
            input,
            "nanors round trip for {}",
            case.id()
        );

        let mut leopard_zero = LeopardBuffer::new(vec![0; case.bytes], case.points);
        leopard_zero.derivative_plus_identity();
        assert!(
            leopard_zero.as_bytes().iter().all(|&byte| byte == 0),
            "Leopard zero augmented derivative for {}",
            case.id()
        );

        let case_id = case.id();
        let mut forward = c.benchmark_group("gf16/full_forward");
        configure_group(&mut forward, case.bytes);
        forward.bench_with_input(
            BenchmarkId::new(&butterfly_fft_name, &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || input.clone(),
                    |mut rows| {
                        butterfly_fft.forward_bytes(black_box(&mut rows), case.row_len);
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        forward.bench_with_input(
            BenchmarkId::new(&leopard_name, &case_id),
            &case,
            |b, _case| {
                b.iter_batched(
                    || LeopardBuffer::new(input.clone(), case.points),
                    |mut rows| {
                        black_box(&mut rows).forward();
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        forward.bench_with_input(
            BenchmarkId::new(&nanors_name, &case_id),
            &case,
            |b, _case| {
                b.iter_batched(
                    || NanorsBuffer::new(input.clone(), case.points),
                    |mut rows| {
                        black_box(&mut rows).forward();
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        forward.finish();

        let mut inverse = c.benchmark_group("gf16/full_inverse");
        configure_group(&mut inverse, case.bytes);
        inverse.bench_with_input(
            BenchmarkId::new(&butterfly_fft_name, &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || input.clone(),
                    |mut rows| {
                        butterfly_fft.inverse_bytes(black_box(&mut rows), case.row_len);
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        inverse.bench_with_input(
            BenchmarkId::new(&leopard_name, &case_id),
            &case,
            |b, _case| {
                b.iter_batched(
                    || LeopardBuffer::new(input.clone(), case.points),
                    |mut rows| {
                        black_box(&mut rows).inverse();
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        inverse.bench_with_input(
            BenchmarkId::new(&nanors_name, &case_id),
            &case,
            |b, _case| {
                b.iter_batched(
                    || NanorsBuffer::new(input.clone(), case.points),
                    |mut rows| {
                        black_box(&mut rows).inverse();
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        inverse.finish();

        let mut derivative = c.benchmark_group("gf16/derivative");
        configure_group(&mut derivative, case.bytes);
        let mut butterfly_fft_derivative = vec![0; case.bytes];
        derivative.bench_with_input(
            BenchmarkId::new(&butterfly_fft_name, &case_id),
            &case,
            |b, case| {
                b.iter(|| {
                    butterfly_fft.derivative_into_bytes(
                        black_box(&mut butterfly_fft_derivative),
                        case.row_len,
                        black_box(&input),
                    );
                    black_box(&butterfly_fft_derivative);
                });
            },
        );
        let leopard_coefficients = LeopardBuffer::new(input.clone(), case.points);
        let mut leopard_derivative = LeopardBuffer::new(vec![0; case.bytes], case.points);
        derivative.bench_with_input(
            BenchmarkId::new(&leopard_name, &case_id),
            &case,
            |b, _case| {
                b.iter(|| {
                    black_box(&mut leopard_derivative)
                        .derivative_exact(black_box(&leopard_coefficients));
                    black_box(&leopard_derivative);
                });
            },
        );
        derivative.finish();

        let mut strategies = c.benchmark_group("gf16/derivative_strategy");
        configure_group(&mut strategies, case.bytes);
        let mut sweep_output = vec![0; case.bytes];
        strategies.bench_with_input(BenchmarkId::new("sweep", &case_id), &case, |b, case| {
            b.iter(|| {
                internals::derivative_into_bytes_sweep(
                    black_box(&mut sweep_output),
                    case.row_len,
                    &butterfly_fft,
                    black_box(&input),
                );
            });
        });
        let mut gather_output = vec![0; case.bytes];
        strategies.bench_with_input(BenchmarkId::new("gather", &case_id), &case, |b, case| {
            b.iter(|| {
                internals::derivative_into_bytes_gather(
                    black_box(&mut gather_output),
                    case.row_len,
                    &butterfly_fft,
                    black_box(&input),
                );
            });
        });
        let mut overwrite_output = vec![0; case.bytes];
        strategies.bench_with_input(BenchmarkId::new("overwrite", &case_id), &case, |b, case| {
            b.iter(|| {
                internals::derivative_into_bytes_overwrite(
                    black_box(&mut overwrite_output),
                    case.row_len,
                    &butterfly_fft,
                    black_box(&input),
                );
            });
        });
        strategies.finish();

        let mut augmented = c.benchmark_group("gf16/derivative_plus_identity");
        configure_group(&mut augmented, case.bytes);
        let mut butterfly_fft_augmented = input.clone();
        butterfly_fft.derivative_plus_identity_bytes(&mut butterfly_fft_augmented, case.row_len);
        butterfly_fft.derivative_plus_identity_bytes(&mut butterfly_fft_augmented, case.row_len);
        assert_eq!(butterfly_fft_augmented, input);
        augmented.bench_with_input(
            BenchmarkId::new(&butterfly_fft_name, &case_id),
            &case,
            |b, case| {
                // In characteristic two D^2 = 0, so (I + D)^2 = I. Repeated
                // execution alternates between two valid, equally sized states
                // without setup allocation or asymmetric cache warming.
                b.iter(|| {
                    butterfly_fft.derivative_plus_identity_bytes(
                        black_box(&mut butterfly_fft_augmented),
                        case.row_len,
                    );
                    black_box(&butterfly_fft_augmented);
                });
            },
        );
        let mut leopard_augmented = LeopardBuffer::new(input.clone(), case.points);
        leopard_augmented.derivative_plus_identity();
        leopard_augmented.derivative_plus_identity();
        assert_eq!(leopard_augmented.as_bytes(), input);
        augmented.bench_with_input(
            BenchmarkId::new(&leopard_name, &case_id),
            &case,
            |b, _case| {
                b.iter(|| {
                    black_box(&mut leopard_augmented).derivative_plus_identity();
                    black_box(&leopard_augmented);
                });
            },
        );
        augmented.finish();
    }
}

fn additive_gfni_supported() -> bool {
    std::arch::is_x86_feature_detected!("avx512f")
        && std::arch::is_x86_feature_detected!("avx512bw")
        && std::arch::is_x86_feature_detected!("gfni")
}

fn raw_gf8(c: &mut Criterion) {
    let butterfly_fft_name = format!("butterfly-fft-cantor-{}", butterfly_fft_backend().name());
    let butterfly_fft_basis = cantor_basis::<Gf8B>().expect("GF8 Cantor basis");
    let additive_basis = CantorBasisLut11d;
    let has_additive_gfni = additive_gfni_supported();

    for case in cases(GF8_POINT_COUNTS) {
        let log_points = case.points.trailing_zeros() as u8;
        let butterfly_fft = TransformPlan::<Gf8B>::with_basis(
            case.points,
            &butterfly_fft_basis.elements()[..log_points as usize],
        )
        .expect("valid butterfly-fft Cantor plan");
        let input = input_bytes(case.bytes);
        let additive_input: Vec<Gf2p8_11d> = input.iter().copied().map(Gf2p8_11d::from).collect();
        let zero = Gf2p8_11d::from(0);

        let mut butterfly_fft_roundtrip = input.clone();
        butterfly_fft.forward_bytes(&mut butterfly_fft_roundtrip, case.row_len);
        butterfly_fft.inverse_bytes(&mut butterfly_fft_roundtrip, case.row_len);
        assert_eq!(
            butterfly_fft_roundtrip,
            input,
            "butterfly-fft GF8 round trip for {}",
            case.id()
        );

        let mut lut_roundtrip = additive_input.clone();
        LutKernel::<Gf2p8_11d>::fft_sharded(
            &additive_basis,
            &mut lut_roundtrip,
            case.row_len,
            log_points,
            zero,
        );
        LutKernel::<Gf2p8_11d>::ifft_sharded(
            &additive_basis,
            &mut lut_roundtrip,
            case.row_len,
            log_points,
            zero,
        );
        assert_eq!(
            lut_roundtrip,
            additive_input,
            "additive LUT round trip for {}",
            case.id()
        );

        if has_additive_gfni {
            let mut gfni_roundtrip = additive_input.clone();
            GfniKernel::<Gf2p8_11d>::fft_sharded(
                &additive_basis,
                &mut gfni_roundtrip,
                case.row_len,
                log_points,
                zero,
            );
            GfniKernel::<Gf2p8_11d>::ifft_sharded(
                &additive_basis,
                &mut gfni_roundtrip,
                case.row_len,
                log_points,
                zero,
            );
            assert_eq!(
                gfni_roundtrip,
                additive_input,
                "additive GFNI round trip for {}",
                case.id()
            );
        }

        let case_id = case.id();
        let mut forward = c.benchmark_group("gf8/full_forward");
        configure_group(&mut forward, case.bytes);
        forward.bench_with_input(
            BenchmarkId::new(&butterfly_fft_name, &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || input.clone(),
                    |mut rows| {
                        butterfly_fft.forward_bytes(black_box(&mut rows), case.row_len);
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        forward.bench_with_input(
            BenchmarkId::new("additive-lut", &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || additive_input.clone(),
                    |mut rows| {
                        LutKernel::<Gf2p8_11d>::fft_sharded(
                            &additive_basis,
                            black_box(&mut rows),
                            case.row_len,
                            log_points,
                            zero,
                        );
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        if has_additive_gfni {
            forward.bench_with_input(
                BenchmarkId::new("additive-avx512-gfni", &case_id),
                &case,
                |b, case| {
                    b.iter_batched(
                        || additive_input.clone(),
                        |mut rows| {
                            GfniKernel::<Gf2p8_11d>::fft_sharded(
                                &additive_basis,
                                black_box(&mut rows),
                                case.row_len,
                                log_points,
                                zero,
                            );
                            black_box(rows);
                        },
                        BatchSize::LargeInput,
                    );
                },
            );
        }
        forward.finish();

        let mut inverse = c.benchmark_group("gf8/full_inverse");
        configure_group(&mut inverse, case.bytes);
        inverse.bench_with_input(
            BenchmarkId::new(&butterfly_fft_name, &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || input.clone(),
                    |mut rows| {
                        butterfly_fft.inverse_bytes(black_box(&mut rows), case.row_len);
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        inverse.bench_with_input(
            BenchmarkId::new("additive-lut", &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || additive_input.clone(),
                    |mut rows| {
                        LutKernel::<Gf2p8_11d>::ifft_sharded(
                            &additive_basis,
                            black_box(&mut rows),
                            case.row_len,
                            log_points,
                            zero,
                        );
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        if has_additive_gfni {
            inverse.bench_with_input(
                BenchmarkId::new("additive-avx512-gfni", &case_id),
                &case,
                |b, case| {
                    b.iter_batched(
                        || additive_input.clone(),
                        |mut rows| {
                            GfniKernel::<Gf2p8_11d>::ifft_sharded(
                                &additive_basis,
                                black_box(&mut rows),
                                case.row_len,
                                log_points,
                                zero,
                            );
                            black_box(rows);
                        },
                        BatchSize::LargeInput,
                    );
                },
            );
        }
        inverse.finish();

        let mut strategies = c.benchmark_group("gf8/derivative_strategy");
        configure_group(&mut strategies, case.bytes);
        let mut sweep_output = vec![0; case.bytes];
        strategies.bench_with_input(BenchmarkId::new("sweep", &case_id), &case, |b, case| {
            b.iter(|| {
                internals::derivative_into_bytes_sweep(
                    black_box(&mut sweep_output),
                    case.row_len,
                    &butterfly_fft,
                    black_box(&input),
                );
            });
        });
        let mut gather_output = vec![0; case.bytes];
        strategies.bench_with_input(BenchmarkId::new("gather", &case_id), &case, |b, case| {
            b.iter(|| {
                internals::derivative_into_bytes_gather(
                    black_box(&mut gather_output),
                    case.row_len,
                    &butterfly_fft,
                    black_box(&input),
                );
            });
        });
        let mut overwrite_output = vec![0; case.bytes];
        strategies.bench_with_input(BenchmarkId::new("overwrite", &case_id), &case, |b, case| {
            b.iter(|| {
                internals::derivative_into_bytes_overwrite(
                    black_box(&mut overwrite_output),
                    case.row_len,
                    &butterfly_fft,
                    black_box(&input),
                );
            });
        });
        strategies.finish();
    }
}

fn slice_rows(input: &[u8], row_len: usize) -> Vec<Vec<u8>> {
    input
        .chunks_exact(row_len)
        .map(|row| row.to_vec())
        .collect()
}

fn bench_slice_transform<F: fgf::binary::BinaryField + fgf::FieldBuffer, const N: usize>(
    group: &mut criterion::BenchmarkGroup<'_, criterion::measurement::WallTime>,
    id: &BenchmarkId,
    case: &Case,
    plan: &TransformPlan<F>,
    input: &[u8],
    inverse: bool,
) {
    debug_assert_eq!(case.points, N);
    group.bench_with_input(id.clone(), case, |b, _case| {
        b.iter_batched(
            || slice_rows(input, case.row_len),
            |mut rows| {
                let mut iter = rows.iter_mut();
                let mut refs: [&mut [u8]; N] =
                    std::array::from_fn(|_| iter.next().expect("row").as_mut_slice());
                if inverse {
                    plan.inverse_byte_slices(black_box(&mut refs));
                } else {
                    plan.forward_byte_slices(black_box(&mut refs));
                }
                black_box(rows);
            },
            BatchSize::LargeInput,
        );
    });
}

fn raw_packet_tails_field<F: fgf::binary::BinaryField + fgf::FieldBuffer>(
    c: &mut Criterion,
    field_tag: &str,
    point_counts: &[usize],
    basis_elements: &[fgf::Elem<F>],
    leopard_name: Option<&str>,
) {
    let backend_name = butterfly_fft_backend().name();
    let contig_name = format!("butterfly-fft-cantor-{backend_name}");
    let slice_name = format!("butterfly-fft-cantor-{backend_name}-slices");
    let fwd_group = format!("packet_tail/{field_tag}/full_forward");
    let inv_group = format!("packet_tail/{field_tag}/full_inverse");

    for case in cases_for(point_counts, PACKET_ROW_LENGTHS) {
        let log_points = case.points.ilog2() as usize;
        let plan = TransformPlan::<F>::with_basis(case.points, &basis_elements[..log_points])
            .expect("valid butterfly-fft packet-tail Cantor plan");
        let input = input_bytes(case.bytes);

        let mut rt = input.clone();
        plan.forward_bytes(&mut rt, case.row_len);
        plan.inverse_bytes(&mut rt, case.row_len);
        assert_eq!(rt, input, "butterfly-fft round trip for {}", case.id());

        let mut srt = slice_rows(&input, case.row_len);
        {
            let mut refs: Vec<&mut [u8]> = srt.iter_mut().map(Vec::as_mut_slice).collect();
            plan.forward_byte_slices(&mut refs);
            plan.inverse_byte_slices(&mut refs);
        }
        assert!(
            srt.iter().flatten().copied().eq(input.iter().copied()),
            "butterfly-fft slice round trip for {}",
            case.id()
        );

        let use_leopard = leopard_name.is_some() && case.row_len.is_multiple_of(64);
        if use_leopard {
            let mut leopard_rt = LeopardBuffer::new(input.clone(), case.points);
            leopard_rt.forward();
            leopard_rt.inverse();
            assert_eq!(
                leopard_rt.as_bytes(),
                input,
                "Leopard round trip for {}",
                case.id()
            );
        }

        let case_id = case.id();
        let slice_id = BenchmarkId::new(&slice_name, &case_id);
        let mut forward = c.benchmark_group(&fwd_group);
        configure_group(&mut forward, case.bytes);
        forward.bench_with_input(
            BenchmarkId::new(&contig_name, &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || input.clone(),
                    |mut rows| {
                        plan.forward_bytes(black_box(&mut rows), case.row_len);
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        match case.points {
            64 => {
                bench_slice_transform::<F, 64>(&mut forward, &slice_id, &case, &plan, &input, false)
            }
            128 => bench_slice_transform::<F, 128>(
                &mut forward,
                &slice_id,
                &case,
                &plan,
                &input,
                false,
            ),
            256 => bench_slice_transform::<F, 256>(
                &mut forward,
                &slice_id,
                &case,
                &plan,
                &input,
                false,
            ),
            512 => bench_slice_transform::<F, 512>(
                &mut forward,
                &slice_id,
                &case,
                &plan,
                &input,
                false,
            ),
            2_048 => bench_slice_transform::<F, 2_048>(
                &mut forward,
                &slice_id,
                &case,
                &plan,
                &input,
                false,
            ),
            other => panic!("unexpected packet-tail point count {other}"),
        }
        if let (true, Some(name)) = (use_leopard, leopard_name) {
            forward.bench_with_input(BenchmarkId::new(name, &case_id), &case, |b, _case| {
                b.iter_batched(
                    || LeopardBuffer::new(input.clone(), case.points),
                    |mut rows| {
                        black_box(&mut rows).forward();
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            });
        }
        forward.finish();

        let mut inverse = c.benchmark_group(&inv_group);
        configure_group(&mut inverse, case.bytes);
        inverse.bench_with_input(
            BenchmarkId::new(&contig_name, &case_id),
            &case,
            |b, case| {
                b.iter_batched(
                    || input.clone(),
                    |mut rows| {
                        plan.inverse_bytes(black_box(&mut rows), case.row_len);
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            },
        );
        match case.points {
            64 => {
                bench_slice_transform::<F, 64>(&mut inverse, &slice_id, &case, &plan, &input, true)
            }
            128 => {
                bench_slice_transform::<F, 128>(&mut inverse, &slice_id, &case, &plan, &input, true)
            }
            256 => {
                bench_slice_transform::<F, 256>(&mut inverse, &slice_id, &case, &plan, &input, true)
            }
            512 => {
                bench_slice_transform::<F, 512>(&mut inverse, &slice_id, &case, &plan, &input, true)
            }
            2_048 => bench_slice_transform::<F, 2_048>(
                &mut inverse,
                &slice_id,
                &case,
                &plan,
                &input,
                true,
            ),
            other => panic!("unexpected packet-tail point count {other}"),
        }
        if let (true, Some(name)) = (use_leopard, leopard_name) {
            inverse.bench_with_input(BenchmarkId::new(name, &case_id), &case, |b, _case| {
                b.iter_batched(
                    || LeopardBuffer::new(input.clone(), case.points),
                    |mut rows| {
                        black_box(&mut rows).inverse();
                        black_box(rows);
                    },
                    BatchSize::LargeInput,
                );
            });
        }
        inverse.finish();
    }
}

fn raw_packet_tails(c: &mut Criterion) {
    let cantor8 = cantor_basis::<Gf8B>().expect("GF8 Cantor basis");
    raw_packet_tails_field::<Gf8B>(c, "gf8", PACKET_GF8_POINT_COUNTS, cantor8.elements(), None);

    let cantor16 = cantor_basis::<Gf16>().expect("GF16 Cantor basis");
    let leopard_name = format!("leopard-{}", leopard_backend());
    raw_packet_tails_field::<Gf16>(
        c,
        "gf16",
        PACKET_GF16_POINT_COUNTS,
        cantor16.elements(),
        Some(&leopard_name),
    );
}

criterion_group!(benches, raw_gf16, raw_gf8, raw_packet_tails);
criterion_main!(benches);
