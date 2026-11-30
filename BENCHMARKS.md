# Benchmarks

Public API performance and matched competitor comparisons for `butterfly-fft`,
one page per transform family. Each cell reports **Tiger Lake / Golden Cove**.
Units live in the column headers, `-` marks an unavailable measurement, and
**bold** marks the highest displayed throughput in each competitor row.

| Transforms | Page | Campaign | Competitors |
| --- | --- | --- | --- |
| `NttPlan` over `Goldilocks`, `QuadMersenne31`, and `FiniteField<0xFFF0_0001, 1>` | [Multiplicative NTT](benchmarks/ntt.md) | `ntt`, `ntt_competitor`, `ntt_same_field` | FastECC |
| `TransformPlan` over `FiniteField<2, 16, Extension<Rijndael16, 2>>`, `FiniteField<2, 8, Polynomial<AES>>` | [Additive transforms](benchmarks/additive.md) | `raw_afft` | Leopard-RS 1.x, nanors, additive-fft-reed-solomon |

## Hosts

The hosts are separate machines, not interchangeable measurement controls.
The release campaign and the wide-row pairs report Tiger Lake measurements.

| Setting | Value |
| --- | --- |
| CPU | Intel Core i5-1135G7 (Tiger Lake) / Intel Core i7-12700K (Golden Cove) |
| OS | Arch Linux, Linux 7.2.7-arch1-1 / - |
| Isolated CPU | 3 / 8 |
| Governor | `performance` / - |
| Resolved backends | `additive = v3_gfni_crypto`, `fgf = v4x` (binary and prime) / - |

## Method

| Setting | Value |
| --- | --- |
| Source | `butterfly-fft` 2.0.0 (`v2.0.0`, `d8b516f`) |
| Toolchain | Rust 1.98.1; GCC and G++ 16.2.1 for native competitors |
| Dependencies | `fgf` 4.1.0, `simdispatch` 0.2.0, `archmage` 0.9.29 |
| Build | Self suite `--all-features`; competitor harness `benchmarks/afft` with `butterfly-fft/simd512,internals` and `fgf/std` |
| Execution | `SCHED_IDLE` (`chrt -i 0`) pinned to isolated CPU 3 (`taskset -c 3`); `RAYON_NUM_THREADS=1` |
| Sampling | Release rows use the Criterion median of one pinned run. Self NTT uses 20 samples, 1 s warm-up, 2 s measurement; competitor groups use 20 samples, 1 s warm-up, and 3 s measurement. |
| Competitor protocol | Arms run in registration order within each harness process. Each arm is validated against its own output contract before timing. |
| Setup | Plans, scratch, input generation, and native pointer tables are built outside timed regions. Inputs are deterministic and buffers are warm. |

The additive harness excludes destruction of owned input buffers and native
row-pointer tables from the timed region. The released additive measurements
predate that correction.

**Wide-row pairs.** Rows tagged `A` and `B` use the same host, compiler,
dependency pins, and harness for each transform family. `A` uses the transform
source at `40ccbf4`; `B` uses the transform source accompanying the comparison
rows. Both additive arms apply the harness correction at `136a336`. Isolated
CPU and scheduling settings match the hosts table. Standalone Criterion
processes run in `ABBAAB` order with `--quick`. Each cell uses the median of
the three per-process Criterion time medians converted to throughput.
The unchanged comparator arms and narrow rows run with each build.
See [#23](https://github.com/nanithefkuc/butterfly-fft/issues/23).

| Paired NTT setting | Value |
| --- | --- |
| Packed row threshold | 128 bytes |
| Product region cap | 64 KiB for both packed and lane-tiled runs |
| FastECC control throughput (B/A) | 0.950–1.016 |

| Paired AFFT setting | Value |
| --- | --- |
| Minimum AES GFNI codelet quarter span | 256 bytes |
| Wide AVX-512 control throughput (B/A) | 0.980–1.101 |
| Wide GF(2^8) LUT control throughput (B/A) | 0.998–1.006 |

**Same-field NTT.** The Rust arm uses the transform source at `f4d87d5`;
the native arm uses the pinned FastECC AVX2 build. Both receive identical
canonical residue rows and the same root of unity. Resetting input and row
pointers is untimed. Natural-order contiguous output, including
normalization for inverse, is timed. The Rust arm uses a prepared plan and
scratch; FastECC retains the setup performed by its native transform entry.
Each cell uses the median of six per-process Criterion time medians
converted to throughput. Arm registration order is balanced across runs.
The per-operation timer is identical for both arms.

| Same-field NTT control | Value |
| --- | --- |
| FastECC throughput, V4x panel / V3 panel (min / median / max) | 0.977 / 1.000 / 1.070 |

## Number format

Values are reported to three significant figures without rounding integer
parts. In every competitor comparison table, the winning value (highest
throughput) for each row is **bold**.

## Named competitors

| Library | License | Pin | Role |
| --- | --- | --- | --- |
| Leopard-RS 1.x | BSD-3-Clause | `catid/leopard` @ `6e5725ebdf9da4370b0bcc4f70fa8eb66f4e6198` | GF(2^16) FF16 transform and derivative, C++, AVX2 build |
| nanors | MIT | `sleepybishop/nanors` @ `593cba13a3db85bcaa9570c61c3aa50cfdd64ccd` | GF(2^16) additive FFT, C, AVX-512 GFNI build on Tiger Lake |
| additive-fft-reed-solomon | Apache-2.0 | `vkomenda/additive-fft-reed-solomon` @ `f1bcc91102b74f860c93dcf0b75887ff85755564` | GF(2^8) LUT and AVX-512 GFNI additive FFT, Rust |
| FastECC | Apache-2.0 | `Bulat-Ziganshin/FastECC` @ `b8ca7db6bf5556185c96009b161e8aec82af734e` | GF(0xFFF00001) MFA NTT, C++, AVX2 build without OpenMP |

All four are dev-only and built inside the unpublished `benchmarks/afft`
package.

## Reproduction

Run every campaign on each host's isolated CPU from the crate root:

```sh
export FEC_GOLDEN_CORE=<cpu> RAYON_NUM_THREADS=1
cargo test --all-features --test backend -- --nocapture
chrt -i 0 taskset -c "$FEC_GOLDEN_CORE" cargo bench --all-features --bench ntt -- \
    --warm-up-time 1 --measurement-time 2 --sample-size 20
cd benchmarks/afft
chrt -i 0 taskset -c "$FEC_GOLDEN_CORE" env BUTTERFLY_FFT_BENCH_MAX_BYTES=67108864 \
    cargo bench --bench raw_afft -- "^(gf16/(full_forward|full_inverse|derivative|derivative_plus_identity)/|gf8/(full_forward|full_inverse)/)"
chrt -i 0 taskset -c "$FEC_GOLDEN_CORE" cargo bench --bench ntt_competitor
```

For the paired rows, build `raw_afft` and `ntt_competitor` with
`cargo bench --locked --bench <name> --no-run` from `benchmarks/afft` in each
tree. Run each resulting executable directly so compilation does not fall in
the run order:

```sh
export FEC_GOLDEN_CORE=3 RAYON_NUM_THREADS=1
export BUTTERFLY_FFT_BENCH_MAX_BYTES=67108864
unset SIMD_BACKEND
chrt -i 0 taskset -c "$FEC_GOLDEN_CORE" \
    "$bench_executable" --bench --quick --noplot "$case_filter"
```

Give each process a separate `CARGO_TARGET_DIR` and read `median.point_estimate`
from its Criterion `new/estimates.json` results. Filter by transform family,
direction, and the geometries listed in the paired rows.

For the same-field NTT rows, build `ntt_same_field` with
`cargo bench --locked --bench ntt_same_field --no-run` in `benchmarks/afft`.
Run the executable directly as above, with `'^ntt_same_field/'` as the
filter. For each tier, use `BUTTERFLY_FFT_BENCH_FASTECC_FIRST` in the order
`0, 1, 1, 0, 0, 1`; set `SIMD_BACKEND=v3` for the AVX2 comparison and
`SIMD_BACKEND=v4x` for the host-best Rust comparison. Record the printed
residue backend and use a separate Criterion output directory for each run.
