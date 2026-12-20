# Benchmarks

Public API performance and matched competitor comparisons for `butterfly-fft`
2.0.0, one page per transform family. Every result cell reports **Tiger Lake /
Golden Cove**. Units live in the column headers, `-` marks an unavailable
measurement (Golden Cove was offline for this campaign), and **bold** marks
the winning value in each row of a competitor comparison table.

| Transforms | Page | Campaign | Competitors |
| --- | --- | --- | --- |
| `NttPlan` over `Goldilocks`, `QuadMersenne31` | [Multiplicative NTT](benchmarks/ntt.md) | `ntt`, `ntt_competitor` | FastECC |
| `TransformPlan` over `FiniteField<2, 16, Extension<Rijndael16, 2>>`, `FiniteField<2, 8, Polynomial<AES>>` | [Additive transforms](benchmarks/additive.md) | `raw_afft` | Leopard-RS 1.x, nanors, additive-fft-reed-solomon |

## Hosts

The hosts are separate machines, not interchangeable measurement controls.
Golden Cove was unavailable when this 2.0.0 campaign ran; its column is
retained as `-` so future measurements slot into the same layout.

| Setting | Value |
| --- | --- |
| CPU | Intel Core i5-1135G7 (Tiger Lake) / Intel Core i7-12700K (Golden Cove) |
| OS | Arch Linux, Linux 7.2.7-arch1-1 / Arch Linux |
| Isolated CPU | 3 / 8 |
| Governor | `performance` / `performance` |
| Resolved backends | `additive = v4x`, `fgf = v4x` (binary and prime) / `additive = v3_gfni_crypto`, `fgf = v3_gfni_crypto` |

> **2.1.0 refresh:** Selected `ntt` (`construct/plan/{1024,65536}` and
> `execute/forward`) and `raw_afft` (`gf16` `p{32,128,512}`, `gf8`
> `p{32,64,128}`) rows were re-measured on both Intel Core i5-1135G7 (`v4x`)
> and Intel Core i7-12700K (`v3_gfni_crypto`) with `fgf` 4.5.0 / Rust 1.100.1
> under `etale-bench` (`setarch -R`, pinned core). Rows not re-measured in that
> pass retain their 2.0.0 values and are marked accordingly on each page.

## Method

| Setting | Value |
| --- | --- |
| Source | `butterfly-fft` 2.0.0 (`v2.0.0`, `d8b516f`) |
| Toolchain | Rust 1.98.1; GCC and G++ 16.2.1 for native competitors |
| Dependencies | `fgf` 4.1.0, `simdispatch` 0.2.0, `archmage` 0.9.29 |
| Build | Self suite `--all-features`; competitor harness `benchmarks/afft` with `butterfly-fft/simd512,internals` and `fgf/std` |
| Execution | `SCHED_IDLE` (`chrt -i 0`) pinned to isolated CPU 3 (`taskset -c 3`); `RAYON_NUM_THREADS=1` |
| Sampling | Every cell is the Criterion median of one pinned run. Self NTT uses 20 samples, 1 s warm-up, 2 s measurement; competitor groups use 20 samples, 1 s warm-up, and 3 s measurement. |
| Competitor protocol | Arms interleave within each harness process and are validated against their own output contract before timing |
| Setup | Plans, scratch, input generation, and native pointer tables are built outside timed regions. Inputs are deterministic and buffers are warm. |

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
export ETALE_CORE=<cpu> RAYON_NUM_THREADS=1
cargo test --all-features --test backend -- --nocapture
chrt -i 0 taskset -c "$ETALE_CORE" cargo bench --all-features --bench ntt -- \
    --warm-up-time 1 --measurement-time 2 --sample-size 20
cd benchmarks/afft
chrt -i 0 taskset -c "$ETALE_CORE" env BUTTERFLY_FFT_BENCH_MAX_BYTES=67108864 \
    cargo bench --bench raw_afft -- "^(gf16/(full_forward|full_inverse|derivative|derivative_plus_identity)/|gf8/(full_forward|full_inverse)/)"
chrt -i 0 taskset -c "$ETALE_CORE" cargo bench --bench ntt_competitor
```
