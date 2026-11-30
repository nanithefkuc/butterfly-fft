# Additive Transform Benchmarks

Matched-payload competitor comparisons for `TransformPlan` using the Cantor
basis (`raw_afft`, capped at 64 MiB per case). Logical payload is
`points × row_len`. Every cell reports **Tiger Lake / Golden Cove** (`-`
where Golden Cove was unavailable), and **bold** marks the winning value in
each row. See [BENCHMARKS.md](../BENCHMARKS.md) for host details, build
flags, and reproduction commands.

On Tiger Lake (`zbox`), `butterfly-fft` runs `v3_gfni_crypto` (256-bit GFNI)
for butterflies and `fgf` `v4x` (AVX-512) for `fgf::ops` calls; `nanors`
builds with `avx512-gfni`; `additive-fft-reed-solomon` runs both its LUT
and AVX-512 GFNI kernels; Leopard-RS 1.x runs its AVX2 build.

## GF(2^16) forward and inverse (`FiniteField<2, 16, Extension<Rijndael16, 2>>`)

### Forward

| Case | `butterfly-fft` (GiB/s) | nanors (GiB/s) | Leopard (GiB/s) |
| --- | ---: | ---: | ---: |
| `p32_r64` | **4.95** / - | 0.582 / - | 4.56 / - |
| `p32_r1024` | 11.9 / - | **13.1** / - | 10.1 / - |
| `p32_r65536` | 9.37 / - | 7.23 / - | **9.62** / - |
| `p128_r64` | **4.29** / - | 0.372 / - | 3.25 / - |
| `p128_r1024` | **8.20** / - | 7.35 / - | 6.36 / - |
| `p128_r65536` | **3.87** / - | 3.46 / - | **3.87** / - |
| `p512_r64` | **3.67** / - | 0.275 / - | 2.40 / - |
| `p512_r1024` | **5.78** / - | 5.29 / - | 4.49 / - |
| `p512_r65536` | **1.98** / - | 1.59 / - | 1.85 / - |
| `p2048_r64` | **3.13** / - | 0.216 / - | 1.86 / - |
| `p2048_r1024` | 4.02 / - | **4.07** / - | 3.10 / - |
| `p8192_r64` | **2.59** / - | 0.177 / - | 1.29 / - |
| `p8192_r1024` | **2.46** / - | 2.24 / - | 1.70 / - |
| `p32768_r64` | **2.18** / - | 0.149 / - | 0.774 / - |
| `p32768_r1024` | **1.54** / - | 1.21 / - | 1.03 / - |

### Inverse

| Case | `butterfly-fft` (GiB/s) | nanors (GiB/s) | Leopard (GiB/s) |
| --- | ---: | ---: | ---: |
| `p32_r64` | **5.00** / - | 0.559 / - | 4.54 / - |
| `p32_r1024` | 14.3 / - | **14.4** / - | 9.33 / - |
| `p32_r65536` | **9.46** / - | 8.85 / - | 8.08 / - |
| `p128_r64` | **4.43** / - | 0.353 / - | 3.16 / - |
| `p128_r1024` | **8.59** / - | 7.22 / - | 5.71 / - |
| `p128_r65536` | **4.25** / - | 3.15 / - | 3.94 / - |
| `p512_r64` | **3.82** / - | 0.263 / - | 2.38 / - |
| `p512_r1024` | **5.80** / - | 5.25 / - | 4.26 / - |
| `p512_r65536` | **2.26** / - | 1.48 / - | 1.87 / - |
| `p2048_r64` | **3.12** / - | 0.203 / - | 1.80 / - |
| `p2048_r1024` | **4.11** / - | 4.02 / - | 2.85 / - |
| `p8192_r64` | **2.60** / - | 0.171 / - | 1.30 / - |
| `p8192_r1024` | **2.66** / - | 2.13 / - | 1.63 / - |
| `p32768_r64` | **2.24** / - | 0.142 / - | 0.753 / - |
| `p32768_r1024` | **1.73** / - | 1.23 / - | 0.990 / - |

## GF(2^16) formal derivative family

- `derivative_into_bytes` computes the exact out-of-place formal derivative
  `D(c)`; Leopard's exact arm subtracts the input copy from its native
  in-place sweep.
- `derivative_plus_identity_bytes` computes the augmented in-place form
  `c + D(c)`, matching Leopard's native sweep directly.

### Exact derivative (`D(c)`)

| Case | `butterfly-fft` (GiB/s) | Leopard (GiB/s) |
| --- | ---: | ---: |
| `p32_r64` | **5.76** / - | 4.66 / - |
| `p32_r1024` | **15.7** / - | 9.44 / - |
| `p32_r65536` | **8.97** / - | 4.64 / - |
| `p128_r64` | **5.60** / - | 4.00 / - |
| `p128_r1024` | **10.9** / - | 7.11 / - |
| `p128_r65536` | **6.07** / - | 2.49 / - |
| `p512_r64` | **4.98** / - | 2.59 / - |
| `p512_r1024` | **6.91** / - | 6.19 / - |
| `p512_r65536` | **3.86** / - | 1.53 / - |
| `p2048_r64` | **4.08** / - | 2.29 / - |
| `p2048_r1024` | **4.01** / - | 3.25 / - |
| `p8192_r64` | **2.74** / - | 1.99 / - |
| `p8192_r1024` | **2.30** / - | 2.03 / - |
| `p32768_r64` | **2.96** / - | 1.93 / - |
| `p32768_r1024` | **1.86** / - | 1.25 / - |

### Augmented derivative (`c + D(c)`)

| Case | `butterfly-fft` (GiB/s) | Leopard (GiB/s) |
| --- | ---: | ---: |
| `p32_r64` | 6.72 / - | **7.52** / - |
| `p32_r1024` | **34.2** / - | 16.8 / - |
| `p32_r65536` | **12.1** / - | 8.36 / - |
| `p128_r64` | **6.07** / - | 5.53 / - |
| `p128_r1024` | **16.7** / - | 10.1 / - |
| `p128_r65536` | **7.00** / - | 6.12 / - |
| `p512_r64` | **5.76** / - | 4.54 / - |
| `p512_r1024` | **12.4** / - | 7.32 / - |
| `p512_r65536` | **2.88** / - | 2.64 / - |
| `p2048_r64` | **4.78** / - | 4.12 / - |
| `p2048_r1024` | **7.79** / - | 6.77 / - |
| `p8192_r64` | **4.27** / - | 3.46 / - |
| `p8192_r1024` | **5.17** / - | 4.33 / - |
| `p32768_r64` | **3.57** / - | 2.92 / - |
| `p32768_r1024` | **2.54** / - | 2.12 / - |

## GF(2^8) forward and inverse (`FiniteField<2, 8, Polynomial<AES>>`)

Compared against `additive-fft-reed-solomon` (over `GF(2^8)` with polynomial
`0x11D`), running both its portable LUT kernel and its AVX-512 GFNI kernel.

### Forward

| Case | `butterfly-fft` (GiB/s) | additive-fft-rs AVX-512 GFNI (GiB/s) | additive-fft-rs LUT (GiB/s) |
| --- | ---: | ---: | ---: |
| `p32_r64` | 5.91 / - | **7.23** / - | 0.721 / - |
| `p32_r1024` | 13.0 / - | **14.8** / - | 0.796 / - |
| `p32_r65536` | 8.27 / - | **9.22** / - | 0.799 / - |
| `p64_r64` | 5.60 / - | **5.77** / - | 0.549 / - |
| `p64_r1024` | 10.8 / - | **12.0** / - | 0.607 / - |
| `p64_r65536` | 6.45 / - | **6.88** / - | 0.610 / - |
| `p128_r64` | **5.25** / - | 4.38 / - | 0.451 / - |
| `p128_r1024` | 9.04 / - | **9.56** / - | 0.492 / - |
| `p128_r65536` | 3.59 / - | **3.78** / - | 0.477 / - |
| `p256_r64` | **4.91** / - | 3.94 / - | 0.385 / - |
| `p256_r1024` | 7.08 / - | **8.08** / - | 0.413 / - |
| `p256_r65536` | 2.61 / - | **2.73** / - | 0.400 / - |

### Inverse

| Case | `butterfly-fft` (GiB/s) | additive-fft-rs AVX-512 GFNI (GiB/s) | additive-fft-rs LUT (GiB/s) |
| --- | ---: | ---: | ---: |
| `p32_r64` | 6.05 / - | **7.41** / - | 0.700 / - |
| `p32_r1024` | 14.6 / - | **16.4** / - | 0.748 / - |
| `p32_r65536` | 8.60 / - | **9.14** / - | 0.720 / - |
| `p64_r64` | 5.73 / - | **6.03** / - | 0.526 / - |
| `p64_r1024` | 11.5 / - | **13.0** / - | 0.571 / - |
| `p64_r65536` | 6.58 / - | **6.89** / - | 0.548 / - |
| `p128_r64` | **5.41** / - | 4.32 / - | 0.424 / - |
| `p128_r1024` | 9.18 / - | **9.75** / - | 0.460 / - |
| `p128_r65536` | 4.00 / - | **4.11** / - | 0.438 / - |
| `p256_r64` | **5.07** / - | 3.92 / - | 0.360 / - |
| `p256_r1024` | 7.21 / - | **8.14** / - | 0.385 / - |
| `p256_r65536` | 2.98 / - | **3.14** / - | 0.364 / - |
