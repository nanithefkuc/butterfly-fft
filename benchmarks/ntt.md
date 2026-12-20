# Multiplicative NTT Benchmarks

Public API timings for `NttPlan` (`Goldilocks` and `QuadMersenne31`) and
matched-geometry comparison against FastECC. Every cell reports **Tiger Lake
/ Golden Cove** (`-` where Golden Cove was unavailable); **bold** marks the
winning value per row in the FastECC comparison. See
[BENCHMARKS.md](../BENCHMARKS.md) for host details, build flags, and
reproduction commands.

## Plan construction (2.1.0 refresh)

Method: `NttPlan::new` (Tiger Lake `v4x` / Golden Cove `v3_gfni_crypto`,
`fgf` 4.5.0, paired `etale-bench` medians).

| Field | 1024 (µs) | 65536 (µs) |
| --- | ---: | ---: |
| Goldilocks | 5.38 / 3.02 | 1125 / 714 |
| QuadMersenne31 | 6.52 / 3.36 | 1191 / 465 |

## Plan construction (2.0.0 baseline)

Method: `NttPlan::new`. Columns are domain point counts.

| Field | 64 (µs) | 256 (µs) | 1024 (µs) | 4096 (µs) | 16384 (µs) | 65536 (µs) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Goldilocks | 2.89 / - | 5.70 / - | 16.2 / - | 57.5 / - | 223 / - | 1239 / - |
| QuadMersenne31 | 2.81 / - | 6.56 / - | 20.6 / - | 76.0 / - | 297 / - | 1175 / - |

## Scratch allocation

Method: `NttPlan::scratch` for a 64-point plan across independent lane counts.

| Field | lanes 1 (ns) | lanes 4 (ns) | lanes 16 (ns) |
| --- | ---: | ---: | ---: |
| Goldilocks | 43.1 / - | 56.7 / - | 145 / - |
| QuadMersenne31 | 45.1 / - | 57.8 / - | 172 / - |

## Execution (2.1.0 refresh — forward)

Methods: `NttPlan::forward_bytes_scratch` with `simd512` enabled
(Tiger Lake `v4x` / Golden Cove `v3_gfni_crypto`, `fgf` 4.5.0, paired
`etale-bench` medians).

### Goldilocks (forward, 2.1.0)

| Size | lanes 1 (Melem/s) | lanes 4 (Melem/s) | lanes 16 (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 65.1 / 127 | 178 / 356 | 396 / 443 |
| 256 | 48.8 / 91.6 | 132 / 251 | 291 / 313 |
| 1024 | 46.0 / 70.4 | 103 / 196 | 212 / 235 |
| 4096 | 43.5 / 65.6 | 84.9 / 153 | 174 / 193 |
| 16384 | 40.4 / 54.7 | 70.9 / 128 | 134 / 142 |
| 65536 | 37.8 / 49.1 | 60.8 / 97.8 | 111 / 118 |

### QuadMersenne31 (forward, 2.1.0)

| Size | lanes 1 (Melem/s) | lanes 4 (Melem/s) | lanes 16 (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 39.2 / 87.2 | 163 / 347 | 356 / 535 |
| 256 | 38.1 / 81.7 | 125 / 268 | 259 / 391 |
| 1024 | 36.7 / 75.1 | 95.7 / 218 | 195 / 296 |
| 4096 | 34.9 / 71.4 | 79.5 / 160 | 164 / 232 |
| 16384 | 32.7 / 61.1 | 67.2 / 136 | 136 / 170 |
| 65536 | 30.2 / 56.1 | 57.7 / 109 | 110 / 142 |

## Execution (2.0.0 baseline)

Methods: `NttPlan::forward_bytes_scratch` and `NttPlan::inverse_bytes_scratch`
with `simd512` enabled (`fgf` resolves `V4x` on Tiger Lake).

### Goldilocks (forward)

| Size | lanes 1 (Melem/s) | lanes 4 (Melem/s) | lanes 16 (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 53.1 / - | 79.5 / - | 165 / - |
| 256 | 41.8 / - | 72.4 / - | 122 / - |
| 1024 | 42.9 / - | 66.1 / - | 99.3 / - |
| 4096 | 38.9 / - | 57.8 / - | 79.1 / - |
| 16384 | 33.8 / - | 50.8 / - | 66.3 / - |
| 65536 | 31.5 / - | 47.0 / - | 56.2 / - |

### Goldilocks (inverse)

| Size | lanes 1 (Melem/s) | lanes 4 (Melem/s) | lanes 16 (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 49.8 / - | 74.0 / - | 145 / - |
| 256 | 39.6 / - | 69.3 / - | 112 / - |
| 1024 | 41.6 / - | 63.5 / - | 93.8 / - |
| 4096 | 38.0 / - | 56.2 / - | 75.3 / - |
| 16384 | 33.1 / - | 49.3 / - | 63.7 / - |
| 65536 | 30.9 / - | 45.7 / - | 54.3 / - |

### QuadMersenne31 (forward)

| Size | lanes 1 (Melem/s) | lanes 4 (Melem/s) | lanes 16 (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 31.6 / - | 52.1 / - | 167 / - |
| 256 | 29.4 / - | 48.2 / - | 128 / - |
| 1024 | 27.6 / - | 44.6 / - | 98.5 / - |
| 4096 | 25.7 / - | 41.2 / - | 78.7 / - |
| 16384 | 23.6 / - | 37.2 / - | 73.8 / - |
| 65536 | 21.4 / - | 35.2 / - | 53.4 / - |

### QuadMersenne31 (inverse)

| Size | lanes 1 (Melem/s) | lanes 4 (Melem/s) | lanes 16 (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 30.9 / - | 50.5 / - | 151 / - |
| 256 | 28.8 / - | 46.9 / - | 119 / - |
| 1024 | 27.2 / - | 43.3 / - | 92.8 / - |
| 4096 | 25.3 / - | 40.2 / - | 75.4 / - |
| 16384 | 23.3 / - | 36.1 / - | 70.5 / - |
| 65536 | 21.1 / - | 34.5 / - | 51.5 / - |

## FastECC comparison

Matched-geometry comparison between `butterfly-fft`'s `Goldilocks` plan
(8-byte lanes, `fgf` `V4x`) and FastECC's MFA NTT over `GF(0xFFF00001)`
(4-byte lanes, pinned AVX2 build without OpenMP). Arms interleave in one
process and validate against their own round-trip contracts before timing.
FastECC's inverse is unnormalized (scales output by point count) and leaves
its row-pointer table permuted; `butterfly-fft` produces normalized,
natural-order output.

### Forward

| Size | lanes | `butterfly-fft` Goldilocks (Melem/s) | FastECC `GF(0xFFF00001)` (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 1 | **53.1** / - | 44.7 / - |
| 64 | 4 | 81.8 / - | **94.9** / - |
| 64 | 16 | 165 / - | **276** / - |
| 256 | 1 | **47.4** / - | 34.9 / - |
| 256 | 4 | 70.2 / - | **71.1** / - |
| 256 | 16 | 125 / - | **200** / - |
| 1024 | 1 | **42.0** / - | 27.7 / - |
| 1024 | 4 | **61.1** / - | 54.7 / - |
| 1024 | 16 | 98.8 / - | **144** / - |
| 4096 | 1 | **37.0** / - | 22.5 / - |
| 4096 | 4 | **54.1** / - | 43.1 / - |
| 4096 | 16 | 82.3 / - | **110** / - |
| 16384 | 1 | **32.4** / - | 17.9 / - |
| 16384 | 4 | **48.5** / - | 35.1 / - |
| 16384 | 16 | 73.8 / - | **91.1** / - |
| 65536 | 1 | **29.5** / - | 12.8 / - |
| 65536 | 4 | **45.3** / - | 27.3 / - |
| 65536 | 16 | 60.3 / - | **67.1** / - |
| 64 (A) | 1 | **54.1** / - | 44.8 / - |
| 64 (B) | 1 | **52.1** / - | 44.8 / - |
| 64 (A) | 16 | 171 / - | **277** / - |
| 64 (B) | 16 | 228 / - | **281** / - |
| 256 (A) | 16 | 128 / - | **198** / - |
| 256 (B) | 16 | 172 / - | **201** / - |
| 1024 (A) | 16 | 97.3 / - | **143** / - |
| 1024 (B) | 16 | 133 / - | **145** / - |
| 4096 (A) | 16 | 80.6 / - | **115** / - |
| 4096 (B) | 16 | **111** / - | 109 / - |
| 16384 (A) | 16 | 68.0 / - | **94.6** / - |
| 16384 (B) | 16 | 88.9 / - | **94.6** / - |
| 65536 (A) | 16 | 55.2 / - | **72.9** / - |
| 65536 (B) | 16 | 69.5 / - | 69.5 / - |

### Inverse

| Size | lanes | `butterfly-fft` Goldilocks (Melem/s) | FastECC `GF(0xFFF00001)` (Melem/s) |
| ---: | ---: | ---: | ---: |
| 64 | 1 | **50.9** / - | 38.5 / - |
| 64 | 4 | 77.0 / - | **87.4** / - |
| 64 | 16 | 149 / - | **260** / - |
| 256 | 1 | **46.0** / - | 33.8 / - |
| 256 | 4 | 67.3 / - | **70.0** / - |
| 256 | 16 | 116 / - | **198** / - |
| 1024 | 1 | **40.9** / - | 27.7 / - |
| 1024 | 4 | **58.7** / - | 54.4 / - |
| 1024 | 16 | 93.3 / - | **144** / - |
| 4096 | 1 | **36.2** / - | 22.5 / - |
| 4096 | 4 | **52.4** / - | 43.1 / - |
| 4096 | 16 | 78.3 / - | **110** / - |
| 16384 | 1 | **31.9** / - | 17.9 / - |
| 16384 | 4 | **47.0** / - | 35.0 / - |
| 16384 | 16 | 70.3 / - | **91.1** / - |
| 65536 | 1 | **28.9** / - | 12.8 / - |
| 65536 | 4 | **44.2** / - | 28.1 / - |
| 65536 | 16 | 59.5 / - | **67.0** / - |
| 64 (A) | 1 | **51.4** / - | 38.5 / - |
| 64 (B) | 1 | **50.8** / - | 38.6 / - |
| 64 (A) | 16 | 154 / - | **261** / - |
| 64 (B) | 16 | 200 / - | **265** / - |
| 256 (A) | 16 | 118 / - | **196** / - |
| 256 (B) | 16 | 156 / - | **198** / - |
| 1024 (A) | 16 | 91.7 / - | **142** / - |
| 1024 (B) | 16 | 123 / - | **144** / - |
| 4096 (A) | 16 | 76.8 / - | **115** / - |
| 4096 (B) | 16 | 104 / - | **109** / - |
| 16384 (A) | 16 | 65.3 / - | **94.6** / - |
| 16384 (B) | 16 | 84.1 / - | **94.5** / - |
| 65536 (A) | 16 | 53.2 / - | **72.9** / - |
| 65536 (B) | 16 | 66.0 / - | **69.5** / - |
