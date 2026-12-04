> [!WARNING]
> This library was made with the help of AI. Audit the code yourself, or with
> your own agent before using.

> [!WARNING]
> `butterfly-fft` makes no constant-time guarantee. Its field arithmetic comes
> from variable-time `fgf`; handling secret elements, coefficients, or buffers
> requires a separate audit.

# butterfly-fft — Additive FFT and NTT over Finite Fields

`butterfly-fft` provides reusable transform plans over finite fields. It
supports additive FFTs over binary fields and multiplicative number-theoretic
transforms over prime and prime-extension fields, for polynomial evaluation,
interpolation, and the transform layer underneath erasure coding.

| Main property | What it provides |
| --- | --- |
| Checked public geometry | Plans validate domains at construction; execution checks buffer lengths, selections, ranges, and byte-row geometry before touching any buffer. |
| Reusable preparation | Plans own precomputed tables; additive execution and NTT execution with reusable scratch allocate nothing in steady state. |
| Runtime SIMD | Dedicated additive byte-row butterflies for one-byte degree-8 binary fields and the `Rijndael16` tower on x86, with portable fallbacks everywhere else. |
| Restricted evaluation | Selected-output, range, truncated, and high-coset additive transforms. |
| Basis conversion | Bit and Cantor bases, coordinate maps, and monomial/novel coefficient conversion. |
| Portable builds | `no_std` with `alloc`, without architecture-specific compiler flags. |

`butterfly-fft` is a transform library, not a codec. It owns transform-buffer
layouts and butterfly kernels; [`fgf`](https://github.com/nanithefkuc/fgf) owns
field arithmetic and packed field encodings. Consumers own wire formats,
recovery protocols, and evaluation-point-to-wire-index mappings.

## Installation

The minimum supported Rust version is 1.93, edition 2024. Examples use the
same `fgf` release as the library so field types match:

```toml
[dependencies]
butterfly-fft = "=2.0.3"
fgf = "=4.3.0"
```

For portable `no_std` execution, plans and tables still require `alloc`:

```toml
[dependencies]
butterfly-fft = { version = "=2.0.3", default-features = false }
fgf = { version = "=4.3.0", default-features = false }
```

## Quick start

An additive plan consumes novel-basis coefficients. A polynomial supplied in
the monomial basis is converted before evaluation; interpolation and the
reverse conversion recover the original coefficients:

```rust
use butterfly_fft::basis::{monomial_to_novel, novel_to_monomial};
use butterfly_fft::transform::TransformPlan;
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::{Elem, FieldElem, FiniteField};

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

let plan = TransformPlan::<Gf16>::new(4);
// p(x) = 3 + 2x.
let coefficients = [3, 2, 0, 0].map(Elem::<Gf16>::from_raw);
let mut values = coefficients;
monomial_to_novel(&mut values, &plan);
plan.forward(&mut values);
for (index, value) in values.iter().enumerate() {
    let expected = Elem::<Gf16>::from_raw(3)
        .add(Elem::<Gf16>::from_raw(2).mul(plan.point_element(index)));
    assert_eq!(*value, expected);
}
plan.inverse(&mut values);
novel_to_monomial(&mut values, &plan);
assert_eq!(values, coefficients);
```

Byte-row transforms apply the same operation independently to each element
column. Buffers hold `size` contiguous rows of `row_len` bytes, with packed
little-endian field elements inside each row:

```rust
use butterfly_fft::transform::TransformPlan;
use fgf::binary::Rijndael16;
use fgf::extension::Extension;
use fgf::FiniteField;

type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;

let plan = TransformPlan::<Gf16>::new(16);
let mut rows = [0x5au8; 16 * 64];
let coefficients = rows;

plan.forward_bytes(&mut rows, 64);
plan.inverse_bytes(&mut rows, 64);
assert_eq!(rows, coefficients);
```

## Supported fields and domains

Both transform families require power-of-two sizes and cap the domain at
`TransformPlan::MAX_SIZE` or `NttPlan::MAX_SIZE` points (a `2^20` table cap,
tightened further by the field's own extension degree for additive plans).
Additive domains are also bounded by the binary field's dimension; NTT
domains require a primitive root of the requested order.

| Transform | Field markers | Domain | Acceleration |
| --- | --- | --- | --- |
| Additive FFT | any `BinaryField + FieldBuffer`: flat `FiniteField<2, N, R>` rows and binary extension towers | binary subspace or affine coset | x86 GFNI/AVX2/SSSE3 byte-row butterflies for one-byte degree-8 fields and `Rijndael16`; portable otherwise |
| NTT | `HasGenerator` fields: `Goldilocks`, `QuadMersenne31` | every power-of-two size up to the plan cap | `fgf` field kernels |
| NTT | `NttPlan::with_root` over any `FieldBuffer` prime or extension field | sizes dividing the multiplicative group order, up to the plan cap | `fgf` field kernels |
| NTT | `Mersenne31` | sizes one and two | `fgf` field kernels |
| NTT | binary fields | identity only (size one) | portable |

`fgf` 4.x exposes binary fields through `FiniteField<2, N, R>` representations
rather than short aliases. One-byte degree-8 fields include
`FiniteField<2, 8, Polynomial<AES>>` (the AES `0x11B` field),
`FiniteField<2, 8, Polynomial<RS>>` (the Reed–Solomon `0x11D` interop field),
`FiniteField<2, 8, Normal<_>>`, `FiniteField<2, 8, Cantor<_>>`, and
`FiniteField<2, 8, Extension<FanPaar8, 2>>`; the `Rijndael16` tower is
`FiniteField<2, 16, Extension<Rijndael16, 2>>`.

There are no `AArch64` SIMD butterflies: `AArch64` and WebAssembly run the
portable scalar path.

## Additive transforms

[`TransformPlan::new`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.TransformPlan.html#method.new)
uses the bit basis,
[`new_shifted`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.TransformPlan.html#method.new_shifted)
translates that span into an affine coset,
[`with_basis`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.TransformPlan.html#method.with_basis)
accepts an independent ordered basis, and
[`with_basis_and_shift`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.TransformPlan.html#method.with_basis_and_shift)
combines a custom basis with a coset shift.
With `std`, [`TransformPlan::shared`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.TransformPlan.html#method.shared)
caches unshifted bit-basis plans per field and size process-wide.
[`transform::PlanCache`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.PlanCache.html)
provides an owned, droppable cache without requiring `std`.

| Operation | Contract |
| --- | --- |
| `forward` / `inverse` | in-place evaluation / interpolation over typed elements |
| `forward_bytes` / `inverse_bytes` | the same operations over independent packed element columns |
| `forward_bytes_selected` / `forward_bytes_range` | only the requested output rows are final |
| `forward_bytes_truncated_range` | evaluate a coefficient prefix with a zero-filled tail, restricted to an output range |
| `forward_bytes_high_coset_range` | evaluate half-domain coefficients at high-coset points using a half-domain buffer |
| `inverse_bytes_truncated_scratch` | recover an active coefficient prefix using caller-owned scratch; the represented polynomial must have a zero coefficient tail |
| `derivative_into` / `derivative_into_bytes` | write the formal derivative to a separate destination |
| `derivative_plus_identity_bytes` | replace coefficients with the sum of the polynomial and its derivative, not the derivative alone |

Restricted transforms define only their documented output rows; other rows
may hold intermediate values. The
[transform module](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/index.html)
owns the per-operation input and scratch requirements.

The
[basis module](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/basis/index.html)
provides [`BitBasis`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/basis/struct.BitBasis.html),
[`CantorBasis`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/basis/struct.CantorBasis.html),
and [`CoordinateMap`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/basis/struct.CoordinateMap.html)
for domain coordinates. `monomial_to_novel` and `novel_to_monomial` convert
polynomial coefficients; their `_scratch` forms borrow workspace instead of
allocating it, and
[`evaluate_bytes_scratch`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/basis/fn.evaluate_bytes_scratch.html)
composes monomial-to-novel conversion with a forward byte transform.
Domain basis selection and polynomial coefficient conversion are distinct
operations.

## Number-theoretic transforms

`NttPlan` consumes and produces natural-order rows. Its forward transform uses
powers of `plan.root()`; the inverse uses the reciprocal root and normalizes
by the inverse domain size. Construction prepares the tables, while
`plan.scratch(row_len)` allocates reusable execution workspace:

```rust
use butterfly_fft::ntt::NttPlan;
use fgf::prime::Goldilocks;

let plan = NttPlan::<Goldilocks>::new(4);
let mut rows = [0u8; 32];
rows[..8].copy_from_slice(&1u64.to_le_bytes());
let original = rows;
let mut scratch = plan.scratch(8);

plan.forward_bytes_scratch(&mut rows, 8, &mut scratch);
for lane in rows.chunks_exact(8) {
    assert_eq!(lane, 1u64.to_le_bytes());
}
plan.inverse_bytes_scratch(&mut rows, 8, &mut scratch);
assert_eq!(rows, original);
```

[`NttPlan::new`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/ntt/struct.NttPlan.html#method.new)
requires the field to provide a primitive root (`HasGenerator`);
[`NttPlan::with_root`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/ntt/struct.NttPlan.html#method.with_root)
accepts any `FieldBuffer` prime or extension field with an explicitly
supplied primitive root.

Prime-field input lanes are canonicalized before execution. Round trips
preserve field values; encoded bytes return unchanged when the input was
canonical. Consumers choose padding and truncation for convolution; an NTT
plan transforms exactly its declared domain. The
[NTT module](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/ntt/index.html)
defines the transform convention and workspace requirements.

## Features

| Feature | Effect |
| --- | --- |
| default | enables `std` and runtime-dispatched `simd` |
| `std` | shared plan and basis caches, plus `fgf` runtime support |
| `simd` | architecture-specific butterfly and field kernels; implies `std` |
| `simd512` | forwards fgf's 64-byte AVX-512 kernels to dispatched fgf calls; implies `simd` |
| `internals` | re-export-only facade of factor tables and tuning APIs |

Without default features, the crate uses `no_std` plus `alloc` and portable
scalar execution. There is no separate `alloc` feature: plans always allocate.
Nothing behind `internals` is a compatibility promise; those APIs may change
or disappear in any release.

## Modules and backends

The public surface has one path per item. [`basis`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/basis/index.html),
[`transform`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/index.html),
and [`ntt`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/ntt/index.html)
are the module facades; the backend queries
[`Backend`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/index.html#reexports),
[`backend()`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/fn.backend.html),
and [`backend_for::<F>()`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/fn.backend_for.html)
live at the crate root.

| Additive butterfly backend | Target |
| --- | --- |
| `v3_gfni_crypto` | `x86`/`x86_64` with AVX2, GFNI, and crypto capabilities |
| `v3` | `x86`/`x86_64` AVX2 shuffle kernels |
| `v2` | `x86`/`x86_64` SSSE3/SSE4.2 shuffle kernels |
| `scalar` | portable fallback, including `AArch64` and WebAssembly |

`backend()` reports the process-wide additive butterfly selection;
`backend_for::<F>()` narrows it to the tiers implemented for a field.
Degree-eight binary fields and the `Rijndael16` tower have dedicated SIMD
butterflies. NTTs use `fgf` field kernels rather than this additive backend
ladder.

[`simdispatch`](https://github.com/nanithefkuc/simdispatch) owns detection and
the downgrade-only `SIMD_BACKEND` override. It may request a weaker backend
at process startup; unsupported upgrades are ignored. Builds need no global
target-feature flags.

## Errors and panics

Every fallible constructor returns a single-condition error type, never a
catch-all enum: `basis::DependentBasisError` for linearly dependent basis
elements, `basis::NoCantorBasisError` for an uncompletable Cantor chain, and
`ntt::InvalidRootError` for a non-primitive root of unity.

Everything else is a precondition. Invalid sizes beyond a plan's `MAX_SIZE`,
zero or non-representable row lengths, mismatched buffer or scratch lengths,
invalid selections, ranges, and active prefixes panic before any destination
or scratch is mutated, naming the operation and the offending operand.
Rejected execution leaves destination and scratch unchanged. Checked geometry
does not validate semantic premises such as a truncated transform's zero
coefficient tail.

## Layout and safety

Additive coefficients use the novel basis, not the monomial basis. Evaluation
point `i` is the coset shift plus the XOR of the ordered basis elements at the
set bits of `i`. Under an unshifted bit-basis plan, point order is field
bit-pattern order. Byte rows use `fgf`'s little-endian element encodings.

The public API is safe but not constant-time.

## Performance

[BENCHMARKS.md](https://github.com/nanithefkuc/butterfly-fft/blob/main/BENCHMARKS.md)
records public transform measurements and the in-process competitor matrix.
The `ntt` benchmark target covers the public NTT surface:

```sh
just bench-save ntt
just bench ntt
```

The separate `benchmarks/afft` project provides the raw additive-transform
competitor harness. It requires `git`, network access, and a C/C++ toolchain:

```sh
cargo bench --manifest-path benchmarks/afft/Cargo.toml --bench raw_afft -- p32_r64 --test
BUTTERFLY_FFT_BENCH_MAX_BYTES=67108864 cargo bench --manifest-path benchmarks/afft/Cargo.toml
```

## Building

From the repository, `just` provides the build and verification commands:

```sh
just build       # release build with all features
just features    # no-default, default, and all-feature tests
just test
just doc
just api         # check the committed public-API inventory under `api/`
just validate    # the pre-PR gate: lint, deps, doc, coverage gaps, unsafe-check, cover
```

## License

MIT — see [LICENSE](https://github.com/nanithefkuc/butterfly-fft/blob/main/LICENSE).
