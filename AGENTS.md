# AGENTS.md

Working rules for `butterfly-fft`. Rustdoc owns API contracts, `README.md`
owns adoption and usage, `BENCHMARKS.md` owns public measurements, and
`CHANGELOG.md` owns release changes and migration guidance.

## Scope and ownership

`butterfly-fft` owns additive FFTs over binary fields and multiplicative
NTTs over supported finite fields: transform plans, factor and twiddle
tables, basis conversion, evaluation-point enumeration, and fused butterfly
kernels. It owns transform-buffer layouts (X1).

It is not a codec. Wire formats, shards, receipt bookkeeping, graph
generation, rate adaptation, and mapping between evaluation points and wire
indexes belong to consumers. Field arithmetic and packed field encodings
come from `fgf`; backend detection and the `SIMD_BACKEND` override come from
`simdispatch` through `fgf`. Never re-implement any of them here.

Rust imports use the package's library identifier, `butterfly_fft`.

## Required workflow

Run routine commands from the crate root through `just`:

```sh
just doctor
just test [ARGS]
just features
just test-tiers
just lint
just doc
just msrv
just cover
just cover-shard <SHARD>
just cover-merge
just api
just api-update
just validate
```

`just validate` is the pull-request gate. A focused regression runs before
the complete gate. The MSRV is Rust 1.93, edition 2024, gated by `fgf`'s
feature floor.

`justfile` is a byte-identical shared file; never edit the vendored copy.
Crate-specific values and recipes belong in `crate.just`. The `api/`
directory holds the committed public-API inventory, checked read-only by
`just api` and regenerated only through `just api-update` inside an
authorized API change. `just cover` is the single-host coverage form;
`just cover-shard <SHARD>` and `just cover-merge` run sharded CI coverage,
executing the emulated tiers under Intel SDE with `BUTTERFLY_FFT_REQUIRE_TIER`
enforcing that each shard's forced tier actually ran.

## Algebra and transform contracts

- Additive execution evaluates and interpolates over a power-of-two domain
  whose points are the coset shift plus the XOR of the ordered basis
  elements at the set bits of the index. Under the default bit basis,
  point order is field bit-pattern order.
- A transform plan consumes coefficients in the novel basis
  `X_i(x) = ∏_j W̄_j(x)^{bit_j(i)}`. `basis::monomial_to_novel` and
  `basis::novel_to_monomial` convert coefficients; basis selection and
  coefficient conversion are distinct operations.
- Plans own their twiddle, derivative, and factor tables. Walkers operate
  in place over caller-provided buffers and allocate nothing in steady
  state; `tests/zero_alloc.rs` enforces this with a counting allocator.
- Restricted selected, range, truncated, and high-coset walkers document
  which rows are final outputs. Other rows may contain undefined
  intermediate values and must not be consumed.
- Every derived byte length and offset is checked before slicing, and all
  runtime preconditions are checked before any destination or scratch is
  mutated. Byte rows must be nonempty, contain whole elements, and have a
  representable total length. Canonicalization of padded binary lanes
  happens only after all geometry validation passes.
- A truncated inverse's scratch precondition is a semantic premise: the
  represented polynomial's novel-basis coefficients above the active
  prefix must vanish. Checked geometry does not verify it; document it.
- Use the ecosystem mutation vocabulary: `_into` overwrites, `_assign`
  reads and replaces, `_add` accumulates, `_with` consumes reusable
  prepared state, `_scratch` borrows a caller-owned workspace. The
  destination is first in every output-writing function.
- NTT execution canonicalizes every input lane before the first butterfly,
  so identities hold in field values and encoded bytes return unchanged
  when the input was canonical.

## Modules and features

The crate keeps thin facade modules. Public modules (`basis.rs`,
`transform.rs`, `ntt.rs`) hold documentation, declarations, and re-exports;
concrete implementations sit in their private submodules (`basis/convert`,
`basis/cantor`, `basis/coordinates`, `basis/gf2`, `transform/plan`,
`transform/walk`, `transform/factors`, `ntt/plan`). The
private modules `error.rs`, `kernel.rs`, and `schedules.rs` are not public
paths. `src/internals.rs` is the sole feature-gated facade: re-exports
only, no implementation bodies, compile unconditionally, and the crate's
single `cfg(feature = "internals")` site. Nothing behind it is a
compatibility promise.

The crate is `no_std` plus `alloc` without default features. `std` adds the
shared plan and basis caches and `fgf` runtime support; `simd` implies
`std`; `simd512` forwards fgf's 64-byte AVX-512 kernels to the dispatched
`fgf` calls without changing the butterfly tiers. Sysroot paths are written
absolutely (`::core::…`, `::alloc::…`). Never reach for `std` outside its
functional gate.

## Public API surface

The crate adopts umbrella A1–A10 in full. Each stable item has exactly one
canonical path; public modules are facades with no operation bodies. The
closed stable module set for the major version is:

- `basis` — ordered bases (`BitBasis`, `CantorBasis`), `CoordinateMap`,
  and polynomial coefficient conversion. `OrderedBasis` is intentionally
  open so consumers can supply custom domain bases.
- `transform` — `TransformPlan` and `PlanCache`.
- `ntt` — `NttPlan` and `NttScratch`.
- the crate root — `Backend`, `backend`, and `backend_for`.

The root backend exports are named A7 exceptions: they are the crate's
per-field narrowing queries, mirroring `fgf::backend_for::<F>()`. No tier
list, threshold, capability boolean, or kernel name otherwise appears in
the stable API. `archmage` is owned by `simd` (K4).

New stable items are placed by this ordered first-match list:

1. A basis, coordinate-map, or coefficient-conversion operation goes in
   `basis`.
2. An additive transform or its prepared plan, cache, or restricted walker
   goes in `transform`.
3. A multiplicative transform or its prepared plan or scratch goes in
   `ntt`.
4. An item that only the `internals` facade reaches stays where the owning
   module places it and is re-exported through `src/internals.rs` with its
   own narrow `#[allow(dead_code)]` where unreachable.
5. Otherwise, stop and ask the maintainer.

## Error classification

Umbrella E1–E4 decides whether a broken contract is a compile-time
assertion, a panic, or a value. The classification below is the crate's
table; moving a row is an API change. Every fallible constructor returns a
single-condition struct, not a catch-all enum.

- **E1 — compile-time type and const assertions.** `fgf` field
  type-constant validity, and the crate's `MAX_LOG_SIZE < usize::BITS`
  assertion. Merely naming an invalid type is not promised to evaluate the
  check.
- **E2 — type-dependent runtime construction checks.** The per-plan caps
  `TransformPlan::MAX_LOG_SIZE`/`MAX_SIZE` and `NttPlan::MAX_LOG_SIZE`/
  `MAX_SIZE`: a size beyond the cap is rejected by type-dependent runtime
  checks and panics with the operation named.
- **E3 — consuming-operation runtime preconditions.** All of these panic
  before any output or scratch is written, naming the operation and the
  offending operand: `TransformPlan::{new, new_shifted, shared}` and
  `PlanCache::shared` for invalid sizes; `NttPlan::new` for an invalid size
  or a field whose group order cannot supply the requested root;
  `NttPlan::scratch` and every byte-row walker for zero or non-representable
  row lengths; every buffer, selection, range, and active-prefix geometry
  check in `forward`, `inverse`, their `_bytes` variants, the restricted
  walkers, `derivative_into`, `derivative_into_bytes`,
  `derivative_plus_identity_bytes`, and the basis conversions
  (`interpolate_bytes_scratch`, `evaluate_bytes_scratch`,
  `novel_to_monomial*_scratch`, `monomial_to_novel*_scratch`);
  `CoordinateMap::to_element` for out-of-range coordinates;
  `CoordinateMap::{new, from_basis}` for a wrong basis length;
  `OrderedBasis::prefix` for an out-of-range count;
  `BitBasis::element` for an out-of-range index;
  `TransformPlan::{with_basis, with_basis_and_shift}` for an invalid size or
  a wrong basis length; `NttPlan::with_root` for an invalid size;
  `point_of` for an out-of-range index.
- **E4 — data-dependent outcomes.** One struct per condition:
  `basis::DependentBasisError` for linearly dependent ordered-basis
  elements, `basis::NoCantorBasisError` for an uncompletable Cantor chain,
  `ntt::InvalidRootError` for a non-primitive `size`-th root of unity.
- **Allocator / OOM.** Allocation failure itself is not classified: the
  allocator aborts, or `Vec` growth panics through `std`'s capacity
  handling.

## Backend selection

`simdispatch` is the single source for backend detection, ordering, and the
stack-wide downgrade-only `SIMD_BACKEND` override. `kernel::BUTTERFLY_FFT_TIERS`
holds the tiers implemented by this crate; the cached `Selection` resolves
once per process, and `backend_for::<F>()` narrows the cached backend to
the fields with dedicated butterflies. Do not add a crate-local CPU probe,
environment override, or second resolver.

The crate's own butterfly tiers are `v3_gfni_crypto`, `v3`, and `v2` on
x86-64/x86 — GFNI, AVX2, and SSSE3 byte-row butterflies for one-byte
degree-8 binary fields and the `Rijndael16` tower. There are no AArch64
kernels: AArch64, WebAssembly, and wider fields report `Backend::Scalar`.
`v4x` appears in `TIERS` only because the dependency's NTT and `fgf::ops`
kernels reach it through `simd512`; no AVX-512 butterfly arm exists.

`Cargo.toml` pins `simdispatch = "=0.2.0"` and `archmage = "=0.9.29"` —
the exact releases `fgf = "=4.2.0"` resolves — so one `simdispatch`, one
`archmage`, and one `Backend` type compile in any closure that also
contains `fgf`. `crate.just` declares `v4x v3_gfni_crypto v3 v2 scalar` on
x86-64 and x86, and `scalar` elsewhere; `just test-tiers` and `just cover`
run one process per requested tier. Unsupported upgrades fall back: a green
forced-tier run is not execution evidence. `tests/backend.rs` prints the
requested override, the resolved additive backend, per-field backends
including `FiniteField<2, 8, Polynomial<RS>>`, and fgf's own process and per-field backends to stderr,
and pairs with `BUTTERFLY_FFT_REQUIRE_TIER` to assert that the requested
tier actually executed, failing the run when the host lacks it or dispatch
fell back.

## Safety and tests

Library code is `#![deny(unsafe_code)]` and owns zero unsafe: every SIMD
kernel is a safe `archmage` capability-token function over reference-based
loads and stores, and nothing in `src/` falls into a sanctioned residue
class. The test-only `GlobalAlloc` adapter in `tests/zero_alloc.rs` sits
outside that attribute; its unsafe forwarding is the crate's only residue.

|Item|Residue|Proof|
|---|---|---|
|`tests/zero_alloc.rs`: `CountingAllocator`'s `GlobalAlloc` implementation|Test-only allocator callbacks|Unchanged pointers and layouts forward to `System`; fallible TLS access and wrapping counter arithmetic prevent bookkeeping unwinding. Each forwarding block states its caller-supplied obligations.|

`MIRI` is empty, so `just unsafe-check` reports a skip. `COV_IGNORE` is
empty: every library line counts toward the coverage gate, and the direct
SIMD differential tests skip only on hosts that cannot summon the required
token. A passing run does not imply that every backend was exercised.

- Public contracts belong in integration tests under `tests/`; private
  state belongs in local unit tests. Deterministic helpers live in
  `tests/common`.
- Every identity documented publicly has an independent behavioral check:
  never use the implementation under test as its own oracle. Formal
  derivatives are checked through monomial-basis differentiation.
- Every SIMD forward and inverse kernel is differentially tested against
  scalar field arithmetic, including tails, zero/one factors, and
  nontrivial factors; tests reach past dispatch with lengths straddling
  lane and unroll boundaries.
- Tests assert exact field values, failure variants, boundaries, and state
  preservation. Do not pin source text, Debug formatting, error wording,
  field copies, or forwarding. Panic tests match only a stable
  operation-specific fragment.
- A bug fix includes a regression that fails for the observed bug.

## Benchmarks

The bench target is `ntt`: `just bench-save ntt`, then `just bench ntt`.
The `ntt_tuning` target (requires `internals`) compares fused, batched,
packed execution outside
production selection. Keep internal schedule measurements in git-ignored storage;
`BENCHMARKS.md` contains public API and competitor measurements only. The
excluded `benchmarks/afft` project is a separate competitor harness, never
part of the published package.

A performance change lands with a before/after measurement pair from one
session, pinned to the campaign's golden core. Never publish a benchmark
number, crossover threshold, or dispatch decision without its
`BENCHMARKS.md` record, and never put numbers in prose or comments.

## Documentation and release

Public items and modules need summary sentences and complete errors,
panics, layout, and ownership contracts. Use third person, present tense,
plain words, and no temporal status or history in prose. Keep measurements
out of comments and guides; link the public record instead. Public files
never cite private planning material.

The package allowlist includes sources, tests, benchmarks, and
user-facing release documents. `AGENTS.md`, `BENCHMARKS.md`, the command
surface, CI, and external tools stay outside the package. The changelog
keeps an `Unreleased` section above release entries; breaking entries
include migration guidance.

Commit subjects use `butterfly-fft: short verb phrase`. One crate per
pull request, `just validate` green before opening it, dependencies landed
and green before consumer pins, and no publication without explicit
authorization.
