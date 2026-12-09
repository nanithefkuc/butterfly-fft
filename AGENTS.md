# AGENTS.md — `butterfly-fft`

Crate-local operating guide for `butterfly-fft` (shared ecosystem rules live
in root `AGENTS.md`, `RULES.md`, and `CONTRIBUTING.md`).

- **Unsafe residue ledger:** `UNSAFE.md`
- **Branch model & contribution rules:** `CONTRIBUTING.md`
- **Public measurements:** `BENCHMARKS.md`
- **Tooling scripts & constants:** `scripts/common.sh` (`scripts/{api,bench,checks,coverage}.sh`)

---

## Scope & Tooling Quick Start

`butterfly-fft` owns additive FFTs over binary fields and multiplicative NTTs
over supported finite fields: transform plans, factor and twiddle tables,
basis conversion, evaluation-point enumeration, and fused butterfly kernels,
plus the transform-buffer layouts. It is not a codec: wire formats, shards,
receipt bookkeeping, graph generation, rate adaptation, and
evaluation-point-to-wire-index mappings belong to consumers. Field arithmetic
and packed field encodings come from `fgf`; backend detection and the
`SIMD_BACKEND` override come from `simdispatch` through `fgf`. Rust imports
use the library identifier `butterfly_fft`.

Run all build, test, and benchmark commands on a remote compute node (`U1`);
run `just --list` for the exact recipe surface:

- `just doctor` — verify required tools and MSRV (`1.93`, edition 2024).
- `just test [ARGS]` / `just test tiers` — host tests, or every tier in
  `v4x v3_gfni_crypto v3 v2 scalar` on x86 (`scalar` elsewhere).
- `just validate` / `just validate <check>` — full PR gate (`all`) or a
  single check (`lint`, `doc`, `doc-stable`, `deps`, `features`, `miri`,
  `coverage`, `coverage-html`, `api`, `msrv`, `cross`, `package`,
  `publish-dry`, `release`; the CI coverage shards run through the private
  `_cover-shard` and `_cover-merge` recipes).
- `just api-update` — regenerate the committed `api/` inventory (only inside
  an authorized API change).
- `just bench <mode> [ARGS]` — crate benchmarks (pin to `ETALE_CORE` under
  `etale-bench` per `B2`).

Normal `cargo` commands are fine for fast inner-loop work.

---

## Closed Public Module Surface (`A1`, `A2`)

Every stable item has exactly one canonical export path behind facade
modules. The module set below is closed for 2.x:

| Module | Holds |
| --- | --- |
| `butterfly_fft` | Crate root: `Backend`, `backend()`, `backend_for::<F>()` — the `A2` exception: explicitly declared per-field narrowing queries mirroring `fgf::backend_for::<F>()` |
| `basis` | Ordered bases (`BitBasis`, `CantorBasis`, intentionally open `OrderedBasis`), `CoordinateMap`, and monomial/novel coefficient conversion |
| `transform` | `TransformPlan`, `PlanCache`, and the additive walkers, including restricted selected/range/truncated/high-coset forms |
| `ntt` | `NttPlan` and `NttScratch` |
| `internals` | Feature-gated re-export-only facade (`internals = []`), no stability promise |

**Placement rules (first match):**
1. A basis, coordinate-map, or coefficient-conversion operation → `basis`.
2. An additive transform or its prepared plan, cache, or restricted walker → `transform`.
3. A multiplicative transform or its prepared plan or scratch → `ntt`.
4. An item only the `internals` facade reaches stays with its owning module and is re-exported through `src/internals.rs` with its own narrow `#[allow(dead_code)]` where unreachable.
5. Otherwise → stop and ask the maintainer.

**Surface constraints:**
- Public modules (`src/basis.rs`, `src/transform.rs`, `src/ntt.rs`) are facades: docs, declarations, and re-exports; implementations sit in private submodules (`basis/{convert,cantor,coordinates,gf2}`, `transform/{plan,walk,factors}`, `ntt/plan`). Private `error.rs`, `kernel.rs`, and `schedules.rs` are not public paths.
- `src/internals.rs` is the sole `cfg(feature = "internals")` site; it compiles unconditionally and exposes no stability promise.
- No tier list, threshold, capability boolean, or kernel name appears in the stable API beyond the root backend queries (`A2`); `archmage` is owned by `simd`.
- Sysroot paths are written absolutely (`::core::…`, `::alloc::…`); never reach for `std` outside its functional gate.

---

## Error Classification (`A3`)

Changing any row is a breaking API change. Every fallible constructor returns
a single-condition struct, never a catch-all enum:

| Check | Class |
| --- | --- |
| `fgf` field type-constant validity; `MAX_LOG_SIZE < usize::BITS` | `E1` (const assert; merely naming an invalid type is not promised to evaluate the check) |
| Per-plan caps `TransformPlan::MAX_LOG_SIZE`/`MAX_SIZE`, `NttPlan::MAX_LOG_SIZE`/`MAX_SIZE` | `E2` (type-dependent runtime construction check; panic naming the operation) |
| Plan construction sizes and roots, zero or non-representable row lengths, buffer/selection/range/active-prefix geometry, basis lengths, coordinate and index ranges, `point_of` range | `E3` (runtime panic before any destination or scratch is written, naming the operation and offending operand) |
| Linearly dependent ordered-basis elements | `E4` (`basis::DependentBasisError`) |
| Uncompletable Cantor chain | `E4` (`basis::NoCantorBasisError`) |
| Non-primitive `size`-th root of unity | `E4` (`ntt::InvalidRootError`) |

Allocator/OOM failure is unclassified: the allocator aborts, or `Vec` growth
panics through `std`'s capacity handling.

---

## Domain Invariants (Frozen for 2.x)

- **Additive geometry:** execution evaluates and interpolates over a
  power-of-two domain whose point `i` is the coset shift plus the XOR of the
  ordered basis elements at the set bits of `i`; under an unshifted bit-basis
  plan, point order is field bit-pattern order.
- **Novel-basis coefficients:** plans consume coefficients in the novel basis
  `X_i(x) = ∏_j W̄_j(x)^{bit_j(i)}`; `monomial_to_novel`/`novel_to_monomial`
  convert, and basis selection and coefficient conversion are distinct
  operations.
- **Zero steady-state allocation:** plans own their twiddle, derivative, and
  factor tables; walkers operate in place over caller-provided buffers
  (`tests/zero_alloc.rs` enforces this with a counting allocator).
- **Restricted walkers:** selected, range, truncated, and high-coset forms
  document which rows are final outputs; other rows may hold undefined
  intermediates and must not be consumed.
- **Validate before write:** every derived byte length and offset is checked
  before slicing and all runtime preconditions before any destination or
  scratch mutation; byte rows are nonempty, whole-element, and representable;
  canonicalization of padded binary lanes happens only after geometry
  validation passes.
- **Truncated-inverse premise:** the represented polynomial's novel-basis
  coefficients above the active prefix must vanish; checked geometry does not
  verify this semantic premise — document it.
- **Mutation vocabulary:** `_into` overwrites, `_assign` reads and replaces,
  `_add` accumulates, `_with` consumes reusable prepared state, `_scratch`
  borrows caller-owned workspace; the destination is first in every
  output-writing function.
- **NTT canonicalization:** execution canonicalizes every input lane before
  the first butterfly, so identities hold in field values and encoded bytes
  return unchanged when the input was canonical.
- **Dependencies & `no_std`:** runtime deps are exact-pinned registry
  releases — `fgf`, `simdispatch`, and optional `archmage` (`simd`) — chosen
  so `fgf` resolves the same versions and one `simdispatch`, one `archmage`,
  and one `Backend` type compile in any closure that also contains `fgf`.
  Without default features the crate is `no_std` plus `alloc`; `std` adds the
  shared plan and basis caches and `fgf` runtime support; `simd` implies
  `std`; `simd512` forwards fgf's 64-byte AVX-512 kernels to the dispatched
  `fgf` calls without changing the butterfly tiers.

---

## Backends, Coverage & Benchmarks

- **Dispatch:** `simdispatch` is the single source for backend detection,
  ordering, and the stack-wide downgrade-only `SIMD_BACKEND` override;
  `kernel::BUTTERFLY_FFT_TIERS` holds the tiers implemented by this crate;
  the cached `Selection` resolves once per process and `backend_for::<F>()`
  narrows to the fields with dedicated butterflies. No crate-local CPU probe,
  environment override, or second resolver.
- **Tiers:** own butterfly tiers are `v3_gfni_crypto`, `v3`, `v2` on
  x86-64/x86 (GFNI, AVX2, SSSE3 byte-row butterflies for one-byte degree-8
  binary fields and the `Rijndael16` tower). No AArch64 kernels: AArch64,
  WebAssembly, and wider fields report `Backend::Scalar`. `v4x` appears in
  `TIERS` only because the dependency's NTT and `fgf::ops` kernels reach it
  through `simd512`; no AVX-512 butterfly arm exists.
- **Tier evidence:** `tests/backend.rs` prints the requested override, the
  resolved additive backend, per-field backends, and fgf's own process and
  per-field backends, and pairs with `BUTTERFLY_FFT_REQUIRE_TIER` to fail
  closed when a forced tier did not actually execute. Unsupported upgrades
  fall back, so a green forced-tier run on a host lacking the tier is not
  execution evidence.
- **Coverage (`U7`):** `COV_IGNORE` is empty — every library line counts
  toward the ≥95% gate. CI runs the `native` shard plus Intel SDE shards
  (`v4x`, `v3_gfni_crypto`) via `.github/scripts/sde-runner.sh`.
- **Unsafe / Miri:** library code denies `unsafe` — every SIMD kernel is a
  safe `archmage` capability-token function over reference-based loads and
  stores. `MIRI` is empty, so `just validate miri` reports and skips; see
  `UNSAFE.md` for the test-only `CountingAllocator` residue.
- **Benchmarks (`B1–B5`):** the public target is `ntt`; `ntt_tuning` (requires
  `internals`) compares fused, batched, and packed execution whose timings
  stay out of `BENCHMARKS.md`; the `benchmarks/afft` competitor harness is
  dev-only and never part of the published package. Performance changes land
  with before/after pairs from one session pinned to `ETALE_CORE` with
  `RAYON_NUM_THREADS=1`; never publish a number without its `BENCHMARKS.md`
  record and never put numbers in prose or comments.
- **Tests:** public contracts belong in integration tests under `tests/`;
  private state belongs in local unit tests; deterministic helpers live in
  `tests/common`. Every documented identity has an independent behavioral
  check — never the implementation as its own oracle; formal derivatives are
  checked through monomial-basis differentiation. Every SIMD forward and
  inverse kernel is differentially tested against scalar field arithmetic,
  including tails, zero/one factors, nontrivial factors, and lengths
  straddling lane and unroll boundaries. Tests assert exact field values,
  failure variants, boundaries, and state preservation — never source text,
  Debug formatting, error wording, field copies, or forwarding; panic tests
  match only a stable operation-specific fragment. A bug fix includes a
  regression that fails for the observed bug.

---

## Documentation & Release

Public items and modules need summary sentences and complete errors, panics,
layout, and ownership contracts: third person, present tense, plain words, no
temporal status or history in prose, measurements linked rather than quoted.
Public files never cite private planning material. The package allowlist
covers sources, tests, benchmark targets, and user-facing release documents;
`AGENTS.md`, `BENCHMARKS.md`, the command surface, CI, and external harnesses
stay outside the package. `CHANGELOG.md` keeps an `Unreleased` section above
release entries; breaking entries include migration guidance.