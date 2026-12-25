# Changelog

All notable changes to butterfly-fft are documented here.

The format follows [Keep a Changelog](https://keepachangelog.com/en/1.1.0/), and
releases follow [Semantic Versioning](https://semver.org/).

## [Unreleased]

## [2.1.1] - 2026-12-25

### Changed

- Replaced scalar remainder loops in AVX-512 and GFNI radix-4 additive FFT
  kernels with narrower-vector SIMD tails and added packet-sized transform
  coverage in tests and benchmarks.
  [#63](https://github.com/nanithefkuc/butterfly-fft/issues/63).

## [2.1.0] - 2026-12-20

### Added

- 64-byte AVX-512 + GFNI (`Backend::V4x`) additive butterfly backend behind the
  `simd512` feature on x86-64 for AES GF(2^8), generic one-byte binary fields,
  and `Rijndael16` (radix-2 and radix-4, in-place and out-of-place).
  [#51](https://github.com/nanithefkuc/butterfly-fft/issues/51).
- Out-of-place and slice-of-slices additive byte-row transforms on
  `TransformPlan` (`forward_bytes_into`, `inverse_bytes_into`,
  `forward_byte_slices`, `inverse_byte_slices`, `forward_byte_slices_into`,
  `inverse_byte_slices_into`, and `forward_byte_slices_range`) so callers with
  separate row buffers can transform directly without copying through
  contiguous scratch. [#49](https://github.com/nanithefkuc/butterfly-fft/issues/49).

### Changed

- Precompute and cache-block narrow-row and `Backend::V2` NTT stages with
  pre-encoded leaf twiddles while routing wide non-scalar rows through
  `fgf::ops::butterfly_dit_stage_with`, and parallelize twiddle-table
  construction with interleaved power chains, top-down stage striding, and a
  branchless bit-reversal recurrence.
  [#59](https://github.com/nanithefkuc/butterfly-fft/issues/59).
- Avoid redundant element copying and allocation when constructing additive
  basis conversion plans and derivative tables, and improve loop locality in
  basis conversion helpers.
  [#60](https://github.com/nanithefkuc/butterfly-fft/issues/60).
- Relaxed dependency requirements in `Cargo.toml` from exact (`=`) pins to
  SemVer caret floors and migrated x86 SIMD kernels to `#[archmage::attune]`.
  [#58](https://github.com/nanithefkuc/butterfly-fft/issues/58).
- Precompute backend-specific butterfly multiplier constants when
  `TransformPlan` is constructed instead of rebuilding them per butterfly call.
  [#49](https://github.com/nanithefkuc/butterfly-fft/issues/49).
- Fuse two adjacent additive butterfly layers into radix-4 steps on the GFNI
  tier (one-byte fields and `Rijndael16`) and AVX2 tier (one-byte fields)
  across full, range, selected, and truncated walkers.
  [#49](https://github.com/nanithefkuc/butterfly-fft/issues/49).

## [2.0.7] - 2026-12-15

### Changed

- Pin `fgf = "=4.5.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#55](https://github.com/nanithefkuc/butterfly-fft/issues/55).

## [2.0.6] - 2026-12-10

### Changed

- Pin `fgf = "=4.4.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#47](https://github.com/nanithefkuc/butterfly-fft/issues/47).

## [2.0.5] - 2026-12-09

Re-publish of 2.0.4 with documentation and test corrections; no library
behavior changes.

### Fixed

- README dependency pins now match the manifest (`butterfly-fft = "=2.0.5"`,
  `fgf = "=4.3.2"`); the pins published with 2.0.4 named releases that do not
  resolve together in a downstream graph.
- Removed internal benchmark-host details from the shipped README performance
  section; public measurements live only in `BENCHMARKS.md`.
- Corrected the `UNSAFE.md` residue-scope claim to the library crate.
- The tuning-schedule rejection tests verify the destination buffer the
  schedules actually mutate instead of comparing helper parameters against
  copies of themselves, and rejected-geometry scratch preservation is
  asserted against the scratch regions themselves in the crate-local suite.

## [2.0.4] - 2026-12-09

### Changed

- Pin `fgf = "=4.3.2"`, `simdispatch = "=0.2.1"`, and `archmage = "=0.9.33"`.
  Consumers with a direct dependency on these crates must match those pins.
- Batch packed NTT row updates to close wide-row AFFT and NTT throughput gaps.
  [#23](https://github.com/nanithefkuc/butterfly-fft/issues/23)
- Prepare `TransformPlan` conversion factors on first use instead of eagerly at
  plan construction. [#29](https://github.com/nanithefkuc/butterfly-fft/issues/29)

## [2.0.3] - 2026-12-04

### Changed

- Pin `fgf = "=4.3.0"`. Consumers with a direct `fgf` dependency must match
  that pin.

## [2.0.2] - 2026-12-03

### Changed

- Pin `fgf = "=4.2.1"`. Consumers with a direct `fgf` dependency must match
  that pin.

## [2.0.1] - 2026-12-02

### Changed

- Pin `fgf = "=4.2.0"`. Consumers with a direct `fgf` dependency must match
  that pin. [#25](https://github.com/nanithefkuc/butterfly-fft/issues/25).

## [2.0.0] - 2026-11-30

### Added

- SIMD additive butterfly kernels dispatch for every one-byte degree-8
  binary field (`FiniteField<2, 8, Polynomial<AES>>`,
  `FiniteField<2, 8, Polynomial<RS>>`, `FiniteField<2, 8, Normal<_>>`,
  `FiniteField<2, 8, Cantor<_>>`, `FiniteField<2, 8, Extension<FanPaar8, 2>>`,
  and the other one-byte `BinaryField + FieldBuffer` types) plus the
  `Rijndael16` tower, on every tier
  the byte fields use: GFNI (`VGF2P8AFFINEQB` with a per-coefficient
  map built from field multiplication) and AVX2/SSSE3 split-nibble tables
  (#13).
- The `simd512` feature selects fgf's 64-byte AVX-512 tier for every
  dispatched fgf call. Butterfly tiers are unchanged (#13).
- `basis::evaluate_bytes_scratch` composes monomial-to-novel conversion
  with a forward byte transform, the evaluation counterpart of
  `interpolate_bytes_scratch` (#15).
- `NttPlan::with_root` builds an NTT over any `FieldBuffer` prime or
  extension field from an explicitly supplied primitive root (#15).

### Changed

- **Breaking:** the `fgf` dependency resolves the registry release `=4.1.0` and
  `simdispatch` the registry release `=0.2.0`, matching every other consumer
  in the closure, so one `fgf`, one `simdispatch`, and one `Backend` type
  compile in a graph that also contains the polynomial crates, and the crate
  adopts `fgf` 4.x's `BinaryField` + `FieldBuffer` markers in place of the
  removed `ButterflyKernels` trait (#13).
  Migration: update `fgf`, `simdispatch`, and `archmage` pins together,
  replace `ButterflyKernels` bounds with
  `fgf::binary::BinaryField + fgf::FieldBuffer`, and see fgf's
  [Migrating from 2.x](https://github.com/nanithefkuc/fgf/wiki/Migrating-from-2.x)
  and [Migrating from 3.x](https://github.com/nanithefkuc/fgf/wiki/Migrating-from-3.x)
  guides.
- **Breaking:** the public surface is one path per item (#15). The root
  `TransformPlan`, `NttPlan`, `pub mod error`, `pub mod kernel`, and
  `transform::MAX_LOG_SIZE` are gone: import
  [`transform::TransformPlan`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/transform/struct.TransformPlan.html),
  [`ntt::NttPlan`](https://docs.rs/butterfly-fft/2.0.0/butterfly_fft/ntt/struct.NttPlan.html),
  the error structs from `basis`/`ntt`, and the backend queries
  `Backend`, `backend`, and `backend_for` from the crate root. The coset
  constructor `TransformPlan::with_shift` is renamed `new_shifted`, and
  `with_basis_and_shift` names the variant that also takes a custom basis.
- **Breaking:** errors follow the umbrella E1–E4 classification (#15). The
  catch-all `TransformError`, `PlanError`, and `NttError` enums are removed.
  Runtime preconditions — sizes, row lengths, buffer, scratch, selection,
  range, and active-prefix geometry — panic before any buffer is touched;
  the remaining data-dependent outcomes are the single-condition structs
  `basis::DependentBasisError`, `basis::NoCantorBasisError`, and
  `ntt::InvalidRootError`. `CoordinateMap` construction returns
  `Result<_, DependentBasisError>`. Migration: remove matches on the deleted
  enums; invalid geometry now panics, so validate inputs before calling;
  match the three error structs where construction can still fail.
- Byte-row basis conversion prepares each subspace-polynomial dimension's
  coefficients once at plan construction instead of per row multiply (#16).

### Removed

- The AArch64 NEON butterfly kernels (`kernel/aarch64.rs`) are removed;
  `AArch64` and WebAssembly hosts run the portable scalar path (#13).
- The rejected `internals::FourStepPlan` and `internals::FourStepScratch`
  experimental four-step NTT surface is removed (#13). The stable `NttPlan`
  schedules cover the supported geometry; downstream experiments own their
  own scaffolding.

### Fixed

- Padded binary lanes canonicalize after all geometry checks across the
  additive byte-row walkers and the basis conversions (#14).
- `derivative_into_bytes` dispatches on `fgf::backend_for::<F>()`,
  including the `V4x` tier (#14).
- `derivative_plus_identity_bytes` takes the trivial-factor XOR fast path
  (#14).
- `forward_bytes_high_coset_range` handles `size == 2` (#14).
- `NttPlan::scratch` uses saturating arithmetic for its row-length bound
  (#14).

## [1.0.2] - 2026-09-24

### Changed

- The `fgf` dependency resolves the registry release `=1.2.1`, matching every
  other consumer in the closure, so one `fgf` and one `FieldKernels` trait
  compile in a graph that also contains the polynomial crates. The release
  adds vector broadcast-XOR coverage for the binary fields'
  `add_assign_scalar`/`sub_assign_scalar`.

## [1.0.1] - 2026-09-24

### Changed

- The `fgf` dependency resolves the registry release `=1.2.0`, matching every
  other consumer in the closure, so one `fgf` and one `FieldKernels` trait
  compile in a graph that also contains the polynomial crates.

## [1.0.0] - 2026-09-18

This dated entry describes the prepared 1.0.0 changes; it does not assert
that the package has been published.

### Changed (checked execution)

- **Breaking:** additive byte-row execution and coefficient conversion return
  `TransformError` for invalid row lengths and overflowing geometry instead
  of panicking. Selected, range, and truncated operations also return errors
  for invalid selections, ranges, and active prefixes. Handle or propagate
  these errors rather than catching a panic; rejected calls leave destination
  and scratch buffers unchanged.
- **Breaking:** `inverse_bytes_truncated_scratch_rows(active)` now returns
  `Result<usize, TransformError>`. Use
  `plan.inverse_bytes_truncated_scratch_rows(active)?` before allocating
  workspace, and handle an invalid active prefix.
- **Breaking:** `TransformLengthError` is replaced by the non-exhaustive
  `TransformError` enum. Replace struct construction or field access with
  `TransformError::BufferLength { expected, got }`, and handle geometry and
  workspace variants separately. Add a wildcard arm when matching any public
  error enum. `PlanError`, `TransformError`, and `NttError` implement
  `core::error::Error` with or without `std`.
- **Breaking:** four-step NTT experiments use `internals::FourStepPlan` and
  `internals::FourStepScratch`. Replace `internals::ntt_forward_fourstep`
  with explicit `FourStepPlan::<F>::new(size)`, `.scratch(row_len)`, and
  `.forward_bytes_scratch(rows, row_len, &mut scratch)`. Stable `NttPlan`
  preparation no longer builds experimental subplans, and `NttScratch` no
  longer contains experimental transpose state. The implementation compiles
  regardless of `internals`; the feature only exposes the facade.

### Changed (kernels)

- The SIMD butterfly kernels are safe `archmage` capability-token functions:
  every `#[target_feature] unsafe fn` and pointer-loop in `kernel/x86.rs`,
  `kernel/x86/gfni.rs`, and `kernel/aarch64.rs` is now a `#[arcane]`
  function taking the exact token its instructions require
  (`X64V3GfniCryptoToken`, `X64V3Token`, `X64V2Token`, `NeonToken`), walking
  the halves with reference-based loads and stores over chunk arrays. The
  crate-private `RawDispatch` proof is gone — the tokens are the proof — and
  the crate is now `#![deny(unsafe_code)]` with no unsafe surface and no
  residue. `archmage` 0.9.29 joins as a dependency of the `simd` feature,
  at the release `fgf` resolves.

### Fixed

- `basis::interpolate_bytes_scratch` validates the scratch geometry before
  transforming, so a rejected call leaves the input rows unchanged instead of
  half-transformed.

### Changed (NTT execution schedule)

- `NttPlan` selects fused, batched, or packed butterfly execution from the
  row geometry and field backend. Explicit controls remain available through
  `internals::ntt_forward_fused`, `ntt_forward_batched`, and
  `ntt_forward_packed`. These free functions take destination, row length,
  plan, and scratch in that order.
- **Breaking:** `NttError::ScratchTooSmall` is replaced by
  `ScratchRowTooSmall`, `ScratchBatchTooSmall`, and `ScratchTransposeTooSmall`.
  Match the relevant capacity variant rather than interpreting every shortage
  as row bytes. `NttScratch` includes bounded batch buffers; reuse with another
  plan requires sufficient row and batch capacity. Four-step transpose capacity
  is checked separately by `FourStepScratch`.

### Changed (naming and layout, fgf alignment)

- **Breaking:** the derivative pair takes the destination first with `_into`
  overwrite semantics: `derivative(coefficients, derivative)` becomes
  `derivative_into(derivative, coefficients)`, and
  `derivative_bytes(coefficients, row_len, derivative)` becomes
  `derivative_into_bytes(derivative, row_len, coefficients)`. The tuning
  schedules follow as `internals::derivative_into_bytes_sweep`,
  `derivative_into_bytes_gather`, and `derivative_into_bytes_overwrite`,
  all `(derivative, row_len, plan, coefficients)`.
- **Breaking:** `_scratch` marks every workspace-taking operation:
  `NttPlan::forward_bytes_scratch` and `inverse_bytes_scratch` (from
  `forward_bytes` / `inverse_bytes`),
  `novel_to_monomial_bytes_scratch` and `monomial_to_novel_bytes_scratch`
  (from `novel_to_monomial_bytes` / `monomial_to_novel_bytes`),
  `interpolate_bytes_scratch` (from `inverse_interpolate_bytes`), and
  `TransformPlan::inverse_bytes_truncated_scratch` (from
  `inverse_truncated_bytes`, with the sizing query
  `inverse_bytes_truncated_scratch_rows`).
- **Breaking:** restriction markers are spelled out and follow the layout
  marker: `forward_bytes_trunc_range` becomes
  `forward_bytes_truncated_range`.
- The crate-private `xor_scaled_bytes` wrapper is deleted; its call sites
  use `fgf::ops::mul_add`, whose zero/one fast paths and panic contract it
  duplicated.
- The crate-private backend-parameterized butterflies are renamed
  `fused_forward_backend` / `fused_inverse_backend`, keeping the `_with`
  suffix reserved for prepared state.
- Per-field kernel wiring moves to `kernel/fields.rs` and the recursive
  transform walkers to `transform/walk.rs`; `kernel.rs` and `transform.rs`
  keep the shared contracts. No public paths change.
- Crate documentation comes from `README.md` through
  `#![doc = include_str!]`, so the README examples compile as doctests; the
  README and package description cover the NTT family beside the additive
  FFT.
- `missing_docs` is denied rather than warned.
- `BENCHMARKS.md` contains public API and competitor measurements only.

### Changed (API reshape)

- **Breaking:** the `core` module is gone. `core::transform` is now
  [`transform`](butterfly_fft::transform), `core::kernel` is
  [`kernel`](butterfly_fft::kernel), and the factor tables live privately
  inside the transform subtree. `TransformPlan`, `NttPlan`, and the three
  error types are re-exported at the crate root.
- **Breaking:** `ShiftedPlan` is folded into `TransformPlan`:
  `TransformPlan::with_shift(size, basis, shift)` builds a coset plan,
  `point_element` is shift-aware (`shift ⊕ point`) for every plan, and
  `points()` lists the evaluation points. The `shifted` module is removed.
- **Breaking:** `NttError` lives in `error` (re-exported from `ntt`).
- **Breaking:** the per-tier `unsafe` kernel entries are no longer public
  API. `ButterflyKernels` keeps only `BUTTERFLY_TIERS`; the kernel entries
  moved to a crate-private trait whose safe functions require genuine
  `archmage` capability tokens. The public surface is fully safe.
- `xor_scaled_bytes` and `xor_scaled_bytes_rows` are no longer public:
  row scaling is `fgf::ops::mul_add`'s contract, and this crate's public
  kernels are the fused butterflies it owns.
- The scratch-taking basis conversions are renamed
  `novel_to_monomial_scratch` / `monomial_to_novel_scratch`, reserving the
  `_with` suffix for reusable prepared state.
- `CoordinateMap::of` is renamed `from_basis`, and `to_element` documents
  its panic on out-of-range coordinates.

### Changed (dependency sweep)

- **Breaking:** `NttPlan::forward_bytes_scratch`, `inverse_bytes_scratch`,
  and `scratch` reject a zero row length with `NttError::InvalidRowLength`,
  matching the additive byte-row APIs and the documented crate rule; they
  were previously accepted no-ops. A scratch built for a different element
  width now reports the new `NttError::ScratchFieldMismatch` instead of a
  self-contradictory `InvalidRowLength`, and `UnsupportedSize`'s message no
  longer blames a missing root when only the table cap rejected the size.
- **Breaking:** the `basis` module (`OrderedBasis`, `BitBasis`,
  `CoordinateMap`, `CantorBasis`, `point_of`) is bounded by
  `ButterflyKernels`, sealing it to binary extension fields; its GF(2)
  coordinate algebra silently misbehaved over prime fields.
- `Gf8D` (the `0x11D` Reed–Solomon interop field) implements
  `ButterflyKernels`, so additive plans and basis conversion work over it on
  the portable scalar backend.
- The `internals` surface is a single re-export-only facade. Tuning derivative
  functions take `(derivative, row_len, plan, coefficients)`;
  `internals::plan_table` takes the plan. Their implementation no longer
  depends on the feature being enabled.
- `TransformPlan::inverse_bytes_truncated_scratch` documents its
  precondition: the evaluations must be the forward transform of a
  polynomial whose novel-basis coefficients `active..` vanish.

- Removed the `rs` feature and RS-specific encoding, locator, recovery, and
  targeted-solve helpers. Systematic Reed-Solomon codec algorithms now live in
  `srs`; this crate exposes only codec-neutral transform operations.


### Added

- `ntt` module: a second transform family over the same object, a radix-two
  Cooley-Tukey multiplicative (number-theoretic) transform. `NttPlan`
  precomputes the root of unity, bit-reversal permutation, both twiddle
  directions, and the `n^-1` scale, so `forward_bytes_scratch` and
  `inverse_bytes_scratch` run over packed byte rows with no allocation and
  no coefficient preparation.
  Goldilocks and `QuadMersenne31` admit sizes to `2^20`; base `Mersenne31`
  admits sizes one and two, and binary fields admit only the identity.
- `TransformPlan::vanishing_polynomial` returns the dense monomial
  coefficients of the domain vanishing polynomial `G(X)` for both subspace and
  affine-coset domains, and `TransformPlan::shift` exposes the coset shift.
- `basis::interpolate_bytes_scratch` composes inverse transform with
  novel-to-monomial conversion for allocation-free received-word
  interpolation, and `TransformPlan::derivative_plus_identity_bytes`
  computes `c + D(c)` in place for workflows that evaluate only at roots
  of `c`.

### Changed

- **Breaking:** field types come from the exact registry dependency
  `fgf = "=1.1.0"` instead of the git dependency. Consumers must use the same
  package source and version to share field types with transform plans.
  Serialization uses `Field::decode`/`Field::encode`, and tower decomposition
  uses `Elem::to_components`. The minimum supported Rust version is 1.93.
- Updated the AArch64 butterfly helpers and README example to use public
  element constructors and raw-value accessors. The standalone AFFT
  comparison project uses the same registry field dependency.
- Renamed the crate from `cafft` to `butterfly-fft`, including its package,
  library identifier, repository URL, and dependent feature paths.
- Replaced the former `fff` field dependency with `fgf`, preserving transform,
  basis-conversion, dispatch, and allocation behavior.
- Took up fgf's tightened field-element encapsulation: the x86 butterfly
  kernels and the kernel unit tests construct and read `gf8b`/`gf16`
  elements through `Elem::from_raw`/`Elem::to_raw` instead of the tuple
  field, which fgf narrowed to crate visibility. No behavior change.
- `TransformPlan::derivative_into_bytes` selects source-sweep,
  overwrite-first, or destination-gather execution by row geometry and backend.
- Transform byte walkers use fused base cases for small dimensions.
- Fused butterflies gained a unit-coefficient fast path alongside the
  zero-coefficient path: `c = 1` runs as two XOR passes with no field
  multiply.
- The benchmark harness tracks the crate's `fgf` pin again (`Gf8B` rename)
  and compares GF(2^16) against leopard on the same Cantor basis. Exact `D(c)`
  and decoder-equivalent `c + D(c)` are now separate persistent-buffer series;
  the prior comparison mislabeled Leopard's in-place augmented derivative as
  an exact derivative and biased cache setup toward its single buffer.

[Unreleased]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.1.0...HEAD
[2.1.0]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.7...v2.1.0
[2.0.7]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.6...v2.0.7
[2.0.6]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.5...v2.0.6
[2.0.5]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.4...v2.0.5
[2.0.4]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.3...v2.0.4
[2.0.3]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.2...v2.0.3
[2.0.2]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.1...v2.0.2
[2.0.1]: https://github.com/nanithefkuc/butterfly-fft/compare/v2.0.0...v2.0.1
[2.0.0]: https://github.com/nanithefkuc/butterfly-fft/compare/v1.0.0...v2.0.0
[1.0.0]: https://github.com/nanithefkuc/butterfly-fft/releases/tag/v1.0.0
