# `butterfly-fft` Unsafe Residue Ledger

Library code in `src/` enforces `#![deny(unsafe_code)]` and owns zero unsafe:
every SIMD kernel is a safe `archmage` capability-token function over
reference-based loads and stores, and `benches/` contains no unsafe either.

The sole surviving `unsafe` residue in the library crate is the test-only
`GlobalAlloc` adapter used to prove steady-state zero-allocation guarantees.
Every `unsafe` item carries a per-item `#[allow(unsafe_code)]` and an
adjacent `SINCE–THUS` safety proof.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc` implementation) | Test-only allocator callbacks for the zero-allocation integration tests. Unchanged pointers and layouts forward to `std::alloc::System`; fallible TLS access and wrapping counter arithmetic prevent bookkeeping unwinding; each forwarding block states its caller-supplied obligations. |

The `benchmarks/afft` competitor harness is a separate `publish = false`
development crate with its own workspace, outside the library package; its
native competitor-FFI bindings are not part of this library's unsafe ledger.

`MIRI` is empty: the library owns no unsafe, so the MIRI validation check
reports and skips.