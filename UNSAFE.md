# `butterfly-fft` Unsafe Residue Ledger

Library code in `src/` enforces `#![deny(unsafe_code)]` and owns zero unsafe:
every SIMD kernel is a safe `archmage` capability-token function over
reference-based loads and stores, and `benches/` contains no unsafe either.

The sole surviving `unsafe` residue in the repository is the test-only
`GlobalAlloc` adapter used to prove steady-state zero-allocation guarantees
(`RULES.md` `A4`, `K1`). Every `unsafe` item carries a per-item
`#[allow(unsafe_code)]` and an adjacent `SINCE–THUS` safety proof.

| Where | Why unsafe remains |
| --- | --- |
| `tests/zero_alloc.rs`: `CountingAllocator` (`GlobalAlloc` implementation) | Test-only allocator callbacks for the zero-allocation integration tests. Unchanged pointers and layouts forward to `std::alloc::System`; fallible TLS access and wrapping counter arithmetic prevent bookkeeping unwinding; each forwarding block states its caller-supplied obligations. |

`MIRI` is empty: the library owns no unsafe, so the MIRI validation check
reports and skips.