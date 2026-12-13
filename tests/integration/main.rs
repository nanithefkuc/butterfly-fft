//! Consolidated integration test suite.

#[path = "../common/mod.rs"]
mod common;

#[cfg(feature = "std")]
mod execution_variants;
#[cfg(feature = "std")]
mod extensions;
mod fields;
mod ntt;
mod padded_binary;
