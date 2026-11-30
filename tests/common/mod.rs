//! Shared deterministic inputs and independent oracles for the integration
//! tests.
//!
//! Every helper here is allocation-only test scaffolding: fixed-seed element
//! streams, byte packing, and the two naive oracles (`horner` for polynomial
//! evaluation and `direct_dft` for the multiplicative transform). The oracles
//! share no code with the crate under test.

use fgf::binary::{
    AES, FanPaar8, FanPaar16, FanPaar32, FanPaar64, Polynomial, RS, Rijndael16, Rijndael32,
    Rijndael64,
};
use fgf::extension::Extension;
use fgf::{Elem, Field, FieldBuffer, FieldElem, FiniteField};

/// AES-basis GF(2^8).
#[allow(dead_code)]
pub type Gf8B = FiniteField<2, 8, Polynomial<AES>>;
/// ISA-L/Reed-Solomon-basis GF(2^8).
#[allow(dead_code)]
pub type Gf8D = FiniteField<2, 8, Polynomial<RS>>;
/// Rijndael GF(2^16).
#[allow(dead_code)]
pub type Gf16 = FiniteField<2, 16, Extension<Rijndael16, 2>>;
/// Rijndael GF(2^32).
#[allow(dead_code)]
pub type Gf32 = FiniteField<2, 32, Extension<Rijndael32, 2>>;
/// Rijndael GF(2^64).
#[allow(dead_code)]
pub type Gf64 = FiniteField<2, 64, Extension<Rijndael64, 2>>;
/// Fan-Paar GF(2^8).
#[allow(dead_code)]
pub type Fp8 = FiniteField<2, 8, Extension<FanPaar8, 2>>;
/// Fan-Paar GF(2^16).
#[allow(dead_code)]
pub type Fp16 = FiniteField<2, 16, Extension<FanPaar16, 2>>;
/// Fan-Paar GF(2^32).
#[allow(dead_code)]
pub type Fp32 = FiniteField<2, 32, Extension<FanPaar32, 2>>;
/// Fan-Paar GF(2^64).
#[allow(dead_code)]
pub type Fp64 = FiniteField<2, 64, Extension<FanPaar64, 2>>;

/// A deterministic xorshift64 stream, shared so every suite consumes the
/// same input sequence for the same seed.
#[allow(dead_code)]
pub struct Rng(pub u64);

#[allow(dead_code)]
impl Rng {
    /// Start the stream at `seed`.
    #[must_use]
    pub fn new(seed: u64) -> Self {
        Self(seed)
    }

    /// The next 64 bits of the stream.
    pub fn next_u64(&mut self) -> u64 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        self.0
    }

    /// A canonical element decoded from the next word.
    pub fn elem<F: FieldBuffer>(&mut self) -> Elem<F> {
        F::decode(&self.next_u64().to_le_bytes()[..F::BYTES])
    }

    /// `count` canonical elements.
    pub fn elems<F: FieldBuffer>(&mut self, count: usize) -> Vec<Elem<F>> {
        (0..count).map(|_| self.elem::<F>()).collect()
    }

    /// `count` raw bytes.
    pub fn bytes(&mut self, count: usize) -> Vec<u8> {
        (0..count).map(|_| self.next_u64() as u8).collect()
    }
}

/// Horner evaluation of a monomial-basis polynomial at `point`.
#[allow(dead_code)]
pub fn horner<F: Field>(coefficients: &[Elem<F>], point: Elem<F>) -> Elem<F> {
    coefficients
        .iter()
        .rev()
        .fold(Elem::<F>::ZERO, |accumulator, &coefficient| {
            accumulator.mul(point).add(coefficient)
        })
}

/// Independent direct transform: `Y[k] = Σ_j x[j] · root^(j·k)`.
#[allow(dead_code)]
pub fn direct_dft<F: FieldBuffer>(input: &[Elem<F>], root: Elem<F>) -> Vec<Elem<F>> {
    let size = input.len();
    (0..size)
        .map(|k| {
            let mut total = Elem::<F>::ZERO;
            for (j, &value) in input.iter().enumerate() {
                let exponent = (j * k) % size;
                total = total.add(value.mul(root.pow(u128::from(exponent as u64))));
            }
            total
        })
        .collect()
}

/// Pack values little-endian, one lane per element.
#[allow(dead_code)]
// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks_mut`.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub fn pack<F: FieldBuffer>(values: &[Elem<F>]) -> Vec<u8> {
    let mut bytes = vec![0u8; values.len() * F::BYTES];
    for (slot, &value) in bytes.chunks_exact_mut(F::BYTES).zip(values) {
        F::encode(slot, value);
    }
    bytes
}

/// Unpack little-endian lanes into field elements.
#[allow(dead_code)]
// Stable Rust cannot use `F::BYTES` as the array length for `as_chunks`.
#[allow(clippy::chunks_exact_to_as_chunks)]
pub fn unpack<F: FieldBuffer>(bytes: &[u8]) -> Vec<Elem<F>> {
    bytes.chunks_exact(F::BYTES).map(F::decode).collect()
}
