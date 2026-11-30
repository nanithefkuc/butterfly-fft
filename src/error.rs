//! Single-condition error types for the crate's fallible constructors.

/// The supplied basis elements are linearly dependent over GF(2).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct DependentBasisError {}

impl ::core::fmt::Display for DependentBasisError {
    fn fmt(&self, formatter: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        write!(
            formatter,
            "basis elements are linearly dependent over GF(2)"
        )
    }
}

impl ::core::error::Error for DependentBasisError {}

/// The Cantor chain `v_i² + v_i = v_{i-1}` cannot be completed for this
/// field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct NoCantorBasisError {
    /// The step at which the chain broke or failed independence.
    ///
    /// A value below the field's degree names the first missing chain link
    /// `v_dimension`, whose quadratic has no root. A value equal to the
    /// degree means every link was built but the finished elements failed
    /// the final GF(2)-independence check.
    pub dimension: usize,
}

impl ::core::fmt::Display for NoCantorBasisError {
    fn fmt(&self, formatter: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        write!(
            formatter,
            "no Cantor basis for this field: chain incomplete at step {}",
            self.dimension
        )
    }
}

impl ::core::error::Error for NoCantorBasisError {}

/// The supplied element is not a primitive `size`-th root of unity in the
/// field.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[non_exhaustive]
pub struct InvalidRootError {}

impl ::core::fmt::Display for InvalidRootError {
    fn fmt(&self, formatter: &mut ::core::fmt::Formatter<'_>) -> ::core::fmt::Result {
        write!(
            formatter,
            "element is not a primitive root of unity of the requested order"
        )
    }
}

impl ::core::error::Error for InvalidRootError {}

#[cfg(test)]
mod tests {
    use super::{DependentBasisError, InvalidRootError, NoCantorBasisError};
    use ::alloc::string::ToString;

    fn assert_error<E: ::core::error::Error>(error: &E) {
        assert_ne!(error.to_string(), "");
    }

    #[test]
    fn dependent_basis_error_is_displayable_and_an_error() {
        assert_error(&DependentBasisError {});
    }

    #[test]
    fn no_cantor_basis_error_is_displayable_and_an_error() {
        assert_error(&NoCantorBasisError { dimension: 3 });
    }

    #[test]
    fn invalid_root_error_is_displayable_and_an_error() {
        assert_error(&InvalidRootError {});
    }
}
