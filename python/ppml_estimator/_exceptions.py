"""Public exception hierarchy for ppml-estimator."""


class PPMLError(Exception):
    """Base exception for ppml-estimator."""


class DataValidationError(PPMLError, ValueError):
    """Raised when normalized relational input violates the data contract."""


class FormulaError(PPMLError, ValueError):
    """Raised when a formula is outside the factorization-safe subset."""


class UnknownCategoryError(DataValidationError):
    """Raised when prediction data contains a category absent during fitting."""


class BackendError(PPMLError, RuntimeError):
    """Raised when a requested computational backend cannot be initialized."""


class PersistenceError(PPMLError, ValueError):
    """Raised when a saved model is corrupt or incompatible."""
