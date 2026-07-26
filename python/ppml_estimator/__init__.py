"""Factorized elastic-net Poisson pseudo-maximum-likelihood estimation."""

from . import _core
from ._dataset import FactorizedDataset, FormulaSchema
from ._estimator import PPMLElasticNet, available_devices
from ._exceptions import (
    BackendError,
    DataValidationError,
    FormulaError,
    PersistenceError,
    PPMLError,
    UnknownCategoryError,
)

__version__ = _core.__version__

__all__ = [
    "BackendError",
    "DataValidationError",
    "FactorizedDataset",
    "FormulaError",
    "FormulaSchema",
    "PPMLElasticNet",
    "PPMLError",
    "PersistenceError",
    "UnknownCategoryError",
    "__version__",
    "available_devices",
]
