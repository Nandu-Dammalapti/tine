"""Numeric conversion that rejects values whose meaning would be changed."""

import numpy as np


def _has_masked_values(values):
    if isinstance(values, np.ma.MaskedArray) and np.ma.is_masked(values):
        return True
    if isinstance(values, np.ndarray) and values.dtype.kind == "O":
        return any(isinstance(item, np.ma.MaskedArray) and np.ma.is_masked(item)
                   for item in values.flat)
    if isinstance(values, (list, tuple)):
        # A sequence can contain entire masked rows, not just missing scalars.
        return any(_has_masked_values(item) for item in values)
    return False


def observed_array(values, name, *, preserve_types=False):
    """Check for missing observations before np.asarray discards their mask."""
    if _has_masked_values(values):
        raise ValueError(f"{name} must not contain masked values")
    dtype = object if preserve_types and not isinstance(values, np.ndarray) else None
    try:
        return np.asarray(values, dtype=dtype)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(f"{name} must be convertible to a rectangular array") from None


def real_array(values, name):
    """Convert numeric inputs without turning booleans or complex values into reals.

    Preserve element types for sequences before NumPy can promote mixed values.
    Already numeric arrays use a fast path without a Python loop.
    """
    message = f"{name} must contain real numeric values, excluding booleans and complex numbers"
    raw = observed_array(values, name, preserve_types=True)
    try:
        if raw.dtype.kind in "bcmM":
            raise ValueError(message)
        if raw.dtype.kind == "O" and any(
            isinstance(value, (bool, np.bool_, complex, np.complexfloating))
            for value in raw.flat
        ):
            raise ValueError(message)
        return np.asarray(raw, dtype=float)
    except (TypeError, ValueError, OverflowError):
        raise ValueError(message) from None
