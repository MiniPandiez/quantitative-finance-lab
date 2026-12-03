"""Technical indicators."""

from __future__ import annotations

import numpy as np


def sma(values, window: int) -> np.ndarray:
    """Simple moving average.

    The first ``window - 1`` entries are NaN because the average is undefined
    until a full window of observations exists.
    """
    v = np.asarray(values, dtype=float)
    if window < 1:
        raise ValueError("window must be at least 1")
    if window > len(v):
        raise ValueError("window cannot exceed the number of observations")

    cumulative = np.cumsum(np.insert(v, 0, 0.0))
    out = np.full(len(v), np.nan)
    out[window - 1 :] = (cumulative[window:] - cumulative[:-window]) / window
    return out
