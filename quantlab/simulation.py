"""Stock price simulation with geometric Brownian motion (GBM)."""

from __future__ import annotations

import numpy as np


def simulate_gbm(
    n_days: int,
    mu: float,
    sigma: float,
    s0: float = 100.0,
    seed: int | None = None,
    periods_per_year: int = 252,
) -> np.ndarray:
    """Simulate one GBM price path using the exact log-normal solution.

    S[t+1] = S[t] * exp((mu - sigma^2 / 2) * dt + sigma * sqrt(dt) * Z),  Z ~ N(0, 1)

    Args:
        n_days: Number of price observations, including the starting price.
        mu: Annualized drift (0.08 means 8% per year).
        sigma: Annualized volatility (0.25 means 25% per year).
        s0: Starting price.
        seed: Seed for reproducible paths.
        periods_per_year: Trading periods per year (252 for daily data).

    Returns:
        Array of length ``n_days`` that starts at ``s0``.
    """
    if n_days < 2:
        raise ValueError("n_days must be at least 2")
    if sigma < 0:
        raise ValueError("sigma must be non-negative")
    if s0 <= 0:
        raise ValueError("s0 must be positive")

    rng = np.random.default_rng(seed)
    dt = 1.0 / periods_per_year
    shocks = rng.standard_normal(n_days - 1)
    log_returns = (mu - 0.5 * sigma**2) * dt + sigma * np.sqrt(dt) * shocks
    log_path = np.concatenate(([0.0], np.cumsum(log_returns)))
    return s0 * np.exp(log_path)
