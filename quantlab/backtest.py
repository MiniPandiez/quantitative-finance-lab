"""Moving-average crossover backtest and performance metrics."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from .indicators import sma


@dataclass(frozen=True)
class Metrics:
    total_return: float
    cagr: float
    annual_volatility: float
    sharpe: float
    max_drawdown: float


@dataclass(frozen=True)
class BacktestResult:
    strategy_equity: np.ndarray
    buy_hold_equity: np.ndarray
    strategy_returns: np.ndarray
    buy_hold_returns: np.ndarray
    positions: np.ndarray


def performance_metrics(returns, periods_per_year: int = 252) -> Metrics:
    """Summarize a series of periodic simple returns (risk-free rate assumed zero)."""
    r = np.asarray(returns, dtype=float)
    if len(r) < 2:
        raise ValueError("at least two returns are required")

    equity = np.cumprod(1.0 + r)
    final = equity[-1]
    years = len(r) / periods_per_year
    cagr = final ** (1.0 / years) - 1.0 if final > 0 else -1.0

    sd = r.std(ddof=1)
    sharpe = float(r.mean() / sd * np.sqrt(periods_per_year)) if sd > 0 else 0.0

    curve = np.concatenate(([1.0], equity))
    drawdown = curve / np.maximum.accumulate(curve) - 1.0

    return Metrics(
        total_return=float(final - 1.0),
        cagr=float(cagr),
        annual_volatility=float(sd * np.sqrt(periods_per_year)),
        sharpe=sharpe,
        max_drawdown=float(drawdown.min()),
    )


def crossover_backtest(prices, fast: int, slow: int, cost_bps: float = 0.0) -> BacktestResult:
    """Backtest a long-or-flat moving-average crossover against buy-and-hold.

    The strategy is long while the fast SMA is above the slow SMA and flat
    otherwise. The signal observed at the close of day ``t-1`` sets the position
    held over day ``t``, so no future information is used (no look-ahead bias).

    Args:
        prices: Price series.
        fast: Fast SMA window (days).
        slow: Slow SMA window (days); must exceed ``fast``.
        cost_bps: Transaction cost in basis points charged on each position change.
    """
    p = np.asarray(prices, dtype=float)
    if fast < 1 or slow <= fast:
        raise ValueError("require 1 <= fast < slow")
    if len(p) <= slow:
        raise ValueError("need more prices than the slow window")
    if cost_bps < 0:
        raise ValueError("cost_bps must be non-negative")

    fast_ma, slow_ma = sma(p, fast), sma(p, slow)
    ready = ~(np.isnan(fast_ma) | np.isnan(slow_ma))
    signal = np.where(ready & (fast_ma > slow_ma), 1.0, 0.0)

    # Position held over day t is the signal from day t-1.
    position = np.concatenate(([0.0], signal[:-1]))
    asset_returns = p[1:] / p[:-1] - 1.0
    turnover = np.abs(np.diff(position))
    strategy_returns = position[1:] * asset_returns - turnover * cost_bps / 1e4

    def equity(returns: np.ndarray) -> np.ndarray:
        return 100.0 * np.concatenate(([1.0], np.cumprod(1.0 + returns)))

    return BacktestResult(
        strategy_equity=equity(strategy_returns),
        buy_hold_equity=equity(asset_returns),
        strategy_returns=strategy_returns,
        buy_hold_returns=asset_returns,
        positions=position,
    )
