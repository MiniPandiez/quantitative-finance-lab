import numpy as np
import pytest

from quantlab import crossover_backtest, performance_metrics, simulate_gbm


def test_no_look_ahead_bias():
    # Results for the first k days must not change when later prices change.
    prices = simulate_gbm(400, 0.08, 0.25, seed=5)
    k = 250
    altered = prices.copy()
    altered[k:] *= 3.0  # drastic change to the "future"
    full = crossover_backtest(prices, 20, 50)
    other = crossover_backtest(altered, 20, 50)
    assert np.allclose(full.strategy_returns[: k - 1], other.strategy_returns[: k - 1])
    assert np.array_equal(full.positions[:k], other.positions[:k])


def test_flat_until_slow_average_is_available():
    prices = simulate_gbm(300, 0.08, 0.25, seed=2)
    result = crossover_backtest(prices, 10, 40)
    assert (result.positions[:40] == 0).all()


def test_uptrend_stays_long_and_matches_buy_and_hold_after_warmup():
    prices = 100 * 1.001 ** np.arange(300)
    result = crossover_backtest(prices, 5, 20)
    assert result.positions[21:].min() == 1.0
    assert result.strategy_equity[-1] <= result.buy_hold_equity[-1]


def test_costs_reduce_returns():
    prices = simulate_gbm(756, 0.08, 0.25, seed=9)
    free = crossover_backtest(prices, 10, 30, cost_bps=0)
    costly = crossover_backtest(prices, 10, 30, cost_bps=25)
    assert costly.strategy_equity[-1] < free.strategy_equity[-1]
    assert np.array_equal(costly.buy_hold_returns, free.buy_hold_returns)


def test_equity_curves_start_at_100_and_have_matching_length():
    prices = simulate_gbm(200, 0.05, 0.2, seed=4)
    r = crossover_backtest(prices, 5, 20)
    assert r.strategy_equity[0] == r.buy_hold_equity[0] == 100.0
    assert len(r.strategy_equity) == len(prices)


@pytest.mark.parametrize("fast,slow", [(20, 20), (30, 10), (0, 10), (5, 500)])
def test_invalid_windows_raise(fast, slow):
    with pytest.raises(ValueError):
        crossover_backtest(simulate_gbm(100, 0.05, 0.2, seed=1), fast, slow)


def test_metrics_on_constant_returns():
    m = performance_metrics([0.01] * 252)
    assert m.total_return == pytest.approx(1.01**252 - 1)
    assert m.cagr == pytest.approx(m.total_return)  # exactly one year
    assert m.annual_volatility == pytest.approx(0.0, abs=1e-12)
    assert m.sharpe == 0.0  # zero volatility is reported as 0, not infinity
    assert m.max_drawdown == 0.0


def test_max_drawdown_known_value():
    # Up 10%, then down 20%, then up 5%: peak 1.10, trough 0.88 -> -20%.
    m = performance_metrics([0.10, -0.20, 0.05])
    assert m.max_drawdown == pytest.approx(-0.20)


def test_sharpe_matches_definition():
    rets = np.array([0.01, -0.005, 0.007, 0.002, -0.001, 0.004])
    expected = rets.mean() / rets.std(ddof=1) * np.sqrt(252)
    assert performance_metrics(rets).sharpe == pytest.approx(expected)


def test_metrics_require_two_returns():
    with pytest.raises(ValueError):
        performance_metrics([0.01])
