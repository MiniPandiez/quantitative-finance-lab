import numpy as np
import pytest

from quantlab import simulate_gbm


def test_same_seed_gives_same_path():
    assert np.array_equal(simulate_gbm(100, 0.08, 0.25, seed=1), simulate_gbm(100, 0.08, 0.25, seed=1))


def test_different_seeds_differ():
    assert not np.array_equal(simulate_gbm(100, 0.08, 0.25, seed=1), simulate_gbm(100, 0.08, 0.25, seed=2))


def test_path_starts_at_s0_and_stays_positive():
    path = simulate_gbm(500, 0.05, 0.4, s0=50.0, seed=3)
    assert len(path) == 500
    assert path[0] == 50.0
    assert (path > 0).all()


def test_zero_volatility_grows_deterministically():
    path = simulate_gbm(253, 0.10, 0.0, s0=100.0, seed=0)
    assert path[-1] == pytest.approx(100.0 * np.exp(0.10), rel=1e-9)


def test_log_return_moments_match_theory():
    # With many samples, per-period log-return mean/std approach (mu - sigma^2/2) dt and sigma sqrt(dt).
    mu, sigma, dt = 0.08, 0.25, 1 / 252
    path = simulate_gbm(200_000, mu, sigma, seed=11)
    log_returns = np.diff(np.log(path))
    standard_error = sigma * np.sqrt(dt) / np.sqrt(len(log_returns))
    assert log_returns.mean() == pytest.approx((mu - 0.5 * sigma**2) * dt, abs=4 * standard_error)
    assert log_returns.std(ddof=1) == pytest.approx(sigma * np.sqrt(dt), rel=0.01)


@pytest.mark.parametrize(
    "kwargs",
    [dict(n_days=1), dict(sigma=-0.1), dict(s0=0.0)],
)
def test_invalid_inputs_raise(kwargs):
    params = dict(n_days=10, mu=0.05, sigma=0.2, s0=100.0)
    params.update(kwargs)
    with pytest.raises(ValueError):
        simulate_gbm(**params)
