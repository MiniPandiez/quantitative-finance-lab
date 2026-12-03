from math import exp

import pytest

from quantlab import black_scholes, implied_volatility

S, K, T, R, V = 100.0, 100.0, 1.0, 0.05, 0.20


def test_reference_values():
    # Standard textbook example (Hull): S=K=100, T=1, r=5%, vol=20%.
    call = black_scholes(S, K, T, R, V, "call")
    put = black_scholes(S, K, T, R, V, "put")
    assert call.price == pytest.approx(10.4506, abs=1e-4)
    assert put.price == pytest.approx(5.5735, abs=1e-4)
    assert call.delta == pytest.approx(0.6368, abs=1e-4)
    assert call.gamma == pytest.approx(0.018762, abs=1e-6)
    assert call.vega == pytest.approx(37.5240, abs=1e-3)


def test_put_call_parity():
    for spot, strike, t, r, v in [(100, 90, 0.5, 0.03, 0.3), (80, 100, 2.0, 0.01, 0.15), (100, 100, 0.1, 0.05, 0.5)]:
        call = black_scholes(spot, strike, t, r, v, "call").price
        put = black_scholes(spot, strike, t, r, v, "put").price
        assert call - put == pytest.approx(spot - strike * exp(-r * t), abs=1e-9)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_greeks_match_finite_differences(option_type):
    h = 1e-4

    def price(spot=S, maturity=T, rate=R, vol=V):
        return black_scholes(spot, K, maturity, rate, vol, option_type).price

    g = black_scholes(S, K, T, R, V, option_type)
    assert g.delta == pytest.approx((price(spot=S + h) - price(spot=S - h)) / (2 * h), abs=1e-6)
    assert g.gamma == pytest.approx((price(spot=S + h) - 2 * price() + price(spot=S - h)) / h**2, abs=1e-5)
    assert g.vega == pytest.approx((price(vol=V + h) - price(vol=V - h)) / (2 * h), abs=1e-5)
    assert g.rho == pytest.approx((price(rate=R + h) - price(rate=R - h)) / (2 * h), abs=1e-4)
    assert g.theta == pytest.approx(-(price(maturity=T + h) - price(maturity=T - h)) / (2 * h), abs=1e-4)


def test_deep_in_the_money_call_approaches_intrinsic_value():
    call = black_scholes(200, 100, 0.25, 0.02, 0.2, "call")
    assert call.price == pytest.approx(200 - 100 * exp(-0.02 * 0.25), abs=1e-6)
    assert call.delta == pytest.approx(1.0, abs=1e-6)


@pytest.mark.parametrize("option_type", ["call", "put"])
def test_implied_volatility_round_trip(option_type):
    price = black_scholes(S, 110, 0.75, R, 0.37, option_type).price
    assert implied_volatility(price, S, 110, 0.75, R, option_type) == pytest.approx(0.37, abs=1e-6)


def test_implied_volatility_rejects_arbitrage_prices():
    with pytest.raises(ValueError):
        implied_volatility(0.0, S, K, T, R, "call")


@pytest.mark.parametrize(
    "args",
    [(0, K, T, R, V), (S, 0, T, R, V), (S, K, 0, R, V), (S, K, T, R, 0)],
)
def test_invalid_inputs_raise(args):
    with pytest.raises(ValueError):
        black_scholes(*args)


def test_invalid_option_type_raises():
    with pytest.raises(ValueError):
        black_scholes(S, K, T, R, V, "straddle")
