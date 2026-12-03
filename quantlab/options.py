"""Black-Scholes pricing, Greeks and implied volatility for European options."""

from __future__ import annotations

from dataclasses import dataclass
from math import erf, exp, log, pi, sqrt


def _norm_cdf(x: float) -> float:
    return 0.5 * (1.0 + erf(x / sqrt(2.0)))


def _norm_pdf(x: float) -> float:
    return exp(-0.5 * x * x) / sqrt(2.0 * pi)


@dataclass(frozen=True)
class Greeks:
    """Price and sensitivities.

    Units: vega is per 1.00 change in volatility, rho per 1.00 change in the
    rate, theta per year. Divide by 100, 100 and 365 for the usual quoting
    conventions (per vol point, per 1% rate, per calendar day).
    """

    price: float
    delta: float
    gamma: float
    vega: float
    theta: float
    rho: float


def _validate(spot: float, strike: float, maturity: float, vol: float, option_type: str) -> None:
    if spot <= 0 or strike <= 0:
        raise ValueError("spot and strike must be positive")
    if maturity <= 0:
        raise ValueError("maturity must be positive")
    if vol <= 0:
        raise ValueError("vol must be positive")
    if option_type not in ("call", "put"):
        raise ValueError("option_type must be 'call' or 'put'")


def black_scholes(
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    vol: float,
    option_type: str = "call",
) -> Greeks:
    """Price a European option on a non-dividend-paying asset."""
    _validate(spot, strike, maturity, vol, option_type)

    sqrt_t = sqrt(maturity)
    d1 = (log(spot / strike) + (rate + 0.5 * vol**2) * maturity) / (vol * sqrt_t)
    d2 = d1 - vol * sqrt_t
    discount = exp(-rate * maturity)
    decay = -(spot * _norm_pdf(d1) * vol) / (2.0 * sqrt_t)

    if option_type == "call":
        price = spot * _norm_cdf(d1) - strike * discount * _norm_cdf(d2)
        delta = _norm_cdf(d1)
        theta = decay - rate * strike * discount * _norm_cdf(d2)
        rho = strike * maturity * discount * _norm_cdf(d2)
    else:
        price = strike * discount * _norm_cdf(-d2) - spot * _norm_cdf(-d1)
        delta = _norm_cdf(d1) - 1.0
        theta = decay + rate * strike * discount * _norm_cdf(-d2)
        rho = -strike * maturity * discount * _norm_cdf(-d2)

    gamma = _norm_pdf(d1) / (spot * vol * sqrt_t)
    vega = spot * _norm_pdf(d1) * sqrt_t
    return Greeks(price=price, delta=delta, gamma=gamma, vega=vega, theta=theta, rho=rho)


def implied_volatility(
    price: float,
    spot: float,
    strike: float,
    maturity: float,
    rate: float,
    option_type: str = "call",
    tol: float = 1e-10,
    max_iter: int = 200,
) -> float:
    """Solve for the volatility that reproduces ``price`` using bisection.

    Option prices are strictly increasing in volatility, so bisection always
    converges when the price lies inside the no-arbitrage bounds.
    """
    low_vol, high_vol = 1e-6, 5.0
    low_price = black_scholes(spot, strike, maturity, rate, low_vol, option_type).price
    high_price = black_scholes(spot, strike, maturity, rate, high_vol, option_type).price
    if not (low_price <= price <= high_price):
        raise ValueError("price is outside the range attainable with 0% to 500% volatility")

    for _ in range(max_iter):
        mid = 0.5 * (low_vol + high_vol)
        mid_price = black_scholes(spot, strike, maturity, rate, mid, option_type).price
        if abs(mid_price - price) < tol:
            return mid
        if mid_price < price:
            low_vol = mid
        else:
            high_vol = mid
    return 0.5 * (low_vol + high_vol)
