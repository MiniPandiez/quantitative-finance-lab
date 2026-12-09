# Quantitative Finance Lab

[![CI](https://github.com/MiniPandiez/quantitative-finance-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/MiniPandiez/quantitative-finance-lab/actions/workflows/ci.yml)

A small, tested Python library for three core quantitative-finance tasks:

1. **Price simulation** with geometric Brownian motion (seeded, reproducible).
2. **Strategy backtesting** of a moving-average crossover against buy-and-hold, with Sharpe ratio, CAGR, volatility and maximum drawdown, optional transaction costs, and no look-ahead bias.
3. **Options pricing** with the Black-Scholes model, the Greeks, and implied volatility.

**[Try the live browser demo](https://minipandiez.github.io/#projects)** of the backtester and pricer on my portfolio.

## Design notes

- **No look-ahead bias.** The signal observed at the close of day *t-1* sets the position held over day *t*. A test confirms that changing future prices never changes past positions or returns.
- **Correctness is tested against independent references.** Option prices and Greeks are checked against textbook values, put-call parity, and finite-difference derivatives of the pricing function itself. Implied volatility is checked by round-trip.
- **Honest edge cases.** Zero-volatility series report a Sharpe ratio of 0 rather than infinity. Prices outside no-arbitrage bounds raise an error instead of returning nonsense.

## Quick start

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install -r requirements-dev.txt

python main.py                   # demo with defaults
python main.py --fast 10 --slow 40 --cost-bps 5 --plot equity.png
pytest                           # 39 tests
```

Example output (`python main.py`, seed 42, simulated data):

```text
Moving-average crossover (20/50) on 756 simulated days
                    Return      CAGR       Vol    Sharpe     MaxDD
Strategy            -32.0%    -12.1%     14.3%     -0.83    -33.3%
Buy & hold          -29.5%    -11.0%     24.7%     -0.35    -42.9%

Black-Scholes call (S=100, K=105, T=0.5, r=4%, vol=25%): 5.7799
delta=0.4703 gamma=0.0225 vega=0.2813 per vol point
```

On a random-walk price series there is no trend to exploit, so a crossover strategy has no systematic edge. Results vary by seed, and that is the expected outcome, not a bug.

## Usage

```python
from quantlab import simulate_gbm, crossover_backtest, performance_metrics, black_scholes, implied_volatility

prices = simulate_gbm(n_days=756, mu=0.08, sigma=0.25, seed=42)
result = crossover_backtest(prices, fast=20, slow=50, cost_bps=5)
print(performance_metrics(result.strategy_returns))

option = black_scholes(spot=100, strike=105, maturity=0.5, rate=0.04, vol=0.25, option_type="call")
print(option.price, option.delta)
print(implied_volatility(option.price, 100, 105, 0.5, 0.04, "call"))  # ~0.25
```

## Project structure

```text
quantlab/
  simulation.py   # simulate_gbm
  indicators.py   # sma
  backtest.py     # crossover_backtest, performance_metrics
  options.py      # black_scholes, Greeks, implied_volatility
tests/            # pytest suite (39 tests)
main.py           # command-line demo
```

## C# / .NET version

[`dotnet/`](dotnet) re-implements the pricer and backtester in C# on .NET 10, with an object-oriented design:

| Design choice | Where |
|---|---|
| `IOptionPricer` interface, so another pricing model can be added without changing callers | [`BlackScholesPricer.cs`](dotnet/QuantLab/Options/BlackScholesPricer.cs) |
| The implied volatility solver receives its pricer through the constructor (dependency injection) | [`ImpliedVolatility.cs`](dotnet/QuantLab/Options/ImpliedVolatility.cs) |
| `ITradingStrategy` interface with three strategies (moving-average crossover, momentum, buy-and-hold), and the one-day delay enforced by the engine | [`Backtester.cs`](dotnet/QuantLab/Backtesting/Backtester.cs) |
| Records that cannot hold an invalid option contract | [`OptionContract.cs`](dotnet/QuantLab/Options/OptionContract.cs) |

```bash
dotnet test dotnet/QuantLab.Tests       # 18 xUnit tests
dotnet run --project dotnet/QuantLab.Cli
```

The two versions use different random number generators, so the same seed gives different price paths. Option values match.

## TypeScript and React version

The pricer is also ported to TypeScript in [options-strategy-analyzer](https://github.com/MiniPandiez/options-strategy-analyzer), a React app that builds multi-leg options strategies, finds exact break-evens and stress-tests them. [Try it live](https://minipandiez.github.io/options-strategy-analyzer/). It checks the same reference values (call price 5.7799, delta 0.4703).

## Methods

- **GBM:** `S[t+1] = S[t] * exp((mu - sigma^2/2) dt + sigma sqrt(dt) Z)` with `Z ~ N(0,1)` and `dt = 1/252`.
- **Sharpe ratio:** mean periodic return divided by sample standard deviation, annualized by `sqrt(252)`, with a zero risk-free rate.
- **Black-Scholes:** closed-form European option price on a non-dividend-paying asset. Normal CDF computed with `math.erf`.

## Limitations

Simulated prices only, one asset, long-or-flat positions, no dividends, no slippage or market impact. This is an educational project, not investment advice.

## License

MIT
