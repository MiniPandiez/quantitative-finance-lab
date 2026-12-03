"""Command-line demo: simulate a price path, backtest a crossover strategy, price an option."""

from __future__ import annotations

import argparse

from quantlab import black_scholes, crossover_backtest, performance_metrics, simulate_gbm


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--days", type=int, default=756, help="trading days to simulate")
    parser.add_argument("--mu", type=float, default=0.08, help="annual drift")
    parser.add_argument("--sigma", type=float, default=0.25, help="annual volatility")
    parser.add_argument("--fast", type=int, default=20)
    parser.add_argument("--slow", type=int, default=50)
    parser.add_argument("--cost-bps", type=float, default=0.0, help="cost per position change")
    parser.add_argument("--plot", metavar="PATH", help="save an equity-curve chart (needs matplotlib)")
    args = parser.parse_args()

    prices = simulate_gbm(args.days, args.mu, args.sigma, seed=args.seed)
    result = crossover_backtest(prices, args.fast, args.slow, cost_bps=args.cost_bps)

    print(f"Moving-average crossover ({args.fast}/{args.slow}) on {args.days} simulated days")
    print(f"{'':16}{'Return':>10}{'CAGR':>10}{'Vol':>10}{'Sharpe':>10}{'MaxDD':>10}")
    for label, rets in (("Strategy", result.strategy_returns), ("Buy & hold", result.buy_hold_returns)):
        m = performance_metrics(rets)
        print(
            f"{label:16}{m.total_return:>10.1%}{m.cagr:>10.1%}"
            f"{m.annual_volatility:>10.1%}{m.sharpe:>10.2f}{m.max_drawdown:>10.1%}"
        )

    option = black_scholes(100, 105, 0.5, 0.04, 0.25, "call")
    print(f"\nBlack-Scholes call (S=100, K=105, T=0.5, r=4%, vol=25%): {option.price:.4f}")
    print(f"delta={option.delta:.4f} gamma={option.gamma:.4f} vega={option.vega / 100:.4f} per vol point")

    if args.plot:
        import matplotlib

        matplotlib.use("Agg")
        import matplotlib.pyplot as plt

        plt.figure(figsize=(9, 4))
        plt.plot(result.strategy_equity, label="Strategy")
        plt.plot(result.buy_hold_equity, label="Buy & hold")
        plt.title("Equity curves (rebased to 100, simulated data)")
        plt.legend()
        plt.tight_layout()
        plt.savefig(args.plot, dpi=150)
        print(f"Saved chart to {args.plot}")


if __name__ == "__main__":
    main()
