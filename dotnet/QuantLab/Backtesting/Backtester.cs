namespace QuantLab.Backtesting;

public sealed record PerformanceMetrics(double TotalReturn, double AnnualVolatility, double Sharpe, double MaxDrawdown)
{
    /// <summary>Summarizes daily simple returns, with a zero risk-free rate.</summary>
    public static PerformanceMetrics From(IReadOnlyList<double> returns, int periodsPerYear = 252)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(returns.Count, 2);

        var mean = returns.Average();
        var deviation = Math.Sqrt(returns.Sum(r => (r - mean) * (r - mean)) / (returns.Count - 1));

        double equity = 1, peak = 1, maxDrawdown = 0;
        foreach (var r in returns)
        {
            equity *= 1 + r;
            peak = Math.Max(peak, equity);
            maxDrawdown = Math.Min(maxDrawdown, equity / peak - 1);
        }

        return new PerformanceMetrics(
            TotalReturn: equity - 1,
            AnnualVolatility: deviation * Math.Sqrt(periodsPerYear),
            Sharpe: deviation > 0 ? mean / deviation * Math.Sqrt(periodsPerYear) : 0,
            MaxDrawdown: maxDrawdown);
    }
}

/// <summary>
/// Runs a strategy over a price series. The engine, not the strategy, applies
/// the one-day delay: the signal from day t-1 is the position held over day t.
/// </summary>
public sealed class Backtester(double costBasisPoints = 0)
{
    private readonly double _costRate = costBasisPoints >= 0
        ? costBasisPoints / 10_000
        : throw new ArgumentOutOfRangeException(nameof(costBasisPoints));

    public double[] DailyReturns(ITradingStrategy strategy, IReadOnlyList<double> prices)
    {
        ArgumentNullException.ThrowIfNull(strategy);
        ArgumentOutOfRangeException.ThrowIfLessThan(prices.Count, 2);

        var signals = strategy.Signals(prices);
        var returns = new double[prices.Count - 1];
        var previous = 0.0;
        for (var t = 1; t < prices.Count; t++)
        {
            var position = signals[t - 1];
            var assetReturn = prices[t] / prices[t - 1] - 1;
            returns[t - 1] = position * assetReturn - Math.Abs(position - previous) * _costRate;
            previous = position;
        }

        return returns;
    }
}
