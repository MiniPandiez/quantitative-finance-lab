namespace QuantLab.Backtesting;

/// <summary>Seeded geometric Brownian motion with daily steps.</summary>
public static class PriceSimulator
{
    public static double[] Simulate(int days, double drift, double volatility, int seed, double start = 100)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(days, 1);
        ArgumentOutOfRangeException.ThrowIfNegative(volatility);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(start);

        var random = new Random(seed);
        const double dt = 1.0 / 252;
        var prices = new double[days + 1];
        prices[0] = start;
        for (var i = 1; i <= days; i++)
        {
            // Box-Muller transform; 1 - NextDouble() is never zero, so the log is safe.
            var z = Math.Sqrt(-2 * Math.Log(1 - random.NextDouble())) * Math.Cos(2 * Math.PI * random.NextDouble());
            prices[i] = prices[i - 1] * Math.Exp((drift - 0.5 * volatility * volatility) * dt + volatility * Math.Sqrt(dt) * z);
        }

        return prices;
    }
}
