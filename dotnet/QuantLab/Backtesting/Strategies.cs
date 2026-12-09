namespace QuantLab.Backtesting;

/// <summary>
/// A trading rule. Element t of the result is the position wanted after the
/// close of day t, and may only use prices up to and including day t.
/// </summary>
public interface ITradingStrategy
{
    double[] Signals(IReadOnlyList<double> prices);
}

public sealed class BuyAndHold : ITradingStrategy
{
    public double[] Signals(IReadOnlyList<double> prices) => Enumerable.Repeat(1.0, prices.Count).ToArray();
}

/// <summary>Long while the fast moving average is above the slow one, otherwise out of the market.</summary>
public sealed class MovingAverageCrossover : ITradingStrategy
{
    private readonly int _fast;
    private readonly int _slow;

    public MovingAverageCrossover(int fast, int slow)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(fast, 1);
        ArgumentOutOfRangeException.ThrowIfLessThanOrEqual(slow, fast);
        _fast = fast;
        _slow = slow;
    }

    public double[] Signals(IReadOnlyList<double> prices)
    {
        var fast = MovingAverage(prices, _fast);
        var slow = MovingAverage(prices, _slow);
        // Any comparison with NaN is false, so there is no position until both averages exist.
        return fast.Zip(slow, (f, s) => f > s ? 1.0 : 0.0).ToArray();
    }

    /// <summary>Simple moving average; NaN until a full window of prices exists.</summary>
    public static double[] MovingAverage(IReadOnlyList<double> values, int window)
    {
        var averages = new double[values.Count];
        var sum = 0.0;
        for (var i = 0; i < values.Count; i++)
        {
            sum += values[i];
            if (i >= window)
            {
                sum -= values[i - window];
            }

            averages[i] = i >= window - 1 ? sum / window : double.NaN;
        }

        return averages;
    }
}

/// <summary>Long while the price is higher than it was a fixed number of days ago (time-series momentum).</summary>
public sealed class Momentum : ITradingStrategy
{
    private readonly int _lookback;

    public Momentum(int lookback)
    {
        ArgumentOutOfRangeException.ThrowIfLessThan(lookback, 1);
        _lookback = lookback;
    }

    public double[] Signals(IReadOnlyList<double> prices) =>
        prices.Select((price, t) => t >= _lookback && price > prices[t - _lookback] ? 1.0 : 0.0).ToArray();
}
