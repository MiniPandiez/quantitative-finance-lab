using QuantLab.Backtesting;
using Xunit;

namespace QuantLab.Tests;

public class BacktestTests
{
    private static double[] Prices() => PriceSimulator.Simulate(days: 300, drift: 0.05, volatility: 0.3, seed: 3);

    [Fact]
    public void Same_seed_gives_same_prices()
    {
        Assert.Equal(Prices(), Prices());
    }

    [Fact]
    public void Moving_average_is_undefined_until_the_window_is_full()
    {
        var average = MovingAverageCrossover.MovingAverage([1, 2, 3, 4], 2);

        Assert.True(double.IsNaN(average[0]));
        Assert.Equal([1.5, 2.5, 3.5], average[1..]);
    }

    [Fact]
    public void A_future_price_cannot_change_past_returns()
    {
        var prices = Prices();
        var changed = (double[])prices.Clone();
        changed[200] *= 1.5;
        var strategy = new MovingAverageCrossover(5, 20);
        var backtester = new Backtester();

        var before = backtester.DailyReturns(strategy, prices);
        var after = backtester.DailyReturns(strategy, changed);

        Assert.Equal(before[..199], after[..199]);
    }

    [Fact]
    public void Buy_and_hold_earns_the_price_change()
    {
        var prices = Prices();

        var returns = new Backtester().DailyReturns(new BuyAndHold(), prices);

        Assert.Equal(prices[^1] / prices[0] - 1, PerformanceMetrics.From(returns).TotalReturn, 9);
    }

    [Fact]
    public void Costs_reduce_returns()
    {
        var strategy = new MovingAverageCrossover(5, 20);

        var free = PerformanceMetrics.From(new Backtester().DailyReturns(strategy, Prices()));
        var costly = PerformanceMetrics.From(new Backtester(25).DailyReturns(strategy, Prices()));

        Assert.True(costly.TotalReturn < free.TotalReturn);
    }

    [Fact]
    public void Metrics_on_a_known_series()
    {
        var metrics = PerformanceMetrics.From([0.1, -0.5, 0.2]);

        Assert.Equal(1.1 * 0.5 * 1.2 - 1, metrics.TotalReturn, 12);
        Assert.Equal(-0.5, metrics.MaxDrawdown, 12);
    }

    [Fact]
    public void Rejects_invalid_settings()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new MovingAverageCrossover(20, 10));
        Assert.Throws<ArgumentOutOfRangeException>(() => new Backtester(-1));
    }
}
