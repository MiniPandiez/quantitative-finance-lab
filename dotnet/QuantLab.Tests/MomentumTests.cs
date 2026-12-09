using QuantLab.Backtesting;
using Xunit;

namespace QuantLab.Tests;

public class MomentumTests
{
    [Fact]
    public void Is_long_only_when_the_price_has_risen_over_the_lookback()
    {
        var signals = new Momentum(2).Signals([10, 11, 12, 9, 12, 13]);

        Assert.Equal([0, 0, 1, 0, 0, 1], signals);
    }

    [Fact]
    public void A_future_price_does_not_change_earlier_signals()
    {
        var prices = PriceSimulator.Simulate(days: 100, drift: 0.05, volatility: 0.3, seed: 11);
        var changed = (double[])prices.Clone();
        changed[60] *= 2;

        Assert.Equal(new Momentum(20).Signals(prices)[..60], new Momentum(20).Signals(changed)[..60]);
    }

    [Fact]
    public void Rejects_a_lookback_below_one()
    {
        Assert.Throws<ArgumentOutOfRangeException>(() => new Momentum(0));
    }
}
