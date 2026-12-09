using QuantLab.Options;
using Xunit;

namespace QuantLab.Tests;

public class OptionTests
{
    private static readonly BlackScholesPricer Pricer = new();

    [Theory]
    [InlineData(OptionType.Call, 4.76)]
    [InlineData(OptionType.Put, 0.81)]
    public void Matches_textbook_example(OptionType type, double expected)
    {
        var value = Pricer.Value(new OptionContract(type, 40, 0.5), new MarketState(42, 0.10, 0.20));

        Assert.InRange(value.Price, expected - 0.005, expected + 0.005);
    }

    [Fact]
    public void Matches_the_python_library()
    {
        var value = Pricer.Value(new OptionContract(OptionType.Call, 105, 0.5), new MarketState(100, 0.04, 0.25));

        Assert.Equal(5.7799, value.Price, 3);
        Assert.Equal(0.4703, value.Delta, 3);
    }

    [Fact]
    public void Satisfies_put_call_parity()
    {
        var market = new MarketState(100, 0.03, 0.30);
        var call = Pricer.Value(new OptionContract(OptionType.Call, 95, 0.75), market);
        var put = Pricer.Value(new OptionContract(OptionType.Put, 95, 0.75), market);

        Assert.Equal(100 - 95 * Math.Exp(-0.03 * 0.75), call.Price - put.Price, 6);
    }

    [Fact]
    public void Delta_and_vega_agree_with_finite_differences()
    {
        const double h = 1e-3;
        var option = new OptionContract(OptionType.Call, 95, 0.75);
        double Price(double spot, double vol) => Pricer.Value(option, new MarketState(spot, 0.03, vol)).Price;
        var value = Pricer.Value(option, new MarketState(100, 0.03, 0.30));

        Assert.Equal((Price(100 + h, 0.30) - Price(100 - h, 0.30)) / (2 * h), value.Delta, 3);
        Assert.Equal((Price(100, 0.30 + h) - Price(100, 0.30 - h)) / (2 * h), value.Vega, 2);
    }

    [Theory]
    [InlineData(OptionType.Call)]
    [InlineData(OptionType.Put)]
    public void Implied_volatility_recovers_the_input(OptionType type)
    {
        var option = new OptionContract(type, 110, 1);
        var price = Pricer.Value(option, new MarketState(100, 0.02, 0.37)).Price;

        var vol = new ImpliedVolatilitySolver(Pricer).Solve(price, option, spot: 100, rate: 0.02);

        Assert.Equal(0.37, vol, 5);
    }

    [Fact]
    public void Rejects_unattainable_prices_and_invalid_inputs()
    {
        var option = new OptionContract(OptionType.Call, 100, 1);

        Assert.Throws<ArgumentOutOfRangeException>(() => new ImpliedVolatilitySolver(Pricer).Solve(1000, option, 100, 0));
        Assert.Throws<ArgumentOutOfRangeException>(() => new OptionContract(OptionType.Call, -1, 1));
        Assert.Throws<ArgumentOutOfRangeException>(() => Pricer.Value(option, new MarketState(100, 0, 0)));
    }
}
