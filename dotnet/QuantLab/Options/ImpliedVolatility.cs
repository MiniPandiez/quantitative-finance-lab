namespace QuantLab.Options;

/// <summary>
/// Finds the volatility that reproduces an observed price, by bisection.
/// Works with any pricer whose price increases with volatility.
/// </summary>
public sealed class ImpliedVolatilitySolver(IOptionPricer pricer)
{
    private const double LowestVolatility = 1e-6;
    private const double HighestVolatility = 5.0;

    public double Solve(double observedPrice, OptionContract option, double spot, double rate, double tolerance = 1e-10)
    {
        double PriceAt(double vol) => pricer.Value(option, new MarketState(spot, rate, vol)).Price;

        var low = LowestVolatility;
        var high = HighestVolatility;
        if (observedPrice < PriceAt(low) || observedPrice > PriceAt(high))
        {
            throw new ArgumentOutOfRangeException(
                nameof(observedPrice), "No volatility between 0% and 500% gives this price.");
        }

        for (var i = 0; i < 200; i++)
        {
            var mid = 0.5 * (low + high);
            var price = PriceAt(mid);
            if (Math.Abs(price - observedPrice) < tolerance)
            {
                return mid;
            }

            if (price < observedPrice)
            {
                low = mid;
            }
            else
            {
                high = mid;
            }
        }

        return 0.5 * (low + high);
    }
}
