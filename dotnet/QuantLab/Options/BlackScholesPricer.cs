namespace QuantLab.Options;

/// <summary>Anything that can value an option. Other models can be added without changing callers.</summary>
public interface IOptionPricer
{
    Valuation Value(OptionContract option, MarketState market);
}

/// <summary>The closed-form Black-Scholes model.</summary>
public sealed class BlackScholesPricer : IOptionPricer
{
    public Valuation Value(OptionContract option, MarketState market)
    {
        ArgumentNullException.ThrowIfNull(option);
        ArgumentNullException.ThrowIfNull(market);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(market.Spot);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(market.Volatility);

        var (spot, rate, vol) = market;
        var strike = option.Strike;
        var maturity = option.MaturityYears;
        var sqrtT = Math.Sqrt(maturity);
        var d1 = (Math.Log(spot / strike) + (rate + 0.5 * vol * vol) * maturity) / (vol * sqrtT);
        var d2 = d1 - vol * sqrtT;
        var discount = Math.Exp(-rate * maturity);

        var gamma = Normal.Pdf(d1) / (spot * vol * sqrtT);
        var vega = spot * Normal.Pdf(d1) * sqrtT;
        var decay = -(spot * Normal.Pdf(d1) * vol) / (2 * sqrtT);

        return option.Type switch
        {
            OptionType.Call => new Valuation(
                Price: spot * Normal.Cdf(d1) - strike * discount * Normal.Cdf(d2),
                Delta: Normal.Cdf(d1),
                Gamma: gamma,
                Vega: vega,
                Theta: decay - rate * strike * discount * Normal.Cdf(d2),
                Rho: strike * maturity * discount * Normal.Cdf(d2)),
            OptionType.Put => new Valuation(
                Price: strike * discount * Normal.Cdf(-d2) - spot * Normal.Cdf(-d1),
                Delta: Normal.Cdf(d1) - 1,
                Gamma: gamma,
                Vega: vega,
                Theta: decay + rate * strike * discount * Normal.Cdf(-d2),
                Rho: -strike * maturity * discount * Normal.Cdf(-d2)),
            _ => throw new ArgumentOutOfRangeException(nameof(option), "Unknown option type."),
        };
    }
}
