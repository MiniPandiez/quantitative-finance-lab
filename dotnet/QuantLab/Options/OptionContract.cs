namespace QuantLab.Options;

public enum OptionType
{
    Call,
    Put,
}

/// <summary>A European option on a non-dividend-paying asset. Invalid contracts cannot be created.</summary>
public sealed record OptionContract
{
    public OptionContract(OptionType type, double strike, double maturityYears)
    {
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(strike);
        ArgumentOutOfRangeException.ThrowIfNegativeOrZero(maturityYears);
        Type = type;
        Strike = strike;
        MaturityYears = maturityYears;
    }

    public OptionType Type { get; }

    public double Strike { get; }

    public double MaturityYears { get; }
}

/// <summary>Market inputs needed to price an option. Rate and volatility are annual decimals.</summary>
public sealed record MarketState(double Spot, double Rate, double Volatility);

/// <summary>
/// Price and sensitivities. Vega is per 1.00 of volatility, theta per year
/// and rho per 1.00 of rate.
/// </summary>
public sealed record Valuation(double Price, double Delta, double Gamma, double Vega, double Theta, double Rho);
