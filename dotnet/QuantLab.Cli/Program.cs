using System.Globalization;
using QuantLab.Backtesting;
using QuantLab.Options;

CultureInfo.CurrentCulture = CultureInfo.InvariantCulture;

var prices = PriceSimulator.Simulate(days: 756, drift: 0.08, volatility: 0.25, seed: 42);
var backtester = new Backtester(costBasisPoints: 5);
var strategies = new (string Name, ITradingStrategy Strategy)[]
{
    ("Crossover 20/50", new MovingAverageCrossover(20, 50)),
    ("Momentum 60", new Momentum(60)),
    ("Buy and hold", new BuyAndHold()),
};

Console.WriteLine($"{"Strategy",-18}{"Return",10}{"Vol",10}{"Sharpe",10}{"MaxDD",10}");
foreach (var (name, strategy) in strategies)
{
    var m = PerformanceMetrics.From(backtester.DailyReturns(strategy, prices));
    Console.WriteLine($"{name,-18}{m.TotalReturn,10:P1}{m.AnnualVolatility,10:P1}{m.Sharpe,10:F2}{m.MaxDrawdown,10:P1}");
}

var call = new OptionContract(OptionType.Call, strike: 105, maturityYears: 0.5);
var valuation = new BlackScholesPricer().Value(call, new MarketState(Spot: 100, Rate: 0.04, Volatility: 0.25));
Console.WriteLine($"\nBlack-Scholes call: price {valuation.Price:F4}, delta {valuation.Delta:F4}");
