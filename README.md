# Deep Hedging with Live-Data Calibration

Research-style derivatives hedging project featuring:

- live market data via yfinance (spot + realised volatility calibration)
- annualised vol estimation from daily log returns
- Black-Scholes pricing and delta engine (PyTorch, float64)
- GBM path simulation calibrated to the live ticker
- cost-aware neural hedging policy (MLP with holding-feedback)
- entropic risk minimisation (log-sum-exp stabilised)
- proportional transaction cost model incl. terminal liquidation
- Black-Scholes delta hedge benchmark under identical costs
- 100k-path out-of-sample Monte Carlo evaluation
- mean / std / entropic risk comparison table
- P&L distribution histogram (deep vs delta)
- fully seeded and reproducible experiments
- CLI configuration (ticker, cost, maturity, epochs)

## Results (AAPL, 2% transaction cost, 100k test paths)

| metric        | deep    | delta   |
|---------------|---------|---------|
| mean P&L      | -9.974  | -16.804 |
| std P&L       | 4.670   | 5.236   |
| entropic risk | 18.563  | 29.197  |

The deep hedger achieves ~36% lower entropic risk and saves ~$6.8 per option
in transaction costs versus daily Black-Scholes delta hedging. Both lose money
at the frictionless BS premium — quantifying how much more the option is worth
in a market with costs.

