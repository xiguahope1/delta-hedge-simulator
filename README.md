# Delta Hedging Simulator

A discrete-time, self-financing hedge for a short European call or put. Use the same underlying paths across hedge frequencies, pricing volatilities and transaction costs to measure what changes terminal replication P&L.

## Run

Python 3.10 or later is required.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt

python simulate.py synthetic --out results/monte-carlo
python simulate.py historical --ticker SPY --interval 1d --period 3mo --out results/spy-daily
python simulate.py historical --ticker SPY --interval 5m --period 5d --out results/spy-intraday
python -m unittest -v
```

Historical data comes from [yfinance](https://ranaroussi.github.io/yfinance/reference/api/yfinance.download.html). Intraday availability depends on the requested interval and lookback. To replay saved observations offline, run `python simulate.py historical --csv prices.csv --out results/replay`. The CSV must have `timestamp` and `close` columns. Each historical run prices a hypothetical option at the first bar and expires it at the last bar, using actual elapsed time on an ACT/365 clock. Rebalance frequencies count observed bars, so a gap between bars, including overnight, remains unhedged.

## Experiment

The default simulation uses 5,000 GBM paths with 252 observation intervals across a quarter-year, $100 initial spot, an at-the-money strike, 20% GBM volatility, and 4% drift and funding rate. It compares Black–Scholes pricing volatilities of 15%, 20%, and 25%, rebalances every 1, 5, or 21 observations, and runs each combination at zero and 5 bps of stock notional traded. A 252-interval quarter is a numerical observation grid. Historical daily replays use actual observed daily bars.

At inception the short option collects the model premium and trades to the model delta. Cash can be positive or negative and accrues continuously at the specified funding rate. At each eligible bar, the portfolio trades the difference between its stock holdings and the updated delta. At expiry it closes its stock position and settles the option in cash. P&L is in dollars per one-share option. The bps input models proportional execution friction, including the opening and closing trades.

### Reading the results

- **scenarios.csv** gives the mean, population standard deviation, RMSE around zero, loss rate and empirical P&L quantiles. For a single historical replay, these summarize a single outcome and offer no distributional inference.
- **path_pnl.csv** gives the terminal P&L and attribution for every path and scenario. Path IDs line up across scenarios within a run.
- **study.png** shows the P&L distribution and frequency sensitivity for simulation, or the underlying price history and terminal P&L by frequency for a historical replay.
- **prices.csv** is saved for historical runs and can be replayed through the same CLI.

The reconciliation is `terminal P&L = base-grid error + stale-delta P&L − friction`. Base-grid error is the frictionless replication error when delta updates at every observed bar, including any volatility mismatch and finite-grid effects. Stale-delta P&L is the additional gain or loss from using an older delta on the same bars. Friction is the expiry value of proportional execution costs. The gamma–theta column is a separate diagnostic: it approximates short-option P&L from the difference between model variance and squared observed moves, weighted by half the model gamma. It can diverge from exact attribution, especially over gaps or near expiry.

Compare frequencies on the same model vol and fee to see how stale-delta risk and turnover change. Compare each fee-bearing run with its zero-cost counterpart to isolate execution drag. Changing the pricing volatility changes both the upfront premium and the deltas, so the volatility scenarios represent separate model-priced trades. The unhedged baseline keeps the same premium in cash until expiry.

Historical Yahoo observations are adjusted-close proxies. The model assumes zero explicit dividends, a flat volatility input, one funding rate, fractional stock positions and immediate execution at each chosen bar plus the proportional charge. The replay uses neither historical option premiums nor bid/ask quotes.

## Example result

In the bundled 5,000-path run, with pricing volatility matched to GBM volatility at 20%, rebalancing every observation produced $0.22 of terminal P&L RMSE before costs. Rebalancing every 21 observations raised RMSE to $0.96. At 5 bps, the more frequent hedge paid $0.31 in average expiry-valued execution costs versus $0.11 for the coarser hedge. See the scenario table and chart in `example/`.
