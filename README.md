# Nasdaq-100 strategy audit

I found an intraday strategy online that trades the Nasdaq-100 around the 10:00 New York open and I wanted to check if it actually works. I backtested it on over 4 years of 1-minute data, optimized the parameters and then tested if the best result is real or just luck.

Short answer: it's not real. The best version looks good in the backtest, but it falls apart outside the period it was fitted to. I wouldn't trade it.

## The strategy

Right after 10:00 NY the price often makes a quick move away from the 10:00 open (a stop hunt) and then reverses back through it. The idea is to wait for the price to come back to the 10:00 open level and enter in the direction of the reversal. The stop loss goes behind the fake move and the take profit is a fixed multiple of the risk (4R in the best version).

R is the amount I risk on one trade. +4R means I made 4 times what I risked, -1R means I hit the stop.

## Data

- USTEC (Nasdaq-100 CFD) from MetaTrader 5, 1-minute candles
- July 2022 to November 2026, about 1090 trading days
- 56 days are missing (15.07.2025 to 09.09.2025) because MT5 doesn't have them

The raw data isn't in this repo. `data/best_strategy_trades.csv` has all 216 trades of the best version.

## Analysis of the best version (notebook)

`notebooks/analysis.ipynb` takes the 216 trades of the best version and checks them step by step with pandas, numpy, matplotlib and scipy:

- 216 trades over 4.35 years, +52.6R before costs and about +45.5R after costs
- win rate 26%, so most trades lose 1R and a few big winners pay for them
- max drawdown 21R and the longest losing streak was 16 trades
- Sharpe ratio about 0.8
- t-test p = 0.046 and a bootstrap 95% interval for the average result from -0.03R to +0.53R, so it's not clearly above zero
- 2022-2024: +0.50R per trade, 2025-2026: -0.05R per trade

The p-value looks significant at first, but this version was picked as the best of 3456. If you test that many, some will pass a 5% test just by luck, so it doesn't prove anything.

## Overfitting tests

- When you test thousands of versions, one of them will look good by pure luck. After correcting for that (Deflated Sharpe Ratio) the chance that the result is real is only 33%. The probability that the optimization just fitted the noise (PBO) is 64%.
- Walk-forward test (re-optimizing every 3 months and trading the next 3 months): only about 20% of the backtest result survives and most of it is from one year.

![Walk-forward results](extended/figures/wfo_oos_equity.png)

The chart shows what you would have made if you had re-optimized the strategy every 3 months and traded the next 3 months with the new settings. Since March 2025 it mostly goes down.

![All 3456 combinations](extended/figures/grid_net_r_distribution.png)

Most combinations end up slightly positive, so the idea isn't completely random, but the "best" one is just the extreme right end of the search.

![Parameter stability](extended/figures/parameter_stability.png)

Most of the extra rules I added during the project (daily bias filters, clean previous candle, break even and partial take profits) made the results worse on average. The simplest version of the rules was the most stable.

## How I made it

I came up with the strategy rules, decided what to test and checked the logic trade by trade on charts in a dashboard that draws every trade on the 1-minute chart. I used AI tools while writing the code.

The `extended` folder has the backtesting engine, the optimization and the overfitting tests. More details in `extended/README.md`.

## What I would do differently

- Split the data into a training part and a test part from the start, before optimizing anything.
- Keep a list of every version I tested. Before the final 3456 combinations I also tested a bigger set (around 9000) on an older version of the code, so the real number of tests is even higher than what the results above assume.
- Include costs in the optimization from the start. The optimization results are before costs, which take around 0.03R per trade.

## How to run

```
pip install -r requirements.txt
jupyter notebook notebooks/analysis.ipynb
```

This is a learning project, not investment advice.
