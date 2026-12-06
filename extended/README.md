# Extended part

This is the more advanced part of the project: the backtest itself, the optimization and the overfitting tests. I checked if it does what it should by looking at the trades on charts.

## Files

- `backtester.py` goes through every trading day minute by minute and looks for the setup (fake move from the 10:00 open, reversal, return to the open). It tests all 3456 parameter combinations, picks the best one by Net R and saves the results of every combination for the overfitting tests.
- `quant_validator.py` takes the results of all parameter combinations and checks for overfitting: Deflated Sharpe Ratio, PBO (probability of backtest overfitting) and walk-forward.
- `regime_split_audit.py` shows the results by year, by half year and in calm vs volatile markets.
- `trade_inspector.py` builds an HTML dashboard where every trade is drawn on the 1-minute chart with its entry, stop and target. I used it to check the logic trade by trade.
- `asia_london_inspector.py` is a separate tool for looking at how the Asia, London and New York sessions move.
- `audit_100k_simulation.pdf` is a report from an earlier version (145 trades, before the final optimization).
- `figures/` has the charts used in the main README.

## Some details about the backtest

- To avoid looking into the future, the daily bias only uses the two previous days.
- If one candle touches both the stop loss and the take profit, the trade counts as a loss, because on 1-minute data you can't know which one was hit first.
- Every skipped day has a reason saved, so you can see why the setup didn't happen.

The scripts need the MT5 database (`nasdaq_data.db`), which isn't in the repo, so they won't run without it.
