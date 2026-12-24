# Probably Overfit

Code from the [Probably Overfit](https://www.youtube.com/@ProbablyOverfit) YouTube channel: one folder per series, one folder per episode inside it.
Each script is the code shown in the video, ready to copy and run.

## How Backtests Lie

| Episode | Video | Code |
|---|---|---|
| 1. What a backtest is | [This Strategy Beat the Market. It's Lying 3 Times.](https://www.youtube.com/watch?v=ptQbElaaAJ8) | [backtest.py](how-backtests-lie/episode-01/backtest.py) |
| 2. Overfitting | [Why Your Best Backtest Is Probably Luck](https://www.youtube.com/watch?v=ckyk7a0oLEw) | [dice.py](how-backtests-lie/episode-02/dice.py) |
| 3. In-sample vs out-of-sample | [This Strategy Beat the Market for 6 Years. Then 2026 Happened.](https://www.youtube.com/watch?v=mpR81TtiRbc) | [out_of_sample.py](how-backtests-lie/episode-03/out_of_sample.py) |
| 4. Lookahead bias | [One Typo Made This Backtest Beat the Market](https://www.youtube.com/watch?v=oYgYGors4D0) | [lookahead.py](how-backtests-lie/episode-04/lookahead.py) |
| 5. Trading costs and slippage | [This Strategy Beat the Market. Until It Paid for Its Trades.](https://www.youtube.com/watch?v=sA2s35RNXjM) | [trading_costs.py](how-backtests-lie/episode-05/trading_costs.py) |
| 6. Survivorship bias | [This Boring Strategy Turned $10,000 Into $400,000. It Cheated.](https://www.youtube.com/watch?v=spraksA0iQE) | [todays_dow.py](how-backtests-lie/episode-06/todays_dow.py) |
| 7. Reading the metrics | (video link after publishing) | [metrics.py](how-backtests-lie/episode-07/metrics.py) |
| 8. Walk-forward testing | (video link after publishing) | [walk_forward.py](how-backtests-lie/episode-08/walk_forward.py) |
| 9. Machine learning | (video link after publishing) | [machine_learning.py](how-backtests-lie/episode-09/machine_learning.py) |
| 10. The checklist | (video link after publishing) | [checklist.py](how-backtests-lie/episode-10/checklist.py) |

## Running it

You need Python 3, pandas and numpy (`pip install pandas numpy`). Episode 9 also needs Python 3.12+ and scikit-learn 1.10+
(`pip install scikit-learn`). Then, inside an episode's folder, run its script:

```
python backtest.py
```

The first run downloads the data and saves it next to the script.

## Data

Daily US stock market and T-bill returns from the
[Fama/French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) (CRSP).
Each script's header says exactly which version of the library its video used. Episodes 1 to 5 and 7 to 10 used the file
built from the 202610 CRSP database (data up to 30 Oct 2026), downloaded on 10 Dec 2026 (episodes 5 and 7 to 10: 17 Dec). The library is updated
every month and updates can revise past days, so anyone using a newer version may get slightly different
final results from the video's.

Episode 6 uses yearly company returns collected from the companies' own reports instead. They are in the episode's
folder (`returns.csv`).

Not financial advice. It's mostly advice about not trusting backtests. Including this one.
