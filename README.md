# Probably Overfit

Code from the [Probably Overfit](https://www.youtube.com/@ProbablyOverfit) YouTube channel: one folder per series, one folder per episode inside it.
Each script is the code shown in the video, ready to copy and run.

## How Backtests Lie

| Episode | Video | Code |
|---|---|---|
| 1. What a backtest is | [This Strategy Beat the Market. It's Lying 3 Times.](https://www.youtube.com/watch?v=ptQbElaaAJ8) | [backtest.py](how-backtests-lie/episode-01/backtest.py) |

## Running it

You need Python 3 and pandas (`pip install pandas`). Then, inside an episode's folder:

```
python backtest.py
```

The first run downloads the data and saves it next to the script.

## Data

Daily US stock market and T-bill returns from the
[Fama/French Data Library](https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html) (CRSP).
The library is revised every month, so your numbers can differ slightly from the video's.

Not financial advice. It's mostly advice about not trusting backtests. Including this one.
