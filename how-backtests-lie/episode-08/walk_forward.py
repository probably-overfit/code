# How Backtests Lie, episode 8: "Walk-forward testing"
#
# The moving-average rule on the US stock market, 1938-2025: in the market while its price is above its N-day average,
# otherwise in cash. 30 settings, N = 10, 20, ..., 300 days, fixed before any of them was run.
#   1. Hindsight: the best setting over all 88 years, judged on the same 88 years.
#   2. Walk-forward: every year, pick the setting that made the most over the ten years before, and hold it for that
#      year. The 88 years stitched together are the backtest.
#   3. When it made its money: four stretches of 22 years.
#   4. The walk-forward's own settings: 18 ways to do the same replay. The one in the video, ten years picked again
#      once a year, was chosen before any of them was run.
#
# Every switch pays 0.1%. Cash earns the T-bill rate. Every signal acts on the next day.
#
# Data: daily US stock market (CRSP value-weighted, total return) and T-bill returns from the
# Fama/French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
#
# Data version: the video used the file built from the 202610 CRSP database (its first line reads
# "This file was created by using the 202610 CRSP database."), with data up to 30 Oct 2026,
# downloaded on 17 Dec 2026. The library is updated every month and updates can revise past days,
# so anyone using a newer version may get slightly different results from the video's.
# The first run downloads the current version and saves it as market.csv.
#
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python walk_forward.py
#
# Not financial advice. Least of all the ten-day average.

import io
import os
import urllib.request
import zipfile

import pandas as pd

# --- Get the data (only on the first run) -----------------------------------------------------
if not os.path.exists("market.csv"):
    url = "https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/ftp/F-F_Research_Data_Factors_daily_CSV.zip"
    with urllib.request.urlopen(url, timeout=60) as response:
        archive = zipfile.ZipFile(io.BytesIO(response.read()))
    lines = archive.read(archive.namelist()[0]).decode("latin-1").splitlines()
    header = next(i for i, line in enumerate(lines) if line.replace(" ", "").startswith(",Mkt-RF"))
    raw = pd.read_csv(io.StringIO("\n".join(lines[header:])), index_col=0)
    raw = raw[raw.index.astype(str).str.strip().str.fullmatch(r"\d{8}")]  # keep the daily rows only
    raw.index = pd.to_datetime(raw.index.astype(str).str.strip(), format="%Y%m%d")
    raw = raw.astype(float) / 100  # the file is in percent
    data = pd.DataFrame({"Market": raw["Mkt-RF"] + raw["RF"], "RF": raw["RF"]})
    data.to_csv("market.csv", index_label="Date", date_format="%Y-%m-%d", float_format="%.6f")

market = pd.read_csv("market.csv", index_col="Date", parse_dates=True)
prices = (1 + market["Market"]).cumprod()
FIRST, LAST = 1938, 2025  # the test; 1928 is the first full year with every average, and the first pick needs ten


# --- The rule, with all 30 settings ---------------------------------------------------------------
def backtest(inside):  # 1 = in the market, 0 = T-bills
    day = market.loc[inside.index]
    costs = inside.diff().abs().fillna(0) * 0.001  # 0.1% per switch
    return inside * day["Market"] + (1 - inside) * day["RF"] - costs


inside = pd.DataFrame({n: (prices > prices.rolling(n).mean()).astype(int).shift(1)
                       for n in range(10, 301, 10)})  # 30 moving averages
returns = inside.apply(backtest)


# --- The walk ---------------------------------------------------------------------------------------
def walk_forward(look_back=10, pick_again="YS"):
    """Before each period, pick the average that made the most over the years before it (look_back=None: all the
    history since 1928), then hold it for the period. YS, QS and MS: pick again every year, quarter or month."""
    starts = pd.date_range(f"{FIRST}-01-01", f"{LAST + 1}-01-01", freq=pick_again)
    one_day = pd.Timedelta(days=1)
    held, picks = [], {}
    for start, end in zip(starts, starts[1:]):
        since = start - pd.DateOffset(years=look_back) if look_back else pd.Timestamp("1928-01-01")
        past = returns[since:start - one_day]  # only the years before
        best = (1 + past).prod().idxmax()  # the best average then
        held.append(inside.loc[start:end - one_day, best])  # hold it for the period
        picks[start] = best
    return pd.concat(held), pd.Series(picks)


def per_year(daily, first=FIRST, last=LAST):
    return (1 + daily[str(first):str(last)]).prod() ** (1 / (last - first + 1)) - 1


buy_and_hold = per_year(market["Market"])

print(f"1. Hindsight: all 30 averages, {FIRST}-{LAST}")
scores = per_year(returns)
best = scores.idxmax()
for n, score in scores.items():
    print(f"{n:5} days {score:7.1%}{'  <- the best' if n == best else ''}")
print(f"Market     {buy_and_hold:7.1%}   ({(scores > buy_and_hold).sum()} of {len(scores)} averages beat it)")
seen_in_1938 = per_year(returns, 1928, 1937)
print(f"On 1928-1937, all that anyone could see in 1938, the {best}-day average ranked "
      f"{(seen_in_1938 > seen_in_1938[best]).sum() + 1} of {len(scores)}.")

held, picks = walk_forward()
walked = backtest(held)
hindsight = backtest(inside.loc[str(FIRST):str(LAST), best])
print("\n2. Walk-forward: the average picked for each year")
streak = (picks != picks.shift()).cumsum()
for _, same in picks.groupby(streak):
    first, last = same.index[0].year, same.index[-1].year
    print(f"{first}{f'-{last}' if last > first else '':5} {same.iloc[0]:4} days")
print(f"{streak.iloc[-1] - 1} changes, {picks.nunique()} different averages")
print(f"\nHindsight     {per_year(hindsight):6.1%} a year")
print(f"Market        {buy_and_hold:6.1%}")
print(f"Walk-forward  {per_year(walked):6.1%}")

print("\n3. When it made its money")
print("             walk-forward   market   switches a year")
switches = held.diff().abs()
for first in range(FIRST, LAST, 22):
    last = first + 21
    print(f"{first}-{last} {per_year(walked, first, last):15.1%} {per_year(market['Market'], first, last):8.1%} "
          f"{switches[str(first):str(last)].sum() / 22:17.1f}")

print("\n4. The same replay, 18 ways")
print("Years to look back   pick again every month   quarter     year")
versions = pd.DataFrame({look_back or "all": {often: per_year(backtest(walk_forward(look_back, often)[0]))
                                              for often in ["MS", "QS", "YS"]}
                         for look_back in [1, 2, 3, 5, 10, None]}).T
for look_back, row in versions.iterrows():
    print(f"{look_back:>18} {row['MS']:24.1%} {row['QS']:9.1%} {row['YS']:8.1%}")
everything = versions.stack()
print(f"From {everything.min():.1%} to {everything.max():.1%} a year. The middle: {everything.median():.1%}. "
      f"{(everything > buy_and_hold).sum()} of {len(everything)} beat the market.")
print(f"The one in the video ranks {(everything > versions.loc[10, 'YS']).sum() + 1} of {len(everything)}.")
