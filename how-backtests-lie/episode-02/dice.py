# How Backtests Lie, episode 2: "Why Your Best Backtest Is Probably Luck"
# Video: https://www.youtube.com/watch?v=ckyk7a0oLEw
#
# A thousand completely random strategies on the US stock market, 2020 to 2025, as in the video:
#   - Day one: a coin flip puts each strategy in the market (it buys the whole US stock market) or in cash.
#   - Every trading day after that it rolls a 20-sided die. On a 1 it switches sides: sells the market and
#     holds cash, or buys the market back. Anything else, it stays where it is.
#   - Every switch pays 5 basis points. Cash earns the T-bill rate.
# No prices, no indicators, no thought. Then: how good does the best one look, and how does that depend on
# how many you try?
#
# The dice are a seeded random number generator (seed 2), so every run rolls the same dice as the video.
#
# Data: daily US stock market (CRSP value-weighted, total return) and T-bill returns from the
# Fama/French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
#
# Data version: the video used the file built from the 202610 CRSP database (its first line reads
# "This file was created by using the 202610 CRSP database."), with data up to 30 Oct 2026,
# downloaded on 10 Dec 2026. The library is updated every month and updates can revise past days,
# so anyone using a newer version may get slightly different final results from the video's.
# The first run downloads the current version and saves it as market.csv.
#
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python dice.py
#
# Not financial advice. Especially the dice.

import io
import os
import urllib.request
import zipfile

import numpy as np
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

market = pd.read_csv("market.csv", index_col="Date", parse_dates=True)["2020":"2025"]
days = len(market)
years = days / 252

# --- Roll the dice ------------------------------------------------------------------------------
STRATEGIES = 1000
rng = np.random.default_rng(2)

start = rng.integers(0, 2, size=STRATEGIES)                              # the coin: 1 = in the market
switch = rng.integers(1, 21, size=(days, STRATEGIES)) == 1               # the die: switch on a 1
switch[0] = False                                                        # day one is the coin's
position = (start + np.cumsum(switch, axis=0)) % 2                       # 1 = in the market, 0 = in cash

# --- Backtest all thousand at once ----------------------------------------------------------------
stocks = market["Market"].to_numpy()[:, None]
cash = market["RF"].to_numpy()[:, None]
trades = np.abs(np.diff(position, axis=0, prepend=position[:1]))
returns = position * stocks + (1 - position) * cash - trades * 0.0005    # 5 basis points per switch

final = np.prod(1 + returns, axis=0)                                     # what $1 became, per strategy
per_year = final ** (1 / years) - 1
market_final = np.prod(1 + market["Market"])
market_per_year = market_final ** (1 / years) - 1


def show(name, value):
    print(f"{name:<34} $10,000 became ${10_000 * value:>7,.0f}  ({value ** (1 / years) - 1:.2%} a year)")


best, worst = per_year.argmax(), per_year.argmin()
show("The market", market_final)
show(f"Best: strategy {best + 1}", final[best])
show(f"Worst: strategy {worst + 1}", final[worst])
show("Average of all thousand", final.mean())
show("Half market, half cash, untouched", 0.5 * market_final + 0.5 * np.prod(1 + market["RF"]))
print()
print(f"{(per_year > market_per_year).sum()} of {STRATEGIES} beat the market.")
print(f"{(final < 1).sum()} ended below the starting amount.")

# --- The more you try, the better your best looks -----------------------------------------------
# Draw N strategies at random, keep the best, and repeat 2,000 times: the median is the typical best of N.
print()
draws = np.random.default_rng(2)
for n in [1, 2, 3, 5, 10, 20, 30, 50, 100, 200, 300, 500, 1000]:
    bests = [per_year[draws.choice(STRATEGIES, n, replace=False)].max() for _ in range(2000)]
    print(f"Try {n:>5,} and the best typically makes {np.median(bests):.2%} a year")
