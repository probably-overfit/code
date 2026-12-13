# How Backtests Lie, episode 1: "This Strategy Beat the Market. It's Lying 3 Times."
# Video: https://www.youtube.com/watch?v=ptQbElaaAJ8
#
# The 5/20-day moving-average crossover from the video, in the three versions shown on screen:
#   1. naive:         the backtest that "beats the market"
#   2. timing fixed:  acts a day later, since you only know the close at the close (lie 1)
#   3. honest:        timing fixed and 5 basis points paid per trade (lie 2)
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
# Needs Python 3 and pandas (pip install pandas). Run: python backtest.py
#
# Not financial advice. It's mostly advice about not trusting backtests. Including this one.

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


def report(name, equity):
    years = len(equity) / 252
    print(f"{name:<14} $10,000 became ${10_000 * equity.iloc[-1]:>7,.0f}  ({equity.iloc[-1] ** (1 / years) - 1:.1%} a year)")


# --- 1. The naive backtest ----------------------------------------------------------------------
market = pd.read_csv("market.csv", index_col="Date", parse_dates=True)
prices = (1 + market["Market"]).cumprod()

fast = prices.rolling(5).mean()
slow = prices.rolling(20).mean()
signal = (fast > slow).astype(int)

strategy = signal * market["Market"] + (1 - signal) * market["RF"]
equity = (1 + strategy["2020":"2025"]).cumprod()
report("Naive", equity)

# --- 2. Timing fixed (lie 1) --------------------------------------------------------------------
market = pd.read_csv("market.csv", index_col="Date", parse_dates=True)
prices = (1 + market["Market"]).cumprod()

fast = prices.rolling(5).mean()
slow = prices.rolling(20).mean()
signal = (fast > slow).astype(int)
signal = signal.shift(1)                     # act a day later

strategy = signal * market["Market"] + (1 - signal) * market["RF"]
equity = (1 + strategy["2020":"2025"]).cumprod()
report("Timing fixed", equity)

# --- 3. Honest: timing fixed and trading costs (lie 2) ------------------------------------------
market = pd.read_csv("market.csv", index_col="Date", parse_dates=True)
prices = (1 + market["Market"]).cumprod()

fast = prices.rolling(5).mean()
slow = prices.rolling(20).mean()
signal = (fast > slow).astype(int)
signal = signal.shift(1)                     # act a day later

strategy = signal * market["Market"] + (1 - signal) * market["RF"]
strategy -= signal.diff().abs() * 0.0005     # 5 basis points per trade
equity = (1 + strategy["2020":"2025"]).cumprod()
report("Honest", equity)

# --- The market, for comparison -----------------------------------------------------------------
report("Market", (1 + market["Market"]["2020":"2025"]).cumprod())
