# How Backtests Lie, episode 4: "Lookahead bias"
# Video: https://www.youtube.com/watch?v=oYgYGors4D0
#
# The 10-month moving-average rule on the US stock market, 2020-2025, as in the video. At each month's end, be in the
# market if the month's last price is above the average of the last 10 month-end prices, otherwise in cash.
#   1. The typo: resample("MS") instead of resample("ME"). The same price, stamped on the month's first day instead
#      of its last, so the strategy acts on it weeks early. The shift(1) after it doesn't help.
#   2. How small a peek has to be: the honest decisions, known 0 to 22 trading days early.
#   3. A leak with no future price in it: a calm-market rule whose median is taken over the whole test.
#   4. Three more one-word leaks: bfill instead of ffill, rolling(center=True), shift(-1) instead of shift(1).
#   5. The cut-off test: cut the data at a date, run again, and check that no decision up to the cut has changed.
#      Done for every trading day of 2020-2025. This part takes a few minutes.
#
# Every switch pays 5 basis points. Cash earns the T-bill rate. Every signal acts on the next day.
#
# Data: daily US stock market (CRSP value-weighted, total return) and T-bill returns from the
# Fama/French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
#
# Data version: the video used the file built from the 202610 CRSP database (its first line reads
# "This file was created by using the 202610 CRSP database."), with data up to 30 Oct 2026,
# downloaded on 10 Dec 2026. The library is updated every month and updates can revise past days,
# so anyone using a newer version may get slightly different results from the video's.
# The first run downloads the current version and saves it as market.csv.
#
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python lookahead.py
#
# Not financial advice. Least of all the typo.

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
TEST = slice("2020", "2025")


# --- The strategies: each returns the daily position (1 in the market, 0 in cash) ----------------
def ten_month(market, label="ME", fill="ffill", center=False, shift=1):
    """The video's code. The honest version is ten_month(market); each leak changes one word."""
    prices = (1 + market["Market"]).cumprod()
    monthly = prices.resample(label).last()  # each month's last price
    signal = (monthly > monthly.rolling(10, center=center).mean()).astype(int)
    return signal.reindex(prices.index, method=fill).shift(shift)


def weekly(market, fill="ffill"):
    """A weekly version, for the bfill leak: Friday's price above the average of the last 4 Fridays."""
    prices = (1 + market["Market"]).cumprod()
    fridays = prices.resample("W-FRI").last()
    signal = (fridays > fridays.rolling(4).mean()).astype(int)
    return signal.reindex(prices.index, method=fill).shift(1)


def calm(market, whole_test_median=False):
    """In the market while the last 21 days were calmer than the median."""
    vol = market["Market"].rolling(21).std()  # how jumpy the last month was
    if whole_test_median:
        threshold = vol[TEST].median()  # the leak: one number from the whole test
    else:
        threshold = vol.expanding().median()  # only what was known at the time, back to 1926
    return (vol < threshold).astype(int).shift(1)


def peeked(market, days):
    """The honest decisions, known this many trading days early."""
    return ten_month(market).shift(-days)


# --- Measuring ----------------------------------------------------------------------------------
def result(signal):
    costs = signal.diff().abs() * 0.0005  # 5 basis points per switch
    strategy = (signal * market["Market"] + (1 - signal) * market["RF"] - costs)[TEST]
    equity = (1 + strategy).cumprod()
    per_year = equity.iloc[-1] ** (252 / len(strategy)) - 1
    worst_drop = (equity / equity.cummax() - 1).min()
    return per_year, worst_drop, int(signal.diff().abs()[TEST].sum())


def cutoff_test(strategy):
    """Cut the data at every trading day of the test; count the cut-offs where a past decision changed."""
    full = strategy(market)
    failed = 0
    for day in market[TEST].index:
        cut = strategy(market[:day])
        a, b = cut["2020":day], full["2020":day]
        failed += bool(((a != b) & ~(a.isna() & b.isna())).any())
    return failed, len(market[TEST])


everyone = {
    "Honest (ME)": lambda m: ten_month(m),
    'The typo: resample("MS")': lambda m: ten_month(m, label="MS"),
    "Calm rule, honest median": lambda m: calm(m),
    "Calm rule, whole-test median": lambda m: calm(m, whole_test_median=True),
    "Weekly rule, ffill": lambda m: weekly(m),
    "Weekly rule, bfill": lambda m: weekly(m, fill="bfill"),
    "rolling(center=True)": lambda m: ten_month(m, center=True),
    "shift(-1)": lambda m: ten_month(m, shift=-1),
    "Peek of one day": lambda m: peeked(m, 1),
}

print("2020-2025                          a year   worst drop   switches")
always_in = pd.Series(1.0, index=market.index)
per_year, worst, _ = result(always_in)
print(f"{'Market (buy and hold)':32} {per_year:8.1%} {worst:12.1%}")
for name, strategy in everyone.items():
    per_year, worst, trades = result(strategy(market))
    print(f"{name:32} {per_year:8.1%} {worst:12.1%} {trades:10}")

print("\nHow small can the peek be? The honest decisions, known early:")
for days in [0, 1, 2, 3, 4, 5, 10, 22]:
    per_year, worst, _ = result(peeked(market, days))
    print(f"  {days:2} trading days early: {per_year:6.1%} a year")

print("\nThe cut-off test, at every trading day of 2020-2025 (takes a few minutes):")
for name, strategy in everyone.items():
    failed, cutoffs = cutoff_test(strategy)
    verdict = "passes" if failed == 0 else f"LEAK: past decisions changed at {failed:,} of {cutoffs:,} cut-offs"
    print(f"  {name:32} {verdict}")
