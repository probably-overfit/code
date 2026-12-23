# How Backtests Lie, episode 5: "Trading costs and slippage"
# Video: https://www.youtube.com/watch?v=sA2s35RNXjM
#
# Two rules on the US stock market, 2020-2025, as in the video.
#   The busy rule: if the market fell today, hold it tomorrow, otherwise cash. About 128 trades a year.
#   The lazy rule: hold the market while its price is above its 200-day average, otherwise cash. 6 trades a year.
#   1. Both with free trading, and at a tenth of a percent (10 basis points) per trade.
#   2. The cost sweep, 0 to 20 basis points per trade, and the costs where the busy rule falls behind the market,
#      the lazy rule and cash.
#   3. The shortcut: yearly edge over the market / trades per year = the most one trade may cost.
#   4. What trades really cost, charged to both rules.
#   5. The cost no broker bills you for: every trade filled one day late, with free trading.
#   6. The busy rule on 1990-2019, with free trading, and the three variations tried after it.
#
# A trade is one switch, in or out. Cash earns the T-bill rate. Except in part 5, both rules trade at the same
# closing price that gave them the signal, as most backtests do.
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
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python trading_costs.py
#
# Not financial advice. Least of all buying after a down day.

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
TEST = slice("2020", "2025")
BP = 0.0001  # a basis point: a hundredth of a percent


# --- The rules: each returns the daily position (1 in the market, 0 in cash) ---------------------
def busy_rule(shift=1):
    down = market["Market"] < 0  # did the market fall today?
    return down.astype(int).shift(shift)  # hold it tomorrow (shift=2: a day late)


def lazy_rule(shift=1):
    above = prices > prices.rolling(200).mean()
    return above.astype(int).shift(shift)


def lower_than(days):
    """The variations: buy when the price is lower than it was this many days ago."""
    return (prices < prices.shift(days)).astype(int).shift(1)


# --- Measuring ----------------------------------------------------------------------------------
def per_year(position, cost=0.0, period=TEST):
    """The return a year, paying this cost on every switch."""
    costs = position.diff().abs() * cost
    strategy = (position * market["Market"] + (1 - position) * market["RF"] - costs)[period]
    return (1 + strategy).prod() ** (252 / len(strategy)) - 1


def break_even(position, target):
    """The cost per trade at which the rule's return falls to target(cost), by halving the interval."""
    low, high = 0.0, 100 * BP
    for _ in range(50):
        middle = (low + high) / 2
        if per_year(position, middle) > target(middle):
            low = middle
        else:
            high = middle
    return low


busy, lazy = busy_rule(), lazy_rule()
buy_and_hold = per_year(pd.Series(1.0, index=market.index))
cash = per_year(pd.Series(0.0, index=market.index))
days = len(market[TEST])
trades = {"busy": busy.diff().abs()[TEST].sum(), "lazy": lazy.diff().abs()[TEST].sum()}

print("1. 2020-2025               free   at 10 bp   trades")
print(f"Busy rule              {per_year(busy):7.1%} {per_year(busy, 10 * BP):10.1%} {trades['busy']:8.0f}")
print(f"Lazy rule              {per_year(lazy):7.1%} {per_year(lazy, 10 * BP):10.1%} {trades['lazy']:8.0f}")
print(f"Market (buy and hold)  {buy_and_hold:7.1%}")
print(f"Cash (T-bills)         {cash:7.1%}")

print("\n2. The cost sweep, % a year")
print("cost per trade     busy     lazy")
for bp in range(0, 21, 2):
    print(f"{bp:11} bp {per_year(busy, bp * BP):8.1%} {per_year(lazy, bp * BP):8.1%}")
print("The busy rule falls behind:")
print(f"  the market above    {break_even(busy, lambda cost: buy_and_hold) / BP:5.1f} bp a trade")
print(f"  the lazy rule above {break_even(busy, lambda cost: per_year(lazy, cost)) / BP:5.1f} bp a trade")
print(f"  cash above          {break_even(busy, lambda cost: cash) / BP:5.1f} bp a trade")

edge = per_year(busy) - buy_and_hold
trades_a_year = trades["busy"] / (days / 252)
print("\n3. The shortcut")
print(f"{edge:.2%} edge a year / {trades_a_year:.0f} trades a year = {edge / trades_a_year / BP:.1f} bp a trade")

print("\n4. What trades really cost         cost     busy     lazy")
real_costs = {
    "SPY, crossing the spread": 0.07,  # State Street, 30 June 2026
    "A big fund's average trade": 12.18,  # market impact; Frazzini, Israel & Moskowitz
    "The smallest US stocks": 46.1,  # half the median effective spread; SEC staff paper, Collver (2014)
}
for name, bp in real_costs.items():
    print(f"{name:28} {bp:7.2f} bp {per_year(busy, bp * BP):8.1%} {per_year(lazy, bp * BP):8.1%}")

print("\n5. Every trade a day late, free trading")
print(f"Busy rule  {per_year(busy):6.1%} -> {per_year(busy_rule(shift=2)):6.1%}")
print(f"Lazy rule  {per_year(lazy):6.1%} -> {per_year(lazy_rule(shift=2)):6.1%}")

earlier = slice("1990", "2019")
print("\n6. Free trading, other tests")
print(f"1990-2019: busy rule {per_year(busy, period=earlier):.1%}, "
      f"market {per_year(pd.Series(1.0, index=market.index), period=earlier):.1%}")
for n in [2, 3, 5]:
    print(f"2020-2025: buy when lower than {n} days ago {per_year(lower_than(n)):.1%}")
