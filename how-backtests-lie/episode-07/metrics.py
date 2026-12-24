# How Backtests Lie, episode 7: "Reading the metrics"
#
# A dip buyer on the US stock market that never lost a trade, and what its win rate, Sharpe ratio and maximum drawdown
# leave out. The rule: when the market closes below its 50-day average, buy; when it closes 2% above the price paid,
# sell. No stop-loss.
#   1. The search: 104 versions of a dip buyer on 2010-2019. The rule is the one with the best Sharpe ratio.
#   2. The calm decade, 2010-2019: the rule against the market.
#   3. Win rate: the same rule since 1926, its longest trade, and a trend rule that loses most of its trades (in the
#      market above the 200-day average).
#   4. Sharpe ratio: a 10-year backtest from every month since 1926.
#   5. Maximum drawdown: the calm decade's own returns, cut into month-long blocks and shuffled 10,000 times.
#   6. What the same rule did after the test ended.
#
# Every switch pays 5 basis points. Cash earns the T-bill rate. Every signal acts on the next day.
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
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python metrics.py
#
# Not financial advice. Least of all the part about never selling at a loss.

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

market = pd.read_csv("market.csv", index_col="Date", parse_dates=True)
prices = (1 + market["Market"]).cumprod()
averages = {n: prices.rolling(n).mean().to_numpy() for n in [5, 10, 20, 50]}
CALM = slice("2010", "2019")


# --- The rules: each returns the daily position (1 in the market, 0 in cash) ---------------------
def dip_buyer(start=None, end=None, average=50, depth=0.0, take_profit=0.02, max_days=None):
    """Buy when the close is more than `depth` below its average. Sell when it's `take_profit` above the price paid
    (or, with take_profit=None, back at its average), or after max_days. Starts in cash on the start date."""
    days = prices[start:end].index
    first = prices.index.get_loc(days[0])
    price = prices.to_numpy()[first:first + len(days)]
    level = averages[average][first:first + len(days)]
    position = np.zeros(len(days))
    holding = False
    for i in range(len(days)):
        if not holding:
            if price[i] < level[i] * (1 - depth):
                holding, paid, bought = True, price[i], i
        else:
            target = level[i] if take_profit is None else paid * (1 + take_profit)
            if price[i] >= target or (max_days and i - bought >= max_days):
                holding = False
        position[i] = holding
    return pd.Series(position, index=days).shift(1, fill_value=0)


def trend_rule():
    return (prices > prices.rolling(200).mean()).astype(int).shift(1, fill_value=0)


# --- The three metrics, and the rest ------------------------------------------------------------
def returns(position):
    m = market.loc[position.index]
    costs = position.diff().abs().fillna(0) * 0.0005  # 5 basis points per switch
    return position * m["Market"] + (1 - position) * m["RF"] - costs


def win_rate(trades):
    return (trades["return"] > 0).mean()  # of the closed trades only


def sharpe_ratio(daily):
    excess = daily - market["RF"][daily.index]
    return excess.mean() / excess.std() * np.sqrt(252)


def max_drawdown(daily):
    equity = np.cumprod(1 + np.asarray(daily))
    return (equity / np.maximum.accumulate(equity) - 1).min()


def per_year(daily):
    return (1 + daily).prod() ** (252 / len(daily)) - 1


def closed_trades(position):
    """One row per trade that was closed: its days, its return, and how far it fell while it was open."""
    daily = returns(position)
    number = (position.diff() == 1).cumsum()  # 1 for the first trade, 2 for the second...
    rows = []
    for _, r in daily[position == 1].groupby(number):
        value = (1 + r).cumprod()
        if r.index[-1] < position.index[-1]:  # otherwise it's still open
            rows.append({"start": r.index[0].date(), "end": r.index[-1].date(), "return": value.iloc[-1] - 1,
                         "worst": min(value.min(), 1) - 1, "worst_day": value.idxmin().date()})
    return pd.DataFrame(rows)


def show(name, daily, trades=None):
    won = "" if trades is None else f"{(trades['return'] > 0).sum():6} of {len(trades)} ({win_rate(trades):.0%})"
    print(f"{name:28} {per_year(daily):7.1%} {sharpe_ratio(daily):8.2f} {max_drawdown(daily):12.1%} {won}")


print("1. The search, on 2010-2019")
versions = []
for average in [5, 10, 20, 50]:
    for depth in [0, 0.01, 0.02, 0.03, 0.05]:
        for take_profit in [None, 0.01, 0.02, 0.03]:
            versions.append({"average": average, "depth": depth, "take_profit": take_profit})
for average in [20, 50]:
    for depth in [0, 0.02]:
        for take_profit in [0.02, 0.03]:
            for max_days in [21, 63, 126]:
                versions.append({"average": average, "depth": depth, "take_profit": take_profit, "max_days": max_days})
scores = [sharpe_ratio(returns(dip_buyer("2010", "2019", **version))) for version in versions]
market_score = sharpe_ratio(market["Market"][CALM])
print(f"{len(versions)} versions tried, {sum(s > market_score for s in scores)} with a better Sharpe ratio than the "
      "market")
print(f"The best: {versions[int(np.argmax(scores))]}")

header = "                              a year   Sharpe   worst drop   trades won"
calm_position = dip_buyer("2010", "2019")
calm = returns(calm_position)
calm_trades = closed_trades(calm_position)
print(f"\n2. 2010-2019\n{header}")
show("Dip buyer", calm, calm_trades)
show("Market (buy and hold)", market["Market"][CALM])
print(f"The dip buyer was in the market {calm_position.mean():.0%} of the time.")
deepest = calm_trades.loc[calm_trades["worst"].idxmin()]
print(f"The trade in the video: held from {deepest['start']}, down {-deepest['worst']:.0%} on {deepest['worst_day']}, "
      f"sold {deepest['end']}, up {deepest['return']:.1%}.")

long_position, trend_position = dip_buyer(), trend_rule()
long_trades, trend_trades = closed_trades(long_position), closed_trades(trend_position)
print(f"\n3. Since 1926\n{header}")
show("Dip buyer", returns(long_position), long_trades)
show("Trend rule", returns(trend_position), trend_trades)
show("Market (buy and hold)", market["Market"])
longest = long_trades.loc[(long_trades["end"] - long_trades["start"]).idxmax()]
print(f"The dip buyer's longest trade: held from {longest['start']}, down {-longest['worst']:.0%} on "
      f"{longest['worst_day']}, sold {longest['end']}, up {longest['return']:.1%}.")
print(f"Its average win: {long_trades['return'].mean():.1%}.")
won = trend_trades["return"] > 0
print(f"The trend rule's average winner: {trend_trades['return'][won].mean():+.1%}. "
      f"Average loser: {trend_trades['return'][~won].mean():+.1%}.")

print("\n4. A 10-year backtest from every month")
months = market.index.to_series().groupby(market.index.to_period("M")).first()
rows = []
for start in months["1926-10":]:  # the 50-day average needs some history first
    end = (start.to_period("M") + 119).end_time  # the last day of the 120th month
    if end.normalize() > market.index[-1]:
        break
    rows.append({"start": start.date(), "rule": sharpe_ratio(returns(dip_buyer(start, end))),
                 "market": sharpe_ratio(market["Market"][start:end])})
backtests = pd.DataFrame(rows)
worst = backtests.loc[backtests["rule"].idxmin()]
print(f"{len(backtests):,} backtests. {(backtests['rule'] >= sharpe_ratio(calm)).sum()} scored as well as 2010-2019.")
print(f"The worst: {worst['rule']:.2f}, starting {worst['start']}.")
print(f"The market had the better Sharpe ratio in {(backtests['market'] >= backtests['rule']).mean():.0%}.")
long_years = (1 + returns(long_position)).groupby(market.index.year).prod() - 1
print(f"The rule's worst year in 2010-2019: {long_years.loc[2010:2019].min():.0%}. "
      f"Since 1926: {long_years.min():.0%}, in {long_years.idxmin()}. The market that year: "
      f"{(1 + market['Market'][str(long_years.idxmin())]).prod() - 1:.0%}.")

print("\n5. The calm decade's returns in 10,000 other orders")
rng = np.random.default_rng(7)
daily = calm.to_numpy()
blocks = [daily[i:i + 21] for i in range(0, len(daily), 21)]  # 21 trading days, about a month
drops = np.array([max_drawdown(np.concatenate([blocks[i] for i in rng.permutation(len(blocks))]))
                  for _ in range(10_000)])
print(f"Worst drop in the backtest:      {max_drawdown(calm):6.1%}")
print(f"The middle shuffle:              {np.median(drops):6.1%}")
print(f"One shuffle in 20 fell at least: {np.quantile(drops, 0.05):6.1%}")
print(f"The worst shuffle:               {drops.min():6.1%}")

print("\n6. After the test: the same rule, kept running")
value = (1 + returns(dip_buyer("2010"))).cumprod()
drop = (value / value.cummax() - 1)["2020"]
print(f"By {drop.idxmin().date()} it was down {-drop.min():.0%}. {(drops < drop.min()).sum()} of the 10,000 shuffles "
      "fell further.")
print(f"The market fell {-max_drawdown(market['Market']['2020']):.0%}.")
