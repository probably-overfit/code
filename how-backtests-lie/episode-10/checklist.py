# How Backtests Lie, episode 10: "The checklist"
#
# One published rule goes through every check of the series. The turn of the month (Lakonishok & Smidt, 1988): hold
# the US stock market on the last trading day of each month and the first three of the next, T-bills otherwise.
# The checks see only July 1926 to the end of 1987. What counts as a pass was written down before any check was run.
#   The backtest as published: the rule against the market.
#   1. Every window: every stretch of at least five calendar years. Pass: the rule wins in 9 of 10.
#   2. Count the tries: 9,452 calendars of four random days a month. Pass: the rule beats the luckiest.
#   3. Edge against noise, and separate events. Pass: a t-statistic of at least 2, and the ten best turns of the
#      month carry less than half the edge.
#   4. The cut-off test, on the first version (the code shown in the video, which reads the future) and on the
#      corrected version. Pass: no decision before the cut changes.
#   5. The break-even cost. Pass: more than a trade cost at the time.
#   6. Which companies, as of when? Nothing to run.
#   7. The worst cases, and 10,000 shuffles of the rule's months. Not a pass or a fail: a drop to plan for.
#   8. Walk-forward, with 59 windows to choose from. Pass: the replay beats the market. Then episode 8's two questions
#      for a winning replay, added later and not part of the pass: when it made its money, and 18 ways to run it.
#   9. The shuffle test. Nothing to run: no model was trained.
#   Then the verdict: the years since, 1988 to October 2026.
#
# Trades are free, except in check 5. A trade is one switch, in or out.
# Takes under a minute: the cut-off test runs the rule more than 33,000 times.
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
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python checklist.py
#
# Not financial advice. Least of all the turn of the month.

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
TRIAL = slice("1926-07", "1987")  # all the checks may see
SINCE = slice("1988", None)  # locked until the verdict
rng = np.random.default_rng(10)  # the dice, for checks 2 and 7


# --- The rule: each version returns the daily position (1 in the market, 0 in T-bills) -----------
def first_version(dates):
    """The code shown in the video. IT READS THE FUTURE: `left` counts back from the next dates in the file, so
    the last date in the file always looks like the end of a month. Check 4 catches it."""
    days = pd.Series(0, index=dates)
    month = dates.to_period("M")
    day = days.groupby(month).cumcount()  # 0 = the month's first trading day
    left = days.groupby(month).cumcount(ascending=False)  # 0 = its last
    return ((day < 3) | (left == 0)).astype(int)


def turn_of_month(dates, calendar, before=1, after=3):
    """The corrected version: the same count, on a trading calendar given up front. Exchanges publish their holidays
    in advance, so a trader knew it, apart from a handful of surprise closures."""
    days = pd.Series(0, index=calendar)
    month = calendar.to_period("M")
    day = days.groupby(month).cumcount()
    left = days.groupby(month).cumcount(ascending=False)
    return ((day < after) | (left < before)).astype(int).loc[dates]


# --- Measuring ----------------------------------------------------------------------------------
def backtest(position, cost=0.0):
    day = market.loc[position.index]
    costs = position.diff().abs().fillna(0) * cost  # paid on every switch
    return position * day["Market"] + (1 - position) * day["RF"] - costs


def per_year(daily):
    years = ((daily.index[-1] - daily.index[0]).days + 1) / 365.25
    return (1 + daily).prod() ** (1 / years) - 1


def worst_drop(daily):
    equity = np.cumprod(1 + np.asarray(daily))
    return (equity / np.maximum.accumulate(equity) - 1).min()


def by_year(daily):
    return (1 + daily).groupby(daily.index.year).prod()


def show(name, daily):
    end = f"${10_000 * (1 + daily).prod():,.0f}"
    print(f"{name:24} {per_year(daily):6.1%} a year   $10,000 -> {end:>10}   "
          f"worst drop {worst_drop(daily):6.1%}")


def turn_days(position):
    """What the turn-of-the-month days made in the market, against all the other days."""
    stocks = market["Market"].loc[position.index]
    turn, other = stocks[position == 1], stocks[position == 0]
    gap = turn.mean() - other.mean()
    t = gap / np.sqrt(turn.var() / len(turn) + other.var() / len(other))
    others_a_month = other.groupby(other.index.to_period("M")).sum().mean()
    return 4 * turn.mean(), others_a_month, gap, t


def verdict(passed):
    return "PASS" if passed else "FAIL"


# The dates in the file are the days the exchange was open, so they stand in for its published calendar.
position = turn_of_month(market.index, calendar=market.index)
trial = position[TRIAL]
rule, stocks, bills = backtest(trial), market["Market"][TRIAL], market["RF"][TRIAL]

print("The backtest as published, July 1926 to 1987")
show("Turn of the month", rule)
show("Market (buy and hold)", stocks)
print(f"In the market {trial.mean():.0%} of trading days")

# --- Check 1 ------------------------------------------------------------------------------------
growth_rule, growth_market = by_year(rule), by_year(stocks)
wins = [growth_rule.loc[start:end].prod() > growth_market.loc[start:end].prod()
        for start in range(1927, 1988) for end in range(start + 4, 1988)]
print("\n1. Every window of five calendar years or more, 1927-1987 (pass: the rule wins in 90%)")
print(f"The rule beat the market in {sum(wins):,} of {len(wins):,} windows, {np.mean(wins):.0%}: "
      f"{verdict(np.mean(wins) >= 0.9)}")

# --- Check 2 ------------------------------------------------------------------------------------
TRIES = 9_452  # the calendar rules listed by Sullivan, Timmermann & White (2001)
extra = np.log1p(stocks) - np.log1p(bills)  # what a day in the market adds to a day in T-bills
total = np.full(TRIES, np.log1p(bills).sum())
for _, month in extra.groupby(extra.index.to_period("M")):
    dice = rng.random((TRIES, len(month)))
    four_days = np.argpartition(dice, 3, axis=1)[:, :4]  # each calendar's four lowest rolls
    total += month.to_numpy()[four_days].sum(axis=1)
years = ((trial.index[-1] - trial.index[0]).days + 1) / 365.25
calendars = np.exp(total / years) - 1
print(f"\n2. Count the tries: {TRIES:,} calendars of four random days a month (pass: beat the luckiest)")
print(f"The luckiest made {calendars.max():.1%} a year, and {(calendars > per_year(stocks)).sum()} beat the market. "
      f"The rule made {per_year(rule):.1%}: {verdict(per_year(rule) > calendars.max())}")

# --- Check 3 ------------------------------------------------------------------------------------
turn, other, _, t = turn_days(trial)
event = (trial.diff().fillna(1) == 1).cumsum()[trial == 1]  # number the turns of the month: each is one event
edges = (stocks[trial == 1] - stocks[trial == 0].mean()).groupby(event).sum()  # above ordinary days
best_ten = edges.nlargest(10).sum() / edges.sum()
print("\n3. Edge against noise, separate events (pass: t of at least 2, ten best turns under half the edge)")
print(f"A month's four turn days made {turn:.2%}, all its other days together {other:.2%}: {turn / other:.1f} times")
print(f"t-statistic {t:.1f}. {len(edges)} turns of the month, and the best ten carry {best_ten:.0%} of the edge: "
      f"{verdict(t >= 2 and best_ten < 0.5)}")


# --- Check 4 ------------------------------------------------------------------------------------
def cutoff_test(version):
    """Cut the data at every trading day and run it again; count the cuts where a decision up to the cut changed."""
    full = version(trial.index).to_numpy()
    return sum((version(trial.index[:n]).to_numpy() != full[:n]).any() for n in range(1, len(trial) + 1))


print("\n4. The cut-off test, at every trading day (pass: no decision changes)")
for name, version in {"First version": first_version,
                      "Calendar given": lambda dates: turn_of_month(dates, calendar=trial.index)}.items():
    changed = cutoff_test(version)
    print(f"{name:15} a decision changed at {changed:6,} of {len(trial):,} cut-offs: {verdict(changed == 0)}")

# --- Check 5 ------------------------------------------------------------------------------------
BP = 0.0001  # a basis point: a hundredth of a percent
COST_THEN = 84 * BP  # one trade in big US stocks, 1925-2000 average; Jones (2002)
edge = per_year(rule) - per_year(stocks)
trades = trial.diff().abs().sum() / years
low, high = 0.0, 100 * BP
for _ in range(50):  # halve the interval until the rule only just matches the market
    middle = (low + high) / 2
    if per_year(backtest(trial, middle)) > per_year(stocks):
        low = middle
    else:
        high = middle
print(f"\n5. The break-even cost (pass: more than a trade cost at the time, about {COST_THEN / BP:.0f} bp)")
print(f"The shortcut: {edge:.1%} edge a year / {trades:.0f} trades a year = {edge / trades / BP:.1f} bp a trade")
print(f"The full backtest: the edge is gone at {low / BP:.2f} bp a trade: {verdict(low > COST_THEN)}")

# --- Check 6 ------------------------------------------------------------------------------------
print("\n6. Which companies, as of when?")
print("The whole US market, rebuilt from every company listed at the time: PASS")

# --- Check 7 ------------------------------------------------------------------------------------
trade = (1 + rule[trial == 1]).groupby(event).cumprod() - 1  # each trade's return so far
year, market_year = growth_rule - 1, growth_market - 1
months = [month.to_numpy() for _, month in rule.groupby(rule.index.to_period("M"))]
drops = [worst_drop(np.concatenate([months[i] for i in rng.permutation(len(months))])) for _ in range(10_000)]
plan = np.quantile(drops, 0.05)
print("\n7. The worst cases")
print(f"The worst a trade fell while open: {trade.min():.1%}, in {trade.idxmin():%B %Y}")
print(f"The worst year: {year.min():.1%}, in {year.idxmin()} "
      f"(the market's: {market_year.min():.1%}, in {market_year.idxmin()})")
print(f"10,000 shuffles of its months: 1 in 20 fell more than {-plan:.1%} (the backtest fell {-worst_drop(rule):.1%}): "
      f"PLAN FOR {plan:.0%}")

# --- Check 8 ------------------------------------------------------------------------------------
windows = {(before, after): turn_of_month(trial.index, trial.index, before, after)
           for before in range(6) for after in range(10) if before + after > 0}
growth = pd.DataFrame({window: by_year(backtest(held)) for window, held in windows.items()})
picks = {y: growth.loc[y - 10:y - 1].prod().idxmax() for y in range(1937, 1988)}  # only the ten years before
replay = backtest(pd.concat([windows[pick].loc[str(y)] for y, pick in picks.items()]))
published, buy_and_hold = backtest(trial["1937":]), stocks["1937":]
print(f"\n8. Walk-forward, {len(windows)} windows to choose from, 1937-1987 (pass: beat the market)")
print(f"Replay {per_year(replay):.1%} a year, published window {per_year(published):.1%}, "
      f"market {per_year(buy_and_hold):.1%}: {verdict(per_year(replay) > per_year(buy_and_hold))}")
print(f"Years it picked the published window: {list(picks.values()).count((1, 3))} of {len(picks)}")

print("When it made its money    replay   market")
for start, end in [("1937", "1949"), ("1950", "1962"), ("1963", "1975"), ("1976", "1987")]:
    print(f"{start}-{end} {per_year(replay[start:end]):21.1%} {per_year(stocks[start:end]):8.1%}")

daily = np.column_stack([backtest(held) for held in windows.values()])  # one column per window
grown = np.vstack([np.zeros(len(windows)), np.log1p(daily).cumsum(axis=0)])
versions = []
for step in ["M", "Q", "Y"]:  # pick again every month, quarter or year
    period = trial.index.to_period(step)
    for look_back in [1, 2, 3, 5, 10, None]:  # years; None: all the history there is
        stitched = pd.Series(0.0, index=buy_and_hold.index)
        for p in stitched.index.to_period(step).unique():
            rows = np.flatnonzero(period == p)
            start = trial.index.searchsorted(p.start_time - pd.DateOffset(years=look_back)) if look_back else 0
            pick = (grown[rows[0]] - grown[start]).argmax()  # only the days before this stretch
            stitched.loc[trial.index[rows]] = daily[rows, pick]
        versions.append(per_year(stitched))
print(f"18 versions of the replay: {min(versions):.1%} to {max(versions):.1%} a year, "
      f"{sum(v > per_year(buy_and_hold) for v in versions)} of them beat the market")

# --- Check 9 ------------------------------------------------------------------------------------
print("\n9. The shuffle test")
print("No model was trained, so there is nothing to shuffle: DOESN'T APPLY")

# --- The verdict --------------------------------------------------------------------------------
since = position[SINCE]
rule_since, market_since = backtest(since), market["Market"][SINCE]
print(f"\nThe verdict: {since.index[0]:%B %Y} to {since.index[-1]:%B %Y}, data the rule had never seen")
show("Turn of the month", rule_since)
show("Market (buy and hold)", market_since)
show("T-bills", market["RF"][SINCE])
beat = (by_year(rule_since) > by_year(market_since)).loc[:2025]  # whole years only
print(f"The rule beat the market in {beat.sum()} of {len(beat)} years")

print("\nWas the pattern real?   four turn days   all other days   t-statistic")
for name, era in {"1926-1987": trial, "1988-2007": position["1988":"2007"], "2008-2026": position["2008":]}.items():
    turn, other, _, t = turn_days(era)
    print(f"{name:20} {turn:9.2%} a month {other:8.2%} a month {t:13.1f}")
print(f"The edge of a turn-of-the-month day, since 1988: {turn_days(since)[2] / turn_days(trial)[2] - 1:.0%}")
