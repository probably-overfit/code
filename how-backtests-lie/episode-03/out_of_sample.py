# How Backtests Lie, episode 3: "In-sample vs out-of-sample"
# Video: https://www.youtube.com/watch?v=mpR81TtiRbc
#
# Two strategies that beat the US stock market in 2020-2025, then 2026 (January to October), which neither had
# seen, as in the video:
#   1. Strategy 891, the best of 1,000 dice-rolled strategies (episode 2). Day one: a coin flip puts each strategy
#      in the market or in cash. Every trading day after that it rolls a 20-sided die and switches sides on a 1.
#      To give it 2026, the seed is kept (seed 2): all the days from 2020 on are rolled in one go, so the 2020-2025
#      rolls are exactly episode 2's (checked below) and the 2026 rolls are simply the next ones.
#   2. The jump rule: after any day the market rises more than 3%, sit out the next day. It was the best of about
#      5,000 simple rule settings on 2020-2025. That search, and the shuffle test that sets the luck bar for it
#      (check one, with the tries counted), aren't in this file: only the rule it found is.
# Then the two checks from the video, on 2020-2025 data only:
#   Check one: t = average lead / bumpiness x sqrt(years); 2 is the usual bar, for one try. Years needed: (2 / IR)^2.
#   Check two: how many separate events is the edge built on?
#
# Every switch pays 5 basis points. Cash earns the T-bill rate. Every signal acts on the next day.
#
# Data: daily US stock market (CRSP value-weighted, total return) and T-bill returns from the
# Fama/French Data Library, https://mba.tuck.dartmouth.edu/pages/faculty/ken.french/data_library.html
#
# Data version: the video used the file built from the 202610 CRSP database (its first line reads
# "This file was created by using the 202610 CRSP database."), with data up to 30 Oct 2026,
# downloaded on 10 Dec 2026. The library is updated every month and updates can revise past days,
# so anyone using a newer version may get slightly different final results from the video's, and 2026 will
# run past October.
# The first run downloads the current version and saves it as market.csv.
#
# Needs Python 3, pandas and numpy (pip install pandas numpy). Run: python out_of_sample.py
#
# Not financial advice. Least of all the rule that skips a day.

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

everything = pd.read_csv("market.csv", index_col="Date", parse_dates=True)
market = everything["2020":"2026"]
days_in = len(market[:"2025"])  # 2020-2025: where both strategies were picked
years = days_in / 252


def per_year(r):
    return np.prod(1 + np.asarray(r)) ** (252 / len(r)) - 1


def total(r):
    return np.prod(1 + np.asarray(r)) - 1


def dice(days):
    """Seed 2, 1,000 strategies: the coin, then one die per strategy per day. 1 = in the market, 0 = in cash."""
    rng = np.random.default_rng(2)
    start = rng.integers(0, 2, size=1000)
    switch = rng.integers(1, 21, size=(days, 1000)) == 1
    switch[0] = False
    return (start + np.cumsum(switch, axis=0)) % 2


def check_one(name, strategy, market_returns):
    """Lead over the market, its bumpiness, and the t-statistic, on 2020-2025."""
    lead = np.asarray(strategy) - np.asarray(market_returns)
    ir = lead.mean() / lead.std(ddof=1) * np.sqrt(252)
    t = ir * np.sqrt(years)
    print(f"{name}: lead {lead.mean() * 252:.1%} a year, bumpiness {lead.std(ddof=1) * np.sqrt(252):.1%}, "
          f"t = {t:.1f} ({'pass' if t >= 2 else 'fail'}), years needed for t = 2: {(2 / ir) ** 2:.1f}, had {years:.0f}")


stocks, cash = market["Market"].to_numpy(), market["RF"].to_numpy()

# --- Part 1: strategy 891, its seed continued into 2026 ----------------------------------------
position = dice(len(market))
assert np.array_equal(position[:days_in], dice(days_in)), "continuing the seed changed the 2020-2025 rolls"
trades = np.abs(np.diff(position, axis=0, prepend=position[:1]))
returns = position * stocks[:, None] + (1 - position) * cash[:, None] - trades * 0.0005

r_in, r_out = returns[:days_in], returns[days_in:]
per_year_in = np.prod(1 + r_in, axis=0) ** (252 / days_in) - 1
total_out = np.prod(1 + r_out, axis=0) - 1
best = per_year_in.argmax()
market_in, market_out = per_year(stocks[:days_in]), total(stocks[days_in:])
winners = per_year_in > market_in

print(f"2026 so far: {market.index[days_in].date()} to {market.index[-1].date()}")
print()
print(f"Strategy {best + 1}, 2020-2025: {per_year_in[best]:.1%} a year (market {market_in:.1%})")
print(f"Strategy {best + 1}, 2026:      {total_out[best]:+.1%} (market {market_out:+.1%}, "
      f"T-bills {total(cash[days_in:]):+.1%}), #{(total_out > total_out[best]).sum() + 1} of 1,000")
print(f"The {winners.sum()} that beat the market in 2020-2025 averaged {total_out[winners].mean():+.1%} in 2026; "
      f"the other {(~winners).sum()}, {total_out[~winners].mean():+.1%}")

# --- Part 2: the jump rule ------------------------------------------------------------------------
# After a day up more than 3%, sit out the next day. Decided at the close, acted on the next day.
m_all = everything["Market"]["2019":"2026"]
rule = (1 - (m_all > 0.03).astype(int)).shift(1).fillna(1)["2020":]
rule_returns = (rule * market["Market"] + (1 - rule) * market["RF"] - rule.diff().abs().fillna(0) * 0.0005)
rule_in, rule_out = rule_returns[:days_in], rule_returns[days_in:]
print()
print(f"Jump rule, 2020-2025: {per_year(rule_in):.1%} a year (market {market_in:.1%})")
print(f"Jump rule, 2026:      {total(rule_out):+.1%} (market {market_out:+.1%}): an illustration, not evidence, "
      "since the rule was picked with 2026 in view")

# --- Check one: could luck alone have done this? (2020-2025 only) ------------------------------
print()
check_one(f"Strategy {best + 1}", r_in[:, best], stocks[:days_in])
check_one("Jump rule", rule_in, stocks[:days_in])

# --- Check two: how many separate events is the jump rule built on? -------------------------------
out = rule[:days_in] == 0
out_days = market.index[:days_in][out]
episode = (out_days.to_series().diff().dt.days > 30).cumsum()  # days out less than 30 days apart: one episode
lead = (rule_in - market["Market"][:days_in])[out]
spring_2020 = (out_days >= "2020-03-01") & (out_days <= "2020-05-31")
print()
print(f"Jump rule: out of the market on {out.sum()} days in 2020-2025, in {episode.nunique()} episodes")
for _, days in lead.groupby(episode.to_numpy()):
    print(f"  {days.index[0].date()} to {days.index[-1].date()}: {len(days)} day{'s' if len(days) > 1 else ''} out, "
          f"{days.sum() / lead.sum():.0%} of the edge")
print(f"Spring 2020 alone: {spring_2020.sum()} days, {lead[spring_2020].sum() / lead.sum():.0%} of the edge")
