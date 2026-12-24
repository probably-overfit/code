# How Backtests Lie, episode 9: "Machine learning"
#
# Models that call the US stock market's direction one day ahead. An "up day" is a day the market beats T-bills.
# Each model gets 13 numbers about the past, all known at the close, and calls the next day.
#   1. The perfect model: a decision tree that learned from 1927-2019, on those years and on 2020-2025. Its first
#      questions, and its backtest on the years it learned from.
#   2. More flexible, more wrong: the same tree at 13 sizes, on the real answers and on shuffled ones.
#   3. The shuffle test: train the same model on shuffled answers, where there is nothing to learn. 20 shuffles.
#   4. The careful fix: 555 versions learn from 1927-2014, the best on 2015-2019 wins, and 2020-2025 stays locked
#      away until the end. Then the same search on shuffled answers. The list was fixed before the first run.
#   5. In money: the winner and the perfect model trade 2020-2025. In the market when the model says up, otherwise
#      in T-bills.
#
# Every switch pays 0.05% (5 basis points), buying in on the first day included. A call made at one day's close earns
# the next day's return, traded at that same close, as most backtests do.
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
# Needs Python 3.12+, pandas, numpy and scikit-learn 1.10+ (pip install pandas numpy scikit-learn).
# Run: python machine_learning.py
# It takes 3 to 4 minutes, almost all of it in part 4. The video used scikit-learn 1.10.0, numpy 2.5.5 and
# pandas 3.1.2; other versions may fit slightly different models.
#
# Not financial advice. Least of all the tree.

import io
import os
import urllib.request
import zipfile
from itertools import combinations, product

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier
from threadpoolctl import threadpool_limits  # installed with scikit-learn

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
threadpool_limits(1)  # one thread per model, so that every run gives exactly the same numbers

# --- The examples: one row per day, the 13 inputs and the answer ------------------------------------
INPUTS = {
    "last five days": ["ret_1", "ret_2", "ret_3", "ret_4", "ret_5"],  # ret_1 is today's return
    "week, month, quarter": ["change_5", "change_21", "change_63"],
    "jumpiness": ["jumpy_5", "jumpy_21"],
    "distance from averages": ["above_10", "above_50", "above_200"],
}
ALL_INPUTS = sum(INPUTS.values(), [])

daily = market["Market"]
prices = (1 + daily).cumprod()
days = pd.DataFrame(index=market.index)
for n in range(1, 6):
    days[f"ret_{n}"] = daily.shift(n - 1)
for n in [5, 21, 63]:
    days[f"change_{n}"] = prices / prices.shift(n) - 1
for n in [5, 21]:
    days[f"jumpy_{n}"] = daily.rolling(n).std()
for n in [10, 50, 200]:
    days[f"above_{n}"] = prices / prices.rolling(n).mean() - 1
days["next_market"] = daily.shift(-1)
days["next_cash"] = market["RF"].shift(-1)
days["up"] = (days["next_market"] - days["next_cash"] > 0).astype(int)  # the answer: 1 for an up day
days = days.dropna()


def features(start, end):
    """The 13 inputs and the answer key."""
    return days.loc[start:end, ALL_INPUTS], days.loc[start:end, "up"]


def days_right(model, X, y):
    return (model.predict(X) == y).sum()


def backtest(says_up, period):
    """Daily returns: in the market after the days the model says up, T-bills after the others."""
    inside = pd.Series(says_up, index=period.index)
    switches = inside.diff().abs().fillna(inside.iloc[0])
    return inside * period["next_market"] + (1 - inside) * period["next_cash"] - switches * 0.0005, switches.sum()


X, y = features("1927", "2019")
X_new, y_new = features("2020", "2025")

# --- 1. The perfect model ------------------------------------------------------------------------------
model = DecisionTreeClassifier(random_state=0)
perfect = model.fit(X, y)  # nobody tells it when to stop
print("1. The perfect model                right")
print(f"1927-2019, days it learned from  {perfect.score(X, y):8.1%}   "
      f"({days_right(perfect, X, y):,} of {len(y):,} days)")
print(f"2020-2025, days it never saw     {perfect.score(X_new, y_new):8.1%}")
print(f"Always say up                    {y_new.mean():8.1%}   (1927-2019: {y.mean():.1%})")

tree = perfect.tree_
no, yes = tree.children_left[0], tree.children_right[0]
print("\nIts first questions")
for name, node in [("First", 0), ("If yes", yes), ("If no", no)]:
    print(f"{name:7} {ALL_INPUTS[tree.feature[node]]:>9} more than {tree.threshold[node]:.1%}?   "
          f"(next day up {tree.value[node][0][1]:.0%} of the time here)")
print(f"{perfect.get_n_leaves():,} endings for {len(y):,} days: {len(y) / perfect.get_n_leaves():.1f} days each")
final = 10_000 * (1 + backtest(perfect.predict(X), days["1927":"2019"])[0]).prod()
print(f"As a backtest of 1927-2019: $10,000 -> ${final:.0e}, a number with {len(str(int(final)))} digits")

# --- 2. More flexible, more wrong ----------------------------------------------------------------------
y_shuffled = np.random.default_rng(0).permutation(y)  # every day gets some other day's answer
print("\n2. The same tree at 13 sizes")
print("                real answers                 shuffled answers")
print("questions   endings  learned  2020-2025     endings  learned")
best = 0
for depth in [1, 2, 3, 4, 5, 6, 8, 10, 12, 15, 20, 25, None]:  # the most questions in a row; None: no limit
    real = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y)
    noise = DecisionTreeClassifier(max_depth=depth, random_state=0).fit(X, y_shuffled)
    best = max(best, days_right(real, X_new, y_new))
    print(f"{depth or 'no limit':>9} {real.get_n_leaves():9,} {real.score(X, y):8.1%} {real.score(X_new, y_new):10.1%} "
          f"{noise.get_n_leaves():11,} {noise.score(X, y_shuffled):8.1%}")
print(f"On 2020-2025 the best tree is right on {best} days of {len(y_new):,}, always-up on {y_new.sum()}.")

# --- 3. The shuffle test ---------------------------------------------------------------------------------
print("\n3. The shuffle test: right on the days it learned from")
real = model.fit(X, y).score(X, y)
noise = []
for seed in range(20):
    y_noise = np.random.default_rng(seed).permutation(y)
    noise.append(model.fit(X, y_noise).score(X, y_noise))
print(f"Real answers      {real:.1%}")
print(f"Shuffled answers  {min(noise):.1%} to {max(noise):.1%} ({len(noise)} shuffles)")

# --- 4. The careful fix ----------------------------------------------------------------------------------
versions = []  # 37 models: four kinds, each with several settings
for alpha in [100.0, 1.0]:  # a straight-line rule; alpha is the penalty on large weights
    versions.append(make_pipeline(StandardScaler(), LogisticRegression(alpha=alpha, max_iter=2000)))
for depth, leaf in product([2, 3, 4, 6, 8, 12, None], [1, 20, 200]):  # one tree; leaf: the fewest days per ending
    versions.append(DecisionTreeClassifier(max_depth=depth, min_samples_leaf=leaf, random_state=0))
for depth, leaf in product([4, 8, None], [1, 50]):  # a forest: 50 trees voting
    versions.append(RandomForestClassifier(50, max_depth=depth, min_samples_leaf=leaf, random_state=0, n_jobs=2))
for rate, depth, rounds in product([0.03, 0.1], [2, 4], [100, 300]):  # boosting: trees fixing trees
    versions.append(HistGradientBoostingClassifier(learning_rate=rate, max_depth=depth, max_iter=rounds,
                                                   early_stopping=False, random_state=0))
mixes = [mix for size in range(1, 5) for mix in combinations(INPUTS, size)]  # 15 mixes of the four input groups

n_learn = len(features("1927", "2014")[1])  # learn from these days, pick on the rest (2015-2019)


def search(answers):
    """Train every version on 1927-2014. Days right on 2015-2019, which pick the winner, and on 2020-2025."""
    rows = []
    for version, mix in product(versions, mixes):
        columns = sum([INPUTS[group] for group in mix], [])
        version.fit(X[columns][:n_learn], answers[:n_learn])
        rows.append({"version": version, "mix": mix, "columns": columns,
                     "pick": days_right(version, X[columns][n_learn:], answers[n_learn:]),
                     "locked": days_right(version, X_new[columns], y_new)})
    return pd.DataFrame(rows)


print(f"\n4. The careful fix: {len(versions)} models x {len(mixes)} mixes of inputs = "
      f"{len(versions) * len(mixes)} versions")
found = search(y.to_numpy())
winner = found.loc[found["pick"].idxmax()]
noise_best = search(y_shuffled)["pick"].max()
up_pick, n_pick = y[n_learn:].sum(), len(y) - n_learn
print(f"The winner: {winner['version']}\n  fed {' + '.join(winner['mix'])}")
print("2015-2019, the years used to pick")
print(f"  The winner                      {winner['pick'] / n_pick:6.1%}   ({winner['pick']} of {n_pick:,} days)")
print(f"  Always say up                   {up_pick / n_pick:6.1%}   ({up_pick})")
print(f"  The best on shuffled answers    {noise_best / n_pick:6.1%}   ({noise_best})")
print("2020-2025, the locked years")
print(f"  The winner                      {winner['locked'] / len(y_new):6.1%}")
print(f"  Always say up                   {y_new.mean():6.1%}")
print(f"  {(found['locked'] > y_new.sum()).sum()} of the {len(found)} beat always-up. "
      f"The winner came number {(found['locked'] > winner['locked']).sum() + 1}.")

# --- 5. In money -----------------------------------------------------------------------------------------
locked_years = days["2020":"2025"]
columns = winner["columns"]
says_up = {
    "The winner": winner["version"].fit(X[columns][:n_learn], y[:n_learn]).predict(X_new[columns]),
    "The market": 1,
    "The perfect model": model.fit(X, y).predict(X_new),
}
print("\n5. In money, 2020-2025   $10,000 became   return   worst drop   switches")
for name, calls in says_up.items():
    returns, switches = backtest(calls, locked_years)
    equity = (1 + returns).cumprod()
    print(f"{name:22} {10_000 * equity.iloc[-1]:17,.0f} {equity.iloc[-1] - 1:8.0%} "
          f"{(equity / equity.cummax() - 1).min():12.0%} {switches:10.0f}")
