# How Backtests Lie, episode 6: "Survivorship bias"
# Video: https://www.youtube.com/watch?v=spraksA0iQE
#
# One rule on two lists of companies, 2000-2025, as in the video.
#   The rule: every January, put equal money in all 30 companies of the Dow. Hold a year, dividends included, repeat.
#   1. Today's 30 companies (the list since 29 June 2026), tested back to 2000. Alphabet, Salesforce and Visa join
#      the first January after they were listed.
#   2. The companies that were really in the Dow each January.
#   3. Today's 30 without Nvidia, and without the five tech giants.
#   4. Today's 30 split in two: those already in the Dow in January 2000, and those added later.
#   5. What $10,000 became in some of the companies the Dow dropped.
#
# Data: returns.csv has one row per company and year, collected from the companies' own annual reports and proxy
# statements.
#   published        the company's own "$100 invested" table or chart, or its pay table's shareholder return
#   price+dividend   worked out from the year-end share price and the year's dividends (a few of those prices are
#                    themselves worked out from other figures in the reports)
#   assumption       General Motors 2009, counted as a total loss (it went bankrupt that June)
# lists.json has today's list ("today"), the first January of companies listed after 2000 ("start"), and the real
# list each January ("real").
#
# Companies report on their own calendars: Apple's year ends in September, Walmart's in January. The years don't line
# up exactly, nobody could have held exactly this portfolio, and the dollar figures are approximate.
# No trading costs or taxes.
#
# Needs Python 3 and pandas (pip install pandas). Run: python todays_dow.py
#
# Not financial advice. Especially not a list of stocks that already went up.

import json

import pandas as pd

returns = pd.read_csv("returns.csv").set_index(["ticker", "year"])["return"]
with open("lists.json") as f:
    lists = json.load(f)

real = {int(year): names for year, names in lists["real"].items()}
today = {year: [t for t in lists["today"] if year >= lists["start"].get(t, 2000)] for year in real}


def backtest(members):
    """$10,000 with equal money in each member, reset every year. Returns the end value and the % a year."""
    value = 10_000
    for year, names in sorted(members.items()):
        value *= 1 + sum(returns[name, year] for name in names) / len(names)
    return value, (value / 10_000) ** (1 / len(members)) - 1


def without(members, out):
    return {year: [t for t in names if t not in out] for year, names in members.items()}


def show(label, members):
    value, yearly = backtest(members)
    print(f"{label:48} ${value:>11,.0f}   {yearly:6.1%} a year")


print("$10,000, 2000 to 2025, equal money in each company, reset every January\n")
show("Today's 30", today)
show("The real list each January", real)

print()
show("Today's 30 without Nvidia", without(today, ["NVDA"]))
show("... and without Apple, Amazon, Alphabet, Microsoft", without(today, ["NVDA", "AAPL", "AMZN", "GOOGL", "MSFT"]))

already_in = [t for t in lists["today"] if t in real[2000]]
added_later = [t for t in lists["today"] if t not in real[2000]]
print()
show(f"The {len(already_in)} already in the Dow in January 2000", without(today, added_later))
show(f"The {len(added_later)} added later", without(today, already_in))

print("\n$10,000 in companies the Dow dropped, over the years the real list held them")
for ticker, name, first, last in (("AIG", "AIG", 2005, 2008), ("C", "Citigroup", 2000, 2009),
                                  ("GM", "General Motors", 2000, 2009), ("GE", "General Electric", 2000, 2018)):
    value = 10_000
    for year in range(first, last + 1):
        value *= 1 + returns[ticker, year]
    print(f"{name:20} {first} to {last}   ${value:>6,.0f}")
