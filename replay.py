import json
import os
from datetime import timedelta

import numpy as np
import pandas as pd

from make_replay import REPLAY_MONTHS
from train_model import SHARE_WE_CAN_CALL, guess_from_small_table, load_facts, score, train_model, use_model
from who_left import day_answers_are_known, first_day_of

EXAM_MONTHS = REPLAY_MONTHS[7:]
MONTHS_TO_LEARN_FROM = 6


def months_we_can_learn_from(exam_month):
    last_day = first_day_of(exam_month) - timedelta(days=1)
    months = []
    for month in REPLAY_MONTHS:
        if day_answers_are_known(month) <= last_day:
            months.append(month)
    return months


def load_months(months):
    tables = []
    for month in months:
        tables.append(load_facts("facts_replay", month))
    return pd.concat(tables, ignore_index=True)


def average(results, way, name):
    values = []
    for answer in results.values():
        values.append(answer["ways"][way][name])
    return sum(values) / len(values)


def main():
    results = {}
    old_model = None
    for exam_month in EXAM_MONTHS:
        months = months_we_can_learn_from(exam_month)[-MONTHS_TO_LEARN_FROM:]
        exam = load_facts("facts_replay", exam_month)
        train = load_months(months)
        last_month_only = load_months(months[-1:])

        model = train_model(train)
        if old_model is None:
            old_model = model
        chances = {
            "same chance for everyone": np.full(len(exam), train["is_churn"].mean()),
            "small table": guess_from_small_table(train, exam),
            "old model, never trained again": use_model(old_model, exam),
            "new model from newest month": use_model(train_model(last_month_only), exam),
            "new model from six months": use_model(model, exam),
        }
        ways = {}
        for way, chance in chances.items():
            ways[way] = score(exam["is_churn"], chance)
        results[exam_month] = {"learned_from": months, "ways": ways}

        first = ways["new model from six months"]
        print()
        print(f"{exam_month}: {len(exam):,} customers, left {first['left']:.1%} | learned from {months[0]} to {months[-1]}")
        for way, answer in ways.items():
            print(
                f"   {way:32}log loss {answer['log_loss']:.4f}   expected {answer['average_chance']:5.1%}"
                f"   right calls {answer['called_who_left']:5.1%}   leavers found {answer['leavers_found']:5.1%}"
            )

    print()
    print("average of all", len(results), "months")
    ways = list(results[EXAM_MONTHS[0]]["ways"])
    for way in ways:
        print(
            f"   {way:32}log loss {average(results, way, 'log_loss'):.4f}"
            f"   right calls {average(results, way, 'called_who_left'):5.1%}"
            f"   leavers found {average(results, way, 'leavers_found'):5.1%}"
        )
    print(f"right calls: we call {SHARE_WE_CAN_CALL:.0%} with highest chance, share of them who left")

    os.makedirs("results", exist_ok=True)
    with open("results/replay.json", "w") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print("saved results/replay.json")


if __name__ == "__main__":
    main()
