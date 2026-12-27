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

SMALLEST_GROUP = 1000
IMPOSSIBLE_SHARE = 0.2


def months_we_can_learn_from(exam_month):
    last_day = first_day_of(exam_month) - timedelta(days=1)
    months = []
    for month in REPLAY_MONTHS:
        if day_answers_are_known(month) <= last_day:
            months.append(month)
    return months


def only_paying(facts):
    # almost everybody leaves after free trial, finding them is too easy
    return facts[facts["last_paid"] > 0].reset_index(drop=True)


def groups_with_missing_payments(facts, columns):
    # normally 1 or 2 of 100 customers with automatic payment leave
    # if 20 of 100 leave at once, payments are missing in data and nobody knows who left
    automatic = facts[(facts["renews_automatically"] == 1) & (facts["last_action_was_cancel"] == 0)]
    groups = automatic.groupby(columns)["is_churn"].agg(["size", "mean"])
    missing = groups[(groups["size"] >= SMALLEST_GROUP) & (groups["mean"] >= IMPOSSIBLE_SHARE)]
    return missing.index


def mark_missing_payments(facts):
    # sometimes whole month of one method is missing, sometimes only one day
    whole_month = groups_with_missing_payments(facts, "payment_method")
    one_day = groups_with_missing_payments(facts, ["payment_method", "days_until_end"])
    method_and_day = pd.MultiIndex.from_frame(facts[["payment_method", "days_until_end"]])
    # answer is unknown also for customers who paid by hand with same method
    facts["payments_missing"] = facts["payment_method"].isin(whole_month) | method_and_day.isin(one_day)
    return facts


def load_month(month):
    return mark_missing_payments(only_paying(load_facts("facts_replay", month)))


def clean(facts):
    return facts[~facts["payments_missing"]].drop(columns="payments_missing").reset_index(drop=True)


def average(results, way, name):
    values = []
    for answer in results.values():
        values.append(answer["ways"][way][name])
    return sum(values) / len(values)


def main():
    tables = {}
    left_out = {}
    for month in REPLAY_MONTHS:
        tables[month] = load_month(month)
        left_out[month] = int(tables[month]["payments_missing"].sum())
        if left_out[month]:
            print(f"{month}: payments missing, {left_out[month]:,} customers left out")

    results = {}
    old_model = None
    for exam_month in EXAM_MONTHS:
        months = months_we_can_learn_from(exam_month)[-MONTHS_TO_LEARN_FROM:]
        exam = clean(tables[exam_month])
        everything = pd.concat([tables[month] for month in months], ignore_index=True)
        train = clean(everything)
        newest = clean(tables[months[-1]])

        model = train_model(train)
        if old_model is None:
            old_model = model
        good_chance = use_model(model, exam)
        misled_chance = good_chance
        if everything["payments_missing"].any():
            misled_model = train_model(everything.drop(columns="payments_missing"))
            misled_chance = use_model(misled_model, exam)

        chances = {
            "same chance for everyone": np.full(len(exam), train["is_churn"].mean()),
            "small table": guess_from_small_table(train, exam),
            "old model, never trained again": use_model(old_model, exam),
            "new model from newest month": use_model(train_model(newest), exam),
            "six months, wrong leavers kept": misled_chance,
            "new model from six months": good_chance,
        }
        ways = {}
        for way, chance in chances.items():
            ways[way] = score(exam["is_churn"], chance)
        results[exam_month] = {"learned_from": months, "ways": ways}

        first = ways["new model from six months"]
        print()
        print(
            f"{exam_month}: {len(exam):,} paying customers, left {first['left']:.1%}"
            f" | learned from {months[0]} to {months[-1]}"
        )
        for way, answer in ways.items():
            print(
                f"   {way:32}log loss {answer['log_loss']:.4f}   expected {answer['average_chance']:5.1%}"
                f"   right calls {answer['called_who_left']:5.1%}   leavers found {answer['leavers_found']:5.1%}",
                flush=True,
            )

    print()
    print("average of all", len(results), "months")
    for way in results[EXAM_MONTHS[0]]["ways"]:
        print(
            f"   {way:32}log loss {average(results, way, 'log_loss'):.4f}"
            f"                    right calls {average(results, way, 'called_who_left'):5.1%}"
            f"   leavers found {average(results, way, 'leavers_found'):5.1%}"
        )
    print(f"right calls: we call {SHARE_WE_CAN_CALL:.0%} with highest chance, share of them who left")

    os.makedirs("results", exist_ok=True)
    with open("results/replay_paying.json", "w") as file:
        json.dump({"left_out": left_out, "months": results}, file, indent=2)
        file.write("\n")
    print("saved results/replay_paying.json")


if __name__ == "__main__":
    main()
