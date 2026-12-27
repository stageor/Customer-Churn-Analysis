import json
import os

import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import log_loss, roc_auc_score

from make_tables import TABLE_FOLDER
from replay import only_paying
from train_model import SHARE_WE_CAN_CALL, SIMPLE_FACTS, load_facts
from when_left import EXAM_MONTHS, LAST_DAY_FOR_TRAINING, TRAIN_MONTHS, days_we_can_see

DAYS_IN_PERIOD = 30
PERIODS = 6
SHARE_FOR_TRAINING = 0.3

# data starts in january 2015, so these facts can only grow from month to month
# late periods are known only for early months, model would learn calendar instead of customers
# found with training months only: learn until april 2016, test on may 2016
GROWING_FACTS = [
    "days_since_first_payment", "payments", "total_paid", "cancels", "share_automatic", "different_plans",
]


def load_customers(name, month):
    facts = only_paying(load_facts("facts_replay", month)).drop(columns="is_churn")
    path = os.path.join(TABLE_FOLDER, "stay", name, "month=" + month)
    stay = pd.read_parquet(path, partitioning=None)
    return facts.merge(stay, on="msno", validate="one_to_one")


def one_row_for_each_period(customers, days_seen):
    # customer who stayed three periods and then left gives rows 0, 0, 0, 1
    # customer we stopped seeing gives only rows for periods we saw completely
    tables = []
    for period in range(1, PERIODS + 1):
        period_end = period * DAYS_IN_PERIOD
        if period_end > days_seen:
            # in half seen period we know only who left, not who stayed
            break
        still_here = customers["days"] > period_end - DAYS_IN_PERIOD
        left_now = (customers["left"] == 1) & (customers["days"] <= period_end)
        seen = left_now | (customers["days"] >= period_end)
        table = customers[still_here & seen].copy()
        table["left_now"] = left_now[still_here & seen].astype(int)
        table["period"] = period
        tables.append(table)
    return pd.concat(tables, ignore_index=True)


def columns_for_model(table):
    names = []
    for name in table.columns:
        if name not in ["msno", "days", "left", "left_now"] + GROWING_FACTS:
            names.append(name)
    return names


def train(rows):
    model = HistGradientBoostingClassifier(
        learning_rate=0.08, max_iter=1000, early_stopping=True, validation_fraction=0.1, random_state=1
    )
    model.fit(rows[columns_for_model(rows)].astype("float32"), rows["left_now"])
    return model


def chance_still_here(risks):
    # to be here after three periods, customer must stay in each of them
    return np.cumprod(1 - risks, axis=1)


def risks_from_model(model, customers):
    risks = []
    for period in range(1, PERIODS + 1):
        table = customers.assign(period=period)
        risks.append(model.predict_proba(table[columns_for_model(table)].astype("float32"))[:, 1])
    return np.column_stack(risks)


def risks_from_groups(rows, customers, facts):
    # share of customers who leave in each period, same for everybody in group
    risks = []
    for period in range(1, PERIODS + 1):
        now = rows[rows["period"] == period]
        average = now["left_now"].mean()
        if not facts:
            risks.append(np.full(len(customers), average))
            continue
        shares = now.fillna({name: -1 for name in facts}).groupby(facts)["left_now"].mean().rename("share")
        found = customers[facts].fillna(-1).merge(shares, left_on=facts, right_index=True, how="left")
        risks.append(found["share"].fillna(average).to_numpy())
    return np.column_stack(risks)


def score(customers, here, period):
    period_end = period * DAYS_IN_PERIOD
    left = ((customers["left"] == 1) & (customers["days"] <= period_end)).to_numpy()
    known = left | (customers["days"] >= period_end).to_numpy()
    left = left[known].astype(int)
    chance = 1 - here[known, period - 1]
    how_many = max(1, round(len(left) * SHARE_WE_CAN_CALL))
    tie_breaker = np.random.default_rng(1).random(len(left))
    called = np.lexsort((tie_breaker, -chance))[:how_many]
    return {
        "customers": len(left),
        "left": round(float(left.mean()), 4),
        "expected": round(float(chance.mean()), 4),
        "log_loss": round(float(log_loss(left, np.clip(chance, 1e-6, 1 - 1e-6), labels=[0, 1])), 4),
        "roc_auc": round(float(roc_auc_score(left, chance)), 4),
        "right_calls": round(float(left[called].mean()), 4),
        "leavers_found": round(float(left[called].sum() / left.sum()), 4),
    }


def main():
    tables = []
    for month in TRAIN_MONTHS:
        customers = load_customers("train", month)
        some = customers.sample(frac=SHARE_FOR_TRAINING, random_state=1)
        tables.append(one_row_for_each_period(some, days_we_can_see(month, LAST_DAY_FOR_TRAINING)))
    rows = pd.concat(tables, ignore_index=True)
    exam = load_customers("exam", EXAM_MONTHS[0])
    print(f"train: {len(rows):,} rows from {TRAIN_MONTHS[0]} to {TRAIN_MONTHS[-1]} | exam: {len(exam):,} customers")

    first_period = rows[rows["period"] == 1]
    if_risks = risks_from_model(train(first_period), exam)
    model = train(rows)
    print("models trained")
    ways = {
        "same for everyone": risks_from_groups(rows, exam, []),
        "small table": risks_from_groups(rows, exam, SIMPLE_FACTS),
        "first period repeated": if_risks,
        "when model": risks_from_model(model, exam),
    }

    results = {"exam_month": EXAM_MONTHS[0], "train_rows": len(rows), "after_days": {}}
    for period in range(1, PERIODS + 1):
        scores = {}
        for way, risks in ways.items():
            scores[way] = score(exam, chance_still_here(risks), period)
        results["after_days"][period * DAYS_IN_PERIOD] = scores
        first = scores["when model"]
        print()
        print(f"left within {period * DAYS_IN_PERIOD} days: {first['left']:.1%} of {first['customers']:,} customers")
        for way, answer in scores.items():
            print(
                f"   {way:24}log loss {answer['log_loss']:.4f}   expected {answer['expected']:5.1%}"
                f"   roc auc {answer['roc_auc']:.4f}   right calls {answer['right_calls']:5.1%}"
                f"   leavers found {answer['leavers_found']:5.1%}"
            )

    os.makedirs("results", exist_ok=True)
    with open("results/when_model.json", "w") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    print("saved results/when_model.json")


if __name__ == "__main__":
    main()
