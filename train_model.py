import json
import os

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.metrics import average_precision_score, log_loss, roc_auc_score

from make_tables import DATA_FOLDER, TABLE_FOLDER

TRAIN_MONTH = "2017-02"
EXAM_MONTH = "2017-03"
SHARE_WE_CAN_CALL = 0.05
SIMPLE_FACTS = ["renews_automatically", "paid_on_last_day", "cancelled_on_last_day"]


def load_facts(table_name, month):
    path = os.path.join(TABLE_FOLDER, table_name, "month=" + month)
    facts = pd.read_parquet(path, partitioning=None)
    # fixed order, so same data always gives same model
    return facts.sort_values("msno").reset_index(drop=True)


def fact_names(facts):
    names = []
    for name in facts.columns:
        if name not in ["msno", "is_churn"]:
            names.append(name)
    return names


def guess_same_for_all(train, exam):
    return np.full(len(exam), train["is_churn"].mean())


def guess_from_small_table(train, exam):
    train_groups = train[SIMPLE_FACTS].fillna(-1).astype(int).astype(str).agg("-".join, axis=1)
    exam_groups = exam[SIMPLE_FACTS].fillna(-1).astype(int).astype(str).agg("-".join, axis=1)
    share_left = train["is_churn"].groupby(train_groups).mean()
    return exam_groups.map(share_left).fillna(train["is_churn"].mean()).to_numpy()


def train_model(train):
    model = HistGradientBoostingClassifier(
        learning_rate=0.08,
        max_iter=1000,
        early_stopping=True,
        validation_fraction=0.1,
        random_state=1,
    )
    model.fit(train[fact_names(train)].astype("float32"), train["is_churn"])
    return model


def use_model(model, exam):
    return model.predict_proba(exam[fact_names(exam)].astype("float32"))[:, 1]


def score(real, chance):
    real = np.asarray(real)
    chance = np.asarray(chance)
    how_many = max(1, round(len(real) * SHARE_WE_CAN_CALL))
    # small random numbers, so equal chances are not ordered by customer id
    tie_breaker = np.random.default_rng(1).random(len(real))
    called = np.lexsort((tie_breaker, -chance))[:how_many]
    return {
        "customers": len(real),
        "left": round(float(real.mean()), 4),
        "average_chance": round(float(chance.mean()), 4),
        "log_loss": round(float(log_loss(real, np.clip(chance, 1e-6, 1 - 1e-6), labels=[0, 1])), 4),
        "roc_auc": round(float(roc_auc_score(real, chance)), 4),
        "average_precision": round(float(average_precision_score(real, chance)), 4),
        "called": how_many,
        "called_who_left": round(float(real[called].mean()), 4),
        "leavers_found": round(float(real[called].sum() / real.sum()), 4),
    }


def show(title, scores):
    print()
    print(title)
    print(f"{'':28}{'log loss':>10}{'roc auc':>10}{'avg prec':>10}{'right calls':>13}{'leavers found':>15}")
    for name, answer in scores.items():
        print(
            f"{name:28}{answer['log_loss']:>10.4f}{answer['roc_auc']:>10.4f}"
            f"{answer['average_precision']:>10.4f}{answer['called_who_left']:>13.1%}"
            f"{answer['leavers_found']:>15.1%}"
        )


def main():
    train = load_facts("facts", TRAIN_MONTH)
    exam = load_facts("facts", EXAM_MONTH)
    print("train:", TRAIN_MONTH, f"{len(train):,}", "| exam:", EXAM_MONTH, f"{len(exam):,}")

    chances = {
        "same chance for everyone": guess_same_for_all(train, exam),
        "small table": guess_from_small_table(train, exam),
    }
    model = train_model(train)
    print("model trained,", model.n_iter_, "trees")
    chances["model"] = use_model(model, exam)

    peeking_train = load_facts("facts_peeking", TRAIN_MONTH)
    peeking_exam = load_facts("facts_peeking", EXAM_MONTH)
    assert (peeking_exam["msno"] == exam["msno"]).all()
    peeking_model = train_model(peeking_train)
    chances["model that sees future"] = use_model(peeking_model, peeking_exam)

    is_new = ~exam["msno"].isin(train["msno"]).to_numpy()
    groups = {
        "all customers": np.ones(len(exam), dtype=bool),
        "only customers not seen in training": is_new,
    }
    results = {"train_month": TRAIN_MONTH, "exam_month": EXAM_MONTH, "trees": model.n_iter_}
    for group_name, wanted in groups.items():
        scores = {}
        for name, chance in chances.items():
            scores[name] = score(exam["is_churn"][wanted], chance[wanted])
        results[group_name] = scores
        first = scores["model"]
        title = f"{group_name}: {first['customers']:,}, left {first['left']:.1%}"
        title += f", model expected {first['average_chance']:.1%}"
        show(title, scores)
    print()
    print(f"right calls: we call {SHARE_WE_CAN_CALL:.0%} with highest chance, share of them who left")

    os.makedirs("results", exist_ok=True)
    with open("results/first_model.json", "w") as file:
        json.dump(results, file, indent=2)
        file.write("\n")
    os.makedirs(os.path.join(DATA_FOLDER, "models"), exist_ok=True)
    joblib.dump(model, os.path.join(DATA_FOLDER, "models", "first_model.joblib"))
    print("saved results/first_model.json")


if __name__ == "__main__":
    main()
