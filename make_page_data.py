import json
import os

import numpy as np
import pandas as pd

from make_replay import REPLAY_MONTHS
from replay import EXAM_MONTHS, MONTHS_TO_LEARN_FROM, clean, load_month, months_we_can_learn_from
from train_model import guess_from_small_table, train_model, use_model

SHARES = [share / 100 for share in range(1, 21)]
HOW_MANY_CUSTOMERS = 200

# facts that belong together, used to explain why customer is on list
REASONS = {
    "pays by hand": ["renews_automatically", "share_automatic", "payment_method"],
    "cancelled": ["last_action_was_cancel", "cancelled_on_last_day", "paid_on_last_day", "cancels"],
    "came back late before": ["times_came_back_late"],
    "listens little or less": [
        "listening_days_7", "listening_days_30", "listening_days_30_before", "listening_days_90",
        "hours_30", "hours_30_before", "songs_30", "share_finished_30", "days_since_last_listening",
    ],
    "plan and price": ["plan_days", "plan_price", "last_paid", "different_plans"],
    "short time as customer": [
        "days_since_first_payment", "days_since_registration", "payments", "payments_90_days", "total_paid",
    ],
}


def made_up_customer(random, kind, loyal=False):
    # invented with simple rules, no value is copied from real customer
    automatic = 0 if kind == "by hand" else 1
    cancelled = 1 if kind == "cancelled" else 0
    months = 20 if loyal else int(random.integers(1, 25))
    came_back = 0 if loyal or months < 6 or automatic else int(random.choice([0, 0, 1, 2]))
    price = 149 if loyal else int(random.choice([99, 149, 149]))
    days_since_payment = 15 if loyal else int(random.integers(3, 29))
    listening_30 = 20 if loyal else int(random.integers(0, 31))
    listening_before = 20 if loyal else int(np.clip(listening_30 + random.integers(-8, 13), 0, 30))
    hours_per_day = 1.5 if loyal else float(random.uniform(0.5, 3))
    songs_per_hour = 15
    first_payment = months * 30 + days_since_payment - 30
    return {
        "renews_automatically": automatic,
        "last_action_was_cancel": cancelled,
        "paid_on_last_day": 1 - cancelled,
        "cancelled_on_last_day": cancelled,
        "plan_days": 30,
        "plan_price": price,
        "last_paid": price,
        "payment_method": 41 if automatic else 38,
        "days_since_last_payment": days_since_payment,
        "days_since_first_payment": first_payment,
        "days_until_end": 31 - days_since_payment,
        "payments": months + cancelled,
        "payments_90_days": min(months, 3) + cancelled,
        "cancels": cancelled,
        "times_came_back_late": came_back,
        "different_plans": 1,
        "share_automatic": automatic,
        "total_paid": months * price,
        "listening_days_7": round(listening_30 * 7 / 30),
        "listening_days_30": listening_30,
        "listening_days_30_before": listening_before,
        "listening_days_90": listening_30 + 2 * listening_before,
        "hours_30": listening_30 * hours_per_day,
        "hours_30_before": listening_before * hours_per_day,
        "songs_30": round(listening_30 * hours_per_day * songs_per_hour),
        "share_finished_30": 0.7 if listening_30 else None,
        "days_since_last_listening": 0 if listening_30 > 20 else (3 if listening_30 else 30),
        "city": 1,
        "registered_how": 7,
        "days_since_registration": first_payment + 30,
    }


def made_up_customers():
    random = np.random.default_rng(5)
    rows = []
    for number in range(HOW_MANY_CUSTOMERS):
        kind = random.choice(["automatic", "by hand", "cancelled"], p=[0.82, 0.14, 0.04])
        rows.append({"msno": f"C-{number + 1:03}", **made_up_customer(random, kind)})
    return pd.DataFrame(rows)


def why(model, customers, chance):
    # give customer one group of facts from loyal customer: how much does risk fall?
    loyal = made_up_customer(np.random.default_rng(1), "automatic", loyal=True)
    falls = {}
    for reason, facts in REASONS.items():
        changed = customers.copy()
        for fact in facts:
            changed[fact] = loyal[fact]
        falls[reason] = chance - use_model(model, changed)
    falls = pd.DataFrame(falls)
    reasons = []
    for number in range(len(customers)):
        row = falls.iloc[number].sort_values(ascending=False)
        # reason must explain at least fifth of risk
        big = row[row >= max(0.02, chance[number] / 5)]
        reasons.append(list(big.index[:2]))
    return reasons


def results_for_all_shares(real, chance):
    tie_breaker = np.random.default_rng(1).random(len(real))
    left = real[np.lexsort((tie_breaker, -chance))]
    answer = []
    for share in SHARES:
        called = max(1, round(len(real) * share))
        found = int(left[:called].sum())
        answer.append([found / called, found / int(real.sum())])
    return np.array(answer)


def main():
    tables = {}
    for month in REPLAY_MONTHS:
        tables[month] = clean(load_month(month))

    curves = {"small table": [], "model": []}
    left = []
    customers = []
    for exam_month in EXAM_MONTHS:
        months = months_we_can_learn_from(exam_month)[-MONTHS_TO_LEARN_FROM:]
        train = pd.concat([tables[month] for month in months], ignore_index=True)
        exam = tables[exam_month]
        real = exam["is_churn"].to_numpy()
        model = train_model(train)
        curves["model"].append(results_for_all_shares(real, use_model(model, exam)))
        curves["small table"].append(results_for_all_shares(real, guess_from_small_table(train, exam)))
        left.append(float(real.mean()))
        customers.append(len(exam))
        print(exam_month, "done", flush=True)

    # newest model scores customers who do not exist
    facts = tables[EXAM_MONTHS[-1]].columns
    people = made_up_customers()[[name for name in facts if name != "is_churn"]]
    chance = use_model(model, people)
    reasons = why(model, people, chance)
    page_people = []
    for number, row in enumerate(people.to_dict("records")):
        page_people.append(
            {
                "id": row["msno"],
                "chance": round(float(chance[number]), 4),
                "price": row["plan_price"],
                "automatic": row["renews_automatically"],
                "cancelled": row["last_action_was_cancel"],
                "days_until_end": row["days_until_end"],
                "listening_days_30": row["listening_days_30"],
                "listening_days_30_before": row["listening_days_30_before"],
                "why": reasons[number],
            }
        )
    page_people.sort(key=lambda person: -person["chance"])

    page = {
        "months": EXAM_MONTHS,
        "customers_per_month": round(sum(customers) / len(customers)),
        "left": round(sum(left) / len(left), 4),
        "shares": SHARES,
        "results": {},
        "made_up_customers": page_people,
    }
    for way, answers in curves.items():
        average = np.mean(answers, axis=0)
        page["results"][way] = {
            "right_calls": [round(float(value), 4) for value in average[:, 0]],
            "leavers_found": [round(float(value), 4) for value in average[:, 1]],
        }
    os.makedirs("docs", exist_ok=True)
    with open("docs/page_data.json", "w") as file:
        json.dump(page, file, indent=1)
        file.write("\n")

    five = SHARES.index(0.05)
    for way, answer in page["results"].items():
        print(f"{way}: call 5%, right calls {answer['right_calls'][five]:.1%}, leavers found {answer['leavers_found'][five]:.1%}")
    print("riskiest made up customers:")
    for person in page_people[:5]:
        print("  ", person["id"], f"{person['chance']:.0%}", person["why"])
    print("saved docs/page_data.json")


if __name__ == "__main__":
    main()
