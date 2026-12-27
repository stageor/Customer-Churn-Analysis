import numpy as np
import pandas as pd
import pytest

import train_model


def test_score_counts_calls():
    real = np.zeros(100, dtype=int)
    real[:10] = 1
    chance = np.linspace(0.9, 0.1, 100)
    answer = train_model.score(real, chance)
    assert answer["called"] == 5
    assert answer["called_who_left"] == 1
    assert answer["leavers_found"] == 0.5
    assert answer["roc_auc"] == 1


def test_order_of_customers_does_not_help():
    real = np.zeros(10000, dtype=int)
    real[:500] = 1
    answer = train_model.score(real, np.full(10000, 0.05))
    assert answer["called_who_left"] < 0.1


def test_small_table():
    train = pd.DataFrame(
        {
            "renews_automatically": [1, 1, 0, 0, None],
            "paid_on_last_day": [1, 1, 1, 1, None],
            "cancelled_on_last_day": [0, 0, 0, 0, None],
            "is_churn": [0, 0, 1, 0, 1],
        }
    )
    exam = pd.DataFrame(
        {
            "renews_automatically": [0, None, 1],
            "paid_on_last_day": [1, None, 0],
            "cancelled_on_last_day": [0, None, 1],
        }
    )
    # last group was never seen, so it gets average
    assert train_model.guess_from_small_table(train, exam) == pytest.approx([0.5, 1, 0.4])


def test_model_never_gets_answer_or_customer_id():
    facts = pd.DataFrame({"msno": ["a"], "is_churn": [1], "payments": [3]})
    assert train_model.fact_names(facts) == ["payments"]
