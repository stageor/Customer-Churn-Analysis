import numpy as np
import pytest

import make_page_data


def test_results_for_all_shares():
    real = np.zeros(100, dtype=int)
    real[:10] = 1
    chance = np.linspace(0.9, 0.1, 100)
    answer = make_page_data.results_for_all_shares(real, chance)
    five, twenty = 4, 19
    assert answer[five] == pytest.approx([1, 0.5])
    assert answer[twenty] == pytest.approx([0.5, 1])


def test_made_up_customers_make_sense():
    people = make_page_data.made_up_customers()
    assert people["msno"].is_unique
    assert (people["days_since_last_payment"] + people["days_until_end"] == 31).all()
    assert people["days_until_end"].between(1, 28).all()
    assert (people["days_since_first_payment"] >= people["days_since_last_payment"]).all()
    assert people["listening_days_30"].between(0, 30).all()
    assert (people["listening_days_7"] <= 7).all()


def test_made_up_customers_are_always_same():
    assert make_page_data.made_up_customers().equals(make_page_data.made_up_customers())


def test_every_reason_uses_known_facts():
    people = make_page_data.made_up_customers()
    for facts in make_page_data.REASONS.values():
        assert set(facts) <= set(people.columns)
