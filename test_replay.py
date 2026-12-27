import pandas as pd

import replay


def group(method, customers, leavers, automatic=1, cancel=0, paid=149, day=10):
    return pd.DataFrame(
        {
            "payment_method": method,
            "renews_automatically": automatic,
            "last_action_was_cancel": cancel,
            "last_paid": paid,
            "days_until_end": day,
            "is_churn": [1] * leavers + [0] * (customers - leavers),
        }
    )


def test_finds_only_method_whose_payments_are_missing():
    facts = pd.concat(
        [
            group(39, 5000, 4990),
            group(41, 5000, 100),
            # cancelled, so it is normal that most of them leave
            group(40, 5000, 4000, cancel=1),
            # paid by hand, they can really all leave
            group(38, 5000, 4000, automatic=0),
            # too few customers to be sure
            group(21, 500, 500),
        ]
    )
    assert list(replay.groups_with_missing_payments(facts, "payment_method")) == [39]


def test_customers_with_unknown_answer_are_left_out(monkeypatch):
    facts = pd.concat([group(39, 5000, 4990), group(39, 10, 5, automatic=0), group(41, 5000, 100)])
    monkeypatch.setattr(replay, "load_facts", lambda table_name, month: facts.reset_index(drop=True))
    cleaned = replay.clean(replay.load_month("2016-03"))
    assert set(cleaned["payment_method"]) == {41}
    assert "payments_missing" not in cleaned


def test_finds_single_day_without_payments():
    facts = pd.concat([group(41, 20000, 200, day=4), group(41, 2000, 600, day=5), group(40, 2000, 20, day=5)])
    marked = replay.mark_missing_payments(facts.reset_index(drop=True))
    missing = marked[marked["payments_missing"]]
    assert len(missing) == 2000
    assert set(zip(missing["payment_method"], missing["days_until_end"])) == {(41, 5)}


def test_free_trials_are_left_out():
    facts = pd.concat([group(41, 10, 1), group(35, 10, 9, paid=0)])
    assert len(replay.only_paying(facts)) == 10
