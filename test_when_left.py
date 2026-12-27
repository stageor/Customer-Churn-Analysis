from datetime import date

import numpy as np
import pandas as pd
import pytest

import train_when
import when_left
from test_make_facts import PAYMENT_TYPES, payment

LAST_DAY = date(2017, 1, 31)


def pay(customer, day, end, cancel=0):
    return payment(customer, day, end, cancel=cancel)


PAYMENTS = [
    # ends 10 september, never comes back: day 10
    pay("leaves first", date(2016, 8, 11), date(2016, 9, 10)),
    # pays twice more, last end is 9 november: day 70
    pay("leaves later", date(2016, 8, 11), date(2016, 9, 10)),
    pay("leaves later", date(2016, 9, 10), date(2016, 10, 10)),
    pay("leaves later", date(2016, 10, 10), date(2016, 11, 9)),
    # pays, but cancels on 20 september: day 20
    pay("cancels", date(2016, 8, 11), date(2016, 9, 10)),
    pay("cancels", date(2016, 9, 10), date(2016, 10, 10)),
    pay("cancels", date(2016, 9, 20), date(2016, 9, 20), cancel=1),
    # away for 30 days and back again, still counts as left: day 10
    pay("comes back too late", date(2016, 8, 11), date(2016, 9, 10)),
    pay("comes back too late", date(2016, 10, 10), date(2017, 6, 1)),
    # left before exam starts and came back, old end does not count
    pay("old break", date(2016, 1, 1), date(2016, 2, 1)),
    pay("old break", date(2016, 8, 11), date(2017, 6, 1)),
    # ends on 10 january, on 31 january nobody knows if customer comes back
    pay("not known yet", date(2016, 8, 11), date(2017, 1, 10)),
]


def stay(spark, payments, last_day=LAST_DAY):
    table = spark.createDataFrame(payments, PAYMENT_TYPES)
    rows = when_left.mark_missing_payments(when_left.memberships(table, last_day), last_day)
    customers = table.select("msno").distinct()
    answer = when_left.how_long_customers_stay(customers, rows, "2016-09", last_day)
    return {row["msno"]: (row["days"], row["left"]) for row in answer.collect()}


def test_how_long_customers_stay(spark):
    # 31 august is day 0, answers are known until 1 january, which is day 123
    assert stay(spark, PAYMENTS) == {
        "leaves first": (10, 1),
        "leaves later": (70, 1),
        "cancels": (20, 1),
        "comes back too late": (10, 1),
        "old break": (123, 0),
        "not known yet": (123, 0),
    }


def test_later_payments_change_nothing(spark):
    later = [pay("leaves first", date(2017, 2, 1), date(2017, 3, 1)), pay("not known yet", date(2017, 2, 1), date(2017, 3, 1))]
    assert stay(spark, PAYMENTS + later) == stay(spark, PAYMENTS)


def test_missing_payments_are_not_leavers(spark, monkeypatch):
    monkeypatch.setattr(when_left, "SMALLEST_GROUP", 5)
    many = []
    for number in range(5):
        many.append(pay(f"customer {number}", date(2016, 8, 11), date(2016, 9, 15)))
    answer = stay(spark, many)
    assert set(answer.values()) == {(15, 0)}


def test_training_ends_before_exam_starts():
    first_exam_day = when_left.first_day_of(when_left.EXAM_MONTHS[0])
    assert when_left.LAST_DAY_FOR_TRAINING < first_exam_day


def test_rows_for_each_period():
    customers = pd.DataFrame(
        {"msno": ["leaves", "seen", "short"], "days": [70, 95, 20], "left": [1, 0, 0], "payments": [1, 2, 3], "hours_30": 5}
    )
    rows = train_when.one_row_for_each_period(customers, 95)
    assert rows[rows["msno"] == "leaves"]["left_now"].tolist() == [0, 0, 1]
    assert rows[rows["msno"] == "seen"]["left_now"].tolist() == [0, 0, 0]
    assert "short" not in set(rows["msno"])
    assert train_when.columns_for_model(rows) == ["hours_30", "period"]


def test_half_seen_period_gives_no_rows():
    # after 32 days we know who left on day 31, but not who stays until day 60
    customers = pd.DataFrame({"msno": ["leaves", "stays"], "days": [31, 32], "left": [1, 0]})
    rows = train_when.one_row_for_each_period(customers, 32)
    assert rows["period"].tolist() == [1, 1]
    assert rows["left_now"].tolist() == [0, 0]


def test_chance_still_here():
    here = train_when.chance_still_here(np.array([[0.1, 0.5]]))
    assert here[0] == pytest.approx([0.9, 0.45])


def test_small_table_keeps_order_of_customers():
    rows = pd.DataFrame({"period": 1, "group": [1, 1, 2, 2], "left_now": [1, 1, 0, 1]})
    customers = pd.DataFrame({"group": [2, 1, 3, 2]})
    risks = train_when.risks_from_groups(rows, customers, ["group"])
    assert risks[:, 0].tolist() == [0.5, 1, 0.75, 0.5]
