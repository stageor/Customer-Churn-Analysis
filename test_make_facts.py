from datetime import date

import pytest

import make_facts
from make_tables import LABEL_COLUMNS

LAST_DAY = date(2017, 1, 31)

PAYMENT_TYPES = """
    msno string, payment_method_id int, payment_plan_days int,
    plan_list_price int, actual_amount_paid int, is_auto_renew int,
    transaction_date date, membership_expire_date date, is_cancel int
"""
LISTENING_TYPES = """
    msno string, date date, num_25 int, num_50 int, num_75 int, num_985 int,
    num_100 int, num_unq int, total_secs double, month string
"""
MEMBER_TYPES = """
    msno string, city int, bd int, gender string,
    registered_via int, registration_init_time date
"""


def payment(customer, day, end, cancel=0, automatic=1, plan_days=30, paid=149):
    return (customer, 41, plan_days, paid, paid, automatic, day, end, cancel)


def listening(customer, day, seconds, finished=8, skipped=2):
    return (customer, day, skipped, 0, 0, 0, finished, 5, float(seconds), day.strftime("%Y-%m"))


LABELS = [("anna", 0, "2017-02"), ("ben", 1, "2017-02"), ("cara", 1, "2017-02"), ("anna", 1, "2017-03")]

PAYMENTS = [
    payment("anna", date(2016, 12, 5), date(2017, 1, 5)),
    payment("anna", date(2017, 1, 5), date(2017, 2, 5)),
    # left in summer, came back 61 days after end
    payment("ben", date(2016, 6, 1), date(2016, 7, 1), automatic=0),
    payment("ben", date(2016, 8, 31), date(2017, 2, 27), automatic=1, plan_days=180, paid=800),
    payment("ben", date(2017, 1, 20), date(2017, 2, 10), cancel=1, plan_days=180, paid=800),
    payment("stranger", date(2017, 1, 5), date(2017, 2, 5)),
]

LISTENING = [
    listening("anna", date(2017, 1, 31), 3600),
    listening("anna", date(2017, 1, 10), 7200, finished=0, skipped=10),
    listening("anna", date(2016, 12, 20), 1800),
    # impossible time, day still counts
    listening("anna", date(2017, 1, 25), -9223372036854775.0, finished=0, skipped=0),
    listening("ben", date(2016, 10, 1), 3600),
]

MEMBERS = [
    ("anna", 1, 0, None, 7, date(2016, 1, 31)),
    ("ben", 5, 30, "male", 9, date(2017, 1, 31)),
]

FUTURE_PAYMENTS = [
    payment("anna", date(2017, 2, 1), date(2017, 3, 5), cancel=1, automatic=0, plan_days=7, paid=1),
    payment("ben", date(2017, 2, 20), date(2017, 9, 1), plan_days=195, paid=900),
    payment("cara", date(2017, 3, 1), date(2017, 4, 1)),
]
FUTURE_LISTENING = [
    listening("anna", date(2017, 2, 1), 9000),
    listening("ben", date(2017, 2, 5), 9000),
    listening("cara", date(2017, 3, 5), 9000),
]
FUTURE_MEMBERS = [("cara", 3, 0, None, 4, date(2017, 2, 1))]


def get_facts(spark, payments, listening_rows, members, last_day=LAST_DAY):
    facts = make_facts.facts_for_month(
        spark.createDataFrame(LABELS, LABEL_COLUMNS + ", month string"),
        spark.createDataFrame(payments, PAYMENT_TYPES),
        spark.createDataFrame(listening_rows, LISTENING_TYPES),
        spark.createDataFrame(members, MEMBER_TYPES),
        "2017-02",
        last_day,
    )
    answer = {}
    for row in facts.collect():
        assert row["msno"] not in answer
        answer[row["msno"]] = row.asDict()
    return answer


@pytest.fixture(scope="module")
def facts(spark):
    return get_facts(spark, PAYMENTS, LISTENING, MEMBERS)


def test_one_row_for_each_customer_of_month(facts):
    assert set(facts) == {"anna", "ben", "cara"}
    assert facts["anna"]["is_churn"] == 0


def test_future_changes_nothing(spark, facts):
    with_future = get_facts(
        spark, PAYMENTS + FUTURE_PAYMENTS, LISTENING + FUTURE_LISTENING, MEMBERS + FUTURE_MEMBERS
    )
    assert with_future == facts


def test_future_rows_would_be_noticed(spark, facts):
    # same rows, later last day: if this gave same facts, test above would prove nothing
    later = date(2017, 3, 31)
    without_future = get_facts(spark, PAYMENTS, LISTENING, MEMBERS, later)
    with_future = get_facts(
        spark, PAYMENTS + FUTURE_PAYMENTS, LISTENING + FUTURE_LISTENING, MEMBERS + FUTURE_MEMBERS, later
    )
    for customer in ["anna", "ben", "cara"]:
        assert with_future[customer] != without_future[customer]


def test_last_known_day_is_day_before_month():
    for month, last_day in make_facts.LAST_KNOWN_DAY.items():
        year, month_number = month.split("-")
        assert (date(int(year), int(month_number), 1) - last_day).days == 1


def test_payment_facts(facts):
    anna = facts["anna"]
    assert anna["payments"] == 2
    assert anna["days_since_last_payment"] == 26
    assert anna["days_since_first_payment"] == 57
    assert anna["days_until_end"] == 5
    assert anna["times_came_back_late"] == 0
    assert anna["total_paid"] == 298

    ben = facts["ben"]
    assert ben["last_action_was_cancel"] == 1
    assert ben["days_until_end"] == 10
    assert ben["paid_on_last_day"] == 0
    assert ben["cancelled_on_last_day"] == 1
    assert ben["times_came_back_late"] == 1
    assert ben["cancels"] == 1
    assert ben["different_plans"] == 2
    assert ben["payments_90_days"] == 1
    assert ben["share_automatic"] == pytest.approx(2 / 3)


def test_listening_facts(facts):
    anna = facts["anna"]
    assert anna["listening_days_7"] == 2
    assert anna["listening_days_30"] == 3
    assert anna["listening_days_30_before"] == 1
    assert anna["listening_days_90"] == 4
    assert anna["hours_30"] == pytest.approx(3)
    assert anna["hours_30_before"] == pytest.approx(0.5)
    assert anna["share_finished_30"] == pytest.approx(8 / 20)
    assert anna["days_since_last_listening"] == 0
    assert facts["ben"]["listening_days_90"] == 0


def test_customer_without_any_history(facts):
    cara = facts["cara"]
    assert cara["payments"] == 0
    assert cara["hours_30"] == 0
    assert cara["renews_automatically"] is None
    assert cara["days_since_registration"] is None


def test_cancel_on_same_day_comes_last(spark):
    same_day = date(2017, 1, 10)
    payments = [
        payment("anna", same_day, date(2017, 1, 12), cancel=1),
        payment("anna", same_day, date(2017, 2, 10)),
    ]
    anna = get_facts(spark, payments, LISTENING, MEMBERS)["anna"]
    assert anna["last_action_was_cancel"] == 1
    assert anna["days_until_end"] == -19
    assert anna["paid_on_last_day"] == 1
    assert anna["cancelled_on_last_day"] == 1
