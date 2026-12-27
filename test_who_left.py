from datetime import date, timedelta

import replay
from make_replay import REPLAY_MONTHS
from test_make_facts import PAYMENT_TYPES, payment
from who_left import (
    day_answers_are_known,
    first_day_of,
    number_payments,
    rebuild_official_answers,
    who_left,
)

END = date(2017, 2, 10)


def first_payment(customer, end=END):
    return payment(customer, date(2017, 1, 10), end)


def days_after_end(days):
    return END + timedelta(days=days)


PAYMENTS = [
    first_payment("never paid again"),
    first_payment("paid early"),
    payment("paid early", days_after_end(-5), date(2017, 8, 10)),
    first_payment("came back after 29 days"),
    payment("came back after 29 days", days_after_end(29), date(2017, 4, 10)),
    first_payment("came back after 30 days"),
    payment("came back after 30 days", days_after_end(30), date(2017, 4, 10)),
    # end moves to 1 february, so 29 days after old end is too late
    first_payment("cancelled first"),
    payment("cancelled first", date(2017, 2, 1), date(2017, 2, 1), cancel=1),
    payment("cancelled first", days_after_end(29), date(2017, 4, 10)),
    first_payment("cancelled only after paying"),
    payment("cancelled only after paying", END, date(2017, 3, 10)),
    payment("cancelled only after paying", days_after_end(1), date(2017, 2, 1), cancel=1),
    first_payment("ends in march", end=date(2017, 3, 1)),
    first_payment("ends in january", end=date(2017, 1, 31)),
    # joined after last known day, nobody could know this customer yet
    payment("joined in february", date(2017, 2, 1), date(2017, 2, 8)),
]


def collect(table, column):
    answer = {}
    for row in table.collect():
        assert row["msno"] not in answer
        answer[row["msno"]] = row[column]
    return answer


def test_who_left(spark):
    numbered = number_payments(spark.createDataFrame(PAYMENTS, PAYMENT_TYPES))
    assert collect(who_left(numbered, "2017-02"), "is_churn") == {
        "never paid again": 1,
        "paid early": 0,
        "came back after 29 days": 0,
        "came back after 30 days": 1,
        "cancelled first": 1,
        "cancelled only after paying": 0,
    }


def test_official_answers_call_early_payer_leaver(spark):
    numbered = number_payments(spark.createDataFrame(PAYMENTS, PAYMENT_TYPES))
    rebuilt = rebuild_official_answers(numbered, "2017-02")
    assert collect(rebuilt, "rebuilt")["paid early"] == 1
    assert collect(rebuilt, "paid_early")["paid early"] == 1
    assert collect(rebuilt, "paid_early")["never paid again"] == 0


def test_replay_learns_only_from_answers_known_in_time():
    for exam_month in replay.EXAM_MONTHS:
        months = replay.months_we_can_learn_from(exam_month)
        assert len(months) >= replay.MONTHS_TO_LEARN_FROM
        for month in months:
            assert day_answers_are_known(month) < first_day_of(exam_month)
    # people whose membership ends late in january can still come back in march
    assert replay.months_we_can_learn_from("2017-02")[-1] == "2016-12"


def test_all_answers_can_be_known_with_our_data():
    for month in REPLAY_MONTHS:
        assert day_answers_are_known(month) <= date(2017, 3, 31)
