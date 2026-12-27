import json
import os
from datetime import date, timedelta

from pyspark.sql import Window
from pyspark.sql import functions as F

from make_facts import DAYS_TO_COME_BACK, in_order
from make_tables import TABLE_FOLDER, start_spark


def first_day_of(month):
    year, number = month.split("-")
    return date(int(year), int(number), 1)


def first_day_after(month):
    return (first_day_of(month) + timedelta(days=32)).replace(day=1)


def day_answers_are_known(month):
    # customer whose membership ends on last day still has 30 days to come back
    last_day = first_day_after(month) - timedelta(days=1)
    return last_day + timedelta(days=DAYS_TO_COME_BACK)


def number_payments(payments):
    payments = payments.withColumn("place", F.row_number().over(in_order(payments)))
    return payments.select("msno", "transaction_date", "membership_expire_date", "is_cancel", "place")


def who_left(numbered, month):
    # same rule as code published by kkbox, but with whole history of customer
    start = F.lit(first_day_of(month))
    after = F.lit(first_day_after(month))

    # who is in group is decided only with payments before month starts
    before = numbered.where(F.col("transaction_date") < start)
    group = before.groupBy("msno").agg(F.max_by("membership_expire_date", "place").alias("end"))
    group = group.where((F.col("end") >= start) & (F.col("end") < after))

    # payments after this day can not change answer
    known = F.lit(day_answers_are_known(month))
    later = numbered.where((F.col("transaction_date") >= start) & (F.col("transaction_date") <= known))
    later = later.join(group.select("msno"), "msno", "left_semi")

    is_payment = F.col("is_cancel") == 0
    first_payment = later.where(is_payment).groupBy("msno").agg(
        F.min("place").alias("payment_place"),
        F.min_by("transaction_date", "place").alias("payment_day"),
    )
    # cancel before that payment can bring end forward
    cancels = later.where(~is_payment).join(first_payment, "msno", "left")
    cancels = cancels.where(F.col("payment_place").isNull() | (F.col("place") < F.col("payment_place")))
    earlier_end = cancels.groupBy("msno").agg(F.min("membership_expire_date").alias("cancelled_end"))

    group = group.join(first_payment, "msno", "left").join(earlier_end, "msno", "left")
    real_end = F.least("end", "cancelled_end")
    days_away = F.datediff("payment_day", real_end)
    left = F.col("payment_day").isNull() | (days_away >= DAYS_TO_COME_BACK)
    return group.select("msno", left.cast("int").alias("is_churn"), F.lit(month).alias("month"))


def rebuild_official_answers(numbered, month):
    # rule we worked out from official answers: only payment on or after end day counts
    start = F.lit(first_day_of(month))
    after = F.lit(first_day_after(month))
    ends_in_month = (F.col("membership_expire_date") >= start) & (F.col("membership_expire_date") < after)
    group = numbered.where(ends_in_month).groupBy("msno").agg(
        F.max_by("membership_expire_date", "place").alias("end"),
        F.max("place").alias("end_place"),
    )
    paid = numbered.where(F.col("is_cancel") == 0)
    paid = paid.select("msno", "transaction_date", "membership_expire_date", "place")
    both = group.join(paid, "msno", "left")

    on_time = F.when(F.col("transaction_date") >= F.col("end"), F.col("transaction_date"))
    paid_early = (
        (F.col("place") > F.col("end_place"))
        & (F.col("transaction_date") < F.col("end"))
        & (F.col("membership_expire_date") > F.col("end"))
    )
    answer = both.groupBy("msno", "end").agg(
        F.min(on_time).alias("payment_day"),
        F.coalesce(F.max(paid_early.cast("int")), F.lit(0)).alias("paid_early"),
    )
    days_away = F.datediff("payment_day", "end")
    left = F.col("payment_day").isNull() | (days_away >= DAYS_TO_COME_BACK)
    return answer.select("msno", left.cast("int").alias("rebuilt"), "paid_early")


def main():
    # shows what is wrong with official answers
    # only february, because march needs payments from april that we do not have
    month = "2017-02"
    spark = start_spark()
    numbered = number_payments(spark.read.parquet(os.path.join(TABLE_FOLDER, "payments")))
    official = spark.read.parquet(os.path.join(TABLE_FOLDER, "labels")).where(F.col("month") == month)
    both = official.join(rebuild_official_answers(numbered, month), "msno", "left")
    answer = both.agg(
        F.count("*").alias("customers"),
        F.count_if(F.col("is_churn") == F.col("rebuilt")).alias("same_as_rebuilt"),
        F.sum("is_churn").alias("official_leavers"),
        F.count_if((F.col("is_churn") == 1) & (F.col("paid_early") == 1)).alias("leavers_who_had_paid"),
    ).first().asDict()
    for name, value in answer.items():
        print("  ", name + ":", f"{value:,}")
    print("   rebuilt:", f"{answer['same_as_rebuilt'] / answer['customers']:.1%}")
    print("   leavers who had already paid:", f"{answer['leavers_who_had_paid'] / answer['official_leavers']:.1%}")
    os.makedirs("results", exist_ok=True)
    with open("results/official_answers.json", "w") as file:
        json.dump({"month": month, **answer}, file, indent=2)
        file.write("\n")
    spark.stop()
    print("saved results/official_answers.json")


if __name__ == "__main__":
    main()
