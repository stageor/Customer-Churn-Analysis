import os
from datetime import date, timedelta

from pyspark.sql import Window
from pyspark.sql import functions as F

from make_facts import DAYS_TO_COME_BACK, in_order
from make_tables import TABLE_FOLDER, start_spark
from replay import IMPOSSIBLE_SHARE, SMALLEST_GROUP
from who_left import first_day_of

# exam starts on 1 september 2016, training sees no payment after 31 august
TRAIN_MONTHS = [
    "2015-12", "2016-01", "2016-02", "2016-03",
    "2016-04", "2016-05", "2016-06", "2016-07",
]
EXAM_MONTHS = ["2016-09"]
LAST_DAY_FOR_TRAINING = date(2016, 8, 31)
LAST_DAY_OF_DATA = date(2017, 3, 31)


def last_day_with_answer(last_day):
    # customer whose membership ends later can still come back
    return last_day - timedelta(days=DAYS_TO_COME_BACK)


def days_we_can_see(month, last_day):
    # day 0 is last day before month starts, same day on which facts were made
    day_0 = first_day_of(month) - timedelta(days=1)
    return (last_day_with_answer(last_day) - day_0).days


def memberships(payments, last_day):
    # one row for each payment: until when it was good, and whether customer paid again in time
    payments = payments.where(F.col("transaction_date") <= F.lit(last_day))
    order = in_order(payments)
    is_payment = (F.col("is_cancel") == 0).cast("int")
    # cancel belongs to payment before it
    payments = payments.withColumn("number", F.sum(is_payment).over(order))
    payments = payments.withColumn("place", F.row_number().over(order))
    rows = payments.groupBy("msno", "number").agg(
        F.min("transaction_date").alias("first_day"),
        F.min("membership_expire_date").alias("end"),
        F.max("is_cancel").alias("cancelled"),
        F.min_by("payment_method_id", "place").alias("payment_method"),
        F.min_by("is_auto_renew", "place").alias("automatic"),
        F.min_by("actual_amount_paid", "place").alias("paid"),
    )
    next_payment = F.lead("first_day").over(Window.partitionBy("msno").orderBy("number"))
    rows = rows.withColumn("next_payment", next_payment)
    away = F.datediff("next_payment", "end")
    not_back = F.col("next_payment").isNull() | (away >= DAYS_TO_COME_BACK)
    known = F.col("end") <= F.lit(last_day_with_answer(last_day))
    return rows.withColumn("left", (not_back & known).cast("int"))


def mark_missing_payments(rows, last_day):
    # same idea as in replay: automatic payment does not stop for 20 of 100 customers on one day
    normal = (F.col("automatic") == 1) & (F.col("cancelled") == 0) & (F.col("paid") > 0)
    known = F.col("end") <= F.lit(last_day_with_answer(last_day))
    groups = rows.where(normal & known).groupBy("payment_method", "end").agg(
        F.count("*").alias("size"), F.avg("left").alias("share")
    )
    groups = groups.where((F.col("size") >= SMALLEST_GROUP) & (F.col("share") >= IMPOSSIBLE_SHARE))
    groups = groups.select("payment_method", "end", F.lit(1).alias("payments_missing"))
    rows = rows.join(F.broadcast(groups), ["payment_method", "end"], "left")
    return rows.fillna(0, subset=["payments_missing"])


def how_long_customers_stay(customers, rows, month, last_day):
    day_0 = first_day_of(month) - timedelta(days=1)

    after = F.col("next_payment").isNull() | (F.col("next_payment") > F.lit(day_0))
    ends = rows.where(after & (F.col("left") == 1)).join(customers.select("msno"), "msno", "left_semi")
    ends = ends.withColumn("days", F.greatest(F.datediff("end", F.lit(day_0)), F.lit(1)))
    first_end = ends.groupBy("msno").agg(
        F.min_by(F.struct("days", "payments_missing"), F.struct("days", "number")).alias("first")
    )
    stay = customers.select("msno").join(first_end, "msno", "left")
    left = F.col("first").isNotNull() & (F.col("first.payments_missing") == 0)
    return stay.select(
        "msno",
        # customer who is still here, or whose payments are missing, is seen only until this day
        F.coalesce(F.col("first.days"), F.lit(days_we_can_see(month, last_day))).alias("days"),
        F.coalesce(left, F.lit(False)).cast("int").alias("left"),
    )


def main():
    spark = start_spark()
    payments = spark.read.parquet(os.path.join(TABLE_FOLDER, "payments"))
    plans = [("train", TRAIN_MONTHS, LAST_DAY_FOR_TRAINING), ("exam", EXAM_MONTHS, LAST_DAY_OF_DATA)]
    for name, months, last_day in plans:
        rows = mark_missing_payments(memberships(payments, last_day), last_day).persist()
        print(name, "| last payment seen:", last_day)
        for month in months:
            facts = spark.read.parquet(os.path.join(TABLE_FOLDER, "facts_replay", "month=" + month))
            customers = facts.where(F.col("last_paid") > 0)
            path = os.path.join(TABLE_FOLDER, "stay", name, "month=" + month)
            how_long_customers_stay(customers, rows, month, last_day).repartition(4).write.mode(
                "overwrite"
            ).parquet(path)
            saved = spark.read.parquet(path)
            both = saved.join(facts.select("msno", "is_churn"), "msno")
            days_in_month = F.lit(32)
            answer = both.agg(
                F.count("*").alias("rows"),
                F.avg("left").alias("left"),
                F.max("days").alias("days"),
                F.avg(
                    (((F.col("left") == 1) & (F.col("days") < days_in_month)).cast("int") == F.col("is_churn")).cast("int")
                ).alias("same"),
            ).first()
            print(
                f"   {month}: {answer['rows']:,} customers, seen for {answer['days']} days,"
                f" left {answer['left']:.1%}, first month agrees with first model {answer['same']:.1%}"
            )
        rows.unpersist()
    spark.stop()
    print("done")


if __name__ == "__main__":
    main()
