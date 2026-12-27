import os
import sys
from datetime import date, timedelta

from pyspark.sql import Window
from pyspark.sql import functions as F

from make_tables import TABLE_FOLDER, start_spark

# last day whose data model may see, always day before month starts
LAST_KNOWN_DAY = {
    "2017-02": date(2017, 1, 31),
    "2017-03": date(2017, 2, 28),
}

# only for experiment that shows how much score comes from seeing future
LAST_DAY_WHEN_PEEKING = {
    "2017-02": date(2017, 2, 28),
    "2017-03": date(2017, 3, 31),
}

FIRST_REAL_DAY = date(2015, 1, 1)
DAYS_TO_COME_BACK = 30
SECONDS_IN_DAY = 24 * 60 * 60


def known_on(table, date_column, last_day):
    # all data goes through here, so nothing from future can get in
    return table.where(F.col(date_column) <= F.lit(last_day))


def days_between(earlier, later):
    return F.datediff(later, earlier)


def in_order(payments):
    # same order as in churn rule of kkbox
    plan = F.concat("plan_list_price", "payment_plan_days", "payment_method_id")
    end_as_number = F.unix_date("membership_expire_date")
    end_order = F.when(F.col("is_cancel") == 1, -end_as_number).otherwise(end_as_number)
    return Window.partitionBy("msno").orderBy(
        F.col("transaction_date"), plan.desc(), F.col("is_cancel"), end_order
    )


def payment_facts(payments, last_day):
    payments = known_on(payments, "transaction_date", last_day)
    order = in_order(payments)
    last_day = F.lit(last_day)

    real_end = F.when(
        F.col("membership_expire_date") >= F.lit(FIRST_REAL_DAY), F.col("membership_expire_date")
    )
    payments = payments.withColumn("real_end", real_end)
    payments = payments.withColumn("end_before", F.lag("real_end").over(order))
    payments = payments.withColumn("place", F.row_number().over(order))

    days_away = days_between(F.col("end_before"), F.col("transaction_date"))
    came_back_late = (F.col("is_cancel") == 0) & (days_away >= DAYS_TO_COME_BACK)
    payments = payments.withColumn("came_back_late", came_back_late)

    def last(column_name):
        return F.max_by(column_name, "place")

    # data has no clock time, so order inside one day is guess, these two are not
    last_payment_day = F.max("transaction_date").over(Window.partitionBy("msno"))
    payments = payments.withColumn("on_last_day", F.col("transaction_date") == last_payment_day)
    paid_on_last_day = F.col("on_last_day") & (F.col("is_cancel") == 0)
    cancelled_on_last_day = F.col("on_last_day") & (F.col("is_cancel") == 1)

    in_last_90_days = days_between(F.col("transaction_date"), last_day) < 90

    return payments.groupBy("msno").agg(
        last("is_auto_renew").alias("renews_automatically"),
        last("is_cancel").alias("last_action_was_cancel"),
        F.max(paid_on_last_day.cast("int")).alias("paid_on_last_day"),
        F.max(cancelled_on_last_day.cast("int")).alias("cancelled_on_last_day"),
        last("payment_plan_days").alias("plan_days"),
        last("plan_list_price").alias("plan_price"),
        last("actual_amount_paid").alias("last_paid"),
        last("payment_method_id").alias("payment_method"),
        days_between(F.max("transaction_date"), last_day).alias("days_since_last_payment"),
        days_between(F.min("transaction_date"), last_day).alias("days_since_first_payment"),
        days_between(last_day, last("real_end")).alias("days_until_end"),
        F.count("*").alias("payments"),
        F.count_if(in_last_90_days).alias("payments_90_days"),
        F.sum("is_cancel").alias("cancels"),
        F.count_if("came_back_late").alias("times_came_back_late"),
        F.countDistinct("payment_plan_days").alias("different_plans"),
        F.avg("is_auto_renew").alias("share_automatic"),
        F.sum("actual_amount_paid").alias("total_paid"),
    )


def listening_facts(listening, last_day):
    first_day = last_day - timedelta(days=89)
    listening = listening.where(F.col("month") >= first_day.strftime("%Y-%m"))
    listening = listening.where(F.col("date") >= F.lit(first_day))
    listening = known_on(listening, "date", last_day)

    # some rows claim impossible times, even negative
    possible = F.col("total_secs").between(0, SECONDS_IN_DAY)
    listening = listening.withColumn("hours", F.when(possible, F.col("total_secs") / 3600))
    listening = listening.withColumn("days_ago", days_between(F.col("date"), F.lit(last_day)))
    all_songs = (
        F.col("num_25") + F.col("num_50") + F.col("num_75") + F.col("num_985") + F.col("num_100")
    )
    listening = listening.withColumn("all_songs", all_songs)

    def total(value, first_day_ago, last_day_ago):
        wanted = F.col("days_ago").between(first_day_ago, last_day_ago)
        return F.coalesce(F.sum(F.when(wanted, value)), F.lit(0))

    def days(first_day_ago, last_day_ago):
        wanted = F.col("days_ago").between(first_day_ago, last_day_ago)
        return F.countDistinct(F.when(wanted, F.col("date")))

    songs = total(F.col("all_songs"), 0, 29)
    finished_songs = total(F.col("num_100"), 0, 29)

    return listening.groupBy("msno").agg(
        days(0, 6).alias("listening_days_7"),
        days(0, 29).alias("listening_days_30"),
        days(30, 59).alias("listening_days_30_before"),
        days(0, 89).alias("listening_days_90"),
        total(F.col("hours"), 0, 29).alias("hours_30"),
        total(F.col("hours"), 30, 59).alias("hours_30_before"),
        songs.alias("songs_30"),
        F.when(songs > 0, finished_songs / songs).alias("share_finished_30"),
        F.min("days_ago").alias("days_since_last_listening"),
    )


def member_facts(members, last_day):
    members = known_on(members, "registration_init_time", last_day)
    return members.select(
        "msno",
        "city",
        F.col("registered_via").alias("registered_how"),
        days_between(F.col("registration_init_time"), F.lit(last_day)).alias("days_since_registration"),
    )


ZERO_IF_MISSING = [
    "payments", "payments_90_days", "cancels", "times_came_back_late", "total_paid",
    "listening_days_7", "listening_days_30", "listening_days_30_before", "listening_days_90",
    "hours_30", "hours_30_before", "songs_30",
]


def facts_for_month(labels, payments, listening, members, month, last_day):
    labels = labels.where(F.col("month") == month)
    customers = labels.select("msno")
    payments = payments.join(customers, "msno", "left_semi")
    listening = listening.join(customers, "msno", "left_semi")
    members = members.join(customers, "msno", "left_semi")

    facts = labels.join(payment_facts(payments, last_day), "msno", "left")
    facts = facts.join(listening_facts(listening, last_day), "msno", "left")
    facts = facts.join(member_facts(members, last_day), "msno", "left")
    return facts.fillna(0, subset=ZERO_IF_MISSING)


def main():
    peeking = sys.argv[1:] == ["peek"]
    if sys.argv[1:] and not peeking:
        print("use: python make_facts.py  or  python make_facts.py peek")
        sys.exit(1)
    last_days = LAST_DAY_WHEN_PEEKING if peeking else LAST_KNOWN_DAY
    table_name = "facts_peeking" if peeking else "facts"
    path = os.path.join(TABLE_FOLDER, table_name)

    spark = start_spark()
    tables = []
    for name in ["labels", "payments", "listening", "members"]:
        tables.append(spark.read.parquet(os.path.join(TABLE_FOLDER, name)))

    for month, last_day in last_days.items():
        print("making", table_name, "for", month, "| last day seen:", last_day)
        facts = facts_for_month(*tables, month, last_day).drop("month")
        month_path = os.path.join(path, "month=" + month)
        facts.repartition(8).write.mode("overwrite").parquet(month_path)

        saved = spark.read.parquet(month_path)
        customers = tables[0].where(F.col("month") == month).count()
        answer = saved.agg(
            F.count("*").alias("rows"),
            F.countDistinct("msno").alias("customers"),
            F.avg("is_churn").alias("left"),
            F.avg((F.col("payments") == 0).cast("int")).alias("no payment known"),
            F.avg((F.col("listening_days_90") == 0).cast("int")).alias("no listening in 90 days"),
        ).first()
        print("   rows:", f"{answer['rows']:,}", "| customers:", f"{answer['customers']:,}")
        for name in ["left", "no payment known", "no listening in 90 days"]:
            print("  ", name + ":", f"{answer[name]:.1%}")
        if answer["rows"] != customers or answer["customers"] != customers:
            print("   wrong number of rows, expected", customers)
            sys.exit(1)
    spark.stop()
    print("done")


if __name__ == "__main__":
    main()
