import os
from datetime import timedelta

from pyspark.sql import functions as F

from make_facts import facts_for_month
from make_tables import TABLE_FOLDER, start_spark
from who_left import first_day_of, number_payments, who_left

REPLAY_MONTHS = [
    "2015-12", "2016-01", "2016-02", "2016-03", "2016-04",
    "2016-05", "2016-06", "2016-07", "2016-08", "2016-09",
    "2016-10", "2016-11", "2016-12", "2017-01", "2017-02",
]
REPLAY_FOLDER = os.path.join(TABLE_FOLDER, "facts_replay")


def main():
    spark = start_spark()
    tables = {}
    for name in ["payments", "listening", "members"]:
        tables[name] = spark.read.parquet(os.path.join(TABLE_FOLDER, name))
    numbered = number_payments(tables["payments"]).persist()

    for month in REPLAY_MONTHS:
        path = os.path.join(REPLAY_FOLDER, "month=" + month)
        # finished months stay, so program can go on after it was stopped
        if os.path.exists(os.path.join(path, "_SUCCESS")):
            print(month, "is already there")
            continue
        last_day = first_day_of(month) - timedelta(days=1)
        answers = who_left(numbered, month).persist()
        customers = answers.count()
        facts = facts_for_month(
            answers, tables["payments"], tables["listening"], tables["members"], month, last_day
        )
        facts.drop("month").repartition(8).write.mode("overwrite").parquet(path)
        saved = spark.read.parquet(path).agg(F.count("*").alias("rows"), F.avg("is_churn").alias("left")).first()
        print(month, "| last day seen:", last_day, f"| customers: {saved['rows']:,} | left: {saved['left']:.1%}")
        if saved["rows"] != customers:
            raise SystemExit(f"wrong number of rows, expected {customers:,}")
        answers.unpersist()
    spark.stop()
    print("done")


if __name__ == "__main__":
    main()
