import os
import sys

from pyspark.sql import SparkSession
from pyspark.sql import functions as F

DATA_FOLDER = os.environ.get("KKBOX_DATA", os.path.expanduser("~/ml-projects/kkbox-data"))
CSV_FOLDER = os.path.join(DATA_FOLDER, "csv")
TABLE_FOLDER = os.path.join(DATA_FOLDER, "tables")
SPARK_MEMORY = os.environ.get("SPARK_MEMORY", "12g")

# size of complete file, half unpacked file must not be used
FULL_SIZE_OF_USER_LOGS = 30514081415

MEMBER_COLUMNS = """
    msno string, city int, bd int, gender string,
    registered_via int, registration_init_time string
"""

LABEL_COLUMNS = "msno string, is_churn int"

PAYMENT_COLUMNS = """
    msno string, payment_method_id int, payment_plan_days int,
    plan_list_price int, actual_amount_paid int, is_auto_renew int,
    transaction_date string, membership_expire_date string, is_cancel int
"""

LISTENING_COLUMNS = """
    msno string, date string, num_25 int, num_50 int, num_75 int,
    num_985 int, num_100 int, num_unq int, total_secs double
"""


def start_spark():
    spark = (
        SparkSession.builder
        .master("local[*]")
        .appName("customer churn")
        .config("spark.driver.memory", SPARK_MEMORY)
        .config("spark.local.dir", os.path.join(DATA_FOLDER, "scratch"))
        .config("spark.sql.session.timeZone", "UTC")
        .config("spark.ui.showConsoleProgress", "true")
        .getOrCreate()
    )
    spark.sparkContext.setLogLevel("ERROR")
    return spark


def read_csv(spark, file_name, columns):
    path = os.path.join(CSV_FOLDER, file_name)
    # wrong column order must stop program, not give wrong numbers
    return spark.read.csv(path, header=True, schema=columns, enforceSchema=False)


def text_to_date(table, column_name):
    # date that does not exist becomes empty
    real_date = F.try_to_timestamp(F.col(column_name), F.lit("yyyyMMdd")).cast("date")
    return table.withColumn(column_name, real_date)


def make_members(spark):
    members = read_csv(spark, "members_v3.csv", MEMBER_COLUMNS)
    return text_to_date(members, "registration_init_time")


def make_labels(spark):
    # month = month in which membership ends
    first_group = read_csv(spark, "train.csv", LABEL_COLUMNS)
    first_group = first_group.withColumn("month", F.lit("2017-02"))
    second_group = read_csv(spark, "train_v2.csv", LABEL_COLUMNS)
    second_group = second_group.withColumn("month", F.lit("2017-03"))
    return first_group.unionByName(second_group)


def make_payments(spark):
    old_payments = read_csv(spark, "transactions.csv", PAYMENT_COLUMNS)
    new_payments = read_csv(spark, "transactions_v2.csv", PAYMENT_COLUMNS)
    payments = old_payments.unionByName(new_payments)
    payments = text_to_date(payments, "transaction_date")
    payments = text_to_date(payments, "membership_expire_date")
    return payments


def make_listening(spark):
    size = os.path.getsize(os.path.join(CSV_FOLDER, "user_logs.csv"))
    if size != FULL_SIZE_OF_USER_LOGS:
        print("user_logs.csv is not complete:", size, "of", FULL_SIZE_OF_USER_LOGS, "bytes")
        sys.exit(1)
    old_listening = read_csv(spark, "user_logs.csv", LISTENING_COLUMNS)
    new_listening = read_csv(spark, "user_logs_v2.csv", LISTENING_COLUMNS)
    listening = old_listening.unionByName(new_listening)
    listening = text_to_date(listening, "date")
    listening = listening.withColumn("month", F.date_format("date", "yyyy-MM"))
    return listening


TABLE_MAKERS = {
    "members": make_members,
    "labels": make_labels,
    "payments": make_payments,
    "listening": make_listening,
}


def save_table(table, table_name):
    path = os.path.join(TABLE_FOLDER, table_name)
    if table_name == "listening":
        # one folder per month, so later programs read only months they need
        table = table.repartition(200, "month", F.crc32("msno") % 8)
        table.write.mode("overwrite").partitionBy("month").parquet(path)
    else:
        table.write.mode("overwrite").parquet(path)
    return path


def check_table(spark, path):
    table = spark.read.parquet(path)
    counts = [F.count(F.lit(1)).alias("rows"), F.countDistinct("msno").alias("customers")]
    date_columns = []
    for column_name, column_type in table.dtypes:
        if column_type == "date":
            date_columns.append(column_name)
            counts.append(F.min(column_name).alias("first " + column_name))
            counts.append(F.max(column_name).alias("last " + column_name))
            counts.append(F.count_if(F.col(column_name).isNull()).alias("empty " + column_name))
    answer = table.agg(*counts).first().asDict()
    for name, value in answer.items():
        if isinstance(value, int):
            value = f"{value:,}"
        print("  ", name + ":", value)


def main():
    table_names = sys.argv[1:]
    if not table_names:
        table_names = list(TABLE_MAKERS)
    for table_name in table_names:
        if table_name not in TABLE_MAKERS:
            print("unknown table:", table_name, "| choose from:", ", ".join(TABLE_MAKERS))
            sys.exit(1)

    spark = start_spark()
    for table_name in table_names:
        print("making", table_name)
        table = TABLE_MAKERS[table_name](spark)
        path = save_table(table, table_name)
        check_table(spark, path)
    spark.stop()
    print("done")


if __name__ == "__main__":
    main()
