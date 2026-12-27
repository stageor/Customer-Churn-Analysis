# Customer Churn at Scale

Which customers of a music streaming service will leave next month, and whom should the company call first?

This project works with real data from KKBox: 23 million payments, 410 million days of listening and 6.8 million customers. It turns 34 GB of raw files into 30 facts per customer with Spark, and predicts who will leave using only what was known before the month started.

## What makes it different

**The model can't see the future.** To predict February, it gets data up to 31 January and nothing later. All data goes through one function that cuts off later days. A test adds payments and listening from the future and fails if even one fact changes.

**The official answers have a problem.** KKBox says who left in February 2017, but I could rebuild 99.7% of those answers with a rule that ignores early payments. 29% of the "leavers" had already paid for more time before their membership ended. This project uses the stricter rule from the code that KKBox published, where an early payment counts as staying.

**It is tested month after month.** The model learns from past months, predicts the next one, and moves on, like in a real company. It only learns from months whose answers were already known at that time.

## First exam, with the official answers

Trained on February 2017, tested on 970,960 customers in March 2017. The company can call 5% of them.

| How to choose whom to call | Calls that reach a leaver | Leavers found | Log loss |
|---|---|---|---|
| Same chance for everyone | 9.0% | 5.0% | 0.3075 |
| Small table with three facts | 50.4% | 28.0% | 0.2276 |
| Model | 73.5% | 40.9% | 0.2038 |
| Model that sees the future | 93.7% | 52.1% | 0.1442 |

The last row is a warning, not a result. It shows how good a model looks when data from the month itself slips in.

These numbers use the official answers, so some of the "leavers" had already paid. The monthly replay with the stricter rule is in progress.

## What it can't tell

- **Whether a call helps.** The data doesn't say what happens when a customer is contacted, so this project says "at risk", never "saved".
- **What happens today.** The data ends in March 2017.
- **Which payment came first on the same day.** The data has dates but no clock times. Two facts tell the model when someone paid and cancelled on the same day.

## How to run it

You need Python 3.11 or newer, Java 21, about 100 GB of free space, and a Kaggle account.

The data isn't in this repository, because its rules don't allow sharing it. Download it from the [KKBox competition](https://www.kaggle.com/c/kkbox-churn-prediction-challenge/data), accept the rules there, and unpack all files into `~/ml-projects/kkbox-data/csv`.

```
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

python -m pytest -q
python make_tables.py
python make_facts.py
python make_facts.py peek
python train_model.py
python who_left.py
python make_replay.py
python replay.py
```

| File | What it does |
|---|---|
| `make_tables.py` | turns the CSV files into Parquet tables |
| `make_facts.py` | builds 30 facts per customer, only from days that were already known |
| `train_model.py` | trains the first model and compares it with simpler ways |
| `who_left.py` | decides who left, and checks the official answers |
| `make_replay.py` | builds answers and facts for 15 months |
| `replay.py` | learns from the past, predicts the next month, and repeats |

The tests need no download. They use a few made-up customers.

## First version

The folder `first_version` holds my earlier Power BI dashboard and the small Telco dataset (7,043 customers) behind it.
