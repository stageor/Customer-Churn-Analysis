# Customer Churn at Scale

[![test](https://github.com/stageor/Customer-Churn-Analysis/actions/workflows/test.yml/badge.svg)](https://github.com/stageor/Customer-Churn-Analysis/actions/workflows/test.yml)

Which customers of a music streaming service will leave next month, and whom should the company call first?

This project works with real data from KKBox: 23 million payments, 410 million days of listening and 6.8 million customers. It turns 34 GB of raw files into 30 facts per customer with Spark, and predicts who will leave using only what was known before the month started.

**[Try it](https://stageor.github.io/Customer-Churn-Analysis/)** | **[Results](#results)** | **[How it is built](#how-it-is-built)**

<a href="https://stageor.github.io/Customer-Churn-Analysis/"><img src="docs/picture.png" width="760" alt="Each dot is one of 1,000 customers. With calls to 5% of the customers the model reaches 52% of those who leave"></a>

*1,000 dots stand for all customers of a month. The filled orange ones are leavers you reach. Choose how many calls you can make and see how many leavers you find. The results are real, the customers on the list are invented.*

| | |
|---|---|
| **The project** | [In short](#in-short) · [The problem in plain words](#the-problem-in-plain-words) · [Results](#results) · [What makes it different](#what-makes-it-different) · [How it is built](#how-it-is-built) |
| **Thinking behind it** | [What I learned](#what-i-learned) · [Limits](#limits) · [What comes next](#what-comes-next) · [Where this could be used](#where-this-could-be-used) |
| **Try it and look inside** | [Run it](#run-it) · [What the tests check](#what-the-tests-check) · [Credits](#credits) |

## In short

| If the company calls 5% of its customers | Leavers found |
|---|---|
| Calling at random | 5% |
| Small table with three facts | 32% |
| **This model, tested on 8 months it had never seen** | **52%** |

### Built with

| Tool | What it does here |
|---|---|
| Python | the whole program |
| Apache Spark | reads the 34 GB and makes 30 facts per customer |
| Parquet | a file format, so a program opens only the months it needs |
| scikit-learn | trains the models |
| pytest | 32 tests, one of them checks that the model cannot see the future |
| GitHub Actions | runs the tests after every push |

## The problem in plain words

A music service loses about 4% of its paying customers every month. That sounds small, but with 800,000 customers it is more than 30,000 people, every month. The company could call some of them and ask what is wrong. It cannot call everybody.

So the question is not only "who will leave?" The useful question is: **if I can make only a few calls, whom do I call first?**

Imagine 1,000 customers. Next month, about 38 of them will leave, but nobody knows which ones. The company has time for 50 calls.

- With 50 calls at random, it reaches about 2 of them.
- With the 50 names from this model, it reaches about 20.

It is the same work for the people on the phone, with about ten times more of the right customers.

## Results

Eight exam months, July 2016 to February 2017, with 750,000 to 875,000 paying customers each. About 4% of them leave every month. The company can call 5% of its customers. The table shows the average of the eight months.

| How to choose whom to call | Calls that reach a leaver | Leavers found | Log loss |
|---|---|---|---|
| Same chance for everyone | 3.8% | 5.0% | 0.1627 |
| Small table with three facts | 24.3% | 31.8% | 0.1185 |
| Old model, never trained again | 35.4% | 46.3% | 0.1256 |
| New model every month, from the newest month | 39.5% | 51.7% | 0.1116 |
| New model every month, from six months, missing payments not removed | 38.3% | 50.1% | 0.1140 |
| **New model every month, from six months** | **39.5%** | **51.8%** | **0.1090** |

- **With 5% of the calls, the model finds half of all leavers.** That is about ten times better than calling at random.
- **A model gets old.** After its first month, the model that is never trained again falls behind, and its log loss is worse than that of the small table.
- **Clean data can matter more than a better model.** In September 2016, removing the false leavers from training raised the right calls from 29.1% to 36.1% with the same model. In most other months the difference was small, and in January 2017 it was slightly worse.

Free trials are not counted. In November 2016, 96% of the customers on a free 7-day trial left. Finding them is easy and makes any model look better than it is.

### Month by month

An average can hide a bad month, so here is every exam month of the best way.

| Month | Paying customers | Really left | Model expected | Calls | Calls that reach a leaver | Leavers found |
|---|---|---|---|---|---|---|
| July 2016 | 751,030 | 4.0% | 4.4% | 37,552 | 41.1% | 51.0% |
| August 2016 | 783,331 | 3.7% | 5.1% | 39,167 | 37.5% | 50.7% |
| September 2016 | 819,500 | 4.0% | 4.5% | 40,975 | 36.1% | 45.8% |
| October 2016 | 831,414 | 3.6% | 4.1% | 41,571 | 38.5% | 52.8% |
| November 2016 | 835,569 | 3.6% | 3.8% | 41,778 | 38.2% | 53.8% |
| December 2016 | 833,510 | 3.7% | 3.8% | 41,676 | 40.4% | 54.9% |
| January 2017 | 862,894 | 4.2% | 4.0% | 43,145 | 45.7% | 54.0% |
| February 2017 | 875,516 | 3.8% | 3.8% | 43,776 | 38.8% | 51.2% |

In the worst month the model still finds 46% of the leavers. The small table with three facts never gets above 34%.

**One month in people, not percent.** In February 2017 about 33,200 customers left. With 43,776 calls at random, the company would reach about 1,660 of them. With the list of this model, it is about 17,000.

The model is also good at the whole order, not only at the top of the list. The average ROC AUC of the eight months is 0.897. This number says how often the model gives a leaver a higher chance than a customer who stays: about 90 times out of 100. The small table gets 0.832, and guessing gets 0.5.

### How to read the table

- **Calls that reach a leaver:** out of all calls, how many go to a person who really leaves. 39.5% means about 4 of 10 calls.
- **Leavers found:** out of all people who leave, how many are on the call list. 51.8% means about half.
- **Log loss:** shows if the percentages of the model can be trusted. A model that is very sure and wrong gets a bad score. Lower is better.

The small table with three facts already finds 31.8% of the leavers. It is there to keep the project honest: a big model is only worth the work if it is clearly better than something simple.

## What makes it different

**The model can't see the future.** To predict February, it gets data up to 31 January and nothing later. All data goes through one function that cuts off later days. A test adds payments and listening from the future and fails if even one fact changes.

**The official answers have a problem.** KKBox says who left in February 2017, but I could rebuild 99.7% of those answers with a rule that ignores early payments. 29% of the "leavers" had already paid for more time before their membership ended. This project uses the stricter rule from the code that KKBox published, where an early payment counts as staying.

**Some payments are missing, and the program finds them.** In March 2016, 18% of customers seemed to leave. About half of them used the same payment method, 90% of those were still listening to music, and 87% paid again in July. Their payments were simply not in the data. The program now looks for groups with automatic payment where 20% or more seem to leave at once (normal is 1 or 2%) and leaves them out, because nobody can know who really left. That is 1.8% of the 11.6 million records of paying customers.

**It is tested month after month.** The model learns from past months, predicts the next one, and moves on, like in a real company. It only learns from months whose answers were already known at that time.

## How it is built

Follow one month, for example February 2017.

- **The raw files.** Payments, listening days and customers come as CSV files, 34 GB together. Reading all of them for each question would take very long, so `make_tables.py` saves them once as Parquet tables, with one folder for each month of listening.
- **The cut.** To predict February, the program may only know what happened up to 31 January. Everything later is cut off in one place.
- **The facts.** Spark turns millions of rows into one row for each customer, with 30 facts.
- **The learning.** The model looks at six past months where the answer is already known, and learns what customers looked like before they left.
- **The list.** It gives every customer a chance of leaving. The highest 5% go on the call list.
- **The score.** One month later, the real answers are known. The program counts how many people on the list really left, and the next month begins.

```mermaid
flowchart LR
    A[CSV files, 34 GB] --> B[make_tables.py]
    B --> C[(Parquet tables, one folder per month)]
    C --> D[make_facts.py, nothing after the last known day]
    D --> E[30 facts per customer]
    E --> F[replay.py learns from past months]
    F --> G[Call list for the next month]
    G -->|one month later| F
```

| Choice | Reason | What I left out |
|---|---|---|
| Spark on one laptop | It reads the data in pieces, so 410 million rows never have to fit into memory | pandas, which loads everything at once |
| Listening is saved in one folder per month | A program opens only the months it needs, not all 27 | One big table |
| All data goes through one function that cuts off later days | There is only one place where the future could slip in, so one test can guard it | A date filter in every query |
| Spark makes the facts, scikit-learn trains the model | After the facts there is one row per customer, and that fits into memory | Training in Spark, which is slower for small tables |
| A new model every month | An old model falls behind after its first month | One model for the whole year |

**With ten times more data** the same Spark code could run on a group of computers, because it already works in pieces. The training would need a change: it would have to learn from a part of the customers, or also move to Spark. In a company, a scheduler would start the programs every month, and an alarm would stop the run when a payment method suddenly loses 20% of its customers.

### One function guards the future

This is the most important function of the project, and it is very short:

```python
def known_on(table, date_column, last_day):
    # all data goes through here, so nothing from future can get in
    return table.where(F.col(date_column) <= F.lit(last_day))
```

Payments, listening days and registrations all pass through it. The test adds payments, listening and customers from the future and makes the facts again. If one single fact changes, the test is red. A second test checks the test itself: it lets the future in on purpose, and then the facts must change.

There is one more way to cheat by accident. The answer for a month is not known when the month ends, because a customer still has 30 days to come back. So the model for July 2016 may learn from May, but not from June. `months_we_can_learn_from` in `replay.py` takes care of this.

<details>
<summary><b>When does a customer count as "left"?</b></summary>

This sounds simple, but it decides everything after it. The rule is the one from the code that KKBox published:

1. Take every customer whose membership ends in this month.
2. Look for the next payment. An early payment, before the end, counts too.
3. If a customer cancels before that payment, the end can move to an earlier day.
4. No payment within 30 days after the end means: this customer left.

</details>

<details>
<summary><b>Finding payments that are missing</b></summary>

Normally 1 or 2% of customers with automatic payment leave in a month. So the program looks at each payment method, and also at each method and end day together. If a group has at least 1,000 customers and 20% or more seem to leave at once, the payments are missing, not the customers.

| Month | Customers left out |
|---|---|
| December 2015 | 29,844 |
| January 2016 | 15,948 |
| February 2016 | 39,072 |
| March 2016 | 88,908 |
| April 2016 | 5,252 |
| May 2016 | 13,212 |
| June 2016 | 3,400 |
| December 2016 | 19,211 |
| All other months | 0 |

Most of these months are used for learning. If the wrong leavers stay in, the model learns that a certain payment method makes people leave. That is not true, and it costs right calls later.

</details>

<details>
<summary><b>The model</b></summary>

The first model is gradient boosting from scikit-learn (`HistGradientBoostingClassifier`). It builds small decision trees one after the other, and each tree repairs mistakes of the trees before it. I chose it for three reasons: it is fast with millions of rows, it can work with empty values, and it does not need the facts to be on the same scale.

| Setting | Value | Why |
|---|---|---|
| Learning rate | 0.08 | small steps, so one tree cannot decide too much |
| Most trees | 1,000 | it can stop earlier, the first model needed only 205 |
| Early stopping | on, with 10% of the rows | it stops when new trees do not help any more |
| Random number | always 1 | same data gives the same model |

One detail in the score is easy to miss. If many customers get exactly the same chance, somebody must decide who is called first. The program lets a random number decide. Without this, the order of the customers in the file could make a score better or worse.

</details>

### The 30 facts

| Group | How many | Examples |
|---|---|---|
| Payments | 18 | does the membership renew by itself, was the last action a cancel, length and price of the plan, days until the membership ends, how often the customer came back late |
| Listening | 9 | days with music in the last 7, 30 and 90 days, hours in the last 30 days and in the 30 days before, days since the last song |
| Customer | 3 | city, way of registration, days since registration |

Some facts are pairs on purpose. Hours in the last 30 days say how much a person listens. Together with the 30 days before, they say if the person is listening less than usual, and this can be a sign that somebody is leaving.

<details>
<summary><b>All 30 facts, one by one</b></summary>

| Fact in the code | What it says |
|---|---|
| `renews_automatically` | the last payment renews by itself |
| `last_action_was_cancel` | the last thing in the list is a cancel |
| `paid_on_last_day`, `cancelled_on_last_day` | what happened on the last day with a payment or a cancel. The data has no clock times, so both are saved |
| `plan_days`, `plan_price`, `last_paid` | length and price of the last plan, and what was really paid |
| `payment_method` | number of the payment method |
| `days_since_last_payment`, `days_since_first_payment` | how fresh and how old the customer is |
| `days_until_end` | days until the membership ends |
| `payments`, `payments_90_days` | payments in the whole time and in the last 90 days |
| `cancels` | how often the customer cancelled |
| `times_came_back_late` | how often the customer was away for 30 days or more and came back |
| `different_plans` | how many different plan lengths |
| `share_automatic` | share of payments that renew by themselves |
| `total_paid` | all money together |
| `listening_days_7`, `listening_days_30`, `listening_days_90` | days with music in the last 7, 30 and 90 days |
| `listening_days_30_before` | the same for the 30 days before that |
| `hours_30`, `hours_30_before` | hours of music, last 30 days and the 30 days before |
| `songs_30` | songs in the last 30 days |
| `share_finished_30` | share of these songs that were played to the end |
| `days_since_last_listening` | days since the last song |
| `city`, `registered_how`, `days_since_registration` | from the customer list |

Some rows in the raw data say that a person listened for more than 24 hours in one day, or for less than zero. These hours are not counted, but the day is.

</details>

<details>
<summary><b>Second model: when will a customer leave?</b></summary>

The first model looks one month ahead. The second one uses survival analysis to give the chance of leaving within 30, 60, 90, 120, 150 and 180 days. Customers who are still there when the data ends are not thrown away and not counted as leavers. The model only learns that they stayed at least that long.

It was trained with everything known on 31 August 2016 and then followed 819,500 paying customers for 180 days. The answer is known for 805,428 of them, and 15.5% left.

| Way, after 180 days | Expected to leave | Calls that reach a leaver | Leavers found | Log loss |
|---|---|---|---|---|
| Same chance for everyone | 18.2% | 15.5% | 5.0% | 0.4340 |
| Small table with three facts | 17.5% | 45.5% | 14.7% | **0.3957** |
| Risk of the first 30 days, repeated | 18.0% | 50.9% | 16.4% | 0.5203 |
| **Survival model** | 16.0% | **53.0%** | **17.1%** | 0.4407 |

- **It is good at the order.** Its call list is the best of the four, and it beats the simple idea "same risk every month" at all six points in time.
- **Its percentages can't be trusted yet.** The small table has a better log loss. The survival model is too sure of itself: in the safest tenth it expected about 1% to leave, but 6% did. In the riskiest tenth it expected 65%, but 47% did. (Both numbers come from a smaller copy of the model, checked on 30% of the customers.)
- **One improvement didn't last.** In a test on May 2016, leaving out facts that can only grow over time, such as the number of payments, raised the right calls after 90 days from 40.5% to 56.2%. In the exam it made almost no difference.

This exam was seen three times: once with a mistake in the training rows, once after fixing it, and once after leaving out the growing facts. So it is a little less strict than a first look.

</details>

<details>
<summary><b>What happens when a model sees the future</b></summary>

This first exam used the official answers: trained on February 2017, tested on 970,960 customers in March 2017.

| How to choose whom to call | Calls that reach a leaver | Leavers found | Log loss |
|---|---|---|---|
| Same chance for everyone | 9.0% | 5.0% | 0.3075 |
| Small table with three facts | 50.4% | 28.0% | 0.2276 |
| Model | 73.5% | 40.9% | 0.2038 |
| Model that sees the future | 93.7% | 52.1% | 0.1442 |

The last row is a warning, not a result. It shows how good a model looks when data from the month itself slips in. All numbers in this table are too kind, because some of the official "leavers" had already paid.

</details>

## What I learned

- **Check the answers before training the model.** The official answers look ready to use, but 29% of the official "leavers" had already paid for more time.
- **A sudden jump is often a data problem.** When 18% of customers seemed to leave in one month, it was not a crisis at the company. Their payments were missing from the data.
- **A score that looks too good is a warning.** When data from the month itself slips in, the right calls go from 73.5% to 93.7%. Nobody could repeat this in real life, because the future is not known yet.
- **A model needs care after it is finished.** The one that was never trained again fell behind after its first month.

## Limits

- **Whether a call helps.** The data doesn't say what happens when a customer is contacted, so this project says "at risk", never "saved".
- **How it does on months nobody has looked at.** I found some of the missing payments while studying the exam months September and December 2016, so these two are not completely fresh exams. One day of December (19,211 customers) was left out of the exam for the same reason.
- **What happens today.** The data ends in March 2017.
- **Which payment came first on the same day.** The data has dates but no clock times. Two facts tell the model when someone paid and cancelled on the same day.

## What comes next

- Better percentages for the second model. Its order is good, but it is too sure of itself.
- A way to measure if a call helps. This needs a test with two groups, one that is called and one that is not.
- An alarm that stops the run by itself when a payment method suddenly loses many customers.

## Where this could be used

The same question comes up wherever customers pay every month: phone and internet, insurance, gyms, software and energy. The data looks different, but three ideas stay the same:

- **Decide first how many customers can be contacted.** A model that is good for 50 calls is not always the best one for 5,000.
- **Use only what was known at that time.** If not, the test looks great and the real month does not.
- **Compare with something simple.** If a small table is nearly as good, the small table is the better choice.

## Run it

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
python when_left.py
python train_when.py
python make_page_data.py
```

| File | What it does |
|---|---|
| `make_tables.py` | turns the CSV files into Parquet tables |
| `make_facts.py` | builds 30 facts per customer, only from days that were already known |
| `train_model.py` | trains the first model and compares it with simpler ways |
| `who_left.py` | decides who left, and checks the official answers |
| `make_replay.py` | builds answers and facts for 15 months |
| `replay.py` | finds missing payments, learns from the past, predicts the next month, and repeats |
| `when_left.py` | finds out how many days each customer stayed |
| `train_when.py` | trains the survival model and tests it over 180 days |
| `make_page_data.py` | prepares results and invented customers for the page in `docs` |

The tests need no download. They use a few made-up customers.

<details>
<summary><b>First version</b></summary>

The folder `first_version` holds my earlier Power BI dashboard and the small Telco dataset (7,043 customers) behind it.

</details>

## What the tests check

<details>
<summary><b>See the tests</b></summary>

There are 32 tests. They use a few customers that I made up, like Anna, Ben and Cara, so I know the right answer for each of them.

| File | Tests | Examples |
|---|---|---|
| `test_make_facts.py` | 8 | Data from the future changes nothing. A customer without any history still gets a row. A cancel on the same day comes last |
| `test_when_left.py` | 8 | Later payments change nothing. Missing payments are not leavers. Training ends before the exam starts |
| `test_who_left.py` | 4 | Who left and who stayed. The replay learns only from answers that were known in time |
| `test_replay.py` | 4 | Only the method with missing payments is found, not the others. Free trials are left out |
| `test_train_model.py` | 4 | The model never gets the answer or the customer number. The order of customers does not help |
| `test_make_page_data.py` | 4 | The invented customers of the page make sense, and are the same each time |

</details>

<details>
<summary><b>Words used here</b></summary>

| Word | What it means |
|---|---|
| Churn | Customers who leave |
| Spark | A program that reads very big data in pieces and works on many pieces at once |
| Parquet | A file format that saves each column on its own, so a program can read only what it needs |
| Log loss | Shows if the percentages of a model can be trusted. Lower is better |
| ROC AUC | Shows how good the order of a model is. 0.5 is guessing, 1 is perfect |
| Data leak | Something from the future or from the answer slips into the data that the model may see |
| Survival analysis | A way to learn how long something lasts, also when some of it has not ended yet |

</details>

## Credits

The data is from the [WSDM KKBox Churn Prediction Challenge](https://www.kaggle.com/c/kkbox-churn-prediction-challenge) on Kaggle. KKBox has nothing to do with this project.
