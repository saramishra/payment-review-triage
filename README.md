# Payment Fraud Review Queue

A fraud analyst can review only a fixed number of payments per shift. This project ranks transactions for that queue and measures how many labeled frauds each model catches within the same review budget. It compares a TensorFlow/Keras neural network and LightGBM against logistic regression and a first-in, first-out review policy on public, anonymized credit card transactions.

## Real-data benchmark

The [ULB/Worldline dataset](https://www.openml.org/search?id=1597&type=data) contains transactions made by European cardholders over roughly two days in September 2013. After removing exact duplicate rows, 283,726 transactions remained. Training used the first four six-hour windows, validation used the next two, and the following two windows were held out for testing. Validation selected Keras based on recall at the review budget.

Logistic regression uses the same scaled numeric inputs and fraud class weight as Keras. It is evaluated on the same transactions and with the same per-window review budgets as the other methods.

The held-out period contained **92,198 transactions and 114 labeled frauds**. With **25 reviews per six-hour window**, each policy could review 50 transactions in total.

| Ranking policy | Frauds caught | Review precision | Fraud recall | Average precision |
| --- | ---: | ---: | ---: | ---: |
| TensorFlow/Keras | 50 / 114 | 100% | 43.86% | 0.773 |
| LightGBM | 46 / 114 | 92% | 40.35% | 0.664 |
| Logistic regression | 48 / 114 | 96% | 42.11% | 0.701 |
| First in, first out | 0 / 114 | 0% | 0% | 0.001 |

At 50 total reviews, Keras filled every slot with a labeled fraud. That budget capped recall at 50 of 114, or 43.9%. At 100 reviews, Keras and LightGBM caught 83 of 114 each, and logistic regression caught 73. At 200 reviews, Keras caught 91, logistic regression caught 89, and LightGBM caught 86. For Keras, going from 100 to 200 reviews caught eight more frauds and lowered review precision from 83% to 45.5%.

These budgets were evaluated on the same two adjacent historical windows. The retrospective batch result assumes complete windows and known labels for evaluation. Deployment would require checking performance across more periods, with attention to label delays and changes in transaction patterns.

### Reproduce the benchmark

Use Python 3.13. From the project folder in PowerShell, create the environment and install the dependencies.

```powershell
py -3.13 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

Create a `data` folder and save the CSV inside it as `creditcard.csv`. The local run used SHA-256 `76274b691b16a6c49d3f159c883398e03ccd6d1ee12d9d8ee38f4b4b98551a89`. [Download the ULB/Worldline CSV](https://storage.googleapis.com/download.tensorflow.org/data/creditcard.csv)

```powershell
.\.venv\Scripts\python.exe train.py --ulb data\creditcard.csv
.\.venv\Scripts\python.exe -m streamlit run app.py
```

Training creates `runs/ulb/`, which appears as **ulb** in the sidebar. Open **Model benchmark** to see the held-out results. Under **Review queue**, select **Use local creditcard.csv** and **Build review queue**. To score a different batch, choose **Upload a CSV**.

The scoring tab accepts `Time`, `Amount`, and `V1` through `V28`. Time sets the review window and the order for the first-in, first-out benchmark. The models use amount and the 28 anonymized numeric components. The underlying variables and details of the publisher's PCA fitting window are unavailable.

### Resume bullet

> Built a TensorFlow and LightGBM fraud triage tool evaluated on 92,198 chronologically held-out transactions. At a simulated budget of 100 reviews, both models surfaced 83 of 114 labeled frauds, compared with 73 for logistic regression.

Use `--review-budget` to change the primary evaluation budget and `--output runs/experiment-name` to save a separate run. Each run saves the two models, `preprocessing.json`, `report.json`, and `review_curves.csv`. Git ignores the downloaded dataset and generated run files.

## Checks

```powershell
.\.venv\Scripts\python.exe -m unittest discover -s tests -v
```
