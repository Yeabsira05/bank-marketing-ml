# Bank marketing classification

Can a bank predict which customers will subscribe to a term deposit? This project compares three classifiers on 4,521 records from the UCI Bank Marketing dataset. The model excludes call duration because it is only known after the call ends.

## Results

Only 521 customers subscribed. Predicting “no” for everyone gave **88.5% accuracy** on the test set but missed every subscriber. The random forest identified **51.0% of subscribers**, at the cost of more false positives. About 31% of its positive predictions were correct.

| Held-out test set | Accuracy | Precision | Recall | F1 |
| --- | ---: | ---: | ---: | ---: |
| Majority baseline | 0.885 | 0.000 | 0.000 | 0.000 |
| Random forest | 0.815 | 0.314 | 0.510 | 0.388 |

![Confusion matrix for the random forest on the test set](results/confusion_matrix.png)

## Model selection

[main.py](main.py) reserves 20% of the data for testing and preserves the class proportions in both splits. The training set is used for tuning and five-fold stratified cross-validation. F1 balances precision and recall for the subscriber class.

| Model | Mean validation F1 | Tuning results |
| --- | ---: | --- |
| Random forest | 0.383 | [CSV](results/random_forest_tuning.csv) |
| Logistic regression | 0.321 | [CSV](results/logistic_regression_tuning.csv) |
| Decision tree | 0.298 | [CSV](results/decision_tree_tuning.csv) |

[Model comparison plot](results/model_comparison.png) · [Validation metrics](results/model_comparison.csv) · [Test metrics](results/test_results.csv)

## Reproduce the results

From the repository root on macOS or Linux, run

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python main.py
```

On Windows PowerShell, use `py -m venv .venv` and `.\.venv\Scripts\Activate.ps1` for the first two steps. Close each plot window to continue. The script overwrites the tables and figures in `results/`.

## Dataset

Moro, S., Rita, P., & Cortez, P. (2014). [Bank Marketing](https://doi.org/10.24432/C5K306). UCI Machine Learning Repository. [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).

The analysis uses `bank.csv` and predicts the binary target `y`. See [bank-names.txt](bank-names.txt) for the variable definitions.

Yeabsira Tesfaye Assefa · T504 Machine Learning · Reykjavík University
