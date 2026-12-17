# Comparing supervised predictors

## Purpose

Estimate delivery time from distance and identify wine cultivars from chemical measurements. Regression returns a number because minutes measure duration. Classification returns a category because the codes 0, 1 and 2 identify distinct cultivars.

## Limitations

The 20 fictional trips omit traffic and preparation time. Only four trips were held out. Wine labels describe cultivars, so these results say nothing about whether a delivery will arrive late.

## Findings

- Linear regression had the lowest validation error and missed held-out delivery times by **2.20 minutes** on average.
- The RBF support vector machine classified **35 of 36** held-out wines correctly. Its validation lead over logistic regression was less than 0.01 macro F1.

[Read the comparison and error analysis](REPORT.md) · [See individual predictions](outputs/predictions.csv)

## Run locally

The trip data are defined in compare.py. Wine, Iris and diabetes come bundled with scikit-learn. No separate data download is needed.

From this directory, use Python 3.12 and run `python -m venv .venv`. Activate it with `.\.venv\Scripts\Activate.ps1` in PowerShell or `source .venv/bin/activate` on macOS or Linux.

```bash
python -m pip install -r requirements.txt
python walkthrough/lesson.py
python walkthrough/supervised_comparison.py
python walkthrough/prediction_contract.py
python compare.py
python test_comparison.py
```

The first three commands after installation print the [reference examples](walkthrough/results.txt). The comparison writes scores and predictions to [outputs](outputs/). The tests read those files and regenerate the [test report](outputs/test_report.csv). Expect **34/34 checks passed**. The [first baseline run](outputs/first_run.txt) stays unchanged.
