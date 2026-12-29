# Wadi Fitness Clubs: Membership Retention

Machine learning capstone project developed as part of the **Advanced Machine Learning Methods** training program (AE-201) at [SDAIA Academy](https://github.com/SDAIAAcademy).

## Project idea

Predict which gym members will not renew, **before** their membership expires, so the club can call the members most at risk. Each row is one membership expiry (12,000 rows, synthetic data).

Business assumptions: a call costs 25 SAR, a lost member costs 600 SAR, a call succeeds 25% of the time, and the club can call at most 20% of members each month.

## Method

- Median imputation, one-hot encoding and scaling, fitted inside each training fold
- Time-based validation: four expanding monthly folds with a one-month gap
- Leakage audit: `exit_survey_score` and `member_lapse_rate` were excluded
- Baselines (no action, low-visits rule) compared with Logistic Regression and Gradient Boosting
- Decision threshold chosen from cost and call capacity, then frozen before the final test

## Validation results (mean of folds)

| Model | Average Precision | ROC AUC | Saving per row (SAR) |
|---|---|---|---|
| Logistic Regression | 0.522 | 0.779 | 10.47 |
| Gradient Boosting | 0.485 | 0.760 | 9.58 |
| Low-visits rule | 0.407 | 0.722 | 8.63 |

## Final test (Logistic Regression, 2,533 rows)

| Average Precision | ROC AUC | Recall | Precision | Expected saving |
|---|---|---|---|---|
| 0.549 | 0.756 | 0.385 | 0.576 | 31,025 SAR |

## Limitations

- The weakest group is the monthly plan (test recall about 0.17)
- The data is synthetic and the savings are modelled estimates, not proven causal effects

## How to run

1. Open [Wadi_Capstone_Demo.ipynb](Wadi_Capstone_Demo.ipynb) and click **Open in Colab**
2. Choose **Runtime > Run all**

The notebook downloads the data automatically from the [course repository](https://github.com/SDAIAAcademy/ae-201).
