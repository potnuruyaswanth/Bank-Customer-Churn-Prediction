# Bank Customer Churn Prediction

Predicts whether a bank customer will churn (leave) using machine learning models trained on the [Churn Modelling dataset](data/Churn_Modelling.csv).

---

## Project Structure

```
Bank Customer Churn Prediction/
├── data/
│   └── Churn_Modelling.csv       # Raw dataset (10,000 customers)
├── notebooks/
│   └── churn_analysis.ipynb      # End-to-end analysis notebook
├── src/
│   ├── preprocess.py             # Data loading, cleaning, encoding, scaling
│   └── model.py                  # Model training and evaluation
└── README.md
```

---

## Dataset

| Feature | Description |
|---|---|
| CreditScore | Customer credit score |
| Geography | Country (France / Germany / Spain) |
| Gender | Male / Female |
| Age | Customer age |
| Tenure | Years with the bank |
| Balance | Account balance |
| NumOfProducts | Number of bank products held |
| HasCrCard | Has credit card (0/1) |
| IsActiveMember | Active member (0/1) |
| EstimatedSalary | Estimated annual salary |
| **Exited** | **Target — 1 = churned, 0 = retained** |

---

## Pipeline

1. **Load** — Read CSV with `pandas`
2. **Clean** — Drop `RowNumber`, `CustomerId`, `Surname`
3. **Encode** — Label-encode `Geography` and `Gender`
4. **Split** — Separate features (`X`) from target (`y`)
5. **Train/Test Split** — 80 / 20, `random_state=42`
6. **Scale** — `StandardScaler` fit on train, applied to both splits
7. **Train** — Logistic Regression & Random Forest
8. **Evaluate** — Accuracy, Confusion Matrix, Classification Report

---

## Results

### Logistic Regression

| Metric | Score |
|---|---|
| Accuracy | **81.5%** |
| Precision (churn) | 0.60 |
| Recall (churn) | 0.18 |
| F1-score (churn) | 0.28 |

```
Confusion Matrix:
[[1559   48]
 [ 322   71]]
```

### Random Forest

| Metric | Score |
|---|---|
| Accuracy | **86.5%** |
| Precision (churn) | 0.75 |
| Recall (churn) | 0.47 |
| F1-score (churn) | 0.58 |

```
Confusion Matrix:
[[1545   62]
 [ 209  184]]
```

> **Random Forest outperforms Logistic Regression** across all metrics, especially recall for churned customers (47% vs 18%).

---

## Feature Importance (Random Forest)

The top features driving churn prediction:

| Rank | Feature | Importance |
|---|---|---|
| 1 | Age | ~0.24 |
| 2 | CreditScore | ~0.14 |
| 3 | EstimatedSalary | ~0.14 |
| 4 | Balance | ~0.14 |
| 5 | NumOfProducts | ~0.13 |
| 6 | Tenure | ~0.08 |
| 7 | IsActiveMember | ~0.04 |
| 8 | Geography | ~0.04 |
| 9 | Gender | ~0.02 |
| 10 | HasCrCard | ~0.02 |

**Age** is the single strongest predictor of churn by a significant margin.

---

## How to Run

```bash
# Install dependencies
pip install pandas scikit-learn matplotlib seaborn

# Open the notebook
jupyter notebook notebooks/churn_analysis.ipynb
```

Or run the source modules directly:

```bash
python src/preprocess.py
python src/model.py
```

---

## Requirements

- Python 3.8+
- pandas
- scikit-learn
- matplotlib
- seaborn
