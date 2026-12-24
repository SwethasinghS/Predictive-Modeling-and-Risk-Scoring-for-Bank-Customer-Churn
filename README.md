# Customer churn analytics: European bank

Predictive and explainable churn modelling, focused on engagement and product utilisation, with a Streamlit dashboard.

## Quick start

```bash
pip install -r requirements.txt
python train.py                  # preprocess, engineer features, train 5 models, evaluate, explain
streamlit run streamlit_app.py   # launch the dashboard
python -m pytest tests           # smoke-test every dashboard page
```

## Project layout

| Path | Contents |
|---|---|
| `data/European_Bank.csv` | Source data (10,000 customers) |
| `churn/features.py` | Preprocessing and feature engineering, shared by training and the app |
| `churn/app_utils.py` | Cached loaders, prediction, SHAP explanations, shared widgets |
| `train.py` | Stratified split, 5-fold CV, logistic regression / decision tree / random forest / gradient boosting / XGBoost, threshold tuning, SHAP, permutation importance, PDPs, figures |
| `streamlit_app.py`, `app_pages/` | Dashboard: risk calculator, what-if simulator, probability distribution, feature importance, customer insights |
| `models/` | Trained pipelines, metrics and importances (`metadata.json`), test-set scores |
| `reports/research_paper.md` | Full research paper (EDA, methods, results, recommendations) |
| `reports/executive_summary.md` | Two-page summary for government stakeholders |
| `reports/figures/` | Figures used in the paper |
| `tests/` | Streamlit AppTest smoke tests |

## Headline results (held-out test set, n = 2,000)

| Model | ROC-AUC | Recall* | Precision* | F1* |
|---|---|---|---|---|
| Logistic regression | 0.777 | 57.7% | 47.4% | 0.520 |
| Decision tree | 0.848 | 65.4% | 56.0% | 0.603 |
| Random forest | 0.861 | 65.8% | 56.5% | 0.608 |
| Gradient boosting | 0.869 | 66.1% | 59.6% | 0.627 |
| **XGBoost (selected by CV)** | 0.865 | 67.1% | 57.6% | 0.620 |

\* At the F1-optimal threshold of 0.285, chosen on out-of-fold training predictions.

Top drivers: age, number of products (two is optimal; 3–4 means near-certain churn), active membership, Germany, gender. Tenure, credit card and salary have almost no effect.

Note: geography and gender codes in the CSV were mapped as 1 = France, 2 = Spain, 3 = Germany and 0 = male, 1 = female, inferred from the data. Confirm against the data dictionary.
