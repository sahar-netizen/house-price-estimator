# Project 1: House Price & Rent Estimator (Pakistan)

Predicts residential **For Sale** property prices in Pakistan using the Zameen.com Property Dataset (`Property_with_Feature_Engineering.csv`), built for the DevTIQ AI & ML Internship.

## Key Engineering Choices
- **Zero Data Leakage:** Excluded derived/leaky columns (`price_bin`, `page_url`, `agency`, `agent`, `property_id`). All imputation, scaling, and encoding run strictly inside a `scikit-learn` `Pipeline` + `ColumnTransformer`.
- **Outlier Handling:** Filtered invalid zero/negative prices and areas, and trimmed 1st–99th percentiles on `price` and `area_sqft`.
- **Log-Target Transform:** Applied `np.log1p` / `np.expm1` via `TransformedTargetRegressor` (reduced target skewness from **2.84** to **0.29**).
- **Reproducibility:** Fixed `RANDOM_SEED = 42` with an 80/20 train/test split (`30,000` sampled rows from `191,393` raw listings).

## Test Set Results (PKR)
| Model | MAE | RMSE |
| :--- | :---: | :---: |
| Dummy Baseline (Median) | PKR 14,819,523 | PKR 27,141,369 |
| Ridge Regression | PKR 9,435,583 | PKR 24,372,898 |
| **Random Forest (Best)** | **PKR 3,910,333** | **PKR 8,623,478** |

## Artifacts Generated
- `models/best_pipeline.joblib` — serialized winning pipeline
- `reports/residuals.png` — residual scatter plot (predicted vs. error)
- `reports/error_analysis.csv` — top 5 worst failure examples

## Limitations & Failure Analysis
Top 5 errors occur on extreme luxury listings or likely listing typos (e.g., a 1,197.90 sqft Karachi house listed at PKR 13.5 Crore vs. predicted PKR 1.44 Crore). Missing micro-location and property-condition details limit accuracy on ultra-prime homes.

## How to Run
```bash
pip install -r requirements.txt
python src/train.py