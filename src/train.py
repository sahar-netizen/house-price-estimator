import os
import joblib
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer, TransformedTargetRegressor
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.dummy import DummyRegressor
from sklearn.linear_model import Ridge
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error

RANDOM_SEED = 42
DATA_PATH = "data/housing.csv"
os.makedirs("reports", exist_ok=True)
os.makedirs("models", exist_ok=True)

# 1. Data load karo
df = pd.read_csv(DATA_PATH)
print("Raw shape:", df.shape)

# 2. Clean filter: For Sale properties aur valid positive numbers
if "purpose" in df.columns:
    df = df[df["purpose"] == "For Sale"].copy()

df = df.dropna(subset=["price"])
df = df[df["price"] > 0]
if "area_sqft" in df.columns:
    df = df[df["area_sqft"] > 0]

# 3. Outlier handling (1st - 99th percentile on price & area_sqft)
p_low, p_high = df["price"].quantile([0.01, 0.99])
df = df[(df["price"] >= p_low) & (df["price"] <= p_high)]
if "area_sqft" in df.columns:
    a_low, a_high = df["area_sqft"].quantile([0.01, 0.99])
    df = df[(df["area_sqft"] >= a_low) & (df["area_sqft"] <= a_high)]

# Speed ke liye agar dataset bohat bara hai to 30,000 rows sample karo
if len(df) > 30000:
    df = df.sample(n=30000, random_state=RANDOM_SEED)

print("Cleaned shape:", df.shape)
print(f"Target price skewness (before log): {df['price'].skew():.2f}")
print(f"Target price skewness (after log1p): {np.log1p(df['price']).skew():.2f}\n")

# 4. Safe feature selection (no leakage columns like price_bin, page_url, agency)
num_candidates = ["area_sqft", "bedrooms", "baths", "latitude", "longitude"]
cat_candidates = ["city", "province_name", "property_type"]

num_cols = [c for c in num_candidates if c in df.columns]
cat_cols = [c for c in cat_candidates if c in df.columns]

X = df[num_cols + cat_cols].copy()
y = df["price"].copy()

# 5. Reproducible 80/20 Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=RANDOM_SEED
)

# 6. Zero-leakage Preprocessing Pipeline
num_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="median")),
    ("scaler", StandardScaler()),
])
cat_pipe = Pipeline([
    ("imputer", SimpleImputer(strategy="most_frequent")),
    ("encoder", OneHotEncoder(handle_unknown="ignore")),
])
preprocessor = ColumnTransformer([
    ("num", num_pipe, num_cols),
    ("cat", cat_pipe, cat_cols),
])

# 7. Compare Baseline, Ridge, and Random Forest (with log-transform on target)
models = {
    "Dummy Baseline": DummyRegressor(strategy="median"),
    "Ridge Regression": Ridge(alpha=1.0),
    "Random Forest": RandomForestRegressor(
        n_estimators=100, random_state=RANDOM_SEED, n_jobs=-1
    ),
}

results = {}
best_name = None
best_rmse = float("inf")
best_pipe = None
best_preds = None

print("=== Model Evaluation (Test Set, PKR) ===")
for name, reg in models.items():
    full_pipe = Pipeline([
        ("prep", preprocessor),
        ("model", TransformedTargetRegressor(
            regressor=reg,
            func=np.log1p,
            inverse_func=np.expm1,
        )),
    ])
    full_pipe.fit(X_train, y_train)
    preds = full_pipe.predict(X_test)
    mae = mean_absolute_error(y_test, preds)
    rmse = mean_squared_error(y_test, preds) ** 0.5
    results[name] = (mae, rmse)
    print(f"{name:18s} -> MAE: PKR {mae:,.0f} | RMSE: PKR {rmse:,.0f}")

    if rmse < best_rmse:
        best_rmse = rmse
        best_name = name
        best_pipe = full_pipe
        best_preds = preds

print(f"\nBest Model: {best_name} (RMSE: PKR {best_rmse:,.0f})")

# 8. Save winning pipeline
joblib.dump(best_pipe, "models/best_pipeline.joblib")
print("Saved model -> models/best_pipeline.joblib")

# 9. Save Residuals Plot
residuals = y_test - best_preds
plt.figure(figsize=(8, 5))
plt.scatter(best_preds / 1e7, residuals / 1e7, alpha=0.35, s=15)
plt.axhline(0, color="red", linestyle="--", linewidth=1.2)
plt.xlabel("Predicted Price (Crore PKR)")
plt.ylabel("Residual: Actual - Predicted (Crore PKR)")
plt.title(f"Residuals Plot - {best_name} (log-target)")
plt.tight_layout()
plt.savefig("reports/residuals.png", dpi=150)
plt.close()
print("Saved plot  -> reports/residuals.png")

# 10. Save 5 Concrete Failure Examples for Error Analysis
errors = X_test.copy()
errors["actual_pkr"] = y_test.values
errors["predicted_pkr"] = np.round(best_preds, 0)
errors["error_pkr"] = np.round(residuals.values, 0)
errors["abs_error_pkr"] = np.round(np.abs(residuals.values), 0)

top5_failures = errors.sort_values("abs_error_pkr", ascending=False).head(5)
top5_failures.to_csv("reports/error_analysis.csv", index=False)
print("Saved errors -> reports/error_analysis.csv\n")
print("=== Top 5 Failure Examples ===")
print(top5_failures[["city", "property_type", "area_sqft", "actual_pkr", "predicted_pkr", "abs_error_pkr"]].to_string(index=False))