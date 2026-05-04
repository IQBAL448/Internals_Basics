import os
import json
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH    = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
MODELS_DIR   = os.path.join(BASE_DIR, "models")
TRACKING_URI = os.path.join(BASE_DIR, "mlruns")

os.makedirs(RESULTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR,  exist_ok=True)

# ── MLflow setup ───────────────────────────────────────────────────────────
mlflow.set_tracking_uri(f"file:///{TRACKING_URI}")
mlflow.set_experiment("econpulse-inflation-index")

# ── Data ───────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
X = df.drop(columns=["inflation_index"])
y = df["inflation_index"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Models to train ────────────────────────────────────────────────────────
models = {
    "LinearRegression": LinearRegression(),
    "GradientBoosting": GradientBoostingRegressor(random_state=42)
}

results = []

for model_name, model in models.items():
    with mlflow.start_run(run_name=model_name):
        # Tag
        mlflow.set_tag("experiment_type", "baseline_comparison")

        # Log params
        params = model.get_params()
        for k, v in params.items():
            mlflow.log_param(k, v)

        # Train
        model.fit(X_train, y_train)
        y_pred = model.predict(X_test)

        # Metrics
        mae  = float(mean_absolute_error(y_test, y_pred))
        rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
        r2   = float(r2_score(y_test, y_pred))

        mlflow.log_metric("mae",  mae)
        mlflow.log_metric("rmse", rmse)
        mlflow.log_metric("r2",   r2)

        # Save model
        model_path = os.path.join(MODELS_DIR, f"{model_name}.pkl")
        mlflow.sklearn.log_model(model, artifact_path=model_name)

        results.append({
            "name": model_name,
            "mae":  round(mae,  4),
            "rmse": round(rmse, 4),
            "r2":   round(r2,   4)
        })

        print(f"{model_name} → MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")

# ── Select best by RMSE ────────────────────────────────────────────────────
best = min(results, key=lambda x: x["rmse"])

# ── Save JSON ──────────────────────────────────────────────────────────────
output = {
    "experiment_name": "econpulse-inflation-index",
    "models": [
        {"name": r["name"], "mae": r["mae"], "rmse": r["rmse"], "r2": r["r2"]}
        for r in results
    ],
    "best_model":        best["name"],
    "best_metric_name":  "rmse",
    "best_metric_value": best["rmse"]
}

out_path = os.path.join(RESULTS_DIR, "step1_s1.json")
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nBest model: {best['name']} (RMSE={best['rmse']})")
print(f"Saved → {out_path}")