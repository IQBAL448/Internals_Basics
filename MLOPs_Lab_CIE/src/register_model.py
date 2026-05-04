import os
import json
import numpy as np
import pandas as pd
import mlflow
import mlflow.sklearn
from mlflow import MlflowClient
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ── Paths ──────────────────────────────────────────────────────────────────
BASE_DIR     = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DATA_PATH    = os.path.join(BASE_DIR, "data", "training_data.csv")
RESULTS_DIR  = os.path.join(BASE_DIR, "results")
TRACKING_URI = os.path.join(BASE_DIR, "mlruns")

os.makedirs(RESULTS_DIR, exist_ok=True)

# ── MLflow setup ───────────────────────────────────────────────────────────
mlflow.set_tracking_uri(f"file:///{TRACKING_URI}")
mlflow.set_experiment("econpulse-inflation-index")

client = MlflowClient()

REGISTERED_MODEL_NAME = "econpulse-inflation-index-predictor"

# ── Data ───────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
X  = df.drop(columns=["inflation_index"])
y  = df["inflation_index"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Train best tuned model (from Task 2) ───────────────────────────────────
best_params = {
    "n_estimators":  150,
    "learning_rate": 0.2,
    "max_depth":     3,
    "random_state":  42
}

model = GradientBoostingRegressor(**best_params)
model.fit(X_train, y_train)
y_pred = model.predict(X_test)

mae  = float(mean_absolute_error(y_test, y_pred))
rmse = float(np.sqrt(mean_squared_error(y_test, y_pred)))
r2   = float(r2_score(y_test, y_pred))

print(f"MAE={mae:.4f}  RMSE={rmse:.4f}  R2={r2:.4f}")

# ── Log run and register model ─────────────────────────────────────────────
with mlflow.start_run(run_name="register-econpulse") as run:
    mlflow.set_tag("experiment_type", "model_registration")

    for k, v in best_params.items():
        mlflow.log_param(k, v)

    mlflow.log_metric("mae",  mae)
    mlflow.log_metric("rmse", rmse)
    mlflow.log_metric("r2",   r2)

    mlflow.sklearn.log_model(
        sk_model=model,
        artifact_path="model",
        registered_model_name=REGISTERED_MODEL_NAME
    )

    run_id = run.info.run_id

print(f"Run ID: {run_id}")

# ── Get version number ─────────────────────────────────────────────────────
versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
version_number = max([int(v.version) for v in versions])

print(f"Registered version: {version_number}")

# ── Save JSON ──────────────────────────────────────────────────────────────
output = {
    "registered_model_name": REGISTERED_MODEL_NAME,
    "version":               version_number,
    "run_id":                run_id,
    "source_metric":         "rmse",
    "source_metric_value":   round(rmse, 4)
}

out_path = os.path.join(RESULTS_DIR, "step3_s6.json")
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"Saved → {out_path}")