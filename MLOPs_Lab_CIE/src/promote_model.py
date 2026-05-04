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
ALIAS_NAME            = "live"

# ── Data ───────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
X  = df.drop(columns=["inflation_index"])
y  = df["inflation_index"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Version 1 RMSE (from Task 3) ──────────────────────────────────────────
v1_params = {
    "n_estimators":  150,
    "learning_rate": 0.2,
    "max_depth":     3,
    "random_state":  42
}
m1 = GradientBoostingRegressor(**v1_params)
m1.fit(X_train, y_train)
v1_rmse = float(np.sqrt(mean_squared_error(y_test, m1.predict(X_test))))
print(f"Version 1 RMSE: {v1_rmse:.4f}")

# ── Version 2 — challenger with random_state=99 ────────────────────────────
v2_params = {
    "n_estimators":  150,
    "learning_rate": 0.2,
    "max_depth":     3,
    "random_state":  99
}
m2 = GradientBoostingRegressor(**v2_params)
m2.fit(X_train, y_train)
v2_rmse = float(np.sqrt(mean_squared_error(y_test, m2.predict(X_test))))
print(f"Version 2 RMSE: {v2_rmse:.4f}")

# ── Register version 2 ────────────────────────────────────────────────────
with mlflow.start_run(run_name="promote-challenger") as run:
    mlflow.set_tag("experiment_type", "model_promotion")
    for k, v in v2_params.items():
        mlflow.log_param(k, v)
    mlflow.log_metric("rmse", v2_rmse)

    mlflow.sklearn.log_model(
        sk_model=m2,
        artifact_path="model",
        registered_model_name=REGISTERED_MODEL_NAME
    )

# ── Get version 2 number ──────────────────────────────────────────────────
versions = client.search_model_versions(f"name='{REGISTERED_MODEL_NAME}'")
version_2 = max([int(v.version) for v in versions])
print(f"Challenger registered as version: {version_2}")

# ── Compare and assign alias ───────────────────────────────────────────────
if v2_rmse < v1_rmse:
    # Challenger is better — promote to live
    champion_version = version_2
    action = "promoted"
    print(f"Version 2 is better → promoting to '{ALIAS_NAME}'")
else:
    # Champion stays — keep version 1
    champion_version = 1
    action = "kept"
    print(f"Version 1 is better → keeping '{ALIAS_NAME}' on version 1")

client.set_registered_model_alias(
    name=REGISTERED_MODEL_NAME,
    alias=ALIAS_NAME,
    version=str(champion_version)
)
print(f"Alias '{ALIAS_NAME}' set to version {champion_version}")

# ── Save JSON ──────────────────────────────────────────────────────────────
output = {
    "registered_model_name": REGISTERED_MODEL_NAME,
    "alias_name":            ALIAS_NAME,
    "champion_version":      champion_version,
    "challenger_version":    version_2,
    "action":                action
}

out_path = os.path.join(RESULTS_DIR, "step4_s7.json")
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"Saved → {out_path}")