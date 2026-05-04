import os
import json
import pandas as pd
import numpy as np
import mlflow
import mlflow.sklearn
from sklearn.ensemble import GradientBoostingRegressor
from sklearn.model_selection import train_test_split, GridSearchCV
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

# ── Data ───────────────────────────────────────────────────────────────────
df = pd.read_csv(DATA_PATH)
X  = df.drop(columns=["inflation_index"])
y  = df["inflation_index"]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# ── Parameter grid ─────────────────────────────────────────────────────────
param_grid = {
    "n_estimators":  [50, 150],
    "learning_rate": [0.05, 0.1, 0.2],
    "max_depth":     [3, 5, 10]
}

total_trials = (
    len(param_grid["n_estimators"]) *
    len(param_grid["learning_rate"]) *
    len(param_grid["max_depth"])
)  # = 18

# ── Parent MLflow run ──────────────────────────────────────────────────────
with mlflow.start_run(run_name="tuning-econpulse") as parent_run:

    mlflow.set_tag("tuning_model", "GradientBoosting")
    mlflow.log_param("n_folds", 3)
    mlflow.log_param("search_type", "grid")

    # ── GridSearchCV ───────────────────────────────────────────────────────
    base_model = GradientBoostingRegressor(random_state=42)
    grid_search = GridSearchCV(
        estimator=base_model,
        param_grid=param_grid,
        cv=3,
        scoring="neg_mean_absolute_error",
        refit=True,
        n_jobs=-1
    )
    grid_search.fit(X_train, y_train)

    # ── Log each trial as nested run ───────────────────────────────────────
    cv_results = grid_search.cv_results_

    for i in range(len(cv_results["params"])):
        with mlflow.start_run(run_name=f"trial_{i+1}", nested=True):
            trial_params = cv_results["params"][i]
            trial_cv_mae = float(-cv_results["mean_test_score"][i])

            for k, v in trial_params.items():
                mlflow.log_param(k, v)
            mlflow.log_metric("cv_mae", trial_cv_mae)

    # ── Best model evaluation on test set ─────────────────────────────────
    best_model  = grid_search.best_estimator_
    best_params = grid_search.best_params_
    best_cv_mae = float(-grid_search.best_score_)

    y_pred = best_model.predict(X_test)
    mae    = float(mean_absolute_error(y_test, y_pred))
    rmse   = float(np.sqrt(mean_squared_error(y_test, y_pred)))

    mlflow.log_params(best_params)
    mlflow.log_metric("best_mae",    mae)
    mlflow.log_metric("best_cv_mae", best_cv_mae)
    mlflow.log_metric("best_rmse",   rmse)
    mlflow.sklearn.log_model(best_model, artifact_path="GradientBoosting_tuned")

    print(f"Best params : {best_params}")
    print(f"Best CV MAE : {best_cv_mae:.4f}")
    print(f"Test MAE    : {mae:.4f}")
    print(f"Test RMSE   : {rmse:.4f}")

# ── Save JSON ──────────────────────────────────────────────────────────────
output = {
    "search_type":      "grid",
    "n_folds":          3,
    "total_trials":     total_trials,
    "best_params":      best_params,
    "best_mae":         round(mae,    4),
    "best_cv_mae":      round(best_cv_mae, 4),
    "parent_run_name":  "tuning-econpulse"
}

out_path = os.path.join(RESULTS_DIR, "step2_s2.json")
with open(out_path, "w") as f:
    json.dump(output, f, indent=2)

print(f"\nSaved → {out_path}")