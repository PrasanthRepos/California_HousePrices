# src/train.py
"""
Train baseline RandomForest model for YOUR housing dataset.
"""
import mlflow
import mlflow.sklearn
import joblib
import os
import json
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error, r2_score
from src.preprocess import get_splits

def train_and_log():
    X_train, X_val, y_train, y_val = get_splits()

    params = {"n_estimators": 200, "max_depth": 20, "random_state": 42, "n_jobs": -1}

    with mlflow.start_run(run_name="baseline_rf"):
        mlflow.log_params(params)

        model = RandomForestRegressor(**params)
        model.fit(X_train, y_train)

        preds = model.predict(X_val)
        mse = mean_squared_error(y_val, preds)
        rmse = mse ** 0.5
        r2 = r2_score(y_val, preds)

        metrics = {"mse": mse, "rmse": rmse, "r2": r2}
        print("Metrics:", metrics)
        mlflow.log_metrics(metrics)

        os.makedirs("model", exist_ok=True)
        joblib.dump(model, "model/model.joblib")
        mlflow.sklearn.log_model(model, "model_artifact")

        with open("model/metrics.json", "w") as f:
            json.dump(metrics, f)

if __name__ == "__main__":
    train_and_log()
