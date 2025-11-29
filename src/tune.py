# src/tune.py
"""
Hyperparameter tuning with Optuna. Finds best RF params using cross-validation,
then trains a final model on the full dataset and logs to MLflow.
Run: python src\tune.py
"""
import optuna
from sklearn.model_selection import cross_val_score
from sklearn.ensemble import RandomForestRegressor
from src.preprocess import load_csv, prepare_xy
import mlflow
import joblib
import numpy as np
import os

def objective(trial):
    df = load_csv()
    X, y = prepare_xy(df)
    n_estimators = trial.suggest_int("n_estimators", 50, 400)
    max_depth = trial.suggest_int("max_depth", 4, 40)
    min_samples_split = trial.suggest_int("min_samples_split", 2, 10)

    model = RandomForestRegressor(
        n_estimators=n_estimators,
        max_depth=max_depth,
        min_samples_split=min_samples_split,
        random_state=42,
        n_jobs=-1
    )
    # 3-fold CV for speed; use more folds for more reliable tuning
    scores = cross_val_score(model, X, y, cv=3, scoring="neg_mean_squared_error", n_jobs=-1)
    return float(np.sqrt(-scores.mean()))

def run_optuna(n_trials=30):
    study = optuna.create_study(direction="minimize")
    study.optimize(objective, n_trials=n_trials, show_progress_bar=True)
    print("Best trial:", study.best_trial.params, "RMSE:", study.best_value)
    return study

def tune_and_log(n_trials=30):
    study = run_optuna(n_trials=n_trials)
    best_params = study.best_trial.params

    # Train final model on all data
    df = load_csv()
    X, y = prepare_xy(df)
    model = RandomForestRegressor(**best_params, random_state=42, n_jobs=-1)
    model.fit(X, y)

    os.makedirs("model", exist_ok=True)
    joblib.dump(model, "model/model_tuned.joblib")

    # Log to MLflow as a "final_tuned" run
    with mlflow.start_run(run_name="tuned_rf"):
        mlflow.log_params(best_params)
        preds = model.predict(X)
        from sklearn.metrics import mean_squared_error
        mse = mean_squared_error(y, preds)
        mlflow.log_metric("mse_full_train", float(mse))
        mlflow.sklearn.log_model(model, "model_sklearn_tuned")
        mlflow.log_artifact("model/model_tuned.joblib")

    return best_params, model

if __name__ == "__main__":
    # ensure data exists
    from src.load_data import load_and_save
    load_and_save()
    tune_and_log(n_trials=30)
