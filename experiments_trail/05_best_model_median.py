# mlflow_exp_dagshub\src\model.py
# data collection to model evaluation
import numpy as np
import pandas as pd
import os
import yaml
import json
import pickle
from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    f1_score, accuracy_score, recall_score, precision_score, confusion_matrix
)
from matplotlib import pyplot as plt
import seaborn as sns

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

import mlflow
import mlflow.sklearn
import dagshub

mlflow.set_tracking_uri("https://dagshub.com/email4prasanth/end-to-end-mlops-practice.mlflow")
mlflow.set_experiment("waterpotability_all_models_median")
dagshub.init(
    repo_owner="email4prasanth",
    repo_name="end-to-end-mlops-practice",
    mlflow=True,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------
def read_params(params_file_path: str) -> dict:
    with open(params_file_path) as file:
        return yaml.safe_load(file)


def split_data(data: pd.DataFrame, test_size: float):
    return train_test_split(data, test_size=test_size, random_state=22)


def save_data(data: pd.DataFrame, path: str):
    data.to_csv(path, index=False)


def impute_with_train_medians(train: pd.DataFrame, test: pd.DataFrame):
    """
    Leak-free imputation: compute column medians on TRAIN only,
    apply the same medians to both train and test.
    """
    train = train.copy()
    test = test.copy()
    for column in train.columns:
        if train[column].isnull().any() or test[column].isnull().any():
            median_value = train[column].median()
            train[column] = train[column].fillna(median_value)
            test[column] = test[column].fillna(median_value)
    return train, test


def model_build(model, x_train, y_train):
    model.fit(x_train, y_train)
    return model


def store_model(model, model_path: str):
    if model is None:
        raise ValueError("Refusing to save a None model")
    with open(model_path, "wb") as file:
        pickle.dump(model, file)


def calculate_metrics(y_test, y_pred, n_estimators, test_size, model_name):
    metrics = {
        "f1-score": f1_score(y_test, y_pred, zero_division=0),
        "acc-score": accuracy_score(y_test, y_pred),
        "recall-score": recall_score(y_test, y_pred, zero_division=0),
        "prec-score": precision_score(y_test, y_pred, zero_division=0),
    }
    params = {
        "n_estimators": n_estimators,
        "test_size": test_size,
        "model_name": model_name,
    }
    for key, value in metrics.items():
        mlflow.log_metric(key, value)
    for key, value in params.items():
        mlflow.log_param(key, value)
    return metrics, params


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------
def main():
    data_file_path = r"data\water_potability.csv"
    params_file_path = "./params.yaml"
    raw_data_file_path = "./data/raw"
    processed_data_path = "./data/processed"
    model_dir = "model"
    reports_dir = "reports"

    # make all output dirs up front so nothing fails on a fresh clone
    for d in (raw_data_file_path, processed_data_path, model_dir, reports_dir):
        os.makedirs(d, exist_ok=True)

    try:
        # ---------- load + split ----------
        data = pd.read_csv(data_file_path)
        params = read_params(params_file_path)
        test_size = params["data_collection"]["test_size"]
        train_data, test_data = split_data(data, test_size)

        save_data(train_data, os.path.join(raw_data_file_path, "train_raw_data.csv"))
        save_data(test_data, os.path.join(raw_data_file_path, "test_raw_data.csv"))

        train_raw_data = pd.read_csv(os.path.join(raw_data_file_path, "train_raw_data.csv"))
        test_raw_data = pd.read_csv(os.path.join(raw_data_file_path, "test_raw_data.csv"))

        # ---------- leak-free imputation ----------
        train_processed_data, test_processed_data = impute_with_train_medians(
            train_raw_data, test_raw_data
        )
        save_data(
            train_processed_data,
            os.path.join(processed_data_path, "train_processed_data.csv"),
        )
        save_data(
            test_processed_data,
            os.path.join(processed_data_path, "test_processed_data.csv"),
        )

        # sanity check: label column must be {0, 1}
        print("Train label distribution:\n",
              train_processed_data.iloc[:, -1].value_counts())
        print("Test  label distribution:\n",
              test_processed_data.iloc[:, -1].value_counts())

        n_estimators = params["model_building"]["n_estimators"]

        x_train = train_processed_data.iloc[:, 0:-1].values
        y_train = train_processed_data.iloc[:, -1].values
        x_test = test_processed_data.iloc[:, 0:-1].values
        y_test = test_processed_data.iloc[:, -1].values

        # ---------- models ----------
        # Tree/naive models don't need scaling; distance/gradient ones do.
        models = {
            "logistic_regression": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", LogisticRegression(max_iter=1000)),
            ]),
            "decision_tree": DecisionTreeClassifier(random_state=22),
            "random_forest": RandomForestClassifier(
                n_estimators=n_estimators, random_state=22
            ),
            "svm": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", SVC()),
            ]),
            "knn": Pipeline([
                ("scaler", StandardScaler()),
                ("clf", KNeighborsClassifier()),
            ]),
            "naive_bayes": GaussianNB(),
            "gradientboost": GradientBoostingClassifier(
                n_estimators=n_estimators, random_state=22
            ),
        }

        all_results = {}

        with mlflow.start_run(run_name="water potability models experiment") as parent_run:
            mlflow.set_tag("author", "prasanth")
            mlflow.set_tag("env", "all")

            # log datasets ONCE on the parent run
            train_df = mlflow.data.from_pandas(train_processed_data)
            test_df = mlflow.data.from_pandas(test_processed_data)
            mlflow.log_input(train_df)
            mlflow.log_input(test_df)

            for model_name, model in models.items():
                with mlflow.start_run(run_name=model_name, nested=True):
                    mlflow.log_param("model_name", model_name)
                    mlflow.set_tag("model_name", model_name)

                    model_path = os.path.join(model_dir, f"model_{model_name}.pkl")
                    metrics_path = os.path.join(reports_dir, f"metrics_{model_name}.json")
                    cm_path = os.path.join(reports_dir, f"confusion_matrix_{model_name}.png")

                    model = model_build(model, x_train, y_train)
                    store_model(model, model_path)

                    y_pred = model.predict(x_test)

                    metrics, run_params = calculate_metrics(
                        y_test, y_pred, n_estimators, test_size, model_name
                    )

                    # metrics json
                    with open(metrics_path, "w") as file:
                        json.dump(
                            {"metrics": metrics, "params": run_params}, file, indent=4
                        )
                    mlflow.log_artifact(metrics_path)

                    # confusion matrix
                    cm = confusion_matrix(y_test, y_pred)
                    plt.figure(figsize=(5, 5))
                    sns.heatmap(cm, annot=True, fmt="d", cmap="Blues")
                    plt.xlabel("predicted value")
                    plt.ylabel("Actual value")
                    plt.title(f"Confusion Matrix - {model_name}")
                    plt.tight_layout()
                    plt.savefig(cm_path)
                    plt.close()
                    mlflow.log_artifact(cm_path)

                    # detect all-majority collapse
                    if y_pred.sum() == 0:
                        print(f"[WARN] {model_name} predicted ZERO positive samples "
                              f"— check confusion matrix {cm_path}")

                    # log model (cloudpickle avoids skops trusted-type issues)
                    mlflow.sklearn.log_model(
                        sk_model=model,
                        name=model_name,
                        serialization_format="cloudpickle",
                    )
                    mlflow.log_artifact(model_path)
                    mlflow.log_artifact(__file__)

                    mlflow.set_tag("author", "prasanth")
                    mlflow.set_tag("env", "all")

                    all_results[model_name] = metrics

            # ---------- pick the best by F1 ----------
            best_name = max(all_results, key=lambda k: all_results[k]["f1-score"])
            best_f1 = all_results[best_name]["f1-score"]
            print("\n=== Ranking by F1-score ===")
            for name, m in sorted(
                all_results.items(), key=lambda kv: kv[1]["f1-score"], reverse=True
            ):
                print(f"{name:22s} f1={m['f1-score']:.4f} "
                      f"acc={m['acc-score']:.4f} "
                      f"recall={m['recall-score']:.4f} "
                      f"prec={m['prec-score']:.4f}")

            mlflow.set_tag("best_model", best_name)
            mlflow.log_metric("best_f1_score", best_f1)

            best_summary = {
                "best_model": best_name,
                "best_f1_score": best_f1,
                "all_results": all_results,
            }
            summary_path = os.path.join(reports_dir, "best_model_summary.json")
            with open(summary_path, "w") as f:
                json.dump(best_summary, f, indent=4)
            mlflow.log_artifact(summary_path)

            print(f"\n>>> BEST MODEL: {best_name}  (F1={best_f1:.4f})")

    except Exception as e:
        print(f"Error in model mlflow experiment tracking: {e}")
        raise


if __name__ == "__main__":
    main()