"""Evaluate both saved pipelines and log the tuned model to the training run."""
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
import pandas as pd
from mlflow.models import infer_signature
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score,
)

ROOT = Path(__file__).resolve().parents[2]
TARGET = "Potability"


def load_model(path):
    with path.open("rb") as file:
        return pickle.load(file)


def calculate_metrics(model, x, y, stage, reports):
    pred = model.predict(x)
    metrics = {
        "accuracy": accuracy_score(y, pred),
        "precision": precision_score(y, pred, zero_division=0),
        "recall": recall_score(y, pred, zero_division=0),
        "f1": f1_score(y, pred, zero_division=0),
    }
    mlflow.log_metrics({f"{stage}_test_{k}": v for k, v in metrics.items()})
    display = ConfusionMatrixDisplay.from_predictions(y, pred, cmap="Blues")
    display.ax_.set_title(stage)
    display.figure_.savefig(reports / f"{stage}_confusion_matrix.png")
    plt.close(display.figure_)
    return metrics


def log_tuned_model(tuned, winner, x_train):
    return mlflow.sklearn.log_model(
        tuned,
        name=f"tuned_{winner}",
        signature=infer_signature(x_train, tuned.predict(x_train)),
        input_example=x_train.head(5),
        serialization_format="cloudpickle",
    )


def main(root=ROOT):
    reports = root / "reports"
    info = json.loads((reports / "experiment_info.json").read_text(encoding="utf-8"))
    processed = root / "data" / "processed"
    train = pd.read_csv(processed / "train_processed_data.csv", float_precision="round_trip")
    test = pd.read_csv(processed / "test_processed_data.csv", float_precision="round_trip")
    x_train = train.drop(columns=TARGET)
    x_test, y_test = test.drop(columns=TARGET), test[TARGET]
    baseline = load_model(root / "model/best_model_before_tuning.pkl")
    tuned = load_model(root / "model/best_model_after_tuning.pkl")

    with mlflow.start_run(run_id=info["run_id"]):
        mlflow.log_artifact(__file__)
        mlflow.log_input(mlflow.data.from_pandas(test, targets=TARGET), context="testing")
        summary = {key: info[key] for key in (
            "winner", "baseline_cv_f1", "best_params", "tuned_cv_f1"
        )}
        for stage, model in [("baseline", baseline), ("tuned", tuned)]:
            summary[stage] = calculate_metrics(model, x_test, y_test, stage, reports)
            mlflow.log_artifact(str(reports / f"{stage}_confusion_matrix.png"))

        summary["test_f1_change"] = summary["tuned"]["f1"] - summary["baseline"]["f1"]
        mlflow.log_metric("test_f1_change", summary["test_f1_change"])
        metrics_path = reports / "metrics.json"
        metrics_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")
        mlflow.log_artifact(str(metrics_path))

        # Leave the training stage's DVC output unchanged for reproducible reruns.
        logged = log_tuned_model(tuned, info["winner"], x_train)
        metadata = {**info, "model_uri": logged.model_uri, "model_id": logged.model_id}
        (reports / "model_info.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(json.dumps(summary, indent=2))
        return summary


if __name__ == "__main__":
    import dagshub

    dagshub.init(repo_owner="email4prasanth", repo_name="end-to-end-mlops-practice", mlflow=True)
    main()
