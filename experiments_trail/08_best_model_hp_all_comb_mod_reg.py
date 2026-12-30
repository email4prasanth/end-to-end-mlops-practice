"""Train and register the tuned winner as candidate. Promotion and archival are manual."""
import json
import pickle
from pathlib import Path

import matplotlib.pyplot as plt
import mlflow
import mlflow.sklearn
from mlflow.models import infer_signature
import pandas as pd
import yaml
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    ConfusionMatrixDisplay, accuracy_score, f1_score, precision_score, recall_score,
)
from sklearn.model_selection import (
    GridSearchCV, StratifiedKFold, cross_val_score, train_test_split,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "params_hp_mean.yaml"


def read_params(params_file_path) -> dict:
    return yaml.safe_load(Path(params_file_path).read_text())

def split_data(data: pd.DataFrame, test_size: float, random_state: int = 22):
    return train_test_split(
        data, test_size=test_size, random_state=random_state, stratify=data["Potability"]
    )


def save_data(data: pd.DataFrame, path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)


def impute_with_train_mean() -> SimpleImputer:
    """Let the pipeline learn means from each fold's training rows only."""
    return SimpleImputer(strategy="mean")


def model_build(model, x_train, y_train):
    return model.fit(x_train, y_train)


def store_model(model, model_path):
    model_path = Path(model_path)
    model_path.parent.mkdir(parents=True, exist_ok=True)
    with model_path.open("wb") as file:
        pickle.dump(model, file)


def build_models(seed):
    classifiers = {
        "logistic_regression": LogisticRegression(max_iter=1000, random_state=seed),
        "decision_tree": DecisionTreeClassifier(random_state=seed),
        "random_forest": RandomForestClassifier(random_state=seed),
        "svm": SVC(),
        "knn": KNeighborsClassifier(),
        "naive_bayes": GaussianNB(),
        "gradientboost": GradientBoostingClassifier(random_state=seed),
    }
    models = {}
    for name, classifier in classifiers.items():
        steps = [("imputer", impute_with_train_mean())]
        if name in {"logistic_regression", "svm", "knn"}:
            steps.append(("scaler", StandardScaler()))
        models[name] = Pipeline([*steps, ("clf", classifier)])
    return models


def select_model(models, x, y, cv):
    scores = {}
    with mlflow.start_run(run_name="Algorithm_Selection", nested=True):
        for name, model in models.items():
            with mlflow.start_run(run_name=name, nested=True):
                folds = cross_val_score(model, x, y, cv=cv, scoring="f1", error_score="raise")
                scores[name] = float(folds.mean())
                mlflow.log_params(model["clf"].get_params())
                mlflow.log_metrics({"cv_f1": scores[name], "cv_std": float(folds.std())})
                print(f"{name:22} CV F1 = {scores[name]:.4f}", flush=True)
        winner = max(scores, key=scores.get)
        mlflow.log_param("winner", winner)
    return winner, scores


def hyper_para_folds(name, model, grid, x, y, cv):
    with mlflow.start_run(run_name=f"Hyperparameter_Tuning_{name}", nested=True):
        search = GridSearchCV(
            model, {f"clf__{k}": v for k, v in grid.items()},
            scoring="f1", cv=cv, error_score="raise", n_jobs=2,
        )
        model_build(search, x, y)
        results = search.cv_results_
        for i, params in enumerate(results["params"]):
            with mlflow.start_run(run_name=f"Combination_{i+1}", nested=True):
                mlflow.log_params({k.removeprefix("clf__"): v for k, v in params.items()})
                mlflow.log_metrics({
                    "cv_f1": results["mean_test_score"][i],
                    "cv_std": results["std_test_score"][i],
                    "rank": results["rank_test_score"][i],
                })
        best = {k.removeprefix("clf__"): v for k, v in search.best_params_.items()}
        mlflow.log_params(best)
        mlflow.log_metric("best_cv_f1", search.best_score_)
        return search.best_estimator_, best, float(search.best_score_)


def calulate_metrics(model, x, y, stage, reports):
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


def register_candidate(model_info, model_name, winner, run_id):
    """Register this run's exact model and move only the candidate alias."""
    client = mlflow.MlflowClient()
    version = mlflow.register_model(
        model_uri=model_info.model_uri,
        name=model_name,
        tags={"model_type": winner, "source_run_id": run_id, "initial_status": "candidate"},
    )
    print(f"Registered {version.name} version {version.version} from {model_info.model_uri}")
    client.set_registered_model_alias(version.name, "candidate", version.version)
    return version


def display_versions(model_name):
    client = mlflow.MlflowClient()
    versions = client.search_model_versions(f"name='{model_name}'")
    print(f"Registered versions of {model_name}")
    for item in sorted(versions, key=lambda v: int(v.version), reverse=True):
        # Fetch current aliases separately because search may omit them.
        info = client.get_model_version(item.name, item.version)
        aliases = ", ".join(info.aliases or []) or "-"
        print(f"v{info.version}  {info.tags.get('model_type', '-')}  aliases={aliases}  "
              f"status={info.tags.get('status', '-')}")


def main(output=ROOT):
    config = read_params(CONFIG)
    model_name = config["registered_model_name"]
    seed = config["random_state"]
    data = pd.read_csv(ROOT / "data" / "water_potability.csv")
    train, test = split_data(data, config["test_size"], seed)
    split_dir = output / "data" / "raw" / "08_hp_mean"
    save_data(train, split_dir / "train_raw_data.csv")
    save_data(test, split_dir / "test_raw_data.csv")
    x, y = train.drop(columns="Potability"), train["Potability"]
    cv = StratifiedKFold(config["cv"], shuffle=True, random_state=seed)
    models = build_models(seed)
    reports = output / "reports" / "08_hp_mean"
    reports.mkdir(parents=True, exist_ok=True)
    model_path = output / "model" / "08_best_model_hp_mean.pkl"

    with mlflow.start_run(run_name="Best_model_hp_mean_registry") as run:
        mlflow.log_params({k: v for k, v in config.items() if k != "grids"})
        mlflow.log_param("imputation", "mean")
        mlflow.log_artifact(__file__)
        mlflow.log_artifact(str(CONFIG))
        for context, frame in [("training", train), ("testing", test)]:
            mlflow.log_input(mlflow.data.from_pandas(frame, targets="Potability"), context=context)

        winner, scores = select_model(models, x, y, cv)
        baseline = model_build(models[winner], x, y)
        tuned, params, best_score = hyper_para_folds(
            winner, baseline, config["grids"][winner], x, y, cv
        )
        # Both choices are fixed before looking at the holdout.
        summary = {"winner": winner, "baseline_cv_f1": scores,
                   "best_params": params, "tuned_cv_f1": best_score}
        for stage, model in [("baseline", baseline), ("tuned", tuned)]:
            summary[stage] = calulate_metrics(
                model, test.drop(columns="Potability"), test["Potability"], stage, reports
            )
        summary["test_f1_change"] = summary["tuned"]["f1"] - summary["baseline"]["f1"]
        report = json.dumps(summary, indent=2)
        print(report, flush=True)
        (reports / "summary.json").write_text(report)
        mlflow.log_artifacts(str(reports))
        mlflow.log_param("winner", winner)
        mlflow.log_metrics({"baseline_cv_f1": scores[winner], "tuned_cv_f1": best_score,
                            "test_f1_change": summary["test_f1_change"]})
        store_model(tuned, model_path)
        signature = infer_signature(x, tuned.predict(x))
        model_info = mlflow.sklearn.log_model(
            tuned,
            name=f"tuned_{winner}",
            signature=signature,
            input_example=x.head(5),
            serialization_format="cloudpickle",
        )
        version = register_candidate(model_info, model_name, winner, run.info.run_id)
        mlflow.set_tag("registered_model_version", version.version)
        display_versions(version.name)
        return version


if __name__ == "__main__":
    import dagshub

    dagshub.init(repo_owner="email4prasanth", repo_name="end-to-end-mlops-practice", mlflow=True)
    mlflow.set_experiment("waterpotability_best_model_hp_mean_registry")
    main()
