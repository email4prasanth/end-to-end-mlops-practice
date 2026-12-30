"""Select and tune a classifier using only the processed training split."""
import json
import pickle
import sys
from pathlib import Path

import mlflow
import pandas as pd
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GridSearchCV, StratifiedKFold, cross_val_score
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))

from src.data.data_collection import CONFIG, ROOT, read_params
from src.data.data_preprocessing import TARGET, preprocessing_steps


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
    return {
        name: Pipeline([*preprocessing_steps(name), ("clf", classifier)])
        for name, classifier in classifiers.items()
    }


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


def main(root=ROOT):
    config = read_params(CONFIG)
    seed = config["random_state"]
    train = pd.read_csv(root / "data/processed/train_processed_data.csv", float_precision="round_trip")
    x, y = train.drop(columns=TARGET), train[TARGET]
    cv = StratifiedKFold(config["cv"], shuffle=True, random_state=seed)
    models = build_models(seed)

    with mlflow.start_run(run_name="Best_model_hp_mean_registry") as run:
        mlflow.log_params({k: v for k, v in config.items() if k != "grids"})
        mlflow.log_param("imputation", "mean")
        mlflow.log_artifact(__file__)
        mlflow.log_artifact(str(CONFIG))
        mlflow.log_input(mlflow.data.from_pandas(train, targets=TARGET), context="training")

        winner, scores = select_model(models, x, y, cv)
        baseline = model_build(models[winner], x, y)
        tuned, params, best_score = hyper_para_folds(
            winner, baseline, config["grids"][winner], x, y, cv
        )
        mlflow.log_param("winner", winner)
        mlflow.log_metrics({"baseline_cv_f1": scores[winner], "tuned_cv_f1": best_score})
        store_model(baseline, root / "model/best_model_before_tuning.pkl")
        store_model(tuned, root / "model/best_model_after_tuning.pkl")

        # Evaluation can resume this exact parent run without searching for the latest run.
        metadata = {
            "experiment_id": run.info.experiment_id,
            "run_id": run.info.run_id,
            "winner": winner,
            "baseline_cv_f1": scores,
            "best_params": params,
            "tuned_cv_f1": best_score,
        }
        report = root / "reports/experiment_info.json"
        report.parent.mkdir(parents=True, exist_ok=True)
        report.write_text(json.dumps(metadata, indent=2), encoding="utf-8")
        print(f"Winner: {winner}, tuned CV F1: {best_score:.4f}, parameters: {params}")
        return metadata


if __name__ == "__main__":
    import dagshub

    dagshub.init(repo_owner="email4prasanth", repo_name="end-to-end-mlops-practice", mlflow=True)
    mlflow.set_experiment("waterpotability_best_model_hp_mean_registry")
    main()
