"""Shared registry configuration for experiments 09 and 10."""
from pathlib import Path

import mlflow
import yaml


def connect_registry():
    import dagshub

    config = Path(__file__).resolve().parents[1] / "params_hp_mean.yaml"
    name = yaml.safe_load(config.read_text())["registered_model_name"]
    dagshub.init(repo_owner="email4prasanth", repo_name="end-to-end-mlops-practice", mlflow=True)
    return mlflow.MlflowClient(), name
