"""Register the evaluated model as candidate. All promotions remain manual."""
import json
from pathlib import Path

import mlflow
import yaml

ROOT = Path(__file__).resolve().parents[2]


def register_candidate(client, model_name, info):
    """Use the exact logged model from evaluation, even if newer runs exist."""
    version = mlflow.register_model(
        model_uri=info["model_uri"],
        name=model_name,
        tags={
            "model_type": info["winner"],
            "source_run_id": info["run_id"],
            "initial_status": "candidate",
        },
    )
    print(f"Registered {version.name} version {version.version} from {info['model_uri']}")
    client.set_registered_model_alias(version.name, "candidate", version.version)
    client.set_tag(info["run_id"], "registered_model_version", str(version.version))
    return version


def display_versions(client, model_name):
    versions = client.search_model_versions(f"name='{model_name}'")
    print(f"Registered versions of {model_name}")
    for item in sorted(versions, key=lambda v: int(v.version), reverse=True):
        info = client.get_model_version(item.name, item.version)
        aliases = ", ".join(info.aliases or []) or "-"
        print(f"v{info.version}  {info.tags.get('model_type', '-')}  aliases={aliases}  "
              f"status={info.tags.get('status', '-')}")


def main(root=ROOT):
    config = yaml.safe_load((root / "params_hp_mean.yaml").read_text(encoding="utf-8"))
    reports = root / "reports"
    info = json.loads((reports / "model_info.json").read_text(encoding="utf-8"))
    client = mlflow.MlflowClient()
    version = register_candidate(client, config["registered_model_name"], info)
    receipt = {
        "model_name": version.name,
        "model_version": str(version.version),
        "model_uri": info["model_uri"],
        "model_id": info["model_id"],
        "run_id": info["run_id"],
        "winner": info["winner"],
        "initial_status": "candidate",
    }
    (reports / "registered_model_info.json").write_text(
        json.dumps(receipt, indent=2), encoding="utf-8"
    )
    display_versions(client, version.name)
    return version


if __name__ == "__main__":
    import dagshub

    dagshub.init(repo_owner="email4prasanth", repo_name="end-to-end-mlops-practice", mlflow=True)
    main()
