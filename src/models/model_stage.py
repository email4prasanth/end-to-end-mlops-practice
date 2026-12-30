"""Manually assign one lifecycle alias or archive a selected model version."""
from pathlib import Path

import mlflow
import yaml


def connect_registry():
    import dagshub

    config = Path(__file__).resolve().parents[2] / "params_hp_mean.yaml"
    name = yaml.safe_load(config.read_text(encoding="utf-8"))["registered_model_name"]
    dagshub.init(repo_owner="email4prasanth", repo_name="end-to-end-mlops-practice", mlflow=True)
    return mlflow.MlflowClient(), name


ALIASES = ("candidate", "staging", "champion")
STATES = (*ALIASES, "archived")


def display_versions(client, name):
    results = client.search_model_versions(f"name='{name}'")
    versions = {}
    while True:
        for item in results:
            versions[str(item.version)] = client.get_model_version(name, item.version)
        if not results.token:
            break
        results = client.search_model_versions(f"name='{name}'", page_token=results.token)

    print(f"\n{name}   Version count: {len(versions)}")
    print(f"{'Version':<10}{'Algorithm':<24}{'Lifecycle':<26}Other aliases")
    for key in sorted(versions, key=int, reverse=True):
        info = versions[key]
        aliases = set(info.aliases or [])
        state = ", ".join(sorted(aliases.intersection(ALIASES)))
        if not state:
            state = "archived" if info.tags.get("status") == "archived" else "unassigned"
        other = ", ".join(sorted(aliases.difference(ALIASES))) or "-"
        print(f"{key:<10}{info.tags.get('model_type', '-'):<24}{state:<26}{other}")
    return versions


def move_version(client, name, version, target, versions):
    selected = versions[version]
    old = set(selected.aliases or []).intersection(ALIASES)
    previous = next((v for v in versions.values() if target in ALIASES
                     and target in (v.aliases or []) and str(v.version) != version), None)
    print(f"Set v{version} to {target}.")
    if old - {target}:
        print("Remove from this version:", ", ".join(sorted(old - {target})))
    if previous:
        print(f"This moves @{target} from v{previous.version}. That version stays registered.")
    if "champion" in old and target != "champion":
        print("Warning: predictions using @champion will stop until a new champion is assigned.")
    if input("Type yes to confirm: ").strip().lower() != "yes":
        print("Cancelled.")
        return

    # Check the alias owners again after the user has reviewed the change.
    current = client.get_registered_model(name).aliases or {}
    expected = {a: str(v.version) for v in versions.values()
                for a in (v.aliases or []) if a in ALIASES}
    if any(str(current.get(a)) != str(expected.get(a)) for a in ALIASES):
        print("Aliases changed during review. Run again to review the new versions.")
        return

    if target in ALIASES:
        client.set_registered_model_alias(name, target, version)
    for alias in old - {target}:
        client.delete_registered_model_alias(name, alias)
    client.set_model_version_tag(name, version, "status", target)
    if previous:
        remaining = (set(previous.aliases) & set(ALIASES)) - {target}
        client.set_model_version_tag(name, previous.version, "status",
                                     ", ".join(sorted(remaining)) or "unassigned")
    print(f"Updated v{version} to {target}.")


def main():
    client, name = connect_registry()
    versions = display_versions(client, name)
    if not versions:
        print("Run py -m src.models.model_registry to register a candidate first.")
        return
    version = input("Choose a version (Enter to quit): ").strip()
    if not version:
        return
    if version not in versions:
        raise SystemExit("Unknown model version.")
    for number, state in enumerate(STATES, 1):
        print(f"{number}. {state}")
    target = input("Choose a state by name or number: ").strip().lower()
    choices = {str(i): state for i, state in enumerate(STATES, 1)}
    target = choices.get(target, target)
    if target not in STATES:
        raise SystemExit("Unknown lifecycle state.")
    move_version(client, name, version, target, versions)
    display_versions(client, name)


if __name__ == "__main__":
    main()
