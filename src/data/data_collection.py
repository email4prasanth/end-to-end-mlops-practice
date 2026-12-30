"""Create the same stratified raw data split as experiment 08."""
from pathlib import Path

import pandas as pd
import yaml
from sklearn.model_selection import train_test_split

ROOT = Path(__file__).resolve().parents[2]
CONFIG = ROOT / "params_hp_mean.yaml"


def read_params(params_file_path: Path) -> dict:
    return yaml.safe_load(Path(params_file_path).read_text(encoding="utf-8"))


def split_data(data: pd.DataFrame, test_size: float, random_state: int = 22):
    return train_test_split(
        data, test_size=test_size, random_state=random_state, stratify=data["Potability"]
    )


def save_data(data: pd.DataFrame, path: Path):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    data.to_csv(path, index=False)


def main(output=ROOT):
    config = read_params(CONFIG)
    data = pd.read_csv(ROOT / "data" / "water_potability.csv")
    train, test = split_data(data, config["test_size"], config["random_state"])
    split_dir = output / "data" / "raw"
    save_data(train, split_dir / "train_raw_data.csv")
    save_data(test, split_dir / "test_raw_data.csv")


if __name__ == "__main__":
    main()
