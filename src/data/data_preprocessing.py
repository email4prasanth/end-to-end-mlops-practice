"""Prepare numeric splits and define experiment 08's fold-safe preprocessing."""
import pandas as pd
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

if __package__:
    from .data_collection import ROOT, save_data
else:
    from data_collection import ROOT, save_data

TARGET = "Potability"


def impute_with_train_mean() -> SimpleImputer:
    return SimpleImputer(strategy="mean")


def preprocessing_steps(model_name: str) -> list:
    """Place these steps before the classifier in the cross-validation pipeline."""
    steps = [("imputer", impute_with_train_mean())]
    if model_name in {"logistic_regression", "svm", "knn"}:
        steps.append(("scaler", StandardScaler()))
    return steps


def prepare_data(data: pd.DataFrame) -> pd.DataFrame:
    if TARGET not in data or not data[TARGET].isin([0, 1]).all():
        raise ValueError("Potability must be present and contain only 0 or 1.")
    # Keep missing features until each training fold fits its own imputer.
    features = data.drop(columns=TARGET).apply(pd.to_numeric, errors="raise")
    return features.assign(Potability=data[TARGET])


def main(root=ROOT):
    raw = root / "data" / "raw"
    processed = root / "data" / "processed"
    train = prepare_data(pd.read_csv(raw / "train_raw_data.csv"))
    test = prepare_data(pd.read_csv(raw / "test_raw_data.csv"))
    if set(train.columns) != set(test.columns):
        raise ValueError("Training and test columns must match.")
    save_data(train, processed / "train_processed_data.csv")
    save_data(test[train.columns], processed / "test_processed_data.csv")


if __name__ == "__main__":
    main()
