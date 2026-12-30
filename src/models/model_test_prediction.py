"""Predict the reference sample using the current champion from experiment 08."""
import mlflow
import pandas as pd
from mlflow.exceptions import MlflowException

if __package__:
    from .model_stage import connect_registry
else:
    from model_stage import connect_registry


def sample_data():
    return pd.DataFrame([{
        "ph": 7.0,
        "Hardness": 204.890455,
        "Solids": 20791.318981,
        "Chloramines": 7.300212,
        "Sulfate": 368.516441,
        "Conductivity": 564.308654,
        "Organic_carbon": 10.379783,
        "Trihalomethanes": 86.99097,
        "Turbidity": 2.963135,
    }])


def main():
    client, name = connect_registry()
    try:
        version = client.get_registered_model(name).aliases.get("champion")
    except MlflowException as exc:
        if exc.error_code != "RESOURCE_DOES_NOT_EXIST":
            raise
        version = None
    if version is None:
        raise SystemExit(
            f"No champion found for {name}. Check registration in src.models.model_registry "
            "and assign champion with py -m src.models.model_stage."
        ) from None

    # Pin the resolved version so the printed version matches the prediction.
    uri = f"models:/{name}/{version}"
    model = mlflow.pyfunc.load_model(uri)
    prediction = model.predict(sample_data())[0]
    print(f"Champion: {uri}")
    label = {0: "Not potable", 1: "Potable"}[prediction]
    print(f"Predicted Potability: {prediction} ({label})")


if __name__ == "__main__":
    main()

