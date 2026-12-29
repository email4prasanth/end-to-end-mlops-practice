# mlflow_exp_dagshub\src\model.py
# data collection to model evaluation
# data collction
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split
import pickle
from sklearn.ensemble import GradientBoostingClassifier
import json
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score


from sklearn.metrics import confusion_matrix
from matplotlib import pyplot as plt
import seaborn as sns

def read_params(params_file_path:str) -> dict:
    try:
        with open(params_file_path) as file:
             params = yaml.safe_load(file)
        return params
    except Exception as e:
            print(f"Error in reading params:{e}")

def split_data(data: pd.DataFrame,test_size:float) -> tuple[pd.DataFrame, pd.DataFrame]:
    try:
       return train_test_split(data,test_size=test_size, random_state=22)
    except Exception as e:
            print(f"Error in spliting data:{e}")

def save_data(data:pd.DataFrame, path:str):
    try:
         data.to_csv(path)
    except Exception as e:
                print(f"Error in saving data:{e}")

def missing_mean_value(data: pd.DataFrame) -> pd.DataFrame:
    try:
        for column in data:
            mean_value = data[column].mean()
            if data[column].isnull().any():
                data.fillna({column:mean_value}, inplace=True)
        return data
            
    except Exception as e:
        print(f"Error in missing mean value:{e}")

def model_build(model, x_train: pd.DataFrame, y_train: pd.date_range):
    try:
        model.fit(x_train, y_train)
        return model
    except Exception as e:
        print(f"Error in model building with x,y and estimators: {e}")    
        raise    

def store_model(model: GradientBoostingClassifier, model_path:str):
    if model is None:
        raise ValueError("Refusing to save a None model")
    with open(model_path,"wb") as file:
        pickle.dump(model,file)

import mlflow
mlflow.set_tracking_uri("https://dagshub.com/email4prasanth/end-to-end-mlops-practice.mlflow")
mlflow.set_experiment("waterpotability_all_models_mean")
import dagshub
dagshub.init(repo_owner='email4prasanth', repo_name='end-to-end-mlops-practice', mlflow=True)


def calulate_metrics(y_test, y_pred,n_estimators,test_size, model_name):
        mertics =  {
            'f1-score' : f1_score(y_test, y_pred),
            'acc-score' : accuracy_score(y_test, y_pred),
            'recall-score': recall_score(y_test, y_pred), 
            'prec-score': precision_score(y_test, y_pred)
        }
        params = {
             'n_estimators': n_estimators,
             'test_size': test_size,
             'model_name': model_name,
        }
        for key, value in mertics.items():
            mlflow.log_metric(key, value)
        for key, value in params.items():
            mlflow.log_param(key, value)
        return mertics, params

# Classification Models
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from sklearn.neighbors import KNeighborsClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.ensemble import GradientBoostingClassifier

def main():
    data_file_path = r"data\water_potability.csv"
    params_file_path = "./params.yaml"
    raw_data_file_path = "./data/raw"
    processed_data_path = "./data/processed"
    params_data_path = "params.yaml"
    try:
        # load data
        data = pd.read_csv(data_file_path)
        params = read_params(params_file_path)
        test_size = params["data_collection"]["test_size"]
        train_data, test_data =  split_data(data,test_size)
        # create raw data path to store
        os.makedirs(raw_data_file_path,exist_ok=True)
        save_data(train_data, os.path.join(raw_data_file_path, "train_raw_data.csv"))
        save_data(test_data, os.path.join(raw_data_file_path, "test_raw_data.csv"))
        train_raw_data = pd.read_csv(os.path.join(raw_data_file_path, "train_raw_data.csv"))
        test_raw_data = pd.read_csv(os.path.join(raw_data_file_path, "test_raw_data.csv"))
        train_processed_data = missing_mean_value(train_raw_data)
        test_processed_data = missing_mean_value(test_raw_data)
        # create processed data path
        os.makedirs(processed_data_path,exist_ok=True)
        save_data(train_processed_data, os.path.join(processed_data_path,"train_processed_data.csv"))
        save_data(test_processed_data, os.path.join(processed_data_path,"test_processed_data.csv"))
        params = read_params(params_data_path)
        n_estimators = params["model_building"]["n_estimators"]
        train_processed_data_path = r"./data/processed/train_processed_data.csv" # path
        train_processed_data = pd.read_csv(train_processed_data_path)
        x_train = train_processed_data.iloc[:,0:-1].values
        y_train = train_processed_data.iloc[:,-1].values

        # Models Dictionary
        models = {
        "logistic_regression": LogisticRegression(max_iter=1000),
        "decision_tree":       DecisionTreeClassifier(random_state=22),
        "random_forest":       RandomForestClassifier(n_estimators=n_estimators, random_state=22),
        "svm":                 SVC(),
        "knn":                 KNeighborsClassifier(),
        "naive_bayes":         GaussianNB(),
        "gradientboost":       GradientBoostingClassifier(n_estimators=n_estimators, random_state=22),
    }

        with mlflow.start_run(run_name="water potability models experiment"):
            # Iterative over each model
            for model_name, model in models.items():
                with mlflow.start_run(run_name=model_name, nested=True):
                    mlflow.log_param("model_name", model_name)
                    mlflow.set_tag("model_name", model_name)

                    model_path   = os.path.join("model",   f"model_{model_name}.pkl")
                    metrics_path = os.path.join("reports", f"metrics_{model_name}.json")
                    cm_path      = os.path.join("reports", f"confusion_matrix_{model_name}.png")

                    model = model_build(model,x_train, y_train)
                    store_model(model, model_path)

                    test_model_data_path = r"./data/processed/test_processed_data.csv"
                    test_model_data = pd.read_csv(test_model_data_path)
                    x_test = test_model_data.iloc[:,0:-1].values
                    y_test = test_model_data.iloc[:,-1].values
                    # y_pred = pickle.load(open(model_path, "rb")).predict(x_test)
                    y_pred = model.predict(x_test)

                    # store the metrics
                    metrics,params = calulate_metrics(y_test, y_pred, n_estimators,test_size,model_name)

                    # write per-model metrics file so they don't overwrite each other
                    with open(metrics_path, "w") as file: 
                        json.dump({"metrics": metrics, "params": params}, file, indent=4)
                    mlflow.log_artifact(metrics_path)          # ← required for DagsHub 

                    # Store cf
                    cm = confusion_matrix(y_test, y_pred)
                    plt.figure(figsize=(5,5))
                    sns.heatmap(cm,annot=True)
                    plt.xlabel("predicted value")
                    plt.ylabel("Actual value")
                    plt.title(f"Confusion Matrix - {model_name}")
                    plt.savefig(cm_path)
                    plt.close()
                    mlflow.log_artifact(cm_path) 

                    # store model
                    mlflow.sklearn.log_model(
                        sk_model=model,
                        name=model_name,
                        # skops_trusted_types=["sklearn.tree._tree.Tree"]
                        serialization_format="cloudpickle"
                    )
                    mlflow.log_artifact(model_path)

                    mlflow.log_artifact(__file__)
                    # store dataset
                    train_df = mlflow.data.from_pandas(train_processed_data)
                    test_df = mlflow.data.from_pandas(test_processed_data)
                    mlflow.log_input(train_df)
                    mlflow.log_input(test_df)

                    mlflow.set_tag("author", "prasanth")
                    mlflow.set_tag("env","all")
            print( "All models executed")   
    except Exception as e:
        print(f"Error in model mlflow experiment tracking:{e}")

if __name__ == "__main__":
    main()