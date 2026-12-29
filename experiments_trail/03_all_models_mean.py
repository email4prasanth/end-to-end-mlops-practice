# dvc_exp_tracking_1\src\model.py
# data collection to model evaluation
import numpy as np
import pandas as pd
import os
import yaml
from sklearn.model_selection import train_test_split
import pickle
from sklearn.ensemble import RandomForestClassifier
import json
from sklearn.metrics import f1_score, accuracy_score, recall_score, precision_score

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
                data.fillna({column:mean_value})
        return data
            
    except Exception as e:
        print(f"Error in missing mean value:{e}")

def model_build(x_train: pd.DataFrame, y_train: pd.date_range, n_estimators:int) -> RandomForestClassifier:
    try:
        clf = RandomForestClassifier(n_estimators)
        clf.fit(x_train, y_train)
        return clf
    except Exception as e:
        print(f"Error in model building with x,y and estimators: {e}")        

def store_model(model: RandomForestClassifier, model_path:str):
    if model is None:
        raise ValueError("Refusing to save a None model")
    with open(model_path,"wb") as file:
        pickle.dump(model,file)

from dvclive import Live
def calulate_metrics(y_test, y_pred,n_estimators):
    with Live(save_dvc_exp=True) as live:
        mertics =  {
            'f1-score' : f1_score(y_test, y_pred),
            'acc-score' : accuracy_score(y_test, y_pred),
            'recall-score': recall_score(y_test, y_pred), 
            'prec-score': precision_score(y_test, y_pred),
            'n_estimators': n_estimators
        }
        for key, value in mertics.items():
             live.log_metric(key, value)
    return mertics

def main():
    data_file_path = r"data\water_potability.csv"
    params_file_path = "./params.yaml"
    raw_data_file_path = "./data/raw"
    processed_data_path = "./data/processed"
    params_data_path = "params.yaml"
    model_path = "model.pkl"
    metrics_path = "metrics.json"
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
        model = model_build(x_train, y_train, n_estimators)
        store_model(model, model_path)
        test_model_data_path = r"./data/processed/test_processed_data.csv"
        test_model_data = pd.read_csv(test_model_data_path)
        x_test = test_model_data.iloc[:,0:-1].values
        y_test = test_model_data.iloc[:,-1].values
        y_pred = pickle.load(open(model_path, "rb")).predict(x_test)
        
        # store the metrics
        mertics = calulate_metrics(y_test, y_pred, n_estimators)
        with open(metrics_path, "w") as file: 
            json.dump(mertics, file, indent=4)

    except Exception as e:
        print(f"Error in model dvc experiment tracking:{e}")

if __name__ == "__main__":
    main()