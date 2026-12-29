import mlflow

mlflow.set_tracking_uri("https://dagshub.com/email4prasanth/end-to-end-mlops-practice.mlflow")

import dagshub
dagshub.init(repo_owner='email4prasanth', repo_name='end-to-end-mlops-practice', mlflow=True)

import mlflow
with mlflow.start_run():
  mlflow.log_param('parameter name', 'value')
  mlflow.log_metric('metric name', 1)