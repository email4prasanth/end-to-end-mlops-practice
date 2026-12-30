### The outcome is to Register the model and change the state from candidate -> staging -> champion -> archive
1. In local Create model in the local with data collection, data preprocessing, model building, model evaluation in a single py file.
2. Fill the missing values wiht **mean**, Use dagshub to track the experiments with all models (RF, KNN, SVC, DT..)
3. Fill the missing values wiht **median**, Use dagshub to track the experiments with all models (RF, KNN, SVC, DT..)
4. Apply hyper parameter tunning with the selected model (RF) to get the best_model
5. Get all the combination of hyper parameter tunning
6. use cookie cutter to place data collection, data preprocessing, model building, model evaluation with all combination
7. Now all model registry to register the model and stages.
Water Potability Dataset
          ↓
Train-Test Split
          ↓
Mean Imputation
          ↓
Train 7 Different Algorithms
          ↓
Evaluate and Compare F1 Scores
          ↓
Select Best Algorithm
          ↓
Hyperparameter Tuning ONLY for Best Algorithm
          ↓
5-Fold Cross Validation
          ↓
Log All Hyperparameter Combinations
          ↓
Select Best Hyperparameters
          ↓
Evaluate Final Tuned Model
          ↓
Save Model and Log to MLflow