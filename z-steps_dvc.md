- 
```sh
dvc stage add --force `
-n data-collection `
-d .\src\data\data_collection.py `
-o .\data\raw\ `
py .\src\data\data_collection.py 
```
- update src\data\data_preprocessing.py with src.data.data_collection
```sh
 dvc stage add --force `
-n data-preprocessing `
-d .\data\raw\ `
-d .\src\data\data_preprocessing.py `
-o .\data\processed\ `
py -m src.data.data_preprocessing   
```
- update src\models\model_building.py with src.data.data_preprocessing
```sh
dvc stage add --force `
-n model-building `
-d .\src\models\model_building.py `
-d .\src\data\data_collection.py `
-d .\src\data\data_preprocessing.py `
-d .\data\processed\train_processed_data.csv `
-d .\params_hp_mean.yaml `
-o .\model\best_model_before_tuning.pkl `
-o .\model\best_model_after_tuning.pkl `
-o .\reports\experiment_info.json `
py -m src.models.model_building
```
- update src\models\model_evalution.py with src.models.model_building 
```sh
dvc stage add --force `
-n model-evalution `
-d .\src\models\model_evalution.py `
-d .\model\best_model_before_tuning.pkl `
-d .\model\best_model_after_tuning.pkl `
-d .\data\processed\train_processed_data.csv `
-d .\data\processed\test_processed_data.csv `
-d .\reports\experiment_info.json `
-o .\reports\baseline_confusion_matrix.png `
-o .\reports\tuned_confusion_matrix.png `
-o .\reports\model_info.json `
--metrics .\reports\metrics.json `
py -m src.models.model_evalution
```
- update src\models\model_registry.py
```sh
```
6. src\models\model_stage.py so that it should allign with experiments_trail\08_best_model_hp_all_comb_mod_reg.py
7. src\models\model_predict.py