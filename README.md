# Wine Quality Prediction with MLflow and DVC

A small experiment-tracking demo. A Random Forest regressor predicts wine quality from a CSV of wine measurements, and every run logs its parameters and metrics to MLflow. The dataset is versioned with DVC.

![Python](https://img.shields.io/badge/Python-3776AB?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![MLflow](https://img.shields.io/badge/MLflow-0194E2?logo=mlflow&logoColor=white)
![DVC](https://img.shields.io/badge/DVC-945DD6?logo=dvc&logoColor=white)

## What it does

`train.py`:
1. loads `data/wine_sample.csv` and checks that the target column (`quality` by default) exists,
2. splits the data (default 80/20, seed 42),
3. trains a `RandomForestRegressor` (default 50 trees, max depth 5),
4. logs parameters (`n_estimators`, `max_depth`, `test_size`, `random_state`, row counts) and metrics (`mse`, `rmse`, `r2`) to MLflow. The trained model itself is not saved or logged by the script.

`utils.py` holds the CSV loader and the feature/target split.

## Run it

```bash
pip install -r requirements.txt
mlflow server --port 7006                 # optional: local tracking server
export MLFLOW_TRACKING_URI=http://localhost:7006   # this is also the default
python train.py --n-estimators 100 --max-depth 8 --run my-run
```

Options: `--csv`, `--target`, `--experiment`, `--run`, `--n-estimators`, `--max-depth`, `--test-size`, `--random-state`.

### Data

The dataset is tracked by DVC (`data/wine_sample.csv.dvc`) and is not stored in git. It is a very small sample file (212 bytes). Pull it with `dvc pull` if a DVC remote is configured, or place your own CSV with a `quality` column at `data/wine_sample.csv`.

## Limitations

- No results are published here, because the sample dataset is tiny and metrics from it are not meaningful. Run the script to see the metrics in the MLflow UI.
- There is no DVC remote configured in the repository, so `dvc pull` will not work until you add one.
