import os
import json
import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost
from mlflow.models import infer_signature
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
)


def train_xgboost(
    train_path: str,
    output_model_path: str = "/opt/airflow/dags/data/xgb_model.json",
    output_metrics_path: str = "/opt/airflow/dags/data/xgb_metrics.json",
    label_col: str = "isFraud",
    test_size: float = 0.2,
    n_iter: int = 30,
    cv_splits: int = 3,
    random_state: int = 42,
    scale_pos_weight: float = None,
    mlflow_tracking_uri: str = None,
    mlflow_experiment: str = "fraud_detection",
    mlflow_run_name: str = None,
) -> tuple:
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(mlflow_experiment)
    mlflow.xgboost.autolog(log_models=False, log_input_examples=False)

    df = pd.read_csv(train_path)
    if label_col not in df.columns:
        raise ValueError(f"нет колонки {label_col}")

    # выкидываем таргет и ненужные поля
    drop = [c for c in [label_col, "calculation_dt"] if c in df.columns]
    X = df.drop(columns=drop)
    y = df[label_col].astype(int)

    # на всякий случай убираем нечисловые колонки
    bad = X.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
    if bad:
        print(f"drop non-numeric: {bad}")
        X = X.drop(columns=bad)

    print(f"X={X.shape}, fraud rate={y.mean():.4f}")

    # последние 20% по порядку идут в валидацию
    split = int(len(X) * (1 - test_size))
    X_tr, X_val = X.iloc[:split], X.iloc[split:]
    y_tr, y_val = y.iloc[:split], y.iloc[split:]

    if len(X_val) == 0 or y_val.nunique() < 2:
        raise ValueError("в валидации меньше двух классов")

    if scale_pos_weight is None:
        n_pos = y_tr.sum()
        scale_pos_weight = (len(y_tr) - n_pos) / max(n_pos, 1)
        print(f"scale_pos_weight={scale_pos_weight:.2f}")

    # из этих параметров далее рандомно будут выбирать лучшая комбинация
    param_dist = {
        "n_estimators": [200, 300, 500, 700],
        "max_depth": [3, 4, 5, 6, 8],
        "learning_rate": [0.01, 0.03, 0.05, 0.1],
        "subsample": [0.6, 0.7, 0.8, 1.0],
        "colsample_bytree": [0.6, 0.7, 0.8, 1.0],
        "min_child_weight": [1, 3, 5, 10],
        "gamma": [0, 0.1, 0.3, 0.5],
        "reg_alpha": [0, 0.1, 1.0],
        "reg_lambda": [1.0, 2.0, 5.0],
    }

    base_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=random_state,
        n_jobs=-1,
    )

    run_name = mlflow_run_name or f"xgb_train_{random_state}"
    with mlflow.start_run(run_name=run_name) as run:
        search = RandomizedSearchCV(
            base_model,
            param_dist,
            n_iter=n_iter,
            scoring="average_precision",
            cv=TimeSeriesSplit(n_splits=cv_splits),
            random_state=random_state,
            n_jobs=-1,
            verbose=1,
            refit=True,
        )
        search.fit(X_tr, y_tr)

        best_model = search.best_estimator_
        val_proba = best_model.predict_proba(X_val)[:, 1]
        val_pred = (val_proba >= 0.5).astype(int)

        # считаем метрики
        metrics = {
            "best_params": search.best_params_,
            "cv_pr_auc": float(search.best_score_),
            "val_roc_auc": float(roc_auc_score(y_val, val_proba)),
            "val_pr_auc": float(average_precision_score(y_val, val_proba)),
            "val_f1": float(f1_score(y_val, val_pred)),
            "val_precision": float(precision_score(y_val, val_pred)),
            "val_recall": float(recall_score(y_val, val_pred)),
            "train_rows": int(len(X_tr)),
            "val_rows": int(len(X_val)),
            "fraud_rate_train": float(y_tr.mean()),
            "fraud_rate_val": float(y_val.mean()),
            "scale_pos_weight": float(scale_pos_weight),
        }
        print(json.dumps(metrics, indent=2))
        print(classification_report(y_val, val_pred, digits=4))

        # сохраняем метрики и параметры в mlflow
        mlflow.log_metrics({
            "cv_pr_auc": metrics["cv_pr_auc"],
            "val_roc_auc": metrics["val_roc_auc"],
            "val_pr_auc": metrics["val_pr_auc"],
            "val_f1": metrics["val_f1"],
            "val_precision": metrics["val_precision"],
            "val_recall": metrics["val_recall"],
        })
        mlflow.log_params(search.best_params_)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)
        mlflow.log_param("test_size", test_size)
        mlflow.log_param("n_iter", n_iter)
        mlflow.log_param("cv_splits", cv_splits)

        # модель с сигнатурой
        signature = infer_signature(X_val, val_proba)
        mlflow.xgboost.log_model(
            best_model,
            artifact_path="xgb_model",
            signature=signature,
            input_example=X_val.iloc[:1],
        )

        # дополнительно локально тоже сохраняем
        os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
        best_model.save_model(output_model_path)

        with open(output_metrics_path, "w") as f:
            json.dump(metrics, f, indent=2)

        features_path = output_metrics_path.replace("metrics", "features")
        with open(features_path, "w") as f:
            json.dump(list(X.columns), f)

        print(f"run_id={run.info.run_id}")
        print(f"model={output_model_path}")
        print(f"metrics={output_metrics_path}")
        print(f"features={features_path}")

    return best_model, metrics