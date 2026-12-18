import os
import json
import hashlib
import pandas as pd
import numpy as np
import xgboost as xgb
import mlflow
import mlflow.xgboost
import mlflow.sklearn
from mlflow.models import infer_signature
from sklearn.model_selection import RandomizedSearchCV, TimeSeriesSplit
from sklearn.linear_model import LogisticRegression
from sklearn.preprocessing import StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    classification_report,
    confusion_matrix,
)


def _file_sha256(path: str) -> str:
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_test(test_path: str, label_col: str):
    df = pd.read_csv(test_path)
    if label_col not in df.columns:
        raise ValueError(f"нет колонки {label_col} в {test_path}")
    drop = [c for c in [label_col, "calculation_dt"] if c in df.columns]
    X = df.drop(columns=drop)
    y = df[label_col].astype(int)
    bad = X.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
    if bad:
        print(f"drop non-numeric: {bad}")
        X = X.drop(columns=bad)
    return X, y, df


def _error_cases(test_df: pd.DataFrame, y: pd.Series, proba: np.ndarray, label_col: str, top_k: int = 2):
    pred = (proba >= 0.5).astype(int)
    wrong = pred != y.values
    if not wrong.any():
        return []
    err = test_df.loc[wrong].copy()
    err["pred_proba"] = proba[wrong]
    err["pred_label"] = pred[wrong]
    err["true_label"] = y.values[wrong]
    err["confidence"] = np.where(err["pred_label"] == 1, err["pred_proba"], 1 - err["pred_proba"])
    err = err.sort_values("confidence", ascending=False).head(top_k)
    return err.to_dict(orient="records")


def train_xgboost(
    train_path: str,
    test_path: str = None,
    output_model_path: str = "/opt/airflow/dags/data/xgb_model.json",
    output_metrics_path: str = "/opt/airflow/dags/data/xgb_metrics.json",
    label_col: str = "isFraud",
    n_iter: int = 10,
    cv_splits: int = 2,
    random_state: int = 42,
    scale_pos_weight: float = None,
    mlflow_tracking_uri: str = None,
    mlflow_experiment: str = "fraud_detection",
    mlflow_run_name: str = None,
) -> tuple:
    if mlflow_tracking_uri:
        mlflow.set_tracking_uri(mlflow_tracking_uri)
    mlflow.set_experiment(mlflow_experiment)
    exp = mlflow.get_experiment_by_name(mlflow_experiment)
    print("artifact_location:", exp.artifact_location)
    if exp.artifact_location and exp.artifact_location.startswith("/"):
        raise RuntimeError(
            f"MLflow experiment has local artifact_location={exp.artifact_location!r}. "
            "Delete the experiment / recreate mlflow DB with --serve-artifacts."
        )
    mlflow.xgboost.autolog(log_models=False, log_input_examples=False)

    df = pd.read_csv(train_path)
    if label_col not in df.columns:
        raise ValueError(f"нет колонки {label_col}")

    # выкидываем таргет из X и ненужные поля
    drop = [c for c in [label_col, "calculation_dt"] if c in df.columns]
    X = df.drop(columns=drop)
    y = df[label_col].astype(int)

    # на всякий случай убираем нечисловые колонки
    bad = X.select_dtypes(exclude=[np.number, "bool"]).columns.tolist()
    if bad:
        print(f"drop non-numeric: {bad}")
        X = X.drop(columns=bad)

    # ограничиваем размер трейна, т.к. мой копа уже не тянет такие объемы...
    max_rows = 400_000
    if len(X) > max_rows:
        rng = np.random.RandomState(random_state)
        idx = rng.choice(len(X), size=max_rows, replace=False)
        X = X.iloc[idx].reset_index(drop=True)
        y = y.iloc[idx].reset_index(drop=True)
        print(f"subsampled train to {max_rows} rows")

    print(f"train X={X.shape}, fraud rate={y.mean():.4f}")

    if test_path is None:
        raise ValueError("нужен test_path (test.csv из split_data)")
    X_test, y_test, test_df = _load_test(test_path, label_col)
    if len(X_test) > 150_000:  # Уменьшаем размер датасета для оптимизации
        rng = np.random.RandomState(random_state + 1)
        idx = rng.choice(len(X_test), size=150_000, replace=False)
        X_test = X_test.iloc[idx].reset_index(drop=True)
        y_test = y_test.iloc[idx].reset_index(drop=True)
        test_df = test_df.iloc[idx].reset_index(drop=True)
        print(f"subsampled test to 150000 rows")
    test_sha = _file_sha256(test_path)
    print(f"test X={X_test.shape}, fraud rate={y_test.mean():.4f}, sha256={test_sha[:12]}...")

    if scale_pos_weight is None:
        n_pos = y.sum()
        scale_pos_weight = (len(y) - n_pos) / max(n_pos, 1)
        print(f"scale_pos_weight={scale_pos_weight:.2f}")

    # из этих параметров далее рандомно будут выбирать лучшая комбинация
    param_dist = {
        "n_estimators": [200, 400],
        "max_depth": [3, 5],
        "learning_rate": [0.05, 0.1],
        "subsample": [0.8, 1.0],
        "colsample_bytree": [0.8, 1.0],
        "min_child_weight": [1, 5],
    }

    # За бейзлайн берем LogisticRegression
    baseline = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(max_iter=1000, class_weight="balanced", random_state=random_state)),
    ])
    with mlflow.start_run(run_name="baseline_logreg") as base_run:
        mlflow.set_tag("model_type", "baseline")
        mlflow.set_tag("eval_file", test_path)
        mlflow.set_tag("eval_sha256", test_sha)
        baseline.fit(X, y)
        base_proba = baseline.predict_proba(X_test)[:, 1]
        base_pred = (base_proba >= 0.5).astype(int)

        base_metrics = {
            "test_roc_auc": float(roc_auc_score(y_test, base_proba)),
            "test_pr_auc": float(average_precision_score(y_test, base_proba)),
            "test_f1": float(f1_score(y_test, base_pred)),
            "test_precision": float(precision_score(y_test, base_pred)),
            "test_recall": float(recall_score(y_test, base_pred)),
        }
        mlflow.log_metrics(base_metrics)
        mlflow.log_param("model", "LogisticRegression")
        mlflow.log_param("class_weight", "balanced")
        mlflow.log_param("random_state", random_state)
        mlflow.log_param("test_rows", len(X_test))

        base_errors = _error_cases(test_df, y_test, base_proba, label_col)
        mlflow.log_dict(base_metrics, "baseline_metrics.json")
        mlflow.log_dict(base_errors, "baseline_errors.json")

        base_sig = infer_signature(X_test, base_proba)
        mlflow.sklearn.log_model(baseline, artifact_path="baseline_model", signature=base_sig)

        print(f"[baseline] run_id={base_run.info.run_id}")
        print(f"[baseline] metrics={json.dumps(base_metrics, indent=2)}")

    # За основую модель - XGBClassifier
    base_model = xgb.XGBClassifier(
        objective="binary:logistic",
        eval_metric="aucpr",
        scale_pos_weight=scale_pos_weight,
        tree_method="hist",
        random_state=random_state,
        n_jobs=1,
    )

    run_name = mlflow_run_name or f"candidate_xgb_{random_state}"
    with mlflow.start_run(run_name=run_name) as run:
        mlflow.set_tag("model_type", "candidate")
        mlflow.set_tag("eval_file", test_path)
        mlflow.set_tag("eval_sha256", test_sha)

        search = RandomizedSearchCV(
            base_model,
            param_dist,
            n_iter=n_iter,
            scoring="average_precision",
            cv=TimeSeriesSplit(n_splits=cv_splits),
            random_state=random_state,
            n_jobs=1,
            verbose=1,
            refit=True,
        )
        search.fit(X, y)

        best_model = search.best_estimator_
        val_proba = best_model.predict_proba(X_test)[:, 1]
        val_pred = (val_proba >= 0.5).astype(int)

        # считаем метрики
        metrics = {
            "best_params": search.best_params_,
            "cv_pr_auc": float(search.best_score_),
            "test_roc_auc": float(roc_auc_score(y_test, val_proba)),
            "test_pr_auc": float(average_precision_score(y_test, val_proba)),
            "test_f1": float(f1_score(y_test, val_pred)),
            "test_precision": float(precision_score(y_test, val_pred)),
            "test_recall": float(recall_score(y_test, val_pred)),
            "train_rows": int(len(X)),
            "test_rows": int(len(X_test)),
            "fraud_rate_train": float(y.mean()),
            "fraud_rate_test": float(y_test.mean()),
            "scale_pos_weight": float(scale_pos_weight),
            "test_sha256": test_sha,
        }
        print(json.dumps(metrics, indent=2))
        print(classification_report(y_test, val_pred, digits=4))

        mlflow.log_metrics({
            "cv_pr_auc": metrics["cv_pr_auc"],
            "test_roc_auc": metrics["test_roc_auc"],
            "test_pr_auc": metrics["test_pr_auc"],
            "test_f1": metrics["test_f1"],
            "test_precision": metrics["test_precision"],
            "test_recall": metrics["test_recall"],
        })
        mlflow.log_params(search.best_params_)
        mlflow.log_param("scale_pos_weight", scale_pos_weight)
        mlflow.log_param("n_iter", n_iter)
        mlflow.log_param("cv_splits", cv_splits)

        signature = infer_signature(X_test, val_proba)
        mlflow.xgboost.log_model(
            best_model,
            artifact_path="xgb_model",
            signature=signature,
            input_example=X_test.iloc[:1],
        )

        cand_errors = _error_cases(test_df, y_test, val_proba, label_col)
        mlflow.log_dict(cand_errors, "candidate_errors.json")

        comparison = {
            "baseline": base_metrics,
            "candidate": {
                "test_roc_auc": metrics["test_roc_auc"],
                "test_pr_auc": metrics["test_pr_auc"],
                "test_f1": metrics["test_f1"],
                "test_precision": metrics["test_precision"],
                "test_recall": metrics["test_recall"],
            },
            "delta": {
                "pr_auc": metrics["test_pr_auc"] - base_metrics["test_pr_auc"],
                "f1": metrics["test_f1"] - base_metrics["test_f1"],
            },
        }
        mlflow.log_dict(comparison, "comparison.json")
        print("comparison:", json.dumps(comparison, indent=2))

        # дополнительно локально тоже сохраняем
        os.makedirs(os.path.dirname(output_model_path), exist_ok=True)
        best_model.save_model(output_model_path)

        metrics["baseline"] = base_metrics
        metrics["comparison"] = comparison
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