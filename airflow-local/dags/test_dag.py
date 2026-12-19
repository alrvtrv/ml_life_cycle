from airflow import DAG
from airflow.decorators import dag, task
from datetime import datetime, timedelta
import os

from pipeline.feature_engineering import build_features
from pipeline.train_test_split import train_test_split_fraud
from pipeline.train_model import train_rf


@dag(
    schedule="0 2 * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
)
def fraud_pipeline():

    @task
    def feature_engineering(**context):
        build_features(
            raw_data_path="/opt/airflow/dags/data/Fraud.csv",
            output_data_path="/opt/airflow/dags/data/Fraud_features.csv",
            calculation_dt=context["ds"],
        )

    @task
    def split_data(**context):
        ds = context["ds"]
        train_test_split_fraud(
            csv_path="/opt/airflow/dags/data/Fraud_features.csv",
            output_train_path=f"/opt/airflow/dags/data/train_{ds}.csv",
            output_test_path=f"/opt/airflow/dags/data/test_{ds}.csv",
            client_col="nameOrig",
            step_col="step",
            test_size=0.2,
            label_col="isFraud",
        )

    @task
    def train_model(**context):
        ds = context["ds"]
        train_rf(
            train_path=f"/opt/airflow/dags/data/train_{ds}.csv",
            test_path=f"/opt/airflow/dags/data/test_{ds}.csv",
            output_model_path=f"/opt/airflow/dags/data/rf_model_{ds}.joblib",
            output_metrics_path=f"/opt/airflow/dags/data/rf_metrics_{ds}.json",
            label_col="isFraud",
            n_iter=6,
            cv_splits=2,
            mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
            mlflow_experiment="fraud_detection",
        )

    @task
    def validate_model(**context):
        ds = context["ds"]
        import json
        metrics_path = f"/opt/airflow/dags/data/rf_metrics_{ds}.json"
        with open(metrics_path) as f:
            m = json.load(f)
        threshold = float(os.environ.get("MIN_PR_AUC", "0.9"))
        pr_auc = m["test_pr_auc"]
        print(f"test_pr_auc={pr_auc:.4f}, threshold={threshold}")
        if pr_auc < threshold:
            raise ValueError(f"Quality gate failed: {pr_auc:.4f} < {threshold}")

    @task
    def publish_model(**context):
        ds = context["ds"]
        import json
        import shutil
        import mlflow
        from mlflow.tracking import MlflowClient

        mlflow.set_tracking_uri(os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"))
        client = MlflowClient()

        metrics_path = f"/opt/airflow/dags/data/rf_metrics_{ds}.json"
        with open(metrics_path) as f:
            m = json.load(f)

        model_uri = m.get("model_uri")
        if not model_uri:
            model_id = m.get("model_id")
            if not model_id:
                raise ValueError("model_uri/model_id not found in metrics file")
            model_uri = f"models:/{model_id}"

        print(f"Registering {model_uri}")
        mv = mlflow.register_model(model_uri, "fraud_rf")
        client.set_registered_model_alias("fraud_rf", "production", mv.version)
        print(f"Registered fraud_rf v{mv.version} as production")

        # делаем копию последней модели
        shutil.copy(
            f"/opt/airflow/dags/data/rf_model_{ds}.joblib",
            "/opt/airflow/dags/data/rf_model_latest.joblib",
        )
        shutil.copy(
            f"/opt/airflow/dags/data/rf_features_{ds}.json",
            "/opt/airflow/dags/data/rf_features_latest.json",
        )
        print("Copied latest model and features")

    feature_engineering() >> split_data() >> train_model() >> validate_model() >> publish_model()


fraud_pipeline()