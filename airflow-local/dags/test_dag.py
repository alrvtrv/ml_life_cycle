from airflow import DAG
from airflow.decorators import dag, task
from datetime import datetime, timedelta
import os

from pipeline.feature_engineering import build_features
from pipeline.train_test_split import train_test_split_fraud
from pipeline.train_model import train_xgboost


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
            # time_format="%Y-%m-%d %H:%M:%S",
            label_col="isFraud",
        )

    @task
    def train_model(**context):
        ds = context["ds"]
        train_xgboost(
            train_path=f"/opt/airflow/dags/data/train_{ds}.csv",
            test_path=f"/opt/airflow/dags/data/test_{ds}.csv",
            output_model_path=f"/opt/airflow/dags/data/xgb_model_{ds}.json",
            output_metrics_path=f"/opt/airflow/dags/data/xgb_metrics_{ds}.json",
            label_col="isFraud",
            n_iter=10,
            cv_splits=2,
            mlflow_tracking_uri=os.environ.get("MLFLOW_TRACKING_URI", "http://mlflow:5000"),
            mlflow_experiment="fraud_detection",
        )

    # Dependency: feature_engineering -> split_data
    feature_engineering() >> split_data() >> train_model()


fraud_pipeline()