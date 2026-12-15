from airflow import DAG
from airflow.decorators import dag, task
from datetime import datetime, timedelta
import os
# import sys
# from pathlib import Path

# current_dir = Path(__file__).resolve().parent.parent

# sys.path.append(current_dir)

from pipeline.feature_engineering import build_features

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

    feature_engineering()

fraud_pipeline()   