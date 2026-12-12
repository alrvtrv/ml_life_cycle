from airflow import DAG
from airflow.decorators import dag, task
from datetime import datetime, timedelta

@dag(
    schedule="0 2 * * *",
    start_date=datetime(2026, 12, 1),
    catchup=False,
    default_args={"retries": 1, "retry_delay": timedelta(minutes=5)},
)
def fraud_pipeline():
    @task
    def prepare_data(**context):
        pass
    prepare_data()

fraud_pipeline()   # ← this line creates the DAG