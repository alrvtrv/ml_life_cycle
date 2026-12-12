# Флоу запуска локального Airflow
# 1. Переходим в дерикторию 
cd airflow-local

# 2. Запускаем построение image
docker compose up -d --build

# 3. Принудительное обновление списка DAG
docker exec airflow-local-airflow-dag-processor-1 airflow dags reserialize

# 4. Открываем UI Aiflow по ссылке http://localhost:8080
# 5. Логинимся через airflow / airflow