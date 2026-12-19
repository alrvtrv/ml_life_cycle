# Fraud Detection ML Lifecycle Pipeline

Учебный проект по обнаружению мошеннических транзакций (Fraud Detection).
Путь: В — небольшая CPU ML-модель (RandomForestClassifier, scikit-learn), без GPU и платных API.

## 1. Задача и пользователь

- Задача: бинарная классификация транзакций (isFraud: 0 — нормальная, 1 — мошенническая).
- Пользователь: антифрод-аналитик / внутренний сервис скоринга транзакций.
- Главная метрика: PR-AUC (average_precision_score) на отложенном тесте (fraud rate ~0.07%).
- Порог Quality Gate: MIN_PR_AUC=0.9 (задается в .env).

## 2. Структура репозитория

```text
ML life-cycle/
├── .github/workflows/ci.yml        # CI (GitHub Actions, запуск pytest)
├── airflow-local/                  # Стек Airflow + MLflow в Docker Compose
│   ├── dags/
│   │   ├── data/                   # CSV, split-ы, модели (в .gitignore)
│   │   ├── pipeline/
│   │   │   ├── feature_engineering.py
│   │   │   ├── train_test_split.py
│   │   │   └── train_model.py      # Baseline (LogReg) + Candidate (RandomForest)
│   │   └── test_dag.py             # DAG: prepare -> evaluate -> validate -> publish
│   ├── .env.example
│   ├── docker-compose.yaml
│   ├── Dockerfile                  # Кастомный образ Airflow
│   └── requirements.txt
├── app/                            # FastAPI сервис для inference
│   ├── main.py                     # /health, /version, /predict
│   ├── Dockerfile                  # python:3.13-slim + sklearn==1.9.1
│   └── requirements.txt
├── tests/
│   └── test_api.py                 # 5 тестов FastAPI
├── artifacts/                      # Отчёты и скриншоты
├── data/Fraud.csv.dvc              # DVC-указатель на датасет
├── project_passport.md             # Паспорт проекта
└── README.md
```

## 3. Требования

- Windows 10/11 (WSL2), macOS или Linux
- Docker Desktop / Docker Engine + Compose v2
- RAM: 6–8 GB
- Python 3.13 (для локальных тестов)
- Свободные порты: 8080 (Airflow), 5000 (MLflow), 8000 (FastAPI)
- GPU и API-ключи не требуются

## 4. Установка и запуск

Клонирование:

git clone <URL_РЕПОЗИТОРИЯ>
cd "ML life-cycle"

Переменные окружения:

cd airflow-local
cp .env.example .env

Сгенерировать FERNET_KEY:

python -c "from cryptography.fernet import Fernet; print(Fernet.generate_key().decode())"

Вписать FERNET_KEY в airflow-local/.env. При необходимости задать MIN_PR_AUC=0.9.

Запуск Airflow и MLflow:

docker compose up -d --build
docker compose ps

- Airflow UI: http://localhost:8080
- MLflow UI: http://localhost:5000

Если порт 8080 зарезервирован Windows (winnat), выполнить в PowerShell от администратора:

net stop winnat
netsh int ipv4 add excludedportrange protocol=tcp startport=8080 numberofports=1
net start winnat

Данные: Fraud.csv положить в airflow-local/dags/data/Fraud.csv или выполнить dvc pull.

## 5. Пайплайн (Airflow DAG)

DAG: fraud_pipeline (airflow-local/dags/test_dag.py), расписание 0 2 * * *, catchup=False.

Шаги:
1. feature_engineering — подготовка признаков
2. split_data — разбиение по клиентам (nameOrig) и step без утечки
3. train_model — LogisticRegression (baseline) и RandomForestClassifier (candidate), логирование в MLflow
4. validate_model — Quality Gate: test_pr_auc >= MIN_PR_AUC
5. publish_model — регистрация fraud_rf в MLflow Registry, alias production, копирование *_latest.*

Запуск: Airflow UI -> fraud_pipeline -> Trigger DAG.

Демонстрация блокировки Quality Gate:
1. В airflow-local/.env установить MIN_PR_AUC=1.
2. Перезапустить: docker compose up -d airflow-worker airflow-scheduler airflow-dag-processor.
3. В Airflow UI очистить (Clear) validate_model и перезапустить.
4. validate_model упадёт с Quality gate failed, publish_model не запустится.
5. Вернуть MIN_PR_AUC=0.9, перезапустить успешный прогон.

## 6. MLflow и откат версии

- Experiment: fraud_detection
- Baseline run: baseline_logreg
- Candidate run: candidate_rf_42
- Registered model: fraud_rf

Откат: MLflow UI -> Model registry -> fraud_rf -> переключить alias production на предыдущую версию (alias previous), затем повторить smoke-test API.

CLI-вариант:

docker compose exec airflow-worker python -c "from mlflow.tracking import MlflowClient; c = MlflowClient(tracking_uri='http://mlflow:5000'); c.set_registered_model_alias('fraud_rf', 'production', '<version_previous>')"

## 7. Локальные тесты

Из корня репозитория:

python -m venv .venv
.venv\Scripts\activate
pip install -r app/requirements.txt pytest httpx2

Запуск:

$env:PYTHONPATH="."
pytest tests/ -v

Ожидается: 5 passed.

## 8. FastAPI сервис

Сборка:

docker build -t fraud-api:dev -f app/Dockerfile app

Запуск (PowerShell):

docker run --rm -p 8000:8000 `
  -v "${PWD}\airflow-local\dags\data:/app/data:ro" `
  -e MODEL_PATH=/app/data/rf_model_latest.joblib `
  -e FEATURES_PATH=/app/data/rf_features_latest.json `
  -e MODEL_VERSION=v1 `
  fraud-api:dev

Проверка:

curl.exe http://localhost:8000/health
curl.exe http://localhost:8000/version
curl.exe --% -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"features\":{\"step\":1,\"amount\":100}}"
curl.exe --% -X POST http://localhost:8000/predict -H "Content-Type: application/json" -d "{\"features\":{}}"

Ожидаемый ответ /predict: {"request_id":"...","fraud_probability":...,"model_version":"v1","latency_ms":...}.
Пустой features возвращает 400 {"detail":"empty features"}.

## 9. CI

Файл .github/workflows/ci.yml: на push/PR устанавливает app/requirements.txt и запускает pytest tests/ -v с PYTHONPATH=.

## 10. Мониторинг и логи

- FastAPI пишет JSON-лог на каждый /predict: request_id, latency_ms, status, model_version, input_keys.
- Логи Airflow: airflow-local/logs/...
- MLflow: метрики и артефакты в UI.
- Сигнал деградации: падение test_pr_auc ниже MIN_PR_AUC или рост ошибок/латентности -> откат на previous.

## 11. Типичные сбои

- PermissionError '/mlflow': пересоздать experiment / volume с --serve-artifacts.
- Invalid Host header: добавить --allowed-hosts "mlflow:5000,localhost:*,127.0.0.1:*".
- OOM при обучении: сабсэмплинг 300k train / 100k test, float32, n_jobs=1.
- __cinit__() при /predict: использовать Docker-образ python:3.13-slim и scikit-learn==1.9.1.
- ModuleNotFoundError в DAG: пересобрать все сервисы Airflow, не только worker.
- Порт 8080 занят Windows: остановить winnat и добавить исключение.
- CI требует httpx2: добавить httpx2 в app/requirements.txt.
- Unable to find logged_model: регистрировать по models:/<model_id>.

## 12. Ограничения

- Обучение на сабсэмпле для локального CPU.
- Airflow и MLflow поднимаются локально через Docker Compose.
- FastAPI загружает модель из локального .joblib.