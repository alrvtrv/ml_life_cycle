# Паспорт проекта: Детекция мошеннических транзакций

## 1. Общая информация
- **Задача:** Бинарная классификация транзакций (`isFraud`: 0 — нормальная, 1 — мошенническая) для выявления фрода в потоке операций.
- **Пользователь / сценарий:** Антифрод-система, которой нужно оценивать вероятность мошенничества по признакам транзакции.
- **Выбранный путь:** **В — Небольшая ML-модель**.
- **Версия проекта:** `v1.0` (дата: 2026-12-19).
- **Репозиторий:** `https://github.com/alrvtrv/ml_life_cycle`
- **Commit / Tag:** `fafcabd7d0284d63dfbcbcaade3b2afc223e6f65` / `v1.0`

## 2. Воспроизводимость и Lineage (версии компонентов)
- **Окружение (Airflow-контейнер для обучения):** Python `3.13`, `scikit-learn==1.9.1`, `numpy==2.5.5`, `joblib==1.6.0`, `mlflow==3.18.2`.
- **Окружение (FastAPI-сервис):** `python:3.13-slim`, `scikit-learn==1.9.1`, `numpy==2.5.5`, `joblib==1.6.0`.
- **Данные:** датасет `Fraud.csv` с [Kaggle](https://www.kaggle.com/datasets/vardhansiramdasu/fraudulent-transactions-prediction)
- **Eval / Test набор:** `airflow-local/dags/data/test_<ds>.csv` (последние 20% клиентов по `step`, без пересечения клиентов между train и test; `client_col="nameOrig"`).
- **Хеш eval-набора (SHA-256):** `f93503e536275b75e02531f6e6138209e9dad48674de6681e89edc8f9d319c00`
- **Признаки и preprocessing:** генерация признаков в `airflow-local/dags/pipeline/feature_engineering.py`; список признаков фиксируется в `rf_features_<ds>.json` / `rf_features_latest.json`; `float32`-приведение.
- **Модель:** `RandomForestClassifier(class_weight="balanced", random_state=42)` + подбор гиперпараметров через `RandomizedSearchCV`.
- **Seed:** `random_state=42`.

## 3. Оценка качества: Baseline vs Candidate
Обе модели обучены на одном `train_<ds>.csv` и оценены на одном и том же `test_<ds>.csv` (SHA-256 зафиксирован в теге MLflow и метриках).

- **Главная метрика:** `PR-AUC` — выбрана из-за сильного дисбаланса классов (fraud rate ≈ 0.07%).
- **Порог Quality Gate:** `MIN_PR_AUC = 0.9` (т.к. минимаьным подбором признаков удалось получить такое качество модели).
- **Baseline:** `LogisticRegression(class_weight="balanced")` + `StandardScaler`.
  - `test_roc_auc`: `0.9984775156381318`
  - `test_pr_auc`: `0.87762283140659`
  - `test_f1`: `0.1342281879194631`
  - `test_precision`: `0.072`
  - `test_recall`: `0.989010989010989`
- **Candidate:** `RandomForestClassifier` + `RandomizedSearchCV`.
  - `test_roc_auc`: `0.999999450048995`
  - `test_pr_auc`: `0.9994026855176925`
  - `test_f1`: `0.9891304347826086`
  - `test_precision`: `0.978494623655914`
  - `test_recall`: `1`

## 4. MLflow, эксперименты и Registry
- **Tracking URI:** `http://mlflow:5000`
- **Experiment:** `fraud_detection`
- **Baseline run ID:** `127209877a404f3d88b5ff1a71113e85`
- **Candidate run ID:** `c4ff71fd5cf94ed6bc22c2d78f96d7b0`
- **Зарегистрированная модель:** `fraud_rf` (MLflow Model Registry), связана с `candidate_rf_42` через `model_id` / `model_uri`.
- **Алиасы версий:**
  - `production` → версия `<N>`
  - `previous` → версия `<N-1>`
- **Артефакты в MLflow:** `baseline_model`, `rf_model`, `baseline_metrics.json`, `candidate_errors.json`, `comparison.json`.
- **Локальные артефакты:** `rf_model_latest.joblib`, `rf_features_latest.json`, `rf_metrics_<ds>.json`.
- **Трасса / структурированный лог запроса:** сервис FastAPI логирует `request_id`, `latency_ms`, `status`, `model_version`, `input_keys` в stdout/логи контейнера.

## 5. Pipeline и Airflow
- **DAG:** `fraud_pipeline` (`airflow-local/dags/test_dag.py`), расписание `0 2 * * *`, `catchup=False`.
- **Релизованы все шаги пайплайна из задания (prepare → evaluate → validate → publish):**
  1. `feature_engineering` (`prepare`): `Fraud.csv` → `Fraud_features.csv`
  2. `split_data` (`prepare`): train-test split по `nameOrig` + упорядочивание по `step` → `train_<ds>.csv`, `test_<ds>.csv`
  3. `train_model` (`evaluate`): baseline `LogisticRegression` + candidate `RandomForestClassifier` через `RandomizedSearchCV`, логирование двух runs в MLflow
  4. `validate_model` (`validate`): Quality Gate — проверка `test_pr_auc >= MIN_PR_AUC` из `rf_metrics_<ds>.json`
  5. `publish_model` (`publish`): регистрация модели в MLflow Registry, установка алиаса `production`, копирование `rf_model_latest.joblib` и `rf_features_latest.json`
- **Успешный запуск:** cкриншот `artifacts/airflow_success_run.png`.
- **Заблокированный запуск:** при `MIN_PR_AUC=1` шаг `validate_model` завершился ошибкой `Quality gate failed`, шаг `publish_model` не выполнялся (скриншот `artifacts/airflow_blocked_run.png`).
- **Повторный запуск:** идемпотентность обеспечена датированными файлами `_<ds>`, фиксированным `random_state=42` и явной связью через `model_uri` / `test_sha256`; повторный запуск с теми же входами создаёт новый run и версию, не ломая предыдущие артефакты.

## 6. Сервис, Docker, тесты и CI
- **Сервис:** FastAPI (`app/main.py`)
  - `GET /health` → `{"status": "ok"}`
  - `GET /version` → `{"model_version": "..."}`
  - `POST /predict` → `{"request_id": "...", "fraud_probability": 0.xx, "model_version": "...", "latency_ms": ...}`
  - Обработка ошибок: пустой `features: {}` → `400 {"detail": "empty features"}`; некорректный JSON → `422`.
- **Docker-образ:** `fraud-api:dev` (`app/Dockerfile`, `FROM python:3.13-slim`, пины `scikit-learn==1.9.1`, `numpy==2.5.5`).
- **Smoke-test:** `curl` проверки `/health`, `/version`, `/predict` (успешный) и `/predict` с пустым вводом (`400`); скриншоты в `artifacts/`.
- **Автотесты:** `tests/test_api.py` (5 тестов: `/health`, `/version`, успешный `/predict`, пустой запрос, невалидный тип в `features`).
- **CI:** `.github/workflows/ci.yml` (GitHub Actions, зелёный прогон `pytest tests/ -v`).
- **Quality Gate:** реализован в `validate_model` через `MIN_PR_AUC`.
- **Выпуск и откат (rollback):**
  - Выпуск: `production` alias в MLflow Registry указывает на актуальную версию `fraud_rf`.
  - Откат: переключить алиас `production` на `previous` в MLflow Model Registry (или заменить `rf_model_latest.joblib` артефактом предыдущей версии) и повторить smoke-test `/health`, `/version`, `/predict`.

## 7. Мониторинг, ресурсы, стоимость и безопасность
- **Мониторинг запросов:** в логах сервиса фиксируются `request_id`, `latency_ms`, `status`, `model_version`, число входных ключей (без персональных данных).
- **Пример запросов и сводка:**
  - `/predict` (валидный): `fraud_probability=0.527`, `latency_ms≈827` (первый вызов с загрузкой модели; последующие — единицы мс).
  - `/predict` (пустой): `400`, `latency_ms` не считается.
- **Сигнал деградации качества и порог реакции:** падение `test_pr_auc` ниже `0.9` (или доли ошибок/латентности выше согласованного SLA) → разбор и откат на `previous`.
- **Стоимость / ресурсы:** обучение и inference полностью локальные на CPU; ограничения по памяти: сабсэмплинг train до 300k строк, test до 100k строк, `float32`.
- **Безопасность и данные:**
  - В репозитории нет настоящих ключей и персональных данных (`Fraud.csv` — учебный датасет; `.env` в `.gitignore`, есть `.env.example`).
  - Тест риска / некорректный ввод: пустой словарь признаков и невалидный тип (`"not-a-number"`) отклоняются до вызова модели / возвращают 400/422.
  - В логи не пишутся сырые чувствительные признаки клиента, только метаданные запроса и агрегаты.

## 8. Чек-лист самопроверки
- [x] Задача, пользователь и метрика (`PR-AUC`) определены.
- [x] Есть бесплатный локальный путь выполнения (Python + scikit-learn, CPU).
- [x] Baseline и Candidate сравнены на одном eval-наборе (`test_<ds>.csv`).
- [x] Версии кода, данных, модели и признаков прослеживаются.
- [x] В MLflow есть 2 runs и зарегистрированная модель `fraud_rf` с алиасами.
- [x] Pipeline и Airflow демонстрируют успешный запуск и блокировку Quality Gate.
- [x] FastAPI, Docker, тесты и CI проверены.
- [x] В логах есть `request_id` и версия; описан откат.
- [x] Нет секретов и персональных данных.
- [x] Паспорт и README заполнены.