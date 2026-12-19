# Fraud Detection ML Lifecycle Pipeline

Учебный сквозной ML-проект по обнаружению мошеннических транзакций.  
**Выбранный путь:** В — небольшая CPU-модель (`RandomForestClassifier`, `scikit-learn`).

---

## 1. Задача и пользователь

- **Задача:** бинарная классификация транзакций (`isFraud`: `0` — нормальная, `1` — мошенническая).
- **Пользователь / сценарий:** cервис скоринга транзакций, которому нужна оценка вероятности мошенничества по признакам операции.
- **Главная метрика:** `PR-AUC` (`average_precision_score`) на отложенном тестовом наборе (из-за сильного дисбаланса классов, fraud rate ≈ 0.07%).
- **Порог Quality Gate:** `MIN_PR_AUC=0.9`.

---

## 2. Архитектура и структура репозитория

```text
ML life-cycle/
├── .github/workflows/ci.yml        # GitHub Actions: запуск pytest
├── airflow-local/                  # Стек Airflow + MLflow в Docker Compose
│   ├── dags/
│   │   ├── data/                   # CSV, split-ы, модели (в .gitignore)
│   │   ├── pipeline/
│   │   │   ├── feature_engineering.py
│   │   │   ├── train_test_split.py
│   │   │   └── train_model.py      # Baseline (LogReg) + Candidate (RandomForest)
│   │   └── test_dag.py             # DAG: prepare → evaluate → validate → publish
│   ├── .env.example
│   ├── docker-compose.yaml
│   ├── Dockerfile                  # Кастомный образ Airflow (libgomp1, sklearn, mlflow)
│   └── requirements.txt
├── app/                            # FastAPI сервис для inference
│   ├── main.py                     # /health, /version, /predict
│   ├── Dockerfile                  # python:3.13-slim + pinned sklearn==1.9.1
│   └── requirements.txt
├── tests/
│   └── test_api.py                 # 5 тестов FastAPI (dummy RF-модель)
├── artifacts/                      # Небольшие отчёты и скриншоты для проверки
├── data/Fraud.csv.dvc              # DVC-указатель на исходный датасет
├── project_passport.md             # Паспорт проекта
└── README.md

## 3. Требования к компьютеру
* ОС: Windows 10/11 (с WSL2), macOS или Linux.
* Docker Desktop (или Docker Engine + Compose v2).
* RAM: минимум 6–8 GB для Airflow+MLflow; при нехватке памяти можно запускать компоненты последовательно.
* Python 3.13 (для локального запуска тестов и API).
* Свободные порты: 8080 (Airflow UI), 5000 (MLflow UI), 8000 (FastAPI).
* GPU и API-ключи не требуются.

4. Установка и запуск с нуля (после чистого клона)
4.1. Клонирование и переменные окружения