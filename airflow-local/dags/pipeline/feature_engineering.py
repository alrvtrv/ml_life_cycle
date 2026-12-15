import logging
import numpy as np
import pandas as pd
from datetime import timedelta

logger = logging.getLogger("fraud_features")
logger.setLevel(logging.INFO)

def build_features(raw_data_path: str, output_data_path: str, calculation_dt: str) -> pd.DataFrame:
    """
    Функция для расчета признаков, которые затем пойдут в модель
    """
    df = pd.read_csv(raw_data_path)
    logger.info(f"Input dataframe: shape={df.shape}")
    logger.info(f"Input dtypes: {df.dtypes.to_string()}", )

    # Исходные данные не содержат дат. Вместо них используется step. 
    # Преобразуем в дату 
    anchor = pd.Timestamp("2026-12-01 01:00:00")
    df["datetime"] = anchor + pd.to_timedelta(df["step"] - 1, unit="h")

    # Определяем период расчет метрик. Берем данные за 7 последних дней
    date_from = pd.to_datetime(calculation_dt) - timedelta(days=7)
    date_to = pd.to_datetime(calculation_dt)

    # Обрезаем данные
    df = df[(df["datetime"] >= date_from) & (df["datetime"] < date_to)]

    logger.info(f"Processing data from {date_from.strftime('%Y-%m-%d')} to {date_to.strftime('%Y-%m-%d')}.")
    logger.info(f"Cutted dataframe: shape={df.shape}")

    # ------------------------------------------------------------------
    # 1. Базовые дельта метрики
    # ------------------------------------------------------------------
    # Считаем на сколько изменился баланс отправителя и получателя
    df["orig_balance_delta"] = df["newbalanceOrig"] - df["oldbalanceOrg"]
    df["dest_balance_delta"] = df["newbalanceDest"] - df["oldbalanceDest"]

    # Флаг перевода всех денег
    df["orig_account_emptied"] = ((df["oldbalanceOrg"] > 0) & (df["newbalanceOrig"] == 0)).astype(int)

    logger.info(f"Step 1: dataframe shape={df.shape}")
    # ------------------------------------------------------------------
    # 2. Считаем ratio метрики
    # ------------------------------------------------------------------
    eps = 1e-9  # Чтобы избежать деления на 0

    # Доля от всего баланса отправителя и получателя
    df["amount_to_orig_balance_ratio"] = df["amount"] / (df["oldbalanceOrg"] + eps)
    df["amount_to_dest_balance_ratio"] = df["amount"] / (df["oldbalanceDest"] + eps)
    logger.info(f"Step 2: dataframe shape={df.shape}")
    # ------------------------------------------------------------------
    # 3. Тип транзакции
    # ------------------------------------------------------------------
    # Черезе one-hot endocing создаем признаки типа перевода
    df["type"] = df["type"].astype("category")
    type_dummies = pd.get_dummies(df["type"], prefix="type", dtype=np.int8)
    df = pd.concat([df, type_dummies], axis=1)

    logger.info(f"Step 3: dataframe shape={df.shape}")
    # ------------------------------------------------------------------
    # 4. Флаги мерчей
    # ------------------------------------------------------------------
    df["orig_is_merchant"] = df["nameOrig"].str.startswith("M").astype(np.int8)
    df["dest_is_merchant"] = df["nameDest"].str.startswith("M").astype(np.int8)

    logger.info(f"Step 4: dataframe shape={df.shape}")
    # ------------------------------------------------------------------
    # 5. Временные фичи
    # ------------------------------------------------------------------
    df['hour_of_day'] = df['datetime'].dt.hour # Час операции
    df['day_of_week'] = df['datetime'].dt.day_of_week # День недели операции
    
    df["is_off_hours"] = df["hour_of_day"].between(0, 6).astype(np.int8)  # флаг операции в ночное время
    df["is_weekend"] = (df["day_of_week"].isin([0, 7])).astype(np.int8)  # Флаг операции в выхи

    logger.info(f"Step 5: dataframe shape={df.shape}")
    # ------------------------------------------------------------------
    # 6. Фичи по суммам транзакций
    # ------------------------------------------------------------------
    df["log_amount"] = np.log1p(df["amount"]).astype(np.float32)

    # флаг кратных операций
    df["amount_is_round_100"] = (df["amount"] % 100 == 0).astype(np.int8)
    df["amount_is_round_1000"] = (df["amount"] % 1000 == 0).astype(np.int8)

    df["just_under_flag_threshold"] = (  # Флаг перевода чуть ниже текущего лимита
        (df["amount"] > 180_000) & (df["amount"] <= 200_000)
    ).astype(np.int8)
    df["just_over_flag_threshold"] = ( # Флаг перевода чуть выше текущего лимита
        (df["amount"] > 200_000) & (df["amount"] <= 220_000)
    ).astype(np.int8)
    logger.info(f"Step 6: dataframe shape={df.shape}")
    # ------------------------------------------------------------------
    # 7. Поведенческие фичи
    # ------------------------------------------------------------------

    # Различные статистики по отправителю
    orig_grp = df.groupby("nameOrig", observed=True)
    df["orig_txn_count"] = orig_grp["amount"].transform("count").astype(np.int32)
    df["orig_amount_sum"] = orig_grp["amount"].transform("sum").astype(np.float32)
    df["orig_amount_mean"] = orig_grp["amount"].transform("mean").astype(np.float32)
    df["orig_amount_std"] = (
        orig_grp["amount"].transform("std").fillna(0).astype(np.float32)
    )
    df["orig_amount_max"] = orig_grp["amount"].transform("max").astype(np.float32)
    logger.info("Computed origin-group aggregations.")

    # Различные статистики по получателю
    dest_grp = df.groupby("nameDest", observed=True)
    df["dest_txn_count"] = dest_grp["amount"].transform("count").astype(np.int32)
    df["dest_amount_sum"] = dest_grp["amount"].transform("sum").astype(np.float32)
    df["dest_amount_mean"] = dest_grp["amount"].transform("mean").astype(np.float32)
    logger.info("Computed destination-group aggregations.")

    # флаг первого перевода на данного получателя
    df["dest_is_new"] = (df["dest_txn_count"] == 1).astype(np.int8)

    # Кол-во уникальных получателей и отправителей для отправителя и получателя соответственно
    df["orig_unique_dest"] = (
        orig_grp["nameDest"].transform("nunique").astype(np.int32)
    )
    df["dest_unique_orig"] = (
        dest_grp["nameOrig"].transform("nunique").astype(np.int32)
    )
    logger.info(f"Step 7: dataframe shape={df.shape}")

    # ------------------------------------------------------------------
    # 8. Считаем кол-во транзакций за последние 24ч
    # ------------------------------------------------------------------
    per_step = (
        df.groupby(["nameOrig", "step"], observed=True)
            .size()
            .rename("txn_count")
            .reset_index()
            .sort_values(["nameOrig", "step"])
            .reset_index(drop=True)
    )
    per_step["orig_txn_count_rolling_24h"] = (
        per_step.groupby("nameOrig", observed=True)["txn_count"]
                .rolling(24, min_periods=1)
                .sum()
                .reset_index(level=0, drop=True)
                .values
    )
    df = df.merge(
        per_step[["nameOrig", "step", "orig_txn_count_rolling_24h"]],
        on=["nameOrig", "step"],
        how="left",
        validate="many_to_one",
    )
    df = df.sort_values("step").reset_index(drop=True)
    logger.info(f"Step 8: dataframe shape={df.shape}")

    # ------------------------------------------------------------------
    # Убираем ненужные колонки
    # ------------------------------------------------------------------
    df = df.drop(columns=["datetime", "step"])
    df = df.drop(columns=df.select_dtypes('str', 'category').columns)
    
    logger.info(f"Step final: dataframe shape={df.shape}")

    df.to_csv(output_data_path, index=False)

