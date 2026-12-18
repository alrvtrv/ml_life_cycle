import pandas as pd
import numpy as np


def train_test_split_fraud(
    csv_path: str,
    output_train_path: str = "train.csv",
    output_test_path: str = "test.csv",
    client_col: str = "client_id",
    step_col: str = "step",
    test_size: float = 0.2,
    label_col: str = "isFraud",
    random_state: int = 42,
    calculation_dt: str = None,
    dt_col: str = "calculation_dt",
) -> tuple:
    df = pd.read_csv(csv_path)

    # базовые проверки
    if step_col not in df.columns:
        raise ValueError(f"нет колонки {step_col}")
    df[step_col] = pd.to_numeric(df[step_col], errors="coerce")
    if df[step_col].isna().any():
        raise ValueError("step не парсится в число")

    # для каждого клиента берём его первый step и флаг фрода
    clients = df.groupby(client_col).agg(
        **{step_col: (step_col, "min"), label_col: (label_col, "max")}
    ).reset_index()
    clients = clients.sort_values(step_col).reset_index(drop=True)

    n = len(clients)
    n_test = max(1, int(round(n * test_size)))

    # берём самых поздних клиентов в тест, отдельно по фрод/не фрод
    rng = np.random.RandomState(random_state)
    test_clients = set()
    for _, grp in clients.groupby(label_col):
        grp = grp.sort_values(step_col)
        k = max(1, int(round(len(grp) * test_size)))
        test_clients.update(grp.iloc[-k:][client_col].tolist())

    # если после округлений промахнулись по количеству — подгоняем
    if len(test_clients) > n_test:
        drop = rng.choice(list(test_clients), len(test_clients) - n_test, replace=False)
        test_clients -= set(drop)
    elif len(test_clients) < n_test:
        rest = clients[~clients[client_col].isin(test_clients)].sort_values(step_col)
        test_clients.update(rest.iloc[-(n_test - len(test_clients)):][client_col].tolist())

    # режем целиком по клиентам, чтобы один клиент не попал в оба сета
    mask = df[client_col].isin(test_clients)
    train_df = df[~mask].copy()
    test_df = df[mask].copy()

    if calculation_dt is not None:
        train_df[dt_col] = calculation_dt
        test_df[dt_col] = calculation_dt

    # проверка, что все ок
    assert set(train_df[client_col]).isdisjoint(set(test_df[client_col])), "клиенты пересекаются"
    assert train_df[step_col].min() <= test_df[step_col].min(), "тест не позже трейна"

    # выкидываем лишние колонки
    for d in (train_df, test_df):
        for c in ["datetime", step_col, "type"]:
            if c in d.columns:
                d.drop(columns=c, inplace=True)
        d.drop(columns=d.select_dtypes(include=["object", "category"]).columns,
               inplace=True, errors="ignore")

    train_df.to_csv(output_train_path, index=False)
    test_df.to_csv(output_test_path, index=False)

    print(f"clients: {n}, train={n - len(test_clients)}, test={len(test_clients)}")
    print(f"rows: train={len(train_df)}, test={len(test_df)}")

    return train_df, test_df