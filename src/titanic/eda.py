"""Funções de apoio à análise exploratória."""

import pandas as pd


def survival_rate(data: pd.DataFrame, by: str | list[str]) -> pd.DataFrame:
    """Total de passageiros, sobreviventes e taxa de sobrevivência por grupo."""
    return data.groupby(by)["Survived"].agg(passageiros="count", sobreviventes="sum", taxa="mean")


def outliers(series: pd.Series, n_std: float = 2) -> pd.Series:
    """Valores fora do intervalo média ± ``n_std`` desvios padrão (ignora nulos)."""
    mean, std = series.mean(), series.std()
    return series[(series < mean - n_std * std) | (series > mean + n_std * std)]
