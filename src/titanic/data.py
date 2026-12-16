"""Leitura e divisão dos dados."""

from pathlib import Path

import pandas as pd
from sklearn.model_selection import train_test_split

# O pacote é instalado em modo editável, então a raiz do projeto fica dois níveis acima.
ROOT = Path(__file__).resolve().parents[2]
RAW_DIR = ROOT / "data" / "raw" / "titanic"

TARGET = "Survived"
NUMERIC = ["Pclass", "Age", "SibSp", "Parch", "Fare"]
CATEGORICAL = ["Sex", "Embarked"]
FEATURES = NUMERIC + CATEGORICAL

TEST_SIZE = 0.3
RANDOM_STATE = 100


def load_train() -> pd.DataFrame:
    """Passageiros com rótulo (891 linhas)."""
    return pd.read_csv(RAW_DIR / "train.csv")


def load_test() -> pd.DataFrame:
    """Passageiros sem rótulo, usados só na submissão do Kaggle (418 linhas)."""
    return pd.read_csv(RAW_DIR / "test.csv")


def split(data: pd.DataFrame):
    """Divide em 70% treino e 30% teste, mantendo a proporção de sobreviventes.

    Retorna ``X_train, X_test, y_train, y_test``.
    """
    return train_test_split(
        data[FEATURES],
        data[TARGET],
        test_size=TEST_SIZE,
        random_state=RANDOM_STATE,
        stratify=data[TARGET],
    )
