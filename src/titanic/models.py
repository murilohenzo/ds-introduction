"""Pré-processamento, modelos e validação cruzada.

Com o pré-processamento dentro do Pipeline, medianas, médias e categorias são
aprendidas apenas com os dados de treino, o que evita vazamento de dados.
"""

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.base import BaseEstimator
from sklearn.calibration import CalibratedClassifierCV
from sklearn.compose import ColumnTransformer
from sklearn.dummy import DummyClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, precision_score
from sklearn.model_selection import (
    GridSearchCV,
    RepeatedStratifiedKFold,
    StratifiedKFold,
    cross_validate,
)
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.pipeline import Pipeline, make_pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.tree import DecisionTreeClassifier

from titanic.data import CATEGORICAL, NUMERIC, RANDOM_STATE

BASELINE = "Baseline (classe majoritária)"
N_SPLITS, N_REPEATS = 5, 5
SCORING = {
    "roc_auc": "roc_auc",
    "acuracia": "accuracy",
    "precisao": make_scorer(precision_score, zero_division=0),
    "recall": "recall",
    "f1": "f1",
    "brier": "neg_brier_score",
}


def build_preprocessor() -> ColumnTransformer:
    """Imputa nulos, padroniza as colunas numéricas e codifica as categóricas."""
    numeric = make_pipeline(SimpleImputer(strategy="median"), StandardScaler())
    categorical = make_pipeline(
        SimpleImputer(strategy="most_frequent"),
        OneHotEncoder(drop="first", sparse_output=False),
    )
    return ColumnTransformer(
        [("num", numeric, NUMERIC), ("cat", categorical, CATEGORICAL)],
        verbose_feature_names_out=False,
    )


def build_models() -> dict[str, BaseEstimator]:
    """Modelos comparados, ainda não treinados.

    Cada um ajusta seus hiperparâmetros por validação cruzada interna ao ser
    treinado, para que a comparação não dependa dos valores padrão.
    """
    # classificador e grade de hiperparâmetros (vazia quando não há o que ajustar)
    candidates = {
        BASELINE: (DummyClassifier(strategy="most_frequent"), {}),
        "Naive Bayes": (GaussianNB(), {}),
        "Regressão Logística": (LogisticRegression(max_iter=1000), {"alpha": [0.1, 1, 10, 100]}),
        "KNN": (KNeighborsClassifier(), {"n_neighbors": [5, 11, 21, 31, 51]}),
        "Árvore de Decisão": (
            DecisionTreeClassifier(random_state=RANDOM_STATE),
            {"max_depth": [3, 4, 5, 6], "min_samples_leaf": [5, 15, 30]},
        ),
        # O SVM não produz probabilidades; a calibração as estima a partir da margem.
        "SVM (RBF)": (
            CalibratedClassifierCV(SVC(), ensemble=False),
            {"estimator__C": [0.1, 1, 10], "estimator__gamma": [0.01, 0.1, "scale"]},
        ),
        "Random Forest": (
            RandomForestClassifier(n_estimators=200, random_state=RANDOM_STATE),
            {"min_samples_leaf": [1, 3, 5, 10]},
        ),
        "Gradient Boosting": (
            GradientBoostingClassifier(learning_rate=0.05, random_state=RANDOM_STATE),
            {"n_estimators": [50, 100, 200], "max_depth": [2, 3]},
        ),
    }
    inner_cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=RANDOM_STATE)
    models = {}
    for name, (classifier, grid) in candidates.items():
        pipeline = Pipeline([("preprocess", build_preprocessor()), ("classifier", classifier)])
        grid = {f"classifier__{param}": values for param, values in grid.items()}
        models[name] = GridSearchCV(pipeline, grid, scoring="roc_auc", cv=inner_cv)
    return models


def cross_validate_models(
    models: dict[str, BaseEstimator],
    X: pd.DataFrame,
    y: pd.Series,
    n_repeats: int = N_REPEATS,
) -> pd.DataFrame:
    """Métricas de cada modelo em cada partição, com as mesmas partições para todos.

    Os modelos se ajustam dentro do treino de cada partição (validação aninhada).
    """
    cv = RepeatedStratifiedKFold(n_splits=N_SPLITS, n_repeats=n_repeats, random_state=RANDOM_STATE)
    frames = []
    for name, model in models.items():
        scores = cross_validate(
            model, X, y, cv=cv, scoring=SCORING, return_train_score=True, n_jobs=-1
        )
        frame = pd.DataFrame({metric: scores[f"test_{metric}"] for metric in SCORING})
        frame["brier"] *= -1
        frame["roc_auc_treino"] = scores["train_roc_auc"]
        frame.insert(0, "particao", range(len(frame)))
        frame.insert(0, "modelo", name)
        frames.append(frame)
    return pd.concat(frames, ignore_index=True)


def summarize(scores: pd.DataFrame) -> pd.DataFrame:
    """Média de cada métrica e desvio padrão da AUC, do melhor para o pior."""
    groups = scores.drop(columns="particao").groupby("modelo")
    summary = groups.mean()
    summary.insert(1, "roc_auc_dp", groups["roc_auc"].std())
    return summary.sort_values("roc_auc", ascending=False)


def compare_to_best(scores: pd.DataFrame) -> pd.DataFrame:
    """Diferença de AUC entre o melhor modelo e os demais, com intervalo de 95%.

    Usa a correção de Nadeau e Bengio: as partições compartilham dados de treino,
    e um teste t comum subestimaria a incerteza. ``conclusiva_ajustada`` aplica também
    a correção de Bonferroni, pois várias comparações aumentam a chance de falso positivo.
    """
    table = scores.pivot(index="particao", columns="modelo", values="roc_auc")
    best = table.mean().idxmax()
    n = len(table)
    test_train_ratio = 1 / (N_SPLITS - 1)
    rows = {}
    for name in table.columns.drop(best):
        diff = table[best] - table[name]
        error = np.sqrt((1 / n + test_train_ratio) * diff.var())
        margin = stats.t.ppf(0.975, n - 1) * error
        adjusted = stats.t.ppf(1 - 0.025 / (table.shape[1] - 1), n - 1) * error
        rows[name] = {
            "diferenca_auc": diff.mean(),
            "ic_inferior": diff.mean() - margin,
            "ic_superior": diff.mean() + margin,
            "conclusiva": bool(diff.mean() > margin),
            "conclusiva_ajustada": bool(diff.mean() > adjusted),
        }
    return pd.DataFrame.from_dict(rows, orient="index").sort_values("diferenca_auc")
