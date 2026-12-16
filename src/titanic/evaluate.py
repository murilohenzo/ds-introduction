"""Métricas e gráficos de avaliação."""

import matplotlib.pyplot as plt
import pandas as pd
from sklearn.base import BaseEstimator
from sklearn.metrics import (
    ConfusionMatrixDisplay,
    RocCurveDisplay,
    accuracy_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)

LABELS = ["Não sobreviveu", "Sobreviveu"]
BLUE, ORANGE, AQUA, GRAY = "#257de0", "#f47230", "#00b894", "#666666"


def evaluate(model: BaseEstimator, X: pd.DataFrame, y: pd.Series) -> dict[str, float]:
    """Métricas de um modelo já treinado; a classe positiva é "sobreviveu"."""
    predictions = model.predict(X)
    return {
        "acuracia": accuracy_score(y, predictions),
        "precisao": precision_score(y, predictions, zero_division=0),
        "recall": recall_score(y, predictions),
        "f1": f1_score(y, predictions),
        # A AUC usa probabilidades: com rótulos 0/1 a curva teria um único ponto.
        "roc_auc": roc_auc_score(y, model.predict_proba(X)[:, 1]),
    }


def plot_confusion_matrix(model: BaseEstimator, X: pd.DataFrame, y: pd.Series, title: str):
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay.from_estimator(
        model, X, y, display_labels=LABELS, cmap="Blues", colorbar=False, ax=ax
    )
    ax.set(title=title, xlabel="Previsto", ylabel="Real")
    fig.tight_layout()
    return fig


def plot_roc(models: dict[str, BaseEstimator], X: pd.DataFrame, y: pd.Series):
    """Curvas ROC dos modelos treinados (até três)."""
    fig, ax = plt.subplots(figsize=(6, 5))
    for (name, model), color in zip(models.items(), [BLUE, ORANGE, AQUA], strict=False):
        RocCurveDisplay.from_estimator(
            model, X, y, name=name, ax=ax, curve_kwargs={"color": color, "linewidth": 2}
        )
    ax.plot([0, 1], [0, 1], color=GRAY, linestyle="--", linewidth=1, label="Acaso (AUC = 0.50)")
    ax.set(
        title="Curva ROC no conjunto de teste",
        xlabel="Taxa de falsos positivos",
        ylabel="Taxa de verdadeiros positivos",
    )
    ax.spines[["top", "right"]].set_visible(False)
    ax.legend(loc="lower right", frameon=False)
    fig.tight_layout()
    return fig


def plot_comparison(summary: pd.DataFrame):
    """AUC média de cada modelo na validação cruzada, com um desvio padrão."""
    data = summary.sort_values("roc_auc")
    fig, ax = plt.subplots(figsize=(8, 4))
    ax.errorbar(
        data["roc_auc"], data.index, xerr=data["roc_auc_dp"], fmt="o", color=BLUE, markersize=8
    )
    for y, value in enumerate(data["roc_auc"]):
        ax.annotate(
            f"{value:.3f}", (value, y), xytext=(0, 8), textcoords="offset points", ha="center"
        )
    ax.set(
        title="Desempenho na validação cruzada",
        xlabel="AUC média ± 1 desvio padrão (o eixo não começa em zero)",
    )
    ax.margins(y=0.12)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    return fig
