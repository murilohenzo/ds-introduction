"""Matriz de tradeoffs: o que se ganha e o que se perde com cada modelo."""

from time import perf_counter

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.base import BaseEstimator, clone

# critério: (rótulo, grupo, maior é melhor?, usa escala logarítmica?, formato)
CRITERIA = {
    "roc_auc": ("AUC", "Desempenho", True, False, "{:.3f}"),
    "f1": ("F1", "Desempenho", True, False, "{:.3f}"),
    "brier": ("Erro das\nprobabilidades\n(Brier)", "Desempenho", False, False, "{:.3f}"),
    "roc_auc_dp": ("Variação\nda AUC (dp)", "Robustez", False, False, "{:.3f}"),
    "sobreajuste": ("Sobreajuste\n(AUC treino\n- validação)", "Robustez", False, False, "{:.3f}"),
    "treino_ms": ("Treino\n(ms)", "Custo", False, True, "{:.0f}"),
    "previsao_ms": ("Previsão\n(ms)", "Custo", False, True, "{:.1f}"),
    "interpretabilidade": (
        "Interpreta-\nbilidade\n(1 a 5)",
        "Interpretabilidade",
        True,
        False,
        "{:.0f}",
    ),
}

# Julgamento qualitativo, não medido: 5 = a decisão pode ser lida diretamente no modelo.
INTERPRETABILITY = {
    "Regressão Logística": 5,
    "Árvore de Decisão": 5,
    "Naive Bayes": 4,
    "KNN": 3,
    "Random Forest": 2,
    "Gradient Boosting": 2,
    "SVM (RBF)": 1,
}

# Pesos por grupo de critérios. São exemplos: ajuste-os ao seu problema.
SCENARIOS = {
    "Desempenho": {
        "Desempenho": 0.7,
        "Robustez": 0.1,
        "Custo": 0.1,
        "Interpretabilidade": 0.1,
    },
    "Equilibrado": {
        "Desempenho": 0.25,
        "Robustez": 0.25,
        "Custo": 0.25,
        "Interpretabilidade": 0.25,
    },
    "Explicabilidade": {
        "Desempenho": 0.3,
        "Robustez": 0.1,
        "Custo": 0.1,
        "Interpretabilidade": 0.5,
    },
    "Baixo custo": {
        "Desempenho": 0.3,
        "Robustez": 0.1,
        "Custo": 0.5,
        "Interpretabilidade": 0.1,
    },
}


def measure_cost(
    models: dict[str, BaseEstimator], X: pd.DataFrame, y: pd.Series, repeats: int = 7
) -> pd.DataFrame:
    """Mediana do tempo (ms) para treinar e para prever ``X``, por modelo já ajustado.

    Mede só a configuração escolhida, sem a busca de hiperparâmetros.
    """
    rows = {}
    for name, model in models.items():
        fit, predict = [], []
        for _ in range(repeats):
            pipeline = clone(model.best_estimator_)
            start = perf_counter()
            pipeline.fit(X, y)
            fitted = perf_counter()
            pipeline.predict_proba(X)
            fit.append(fitted - start)
            predict.append(perf_counter() - fitted)
        rows[name] = {
            "treino_ms": np.median(fit) * 1000,
            "previsao_ms": np.median(predict) * 1000,
        }
    return pd.DataFrame.from_dict(rows, orient="index")


def build_matrix(summary: pd.DataFrame, costs: pd.DataFrame) -> pd.DataFrame:
    """Junta desempenho, robustez, custo e interpretabilidade em uma linha por modelo."""
    matrix = summary.join(costs, how="inner")
    matrix["sobreajuste"] = matrix["roc_auc_treino"] - matrix["roc_auc"]
    matrix["interpretabilidade"] = pd.Series(INTERPRETABILITY)
    return matrix[list(CRITERIA)].rename_axis("modelo")


def normalize(matrix: pd.DataFrame) -> pd.DataFrame:
    """Nota de 0 (pior entre os modelos comparados) a 1 (melhor) em cada critério."""
    scores = {}
    for column, (_, _, higher_is_better, log_scale, _) in CRITERIA.items():
        values = np.log10(matrix[column]) if log_scale else matrix[column]
        score = (values - values.min()) / (values.max() - values.min())
        scores[column] = score if higher_is_better else 1 - score
    return pd.DataFrame(scores)


def rank(matrix: pd.DataFrame, scenarios: dict[str, dict[str, float]] = SCENARIOS) -> pd.DataFrame:
    """Nota de cada modelo em cada cenário: média ponderada das notas dos grupos."""
    groups = {column: group for column, (_, group, *_) in CRITERIA.items()}
    by_group = normalize(matrix).T.groupby(groups).mean().T
    return pd.DataFrame(
        {
            name: (by_group * pd.Series(weights)).sum(axis=1) / sum(weights.values())
            for name, weights in scenarios.items()
        }
    )


def plot_matrix(matrix: pd.DataFrame):
    """Mapa de calor: o texto é o valor medido e a cor é a nota relativa."""
    scores = normalize(matrix)
    labels = pd.DataFrame(
        {column: matrix[column].map(CRITERIA[column][4].format) for column in CRITERIA}
    )
    fig, ax = plt.subplots(figsize=(12, 5.5))
    sns.heatmap(
        scores,
        annot=labels,
        fmt="",
        cmap="Blues",
        vmin=0,
        vmax=1,
        linewidths=2,
        cbar_kws={"label": "Nota relativa (0 = pior, 1 = melhor)"},
        ax=ax,
    )
    ax.set_xticklabels([CRITERIA[c][0] for c in CRITERIA], rotation=0, fontsize=9)
    ax.set(title="Matriz de tradeoffs (quanto mais escuro, melhor)", xlabel="", ylabel="")
    fig.tight_layout()
    return fig
