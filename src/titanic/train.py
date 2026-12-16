"""Executa o fluxo completo: compara, treina, avalia e gera a submissão.

Uso: ``python -m titanic.train`` (leva cerca de um minuto).
"""

import json

import joblib
import matplotlib

matplotlib.use("Agg")

from titanic.data import FEATURES, ROOT, load_test, load_train, split  # noqa: E402
from titanic.evaluate import (  # noqa: E402
    evaluate,
    plot_comparison,
    plot_confusion_matrix,
    plot_roc,
)
from titanic.models import (  # noqa: E402
    BASELINE,
    build_models,
    compare_to_best,
    cross_validate_models,
    summarize,
)
from titanic.tradeoffs import build_matrix, measure_cost, plot_matrix, rank  # noqa: E402


def main() -> None:
    reports = ROOT / "reports"
    figures = reports / "figures"
    models_dir = ROOT / "models"
    figures.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(exist_ok=True)

    data = load_train()
    X_train, X_test, y_train, y_test = split(data)
    models = build_models()

    # A escolha usa só o treino; o teste fica reservado para a avaliação final.
    scores = cross_validate_models(models, X_train, y_train)
    cv = summarize(scores)
    best = cv.index[0]
    differences = compare_to_best(scores)
    print("Validação cruzada (treino):")
    print(cv.round(3).to_string())
    print(f"\nModelo escolhido pela ROC AUC: {best}")

    print("\nDiferença de AUC em relação ao escolhido:")
    print(differences.round(3).to_string())

    for model in models.values():
        model.fit(X_train, y_train)
    test_metrics = {name: evaluate(model, X_test, y_test) for name, model in models.items()}
    print("\nTeste:")
    for name, metrics in test_metrics.items():
        print(f"  {name}: " + ", ".join(f"{k}={v:.3f}" for k, v in metrics.items()))

    candidates = {name: model for name, model in models.items() if name != BASELINE}
    matrix = build_matrix(cv, measure_cost(candidates, X_train, y_train))
    ranking = rank(matrix)
    print("\nNota por cenário (0 a 1):")
    print(ranking.round(2).to_string())

    report = {
        "modelo_escolhido": best,
        "hiperparametros": {name: model.best_params_ for name, model in models.items()},
        "validacao_cruzada": cv.round(4).to_dict(orient="index"),
        "diferenca_para_o_escolhido": differences.round(4).to_dict(orient="index"),
        "teste": {n: {k: round(v, 4) for k, v in m.items()} for n, m in test_metrics.items()},
    }
    (reports / "metrics.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8"
    )
    scores.round(4).to_csv(reports / "cv_scores.csv", index=False)
    matrix.round(4).to_csv(reports / "tradeoffs.csv")
    plot_comparison(cv.drop(index=BASELINE)).savefig(figures / "model_comparison.png", dpi=150)
    plot_matrix(matrix).savefig(figures / "tradeoffs.png", dpi=150)
    plot_confusion_matrix(models[best], X_test, y_test, f"Matriz de confusão: {best}").savefig(
        figures / "confusion_matrix.png", dpi=150
    )
    # Só os três primeiros da validação cruzada, para o gráfico continuar legível.
    plot_roc({name: models[name] for name in cv.index[:3]}, X_test, y_test).savefig(
        figures / "roc_curve.png", dpi=150
    )

    # Com a avaliação concluída, o modelo final aproveita todos os dados rotulados.
    final = build_models()[best].fit(data[FEATURES], data["Survived"])
    joblib.dump(final.best_estimator_, models_dir / "model.joblib")
    kaggle = load_test()
    kaggle.assign(Survived=final.predict(kaggle[FEATURES]))[["PassengerId", "Survived"]].to_csv(
        reports / "submission.csv", index=False
    )
    print("\nArtefatos salvos em reports/ e models/.")


if __name__ == "__main__":
    main()
