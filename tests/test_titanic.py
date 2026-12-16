import numpy as np
import pandas as pd
import pytest

from titanic.data import FEATURES, TARGET, load_test, load_train, split
from titanic.eda import outliers, survival_rate
from titanic.evaluate import evaluate
from titanic.models import (
    BASELINE,
    build_models,
    build_preprocessor,
    compare_to_best,
    cross_validate_models,
    summarize,
)
from titanic.tradeoffs import CRITERIA, INTERPRETABILITY, SCENARIOS, normalize, rank


@pytest.fixture(scope="module")
def data():
    return load_train()


def test_dados_brutos(data):
    assert data.shape == (891, 12)
    assert load_test().shape == (418, 11)
    assert data["PassengerId"].is_unique
    assert set(data[TARGET]) == {0, 1}


def test_split_preserva_proporcao_e_nao_repete_passageiros(data):
    X_train, X_test, y_train, y_test = split(data)
    assert len(X_test) == 268
    assert X_train.index.intersection(X_test.index).empty
    assert y_train.mean() == pytest.approx(y_test.mean(), abs=0.01)


def test_preprocessamento_nao_cria_categoria_falsa(data):
    # Regressão: preencher toda a tabela com a idade média criava um quarto porto.
    pre = build_preprocessor().fit(data[FEATURES])
    ports = [c for c in pre.get_feature_names_out() if c.startswith("Embarked")]
    assert ports == ["Embarked_Q", "Embarked_S"]
    assert not np.isnan(pre.transform(data[FEATURES])).any()


def test_imputacao_usa_apenas_o_treino():
    row = {"Pclass": 3, "SibSp": 0, "Parch": 0, "Fare": 8.0, "Sex": "male", "Embarked": "S"}
    train = pd.DataFrame([{**row, "Age": age} for age in (10.0, 20.0, 90.0)])
    pre = build_preprocessor().fit(train)
    missing = pd.DataFrame([{**row, "Age": np.nan}])
    median = pd.DataFrame([{**row, "Age": 20.0}])
    assert np.allclose(pre.transform(missing), pre.transform(median))


def test_outliers():
    series = pd.Series([10.0] * 20 + [100.0, np.nan])
    assert outliers(series).tolist() == [100.0]


def test_taxa_de_sobrevivencia(data):
    rate = survival_rate(data, "Sex")
    assert rate.loc["female", "sobreviventes"] == 233
    assert rate.loc["female", "taxa"] == pytest.approx(233 / 314)


def test_modelos_superam_o_baseline(data):
    X_train, X_test, y_train, y_test = split(data)
    scores = {
        name: evaluate(model.fit(X_train, y_train), X_test, y_test)
        for name, model in build_models().items()
    }
    assert scores[BASELINE]["roc_auc"] == 0.5
    for name, metrics in scores.items():
        if name != BASELINE:
            assert metrics["acuracia"] > scores[BASELINE]["acuracia"] + 0.1


def test_validacao_cruzada_e_comparacao(data):
    X_train, _, y_train, _ = split(data)
    models = {name: build_models()[name] for name in (BASELINE, "Naive Bayes")}
    scores = cross_validate_models(models, X_train, y_train, n_repeats=1)
    assert len(scores) == 2 * 5
    assert summarize(scores).index[0] == "Naive Bayes"
    difference = compare_to_best(scores)
    assert difference.index.tolist() == [BASELINE]
    assert difference.loc[BASELINE, "conclusiva_ajustada"]


def test_todo_modelo_tem_nota_de_interpretabilidade():
    assert set(INTERPRETABILITY) == set(build_models()) - {BASELINE}


def test_matriz_respeita_a_direcao_de_cada_criterio():
    better = {c: 10.0 if higher else 1.0 for c, (_, _, higher, *_) in CRITERIA.items()}
    worse = {c: 1.0 if higher else 10.0 for c, (_, _, higher, *_) in CRITERIA.items()}
    matrix = pd.DataFrame([better, worse], index=["melhor", "pior"])
    assert (normalize(matrix).loc["melhor"] == 1).all()
    assert (normalize(matrix).loc["pior"] == 0).all()
    assert np.allclose(rank(matrix).loc["melhor"], 1)


def test_pesos_dos_cenarios_somam_um():
    for weights in SCENARIOS.values():
        assert sum(weights.values()) == pytest.approx(1)
