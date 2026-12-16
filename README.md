# Introdução a Data Science com o Titanic

Um estudo didático, em português, de classificação binária: prever quais passageiros do [Titanic](https://www.kaggle.com/c/titanic) sobreviveram. O projeto passa por análise exploratória, pré-processamento, comparação de modelos e avaliação.

## Resultados

Sete modelos foram comparados por validação cruzada aninhada no treino (623 passageiros) e avaliados no teste (268 passageiros):

| Modelo | AUC (validação cruzada) | AUC (teste) | Acurácia (teste) | F1 (teste) |
| --- | --- | --- | --- | --- |
| Random Forest | 0,858 ± 0,031 | 0,894 | 82,5% | 0,766 |
| Gradient Boosting | 0,851 ± 0,031 | 0,895 | 83,6% | 0,766 |
| Regressão Logística | 0,846 ± 0,035 | 0,855 | 79,1% | 0,725 |
| SVM (RBF) | 0,840 ± 0,038 | 0,859 | 78,4% | 0,721 |
| KNN | 0,838 ± 0,035 | 0,855 | 79,9% | 0,738 |
| Árvore de Decisão | 0,835 ± 0,032 | 0,868 | 81,7% | 0,726 |
| Naive Bayes | 0,825 ± 0,031 | 0,831 | 77,6% | 0,727 |
| Baseline (classe majoritária) | 0,500 | 0,500 | 61,6% | 0,000 |

O Random Forest tem a maior AUC na validação cruzada, mas a vantagem sobre Gradient Boosting, Regressão Logística e SVM não é conclusiva. Com a correção para múltiplas comparações, ela não é conclusiva contra nenhum dos seis.

### Qual modelo usar?

| Prioridade | Modelo |
| --- | --- |
| Explicar as previsões, ou um equilíbrio geral | **Regressão Logística** (recomendado para este projeto) |
| Só a qualidade da previsão | Gradient Boosting ou Random Forest |
| Regras fáceis de seguir | Árvore de Decisão |

![Matriz de tradeoffs entre os sete modelos, com desempenho, robustez, custo e interpretabilidade](reports/figures/tradeoffs.png)

A cor compara os modelos entre si e amplia diferenças pequenas, então leia sempre o valor. A nota de interpretabilidade é um julgamento, não uma medida. Os detalhes estão no [notebook de tradeoffs](notebooks/03_tradeoffs.ipynb).

## Como executar

Requer Python 3.12 ou superior. Na raiz do projeto, crie o ambiente virtual:

```
python -m venv .venv
```

Ative-o com `.venv\Scripts\Activate.ps1` (Windows PowerShell) ou `source .venv/bin/activate` (Linux e macOS) e instale o projeto:

```
python -m pip install -e ".[dev]"
```

Depois:

| Comando | O que faz |
| --- | --- |
| `jupyter lab` | abre os notebooks |
| `python -m titanic.train` | compara, treina e avalia os modelos |
| `python -m pytest` | roda os testes |
| `ruff check .` | verifica o estilo do código |

O treino leva cerca de um minuto e atualiza as métricas e os gráficos em `reports/`. Também gera o modelo final (`models/model.joblib`), o de maior AUC na validação cruzada, e a submissão do Kaggle (`reports/submission.csv`), que ficam fora do Git.

## Estrutura

```
├── data/raw/titanic/     dados originais do Kaggle (não editar)
├── docs/                 dicionário de dados e metodologia
├── notebooks/
│   ├── 01_analise_exploratoria.ipynb
│   ├── 02_modelagem.ipynb
│   └── 03_tradeoffs.ipynb
├── reports/              métricas e gráficos gerados pelo treino
├── src/titanic/
│   ├── data.py           leitura e divisão dos dados
│   ├── eda.py            apoio à análise exploratória
│   ├── models.py         pré-processamento, modelos e validação cruzada
│   ├── evaluate.py       métricas e gráficos
│   ├── tradeoffs.py      matriz de tradeoffs e cenários
│   └── train.py          fluxo completo
├── tests/                testes automatizados
└── pyproject.toml        dependências e configuração
```

## Documentação

* [Dicionário de dados](docs/dicionario-de-dados.md): colunas, valores ausentes e uso no modelo.
* [Metodologia](docs/metodologia.md): decisões, correções em relação à primeira versão e limitações.
