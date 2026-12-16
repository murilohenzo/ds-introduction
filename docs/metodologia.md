# Metodologia

## Decisões

| Decisão | Motivo |
| --- | --- |
| Divisão 70/30 estratificada, com semente fixa (100) | Mantém a proporção de sobreviventes e permite repetir o resultado |
| Pré-processamento dentro do `Pipeline` | Medianas, médias e categorias são aprendidas só com o treino |
| Mediana para as colunas numéricas | Sofre menos influência de valores extremos que a média |
| `Pclass` tratada como número | As classes têm uma ordem natural |
| Hiperparâmetros ajustados para todos os modelos | A comparação não depende dos valores padrão |
| Validação cruzada aninhada, 5 partes × 5 repetições | O ajuste nunca vê a parte usada para avaliar |
| Escolha pela AUC da validação cruzada no treino | O teste não participa da escolha |
| Baseline de classe majoritária | Mostra o mínimo a superar (61,6% de acurácia) |
| Outliers mantidos | São passageiros reais, sem sinal de erro de digitação |

Depois da avaliação, o modelo escolhido é treinado de novo com os 891 passageiros para gerar a submissão. As métricas publicadas são do modelo treinado só com os 70%.

## Comparação dos modelos

A diferença de AUC para o primeiro colocado (Random Forest) é calculada nas mesmas 25 partições:

| Modelo | Diferença de AUC | Intervalo de 95% | Conclusiva? |
| --- | --- | --- | --- |
| Gradient Boosting | 0,007 | -0,008 a 0,022 | não |
| Regressão Logística | 0,011 | -0,011 a 0,034 | não |
| SVM (RBF) | 0,017 | -0,005 a 0,040 | não |
| KNN | 0,019 | 0,002 a 0,037 | só sem ajuste |
| Árvore de Decisão | 0,022 | 0,001 a 0,043 | só sem ajuste |
| Naive Bayes | 0,032 | 0,004 a 0,060 | só sem ajuste |

O intervalo usa a correção de Nadeau e Bengio, porque as partições compartilham dados de treino. "Ajuste" é a correção de Bonferroni para múltiplas comparações. Uma diferença não conclusiva não prova que os modelos são iguais.

## Matriz de tradeoffs

1. **Critérios:** AUC, F1 e Brier (desempenho); desvio da AUC e sobreajuste (robustez); tempo de treino e de previsão (custo); nota de 1 a 5 (interpretabilidade).
2. **Nota relativa:** cada critério vai de 0 (pior modelo) a 1 (melhor). Os tempos usam escala logarítmica.
3. **Cenários:** os critérios de um grupo têm a mesma importância, e cada cenário pondera os quatro grupos.

| Cenário | Pesos (desempenho / robustez / custo / interpretabilidade) | Maior nota |
| --- | --- | --- |
| Desempenho | 70 / 10 / 10 / 10 | Gradient Boosting (0,81) |
| Equilibrado | 25 / 25 / 25 / 25 | empate: Árvore (0,80) e Regressão Logística (0,79) |
| Explicabilidade | 30 / 10 / 10 / 50 | Regressão Logística (0,84) |
| Baixo custo | 30 / 10 / 50 / 10 | empate: Regressão Logística e Árvore (0,79) |

No empate, a recomendação é a Regressão Logística, que tem AUC e F1 maiores que a Árvore. Se o desempenho pesa mais que cerca de metade da decisão, o Gradient Boosting passa à frente.

As notas dependem dos modelos incluídos, dos pesos e do julgamento de interpretabilidade, todos definidos em `src/titanic/tradeoffs.py`. Os tempos mudam a cada execução, então `tradeoffs.csv` e as notas podem variar um pouco.

## Correções em relação à primeira versão

A primeira versão era um único notebook, com Naive Bayes e 79,5% de acurácia.

| Problema | Correção |
| --- | --- |
| `data.fillna(data['Age'].mean())` preenchia todas as colunas e criava um quarto porto de embarque, de valor `29.69...` | Imputação separada por tipo de coluna |
| O texto falava em mediana, mas o código usava a média | Mediana nos dois |
| Valores ausentes eram preenchidos antes da divisão (vazamento de dados) | Imputação dentro do `Pipeline` |
| A curva ROC usava as previsões 0/1 e a legenda "AUC" mostrava a acurácia | Curva e AUC calculadas com probabilidades |
| A correlação -1 era descrita como "fraca" | -1 é uma correlação forte e negativa |
| F1 descrito como média ponderada | F1 é a média harmônica de precisão e recall |
| `%pip scikit-learn` não instalava a biblioteca | Dependências no `pyproject.toml` |
| Sobrevivência comparada por contagem | Comparação por taxa, pois os grupos têm tamanhos diferentes |

A acurácia do Naive Bayes passou de 79,5% para 77,6%. Os dois números **não são diretamente comparáveis**: a divisão agora é estratificada, então os passageiros do teste são outros.

## Limitações

* O teste tem só 268 passageiros: cada acerto vale cerca de 0,4 ponto percentual, e outra semente mudaria os resultados.
* O teste já foi consultado em versões anteriores do projeto. Ele não decidiu a escolha, mas não é mais um dado totalmente inédito.
* As grades de hiperparâmetros são pequenas.
* `Name`, `Ticket` e `Cabin` podem conter informação útil que não foi explorada.
* As relações encontradas são associações, não causas.
* Versões diferentes das bibliotecas podem alterar um pouco as métricas. Os resultados publicados usaram Python 3.12, scikit-learn 1.10 e pandas 3.1.
