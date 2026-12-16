# Dicionário de dados

Fonte: [competição Titanic do Kaggle](https://www.kaggle.com/c/titanic).

* `data/raw/titanic/train.csv`: 891 passageiros, com a coluna `Survived`.
* `data/raw/titanic/test.csv`: 418 passageiros, sem `Survived`. Serve só para a submissão ao Kaggle.

| Coluna | Descrição | Valores | Nulos (train) | Nulos (test) | No modelo |
| --- | --- | --- | --- | --- | --- |
| PassengerId | Identificador | inteiro | 0 | 0 | não |
| Survived | Sobreviveu (alvo) | 0 = não, 1 = sim | 0 | não existe | alvo |
| Pclass | Classe do bilhete | 1, 2, 3 | 0 | 0 | sim |
| Name | Nome, com título | texto | 0 | 0 | não |
| Sex | Sexo | male, female | 0 | 0 | sim |
| Age | Idade em anos (fracionada para bebês) | número | 177 | 86 | sim |
| SibSp | Irmãos e cônjuges a bordo | inteiro | 0 | 0 | sim |
| Parch | Pais e filhos a bordo | inteiro | 0 | 0 | sim |
| Ticket | Número do bilhete | texto | 0 | 0 | não |
| Fare | Tarifa paga | número | 0 | 1 | sim |
| Cabin | Número da cabine | texto | 687 | 327 | não |
| Embarked | Porto de embarque | C = Cherbourg, Q = Queenstown, S = Southampton | 2 | 0 | sim |
