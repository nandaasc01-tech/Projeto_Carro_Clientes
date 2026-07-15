# 🚗 Previsão de Propensão de Compra de Carro (Web Purchase)

Projeto de Machine Learning para prever se um cliente irá realizar uma compra (`Purchased`) a partir de dados demográficos e de renda, comparando um modelo de baseline (**SVM**, com kernels Linear e Poly) com um modelo otimizado (**XGBoost**, com tuning de hiperparâmetros).

## 📌 Sobre o projeto

O objetivo é construir um classificador binário capaz de prever a propensão de compra de um cliente com base em três variáveis: gênero, idade e salário anual. O projeto foi dividido em duas etapas:

1. **Baseline (SVM)** — modelos de Support Vector Machine com kernels `linear` e `poly`, usados como ponto de partida para entender a separabilidade dos dados.
2. **Modelo otimizado (XGBoost)** — um `XGBClassifier` com balanceamento de classes e busca de hiperparâmetros via `RandomizedSearchCV`, usado para elevar a performance de forma significativa.

## 🗂️ Estrutura do repositório

```
├── notebooks/
│   ├── 01_modelo_svm_baseline.ipynb        # SVM com kernel Linear e Poly (treino e teste)
│   └── 02_modelo_xgboost_otimizado.ipynb   # XGBoost com RandomizedSearchCV
├── data/
│   └── README.md                           # instruções sobre o dataset
├── imagens/                                # gráficos exportados (opcional)
├── requirements.txt
├── .gitignore
└── README.md
```

## 📊 Dataset

- **Arquivo:** `CARRO_CLIENTES.csv`
- **Linhas:** 1000 clientes
- **Colunas:**
  | Coluna | Descrição |
  |---|---|
  | `User ID` | identificador do cliente (removido na modelagem) |
  | `Gender` | gênero do cliente (`Male`/`Female`, codificado com `LabelEncoder`) |
  | `Age` | idade do cliente |
  | `AnnualSalary` | salário anual do cliente |
  | `Purchased` | variável alvo — `1` se comprou, `0` caso contrário |


## 🧪 Metodologia

1. **Limpeza:** remoção da coluna `User ID`, checagem de tipos e valores nulos.
2. **Codificação:** `LabelEncoder` na coluna `Gender`.
3. **Análise exploratória:** matriz de correlação entre as variáveis numéricas.
4. **Separação treino/teste:** `train_test_split` (80/20), com estratificação por classe no notebook de XGBoost.
5. **Padronização:** `StandardScaler` aplicado antes do SVM (necessário para modelos baseados em distância/margem).
6. **Modelagem:**
   - `SVC(kernel='linear')` e `SVC(kernel='poly')`, avaliados em treino **e** teste (accuracy, classification report, matriz de confusão).
   - `XGBClassifier` com `scale_pos_weight` para lidar com desbalanceamento de classes e `RandomizedSearchCV` (20 iterações, `StratifiedKFold` de 5 folds, otimizando ROC AUC).
7. **Avaliação:** accuracy, precision, recall, f1-score, matriz de confusão e curva ROC/AUC (para o XGBoost).

## 📈 Resultados

| Modelo | Conjunto | Acurácia | Observação |
|---|---|---|---|
| SVM (kernel Linear) | Treino | 82,75% | resultado do notebook original |
| SVM (kernel Poly) | Teste | 79,00% | resultado do notebook original |
| **XGBoost otimizado** | Teste | **91%** | ROC AUC = **0,9704** |

**Sobre o XGBoost (modelo final):**
- Verdadeiros Negativos: 108 · Falsos Positivos: 12 · Falsos Negativos: 7 · Verdadeiros Positivos: 73 (de 200 amostras de teste).
- Precisão/Recall equilibrados entre as duas classes, mesmo com desbalanceamento (120 vs 80 amostras).
- As variáveis com maior importância no modelo (`feature_importances_`) coincidem com as que apresentaram maior correlação com `Purchased` na matriz de correlação.

**Conclusão:** o XGBoost otimizado superou claramente o SVM (linear ou poly), o que é esperado dado o tuning de hiperparâmetros e o tratamento de desbalanceamento — sendo o modelo recomendado para uso em produção.

## ⚙️ Como executar

```bash
# 1. Clone o repositório
git clone <url-do-seu-repositorio>
cd <nome-do-repositorio>

# 2. Crie um ambiente virtual (opcional, mas recomendado)
python -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Coloque o arquivo CARRO_CLIENTES.csv na pasta data/ (veja data/README.md)

# 5. Rode os notebooks em ordem
jupyter notebook notebooks/01_modelo_svm_baseline.ipynb
jupyter notebook notebooks/02_modelo_xgboost_otimizado.ipynb
```

## 🛠️ Tecnologias

- Python 3.13
- pandas / numpy
- scikit-learn
- xgboost
- seaborn / matplotlib
- Jupyter Notebook

## ✍️ Autoria

Projeto desenvolvido por Fernanda como prática de Machine Learning (classificação binária), comparando modelos de baseline (SVM) com um modelo otimizado (XGBoost).
