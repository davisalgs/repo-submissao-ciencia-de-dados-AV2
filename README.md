# Repositório de Submissão — Previsão de Preços de Imóveis

Este repositório contém **somente o necessário para a avaliação automatizada** da competição (Seção 3.A do enunciado). Para o histórico de desenvolvimento, notebooks de EDA, ablações, ajuste de hiperparâmetros e relatório técnico, consulte o repositório de desenvolvimento.

---

## Equipe

- **Mateus Mello Souza** 
- **Davi Salgueiro Segundo**
- **João Gustavo Nobre**
- **Alisson Frota**

## Resultados de validação

| Métrica | Valor | Comparação |
|---|---|---|
| **RMSLE** | **0,11962 ± 0,01070** | -31,8% vs baseline do professor (0,17543) |
| **MAE** | **R\$ 14.509** | erro médio de aprox. R\$ 14,5 mil por imóvel |
| **R²** | **0,8966** | 89,7% da variância explicada |
| Tempo de inferência | 2,02 s sobre 1.459 linhas | bem abaixo do limite de 1 min |

Avaliados via `RepeatedKFold(n_splits=5, n_repeats=3, random_state=42)` no repositório de desenvolvimento.

---

## Arquivos

| Arquivo | Função |
|---|---|
| `pipeline.py`            | Ponto de entrada. Função `prever_precos(caminho_csv) -> np.ndarray`. |
| `modelo.joblib`          | Modelo treinado serializado (~520 KB). |
| `src/preprocessing.py`   | Transformadores customizados referenciados pelo pickle do modelo. |
| `src/__init__.py`        | Marcador de pacote. |
| `train_final_model.py`   | Re-treina o modelo a partir de `treino.csv` (opcional; o `modelo.joblib` já vem pronto). |
| `treino.csv`             | Conjunto de treino, mantido apenas para reprodutibilidade. |
| `requirements.txt`       | Dependências de execução. |

---

## Como o avaliador executa

```bash
pip install -r requirements.txt
python -c "from pipeline import prever_precos; print(prever_precos('teste_secreto.csv'))"
```

A função `prever_precos(caminho_csv)` retorna um `numpy.ndarray` 1-D de `float64`, uma predição por linha do CSV de entrada, na mesma ordem das linhas, sem coluna de `Id`, sem `NaN`, sem `inf`, sem valores negativos.

Também é possível executar como script para um *smoke test*:
```bash
python pipeline.py teste_publico.csv
```

---

## Contrato de saída (Seção 3.A do enunciado)

- Tipo de retorno: `numpy.ndarray` (também aceita `list` ou `pd.Series` segundo o enunciado, mas usamos `ndarray`).
- Forma: 1-D, comprimento igual ao número de linhas do CSV de entrada.
- Conteúdo: apenas valores contínuos de `SalePrice` em dólares; sem coluna de `Id`.
- Garantias: todos os valores são finitos (`np.isfinite(...).all()`) e não-negativos.

Asserts equivalentes estão embutidos na seção `if __name__ == "__main__":` de `pipeline.py`.

---

## Pipeline interno do modelo

```
Raw CSV (1459 rows × 80 cols)
  → drop "Id"
  → clean_data           (NA-as-absent imputation; LotFrontage medians by Neighborhood)
  → OrdinalQualityMapper (Po<Fa<TA<Gd<Ex mapped to integers)
  → FeatureEngineer      (+TotalSF, +TotalBath, +HouseAge, +RemodAge, has_* flags, ...)
  → NeighborhoodTierBinner (5-tier qcut by mean log-price, fit on train only)
  → ColumnTransformer    (median + StandardScaler on numerics; mode + OneHotEncoder
                          on categoricals; OHE uses handle_unknown="ignore")
  → GradientBoostingRegressor (lr=0.041, n=489, depth=3, subsample=0.64,
                               max_features=0.52, min_samples_leaf=16, ...)
  → TransformedTargetRegressor(log1p / expm1)
  → np.maximum(preds, 0)
```

Todos os passos são reajustados no treino dentro de cada *fold* da validação cruzada (sem vazamento), conforme dica de Seção 6 do enunciado.

---

## Reprodutibilidade

Para re-treinar o modelo do zero (idempotente: produz o mesmo `modelo.joblib`):

```bash
python train_final_model.py
```

A semente está fixada em `random_state=42` em todos os componentes estocásticos (split de fold, `GradientBoostingRegressor`, `subsample`, `max_features`).
