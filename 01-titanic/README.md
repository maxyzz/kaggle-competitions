# Titanic - Machine Learning from Disaster

Solution and experiments for the classic [Kaggle Titanic Competition](https://kaggle.com).

**Best Kaggle Public Leaderboard Score:** `0.80143` (Top ~5–7% among leak-free tabular solutions)

---

## Project Structure

```text
01-titanic/
├── 01-titanic-random-forest-0.80143.ipynb   # Best submission: 7-seed Random Forest pipeline
├── 02-titanic-catboost-0.79665.ipynb        # 7-seed CatBoost Classifier with native categoricals
├── 03-titanic-lr-0.77751.ipynb              # Logistic Regression with log-Fare & OneHotEncoder
├── 04-titanic-ensemble-0.79904.ipynb        # Soft-voting weighted blend (RF + CatBoost + LogReg)
├── 10-titanic-experiments.ipynb             # EDA, HistGradientBoosting, feature selection & tuning
└── README.md
```

---

## Model Comparison & Results

All models were evaluated using a **leak-free 5-Fold Stratified Cross-Validation** (recomputing group-level target features strictly inside each fold) before generating test predictions.

| Notebook | Model Architecture | 5-Fold CV Accuracy | Kaggle LB Score | Notes |
| :--- | :--- | :---: | :---: | :--- |
| `01-titanic-random-forest-0.80143.ipynb` | **Random Forest (7-seed average)** | **0.8485** | **0.80143** | `max_depth=6`, `min_samples_leaf=5`, `max_features='sqrt'` |
| `04-titanic-ensemble-0.79904.ipynb` | **Weighted Blend (RF + CB + LR)** | ~0.8440 | `0.79904` | Weights: `0.50 RF + 0.35 CatBoost + 0.15 LogReg` |
| `02-titanic-catboost-0.79665.ipynb` | **CatBoost (7-seed average)** | `0.8440` | `0.79665` | `depth=4`, `l2_leaf_reg=5.0`, `iterations=380` |
| `03-titanic-lr-0.77751.ipynb` | **Logistic Regression** | `0.8440` | `0.77751` | `C=10.0`, `StandardScaler`, `log1p(Fare)` |
| `10-titanic-experiments.ipynb` | **experiments (HistGradientBoosting)** | `0.8380` | `0.78708` | Baseline boosting & permutation importance analysis |

---

## Key Feature Engineering & Insights

1. **Title Extraction & Age Imputation (`Title`, `Age`):**
   - Extracted honorifics (`Mr`, `Mrs`, `Miss`, `Master`, `Other`) and mapped rare European/noble synonyms (`Mlle`, `Ms`, `Mme`, `Lady`, `Countess`, `Dona`).
   - Imputed missing `Age` values using group medians conditioned on `['Title', 'Pclass']`.
2. **Leak-Free Family Survival (`Family_Survival`):**
   - Grouped passengers by `['Surname', 'Fare']` to identify families and traveling groups.
   - Assigned survival signals (`1.0` if at least one relative survived, `0.0` if all known relatives perished, `0.5` if unknown) while strictly excluding the target passenger during training and validation.
3. **Additional Signal Features:**
   - `Has_Brackets`: Binary flag detecting maiden/alternative names in parentheses (strong proxy for marital status and record completeness).
   - `Family_size`: Total party size (`SibSp + Parch + 1`).
4. **Feature Selection via Permutation Importance:**
   - Dropping noisy or high-cardinality features (`Cabin`/`Deck`, `Name_Length`, `Fare_per_person`, `Ticket_prefix`) improved generalization and prevented overfitting on the 891-row training set.
   - Final 10-feature core: `Title`, `Family_Survival`, `Embarked`, `Age`, `Has_Brackets`, `Fare`, `Pclass`, `Parch`, `Sex`, `Family_size`.

---

## How to Run

1. Install dependencies from the root directory:
   ```bash
   pip install -r ../requirements.txt
   ```
2. Ensure your Kaggle API credentials (`kaggle.json`) are configured so `kagglehub` can download the competition dataset automatically.
3. Run `01-titanic-random-forest-0.80143.ipynb` to reproduce the best submission (`submission.csv`).
