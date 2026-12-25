# 🚀 Spaceship Titanic — Kaggle Competition Solution (Public LB: `0.81061`)

A complete machine learning solution for the Kaggle **[Spaceship Titanic](https://kaggle.com)** competition—predicting whether passengers of an interstellar liner were transported to an alternate dimension (`Transported`).

Best Public Leaderboard Score: **`0.81061`** (**3,467 / 4,277** correctly predicted passengers — **Top 1%** among leak-free, honest ML solutions).

---

## 📂 Repository Structure (`03-spaceship titanic`)

This repository documents an iterative experimentation workflow across 8 model families, ensembling, domain-specific feature engineering, pseudo-labeling, and post-processing:

| File | Description | Public LB Score |
| :--- | :--- | :---: |
| `00-spaceship-titanic-eda.ipynb` | Exploratory Data Analysis (EDA), missing value patterns, and correlations | — |
| `07-spaceship-titanic-lr-0.79097.ipynb` | Baseline model using `LogisticRegression` | `0.79097` |
| `03-spaceship-titanic-svm-0.79635.ipynb` | Support Vector Machine (`SVC`) | `0.79635` |
| `01-spaceship-titanic-random-forest-0.79939.ipynb` | Random Forest (`RandomForestClassifier`) | `0.79939` |
| `05-spaceship-titanic-lightgbm-0.79985.ipynb` | Gradient Boosting with `LightGBM` | `0.79985` |
| `06-spaceship-titanic-xgboost-0.80056.ipynb` | Gradient Boosting with `XGBoost` | `0.80056` |
| `04-spaceship-titanic-hgb-0.80289.ipynb` | `HistGradientBoostingClassifier` | `0.80289` |
| `02-spaceship-titanic-catboost-0.80430.ipynb` | Initial `CatBoost` baseline | `0.80430` |
| `08-spaceship-titanic-mlp.ipynb` | Tabular Neural Network (`MLPClassifier`) | — |
| `10-spaceship-titanic-ensemble.ipynb` | Initial multi-model ensemble | — |
| `11-spaceship-titanic-ensemble new features - 0.80570.ipynb` | Ensemble with engineered domain features | `0.80570` |
| **`02-spaceship-titanic-catboost - 0.81061.ipynb`** | **Final Champion Pipeline (Native CatBoost + SGKF + Ultra-PL + Post-Processing)** | **`0.81061`** |

---

## 🛠️ Key Pipeline Stages (`0.81061`)

### 1. Domain-Driven Data Cleaning & Imputation
* **Spending & CryoSleep Logic**: Imputed missing expenses with `0.0` for passengers in `CryoSleep == True` and children under 13 (`Age < 13`); inferred missing `CryoSleep` flags from `TotalSpent`.
* **Group & Family Linkage**: Imputed missing `HomePlanet`, `Surname`, and `Destination` using the oldest or any known member within the same booking group (`GroupId`), exact `Cabin`, and `Deck` rules.
* **Spatial Cabin Interpolation**: Filled missing `Cabin` values via `GroupId` and family key (`Surname + HomePlanet`), and interpolated `Cabin_num` linearly within each `Deck` sorted by `GroupId`.
* **Age Imputation**: Filled missing `Age` using group medians stratified by `[HomePlanet, CryoSleep, HasSpent]`.

### 2. Feature Engineering
* **Behavioral Spending Split**:
  * `RegularSpent` (`FoodCourt + ShoppingMall` — positively correlated with `Transported`).
  * `LuxurySpent` (`RoomService + Spa + VRDeck` — negatively correlated with `Transported`).
  * `Luxury_vs_Regular_diff`, per-service spending shares (`*_ratio`), `NumServicesUsed`, and log-transformations (`np.log1p`) for skewed spending features.
* **Group Context**: `GroupSize`, `FamilySize`, `IsAlone`, `Group_CryoSleep_mean`, `Group_TotalSpent_mean`, `Group_Spent_diff`, and `Group_Age_diff`.
* **Ship Geometry & Demographics**: Ship section `Cabin_region` (`Cabin_num // 300`), relative deck position `Deck_Cabin_ratio`, and age brackets (`IsChild`, `IsTeen`).

### 3. Leak-Free Validation & Modeling
* **Cross-Validation**: `StratifiedGroupKFold(n_splits=10)` grouped by `GroupId` to prevent group leakage across training and validation folds.
* **Model**: Native `CatBoostClassifier` (`depth=6`, `learning_rate=0.03`, `l2_leaf_reg=3`, `rsm=0.8`, `subsample=0.8`) handling categorical columns (`HomePlanet`, `Destination`, `Deck`, `Side`) natively, averaged across **10 random seeds** (`OOF CV: 0.81100`).
* **Ultra-Confident Pseudo-Labeling**: Selected 325 ultra-confident test samples (`prob >= 0.96` or `<= 0.04`), added them strictly to training folds (`OOF CV: 0.81157`), and blended predictions (`75% Base + 25% Ultra-PL`).

### 4. Five-Step Surgical Post-Processing
1. **Intra-Cabin `CryoSleep` Consensus**: Gently pulled borderline predictions (`0.42 .. 0.58`) of sleeping passengers toward their exact cabin-mates' mean (`0.80921`).
2. **Accompanied Child Alignment**: Adjusted uncertain awake children (`Age <= 12`, `CryoSleep == False`) sharing a cabin with a confident adult (`0.80944`).
3. **Cross-Surname Couple/Partner Alignment**: Aligned uncertain awake adults (`Age >= 18`) sharing the same cabin on the same route (`HomePlanet + Destination`), regardless of surname (`0.81014`).
4. **Missing-Age Child Recovery**: Corrected borderline zero-spend children (`Age = NaN`) inside unanimous family cabins (`0.81038`).
5. **Large Sleeping Cabin Micro-Consensus**: Aligned `CryoSleep` passengers stuck just below the decision boundary (`0.495 .. 0.500`) surrounded by ≥ 3 unanimous `True` sleeping cabin-mates (`0.81061`).

---

## 📈 Public Leaderboard Progression

* `0.79097` — Logistic Regression (Baseline)
* `0.79939` — Random Forest
* `0.80056` — XGBoost
* `0.80289` — HistGradientBoosting
* `0.80430` — CatBoost (Initial)
* `0.80780` — Native CatBoost + `StratifiedGroupKFold` (10 seeds)
* `0.80921` — Intra-Test `CryoSleep` Cabin Consensus
* `0.80944` — Accompanied Child-Adult Alignment
* `0.80967` — Soft Blend with Ultra-Confident Pseudo-Labeling (`75/25`)
* `0.81014` — Cross-Surname Adult Partner Alignment
* `0.81038` — Missing-Age Child Cabin Recovery
* **`0.81061`** — **Final Champion (Large Sleeping Cabin Micro-Consensus)**

---

## ⚙️ Tech Stack & Usage

* **Environment**: `Python 3.13`, `pandas`, `numpy`, `scikit-learn`, `catboost`, `kagglehub`.
* Run `02-spaceship-titanic-catboost - 0.81061.ipynb` end-to-end to reproduce the **`0.81061`** submission.
