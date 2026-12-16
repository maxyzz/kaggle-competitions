# House Prices - Advanced Regression Techniques (Kaggle)

End-to-end machine learning solution for predicting residential home prices in Ames, Iowa. Through iterative feature engineering, domain-driven ordinal encoding, hyperparameter tuning, and multi-seed ensembling, the public leaderboard score improved from a baseline of **0.12805** down to **0.11692** (RMSLE) (Top ~4–5% among leak-free tabular solutions)

---

## Project Structure

```text
02-house-prices/
├── 00-EDA.ipynb                                              # Exploratory data analysis, distributions, missing values & outlier checks
├── 01-house-prices-HistGradientBoostingRegressor-0.12805.ipynb # Baseline tree model
├── 02-house-prices-ridge-0.12054.ipynb                       # Regularized linear regression with log-transformed features
├── 03-house-prices-catboost-0.12349.ipynb                    # Symmetric trees with native categorical handling
├── 04-house-prices-lasso-0.12323.ipynb                       # L1-regularized linear model & feature selection
├── 05-house-prices-lightgbm-0.12191.ipynb                    # Leaf-wise gradient boosting with hyperparameter tuning
├── 06-house-prices-svg.ipynb                                 # Support Vector Regressor (RBF kernel) experiments
├── 07-house-prices-mlpRegressor.ipynb                        # Multi-Layer Perceptron neural network with target scaling
├── 08-house-prices-xgboost.ipynb                             # Depth-wise gradient boosting with native categoricals
├── 10-house-prices-ensemble-0.11692.ipynb                    # Final 10-Fold CV, 5-seed multi-model ensemble pipeline
└── README.md
```

---

## Leaderboard Progression

| Stage / Notebook | Model / Approach | Public Score (RMSLE) |
| :--- | :--- | :---: |
| `01-HistGradientBoostingRegressor` | Baseline HGB model | `0.12805` |
| `03-CatBoost` | Tuned CatBoost (`depth=4`, `l2_leaf_reg=3`) | `0.12349` |
| `04-Lasso` | Tuned L1 Linear Regression (`alpha=0.0004`) | `0.12323` |
| `05-LightGBM` | Tuned LightGBM (`num_leaves=14`, `colsample_bytree=0.5`) | `0.12191` |
| `02-Ridge` | Tuned L2 Linear Regression + `log1p` & `RobustScaler` | `0.12054` |
| Feature Engineering + 3-Model Blend | `Ridge + CatBoost + HGB` (10-Fold CV) | `0.11730` |
| 4-Model Blend | `RIDGE + CATBOOST + XGBOOST + LightGBM`(10-Fold CV)| `0.11764` |
| 4-Model Blend | `Ridge + CatBoost + LightGBM + HGB` (10-Fold CV) | `0.11696` |
| **`10-Ensemble (Final)`** | **5-Seed Averaged Ensemble (`Ridge + CatBoost + LightGBM + HGB`)** | **`0.11692`** |

---

## Key Engineering Highlights

* **Data Cleaning & Leak-Free Imputation:**
  * Fixed known manual entry typo in test data (`GarageYrBlt == 2207` $\rightarrow$ `2007`).
  * Imputed structural missingness (`None` / `Unknown` for absent basements, garages, fireplaces, and masonry veneer) and median-imputed `LotFrontage` and `GarageYrBlt` strictly from training statistics.
  * Filtered extreme area/price outliers in the training set (`GrLivArea > 4000` with low sale price, `LotArea > 100000`).
* **Domain-Driven Feature Engineering:**
  * Converted numerical codes representing categories (`MSSubClass`, `MoSold`) into categorical features.
  * Mapped 15+ quality and condition scales (`ExterQual`, `KitchenQual`, `BsmtQual`, `BsmtExposure`, `Functional`, `GarageFinish`, etc.) to numeric ordinal scales.
  * Created aggregate metrics (`TotalSF`, `TotalBath`, `HouseAge`, `RemodAge`, `TotalQual`, `BsmtScore`), interaction terms (`OverallQual * TotalSF`), and neighborhood-relative benchmarks (`TotalSF_vs_Neighborhood`, `Qual_vs_Neighborhood`).
* **Model-Specific Preprocessing:**
  * Applied `log1p` + `RobustScaler` + `OneHotEncoder` for `Ridge`, excluding highly collinear derived area ratios to prevent multicollinearity while keeping the full feature set for tree-based models.
* **Final Ensemble Strategy:**
  * Combined four diverse architectures across 10-Fold Cross-Validation and averaged predictions across **5 random seeds** (`[42, 100, 2024, 777, 999]`):
    * **RidgeCV:** `38.2%`
    * **CatBoostRegressor:** `37.8%`
    * **LightGBMRegressor:** `22.1%`
    * **HistGradientBoostingRegressor:** `1.9%`

---

## Tech Stack

* **Language:** Python 3.12
* **Libraries:** `pandas`, `numpy`, `scikit-learn`, `catboost`, `lightgbm`, `xgboost`, `scipy`, `kagglehub`
