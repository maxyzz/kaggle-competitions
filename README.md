# 🏆 Kaggle Competitions & Data Science Portfolio

Welcome to my repository of solutions, exploratory data analysis (EDA), and machine learning pipelines for [Kaggle](https://kaggle.com) competitions.

The goal of this repository is to practice end-to-end ML workflows: data cleaning, feature engineering, cross-validation, model tuning, ensembling, and reproducible submission generation.

🔗 **My Kaggle Profile:** [https://kaggle.com](https://kaggle.com)

---

## 📊 Competitions Overview

| # | Competition | Task Type | Key Techniques & Models | Best Score | Leaderboard | Solution |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: |
| 01 | [Titanic - Machine Learning from Disaster](https://kaggle.com) | Binary Classification | Feature engineering, Random Forest, CatBoost, Logistic Regression, weighted blend | `0.80143` Accuracy | Top ~5-7% | [Folder](./01-titanic) |
| 02 | [House Prices - Advanced Regression Techniques](https://kaggle.com) | Tabular Regression | Feature engineering, Ridge, CatBoost, LightGBM, HistGradientBoosting, 5-seed ensemble | `0.11692` RMSLE | Top ~4-5% | [Folder](./02-house-prices) |
| 03 | [Spaceship Titanic](https://kaggle.com) | Binary Classification | Domain imputation, Native CatBoost, StratifiedGroupKFold (10 seeds), ultra-confident pseudo-labeling, intra-cabin post-processing | `0.81061` Accuracy | Top ~1% | [Folder](./03-spaceship%20titanic) |

---

## 🗂️ Repository Structure

Each competition is organized into a standalone directory with reproducible code:

```text
kaggle-competitions/
├── 01-titanic/
│   ├── ...              # Notebooks 01, 02, 03 ... 
│   └── README.md        # Detailed problem description, hypotheses, and results
├── 02-house-prices/
│   ├── ...              # Notebooks 01, 02, 03 ... 
│   └── README.md        # Detailed problem description, hypotheses, and results
├── 03-spaceship titanic/
│   ├── ...              # Notebooks 00, 01, 02 ... 
│   └── README.md        # Detailed problem description, hypotheses, and results
├── .gitignore           # Ignored data files, model weights, and system cache
├── requirements.txt     # Core Python dependencies
└── README.md            # Main portfolio overview
```

---

## 🛠️ Tech Stack

* **Languages:** Python 3.12 / 3.13
* **Data Manipulation:** Pandas, NumPy
* **Visualization:** Matplotlib, Seaborn, Plotly
* **Machine Learning:** Scikit-learn, LightGBM, XGBoost, CatBoost
* **Experimentation:** KaggleHub, cross-validation, multi-seed model averaging, pseudo-labeling, domain post-processing

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd kaggle-competitions
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv .venv
   # Windows
   .venv\Scripts\activate
   # macOS/Linux
   source .venv/bin/activate
   pip install -r requirements.txt
   ```

3. **Download data:**
   Competition data is excluded from this repository via `.gitignore`. Download it directly from Kaggle or use the Kaggle API:
   ```bash
   # Titanic
   kaggle competitions download -c titanic -p 01-titanic

   # House Prices
   kaggle competitions download -c house-prices-advanced-regression-techniques -p 02-house-prices

   # Spaceship Titanic
   kaggle competitions download -c spaceship-titanic -p "03-spaceship titanic"
   ```
