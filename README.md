# 🏆 Kaggle Competitions & Data Science Portfolio

Welcome to my repository with solutions, exploratory data analysis (EDA), and machine learning pipelines for [Kaggle](https://kaggle.com) competitions. 

The goal of this repository is to practice end-to-end ML workflows: from data cleaning and feature engineering to model validation, hyperparameter tuning, and structured code organization.

🔗 **My Kaggle Profile:** [https://www.kaggle.com/maximzatsepin](https://www.kaggle.com/maximzatsepin)

---

## 📊 Competitions Overview

| # | Competition | Task Type | Key Techniques & Models | Best Score | Leaderboard | Solution |
| :-: | :--- | :--- | :--- | :-: | :-: | :-: |
| 01 | [Titanic - Machine Learning from Disaster](https://kaggle.com) | Binary Classification | Feature Engineering, CatBoost, Stacking, Random Forest, Logistic Regression | `0.80143` (Accuracy) | Top 10% | [Folder](./01-titanic) |
| 02 | *Next Competition Name* | *NLP / CV / Tabular* | *In progress...* | `-` | `-` | `-` |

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
├── .gitignore           # Ignored data files, model weights, and system cache
├── requirements.txt     # Core Python dependencies
└── README.md            # Main portfolio overview
```

---

## 🛠️ Tech Stack

* **Languages:** Python 3.12.10
* **Data Manipulation:** Pandas, NumPy, Polars
* **Visualization:** Matplotlib, Seaborn, Plotly
* **Machine Learning:** Scikit-learn, LightGBM, XGBoost, CatBoost
* **Deep Learning:** PyTorch 
* **Experiment Tracking & Tuning:** Optuna, MLflow 

---

## 🚀 How to Run Locally

1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd kaggle-competitions
   ```

2. **Create a virtual environment and install dependencies:**
   ```bash
   python -m venv venv
   source venv/bin/activate  # On Windows: venv\Scripts\activate
   pip install -r requirements.txt
   ```

3. **Download data:**
   Data files are excluded from this repository via `.gitignore`. You can download them directly from the respective Kaggle competition page or via Kaggle API:
   ```bash
   kaggle competitions download -c titanic -p 01-titanic/data/
   ```
