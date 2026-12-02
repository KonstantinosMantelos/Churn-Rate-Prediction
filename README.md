# 📉 Customer Churn Prediction

![Python](https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white)
![pandas](https://img.shields.io/badge/pandas-150458?logo=pandas&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-F7931E?logo=scikitlearn&logoColor=white)
![XGBoost](https://img.shields.io/badge/XGBoost-189FDD)
![PyTorch](https://img.shields.io/badge/PyTorch-EE4C2C?logo=pytorch&logoColor=white)
![Status](https://img.shields.io/badge/status-thesis-success)

> Bachelor's thesis, **Department of Informatics, University of Piraeus**
> Author: **Konstantinos Mantelos**

This project predicts which customers are likely to **churn** (stop using a service). It compares classical machine-learning models with a neural network. Spotting at-risk customers early lets a business act on retention before revenue is lost.

---

## 🏆 Results

| Model | Accuracy | ROC-AUC |
|---|:---:|:---:|
| Logistic Regression | 0.8723 | 0.9601 |
| Random Forest | 0.9317 | **0.9755** |
| **XGBoost** | **0.9340** | 0.9753 |
| Neural Network (MLP) | 0.9217 | 0.9720 |

**Key takeaways**
- **XGBoost** has the best accuracy (93.4%). **Random Forest** has the best AUC (0.9755). The two are effectively tied.
- Tree-based ensembles beat the linear baseline by about **6 points of accuracy**. That points to non-linear relationships between the features and churn.
- The **MLP** comes close to the ensembles but doesn't beat them. This is common on tabular data, where gradient-boosted trees are usually the strongest choice.
- Every model scores an AUC above **0.96**, so they all separate churners from non-churners well.

---

## 📊 Dataset

<!-- TODO: replace with your dataset details -->
- **Source:** `<dataset name / link>`
- **Size:** `<N>` customers × `<M>` features
- **Target:** `Churn` (1 = churned, 0 = retained)
- **Class balance:** `<x% churn>`

---

## 🔬 Methodology

1. **Data cleaning**: handling missing values, removing duplicates, fixing types
2. **Exploratory Data Analysis**: distributions, correlations, churn rate by segment
3. **Feature engineering**: encoding categorical variables, scaling numerical features
4. **Train / test split**: stratified, to keep the churn ratio the same in both sets
5. **Modelling**
   - Logistic Regression (baseline)
   - Random Forest
   - XGBoost
   - Multi-Layer Perceptron (PyTorch)
6. **Evaluation**: Accuracy and ROC-AUC on the held-out test set

---

## 📁 Project Structure

<!-- TODO: adjust to match your actual files -->
```
CHURN/
├── data/               # raw & processed datasets
├── notebooks/          # EDA and experiments
├── src/                # preprocessing, training, evaluation scripts
├── results/            # metrics, plots
├── requirements.txt
└── README.md
```

---

## ⚙️ Installation & Usage

```bash
# clone the repository
git clone https://github.com/<your-username>/churn-prediction.git
cd churn-prediction

# create a virtual environment
python -m venv venv
venv\Scripts\activate        # Windows
# source venv/bin/activate   # macOS / Linux

# install dependencies
pip install -r requirements.txt

# run the pipeline
python main.py
```

---

## 🛠️ Tech Stack

**Python** · **pandas** · **NumPy** · **scikit-learn** · **XGBoost** · **PyTorch** · **Matplotlib / Seaborn**

---

## 🚀 Future Work

- Hyperparameter tuning (Optuna / GridSearchCV)
- Add Precision, Recall and F1, which matter for imbalanced churn data
- Model explainability with **SHAP**, to show *why* a customer is predicted to churn
- Deploy the best model as a simple API or Streamlit dashboard

---

## 📬 Contact

**Konstantinos Mantelos**
[LinkedIn](<your-linkedin-url>) · [Email](mailto:<your-email>)
