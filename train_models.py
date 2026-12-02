import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.model_selection import train_test_split

from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.neural_network import MLPClassifier
from xgboost import XGBClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    roc_auc_score,
    roc_curve,
    auc,
)


# 1. φορτώνω το καθαρό πλέον dataset και προετοιμασία
df = pd.read_csv("churn_clean.csv")

target = "churn_risk_score"
X = df.drop(columns=[target])
y = df[target]

# Πετάμε αναγνωριστικά (IDs) και ημερομηνίες που δεν βοηθούν στην πρόβλεψη
drop_cols = ["security_no", "last_visit_time", "joining_date", "Unnamed: 0"]
X = X.drop(columns=[c for c in drop_cols if c in X.columns])

# Referral ID: Ομαδοποίηση όσων εμφανίζονται κάτω από 50 φορές σε "Other"
THRESH = 50
if "referral_id" in X.columns:
    counts = X["referral_id"].value_counts(dropna=False)
    rare_ids = counts[counts < THRESH].index
    X["referral_id"] = X["referral_id"].where(~X["referral_id"].isin(rare_ids), "Other")

cat_cols = X.select_dtypes(include="object").columns.tolist()
num_cols = X.select_dtypes(exclude="object").columns.tolist()


# pipeline, oneHotEncoding και scaling

preprocessor = ColumnTransformer(
    transformers=[
        ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False, min_frequency=THRESH), cat_cols),
        ("num", StandardScaler(), num_cols),
    ],
    remainder="drop",
)

# Διαχωρισμός σε Train (80%) και Test (20%)
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y
)

X_train_proc = preprocessor.fit_transform(X_train)
X_test_proc = preprocessor.transform(X_test)



# Εκπαίδευση των μοντέλων

# --- Μοντέλο 1: Logistic Regression ---
print(">>> Εκπαίδευση Logistic Regression...")
lr = LogisticRegression(solver="saga", max_iter=500, class_weight="balanced", random_state=42, n_jobs=-1)
lr.fit(X_train_proc, y_train)
pred_lr = lr.predict(X_test_proc)
prob_lr = lr.predict_proba(X_test_proc)[:, 1]

# --- Μοντέλο 2: Random Forest ---
print(">>> Εκπαίδευση Random Forest...")
rf = RandomForestClassifier(n_estimators=200, max_depth=15, min_samples_split=5, class_weight="balanced", random_state=42, n_jobs=-1)
rf.fit(X_train_proc, y_train)
pred_rf = rf.predict(X_test_proc)
prob_rf = rf.predict_proba(X_test_proc)[:, 1]

# --- Μοντέλο 3: XGBoost ---
print(">>> Εκπαίδευση XGBoost...")
xgb = XGBClassifier(n_estimators=200, learning_rate=0.05, max_depth=6, eval_metric="logloss", random_state=42, n_jobs=-1)
xgb.fit(X_train_proc, y_train)
pred_xgb = xgb.predict(X_test_proc)
prob_xgb = xgb.predict_proba(X_test_proc)[:, 1]

# --- Μοντέλο 4: Νευρωνικό Δίκτυο με EPOCHS (MLPClassifier) ---
# Εδώ ορίζονται ρητά τα Epochs μέσω του max_iter
print(">>> Εκπαίδευση Νευρωνικού Δικτύου (Neural Network)...")
mlp = MLPClassifier(
    hidden_layer_sizes=(64, 32), # 2 κρυφά επίπεδα με 64 και 32 νευρώνες
    max_iter=150,                 # Μέγιστος αριθμός Epochs
    early_stopping=True,         # Σταματάει αν συγκλίνει νωρίτερα για να μην κάνει overfitting
    n_iter_no_change=5,
    random_state=42
)
mlp.fit(X_train_proc, y_train)
pred_mlp = mlp.predict(X_test_proc)
prob_mlp = mlp.predict_proba(X_test_proc)[:, 1]
print(f"Το Νευρωνικό Δίκτυο ολοκλήρωσε την εκπαίδευση σε {mlp.n_iter_} Epochs.")



# Πίνακας σύγκρισης

models_data = {
    "Model": ["Logistic Regression", "Random Forest", "XGBoost", "Neural Network (MLP)"],
    "Accuracy": [
        accuracy_score(y_test, pred_lr),
        accuracy_score(y_test, pred_rf),
        accuracy_score(y_test, pred_xgb),
        accuracy_score(y_test, pred_mlp),
    ],
    "AUC": [
        roc_auc_score(y_test, prob_lr),
        roc_auc_score(y_test, prob_rf),
        roc_auc_score(y_test, prob_xgb),
        roc_auc_score(y_test, prob_mlp),
    ]
}

comparison_df = pd.DataFrame(models_data)
print("\n========== ΣΥΓΚΡΙΣΗ ΑΠΟΔΟΣΗΣ ΜΟΝΤΕΛΩΝ ==========\n")
print(comparison_df.round(4).to_string(index=False))



# 5. roc curves για ολα τα μοντέλα

plt.figure(figsize=(9, 6))
all_models = [
    ("Logistic Regression", prob_lr),
    ("Random Forest", prob_rf),
    ("XGBoost", prob_xgb),
    ("Neural Network", prob_mlp)
]

for name, prob in all_models:
    fpr, tpr, _ = roc_curve(y_test, prob)
    plt.plot(fpr, tpr, label=f"{name} (AUC = {auc(fpr, tpr):.3f})")

plt.plot([0, 1], [0, 1], "k--", label="Τυχαία μαντεψιά")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves - Σύγκριση 4 Μοντέλων")
plt.legend(loc="lower right")
plt.grid(True)
plt.show()