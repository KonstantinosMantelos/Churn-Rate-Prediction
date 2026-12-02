import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# 1. φόρτωμα δεδομένων

# Φορτώνω το αρχικό csv που έχει όλα τα θέματα μέσα
df = pd.read_csv("churn.csv")
print(f"Αρχικό μέγεθος dataset: {df.shape}")

# Αν υπάρχει άκυρη στήλη τύπου 'Unnamed: 0', τη σουτάρω κατευθείαν από τώρα
if "Unnamed: 0" in df.columns:
    df.drop(columns=["Unnamed: 0"], inplace=True)

# Όπου έχει βάλει ο άλλος ερωτηματικό '?', το κάνω 'Unknown' για να μην σκάει
df.replace("?", "Unknown", inplace=True)



# 2. καθαρισμός και διόρθωση αρνητικών και περίερων τιμών

# --- avg_frequency_login_days ---
# Κάποια νούμερα ήταν περασμένα σαν κείμενο, τα γυρνάω σε αριθμούς
df["avg_frequency_login_days"] = pd.to_numeric(df["avg_frequency_login_days"], errors="coerce")

# Κρατάω flag: 1 αν είχε αρνητική τιμή (bug συστήματος), 0 αν ήταν κομπλέ
df["avg_frequency_negative"] = (df["avg_frequency_login_days"] < 0).astype(int)

# Βρίσκω τη διάμεσο μόνο από τα σωστά (>= 0) και αντικαθιστώ τα αρνητικά & τα κενά
median_freq = df.loc[df["avg_frequency_login_days"] >= 0, "avg_frequency_login_days"].median()
df.loc[df["avg_frequency_login_days"] < 0, "avg_frequency_login_days"] = median_freq
df["avg_frequency_login_days"].fillna(median_freq, inplace=True)


# --- days_since_last_login ---
# Το -999 σημαίνει 'δεν μπήκε ποτέ στο site', οπότε φτιάχνω δικό του flag
df["never_logged_in"] = (df["days_since_last_login"] == -999).astype(int)
df["days_since_last_login"] = df["days_since_last_login"].replace(-999, np.nan)

# Ό,τι έμεινε κενό, το γεμίζω με τη διάμεσο
median_login = df["days_since_last_login"].median()
df["days_since_last_login"].fillna(median_login, inplace=True)


# --- avg_time_spent ---
# Δεν παίζει να κάθισε αρνητικά λεπτά, οπότε κρατάω flag και διορθώνω με median
df["avg_time_spent_negative"] = (df["avg_time_spent"] < 0).astype(int)
median_time = df.loc[df["avg_time_spent"] >= 0, "avg_time_spent"].median()
df.loc[df["avg_time_spent"] < 0, "avg_time_spent"] = median_time


# --- points_in_wallet ---
# Αντίστοιχα και για τους πόντους: αρνητικοί πόντοι δεν υπάρχουν
df["negative_points"] = (df["points_in_wallet"] < 0).astype(int)
median_wallet = df.loc[df["points_in_wallet"] >= 0, "points_in_wallet"].median()
df.loc[df["points_in_wallet"] < 0, "points_in_wallet"] = median_wallet
df["points_in_wallet"].fillna(median_wallet, inplace=True)



# 3. κατηγορικές στήλες με κενά

df["region_category"].fillna("Unknown", inplace=True)
df["preferred_offer_types"].fillna("Unknown", inplace=True)

# 4. outliers and plots

# Τσεκάρω ποιες στήλες ξεφεύγουν πολύ σε τιμές για να έχω εικόνα
num_cols = df.select_dtypes(include=["number"]).columns.tolist()
outlier_report = []

for col in num_cols:
    val = df[col].dropna()
    q1 = val.quantile(0.25)
    q3 = val.quantile(0.75)
    iqr = q3 - q1
    lower = q1 - 1.5 * iqr
    upper = q3 + 1.5 * iqr
    
    total_outliers = ((val < lower) | (val > upper)).sum()
    outlier_report.append({"column": col, "outliers_count": int(total_outliers)})

outlier_df = pd.DataFrame(outlier_report).sort_values(by="outliers_count", ascending=False)
print("\n--- OUTLIERS REPORT ---")
print(outlier_df.head(10))

# Πετάω και δύο γραφήματα να δω πώς απλώνονται οι τιμές
plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
sns.boxplot(x=df["avg_transaction_value"])
plt.title("Boxplot: Αξία Συναλλαγών")

plt.subplot(1, 2, 2)
sns.histplot(df["avg_time_spent"], bins=30, kde=True)
plt.title("Histogram: Χρόνος στο Site")
plt.tight_layout()
plt.show()



# 5. αποθηκεύω το τελικό αρχείο csv με καθαρά πλέον δεδομένα

df.to_csv("churn_clean.csv", index=False)
print("\nΤο dataset καθαρίστηκε κομπλέ και σώθηκε ως 'churn_clean.csv'!")