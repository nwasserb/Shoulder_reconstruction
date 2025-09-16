from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score, roc_curve
import matplotlib.pyplot as plt

# === CONFIG ===
FILE_PATH = "alex-dataset-dec2024_241019 Bdd Alex coiffe (1).xlsx"
SHEET_NAME = "ARCR Database"
ASES_MCID = 17.5  # Update this if the team confirms a different threshold
Constant_MCID = 10.4  # Used later if needed

# === LOAD DATA ===
df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)

# === FILTER FOR COMPLETE CASES ===
required_columns = ['Pre_SSV', 'Pre_VAS_Pain', 'Pre_ASES', 'Pre_Constant',
                    'Post_LFU_ASES', 'Post_LFU_Constant']
df_clean = df.dropna(subset=required_columns).copy()

# === OUTCOME LABEL: MCID HIT (ASES) ===
df_clean['Delta_ASES'] = df_clean['Post_LFU_ASES'] - df_clean['Pre_ASES']
df_clean['mcid_hit_ASES'] = (df_clean['Delta_ASES'] >= ASES_MCID).astype(int)

# === CREATE RATIOS ===
df_clean['r1_SSV_ASES'] = df_clean['Pre_SSV'] / df_clean['Pre_ASES']
df_clean['r2_SSV_Constant'] = df_clean['Pre_SSV'] / df_clean['Pre_Constant']
df_clean['r3_VAS_ASES'] = df_clean['Pre_VAS_Pain'] / df_clean['Pre_ASES']
df_clean['r4_VAS_Constant'] = df_clean['Pre_VAS_Pain'] / df_clean['Pre_Constant']

# === MODELING LOOP ===
ratios = ['r1_SSV_ASES', 'r2_SSV_Constant', 'r3_VAS_ASES', 'r4_VAS_Constant']
results = []

plt.figure(figsize=(10, 8))

for ratio in ratios:
    # Drop rows with missing/infinite values
    model_df = df_clean[[ratio, 'mcid_hit_ASES']].replace([np.inf, -np.inf], np.nan).dropna()
    X = model_df[[ratio]]
    y = model_df['mcid_hit_ASES']

    # Train logistic regression
    model = LogisticRegression()
    model.fit(X, y)
    y_prob = model.predict_proba(X)[:, 1]

    # AUC and ROC curve
    auc = roc_auc_score(y, y_prob)
    results.append((ratio, auc))

    fpr, tpr, _ = roc_curve(y, y_prob)
    plt.plot(fpr, tpr, label=f"{ratio} (AUC = {auc:.3f})")

# === PLOT FINAL ROC CURVES ===
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curves — Predicting MCID Hit (ASES)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# === PRINT AUC RESULTS ===
print("\nAUC Scores:")
for ratio, auc in results:
    print(f"{ratio}: AUC = {auc:.3f}")

# Drop rows with missing Pre_VAS_Pain or Pre_ASES
model_df = df_clean[['Pre_VAS_Pain', 'Pre_ASES', 'mcid_hit_ASES']].dropna()

# Features and labels
X = model_df[['Pre_VAS_Pain', 'Pre_ASES']]
y = model_df['mcid_hit_ASES']

# Train logistic regression
model = LogisticRegression()
model.fit(X, y)
y_prob = model.predict_proba(X)[:, 1]

# Evaluate AUC
auc = roc_auc_score(y, y_prob)
print(f"\nLogistic Model with Pre_VAS_Pain + Pre_ASES: AUC = {auc * 100:.1f}%")

# ROC Curve
fpr, tpr, _ = roc_curve(y, y_prob)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {auc:.3f}")
plt.plot([0, 1], [0, 1], 'k--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve — Logistic Model (VAS + ASES)")
plt.legend()
plt.grid(True)
plt.show()
