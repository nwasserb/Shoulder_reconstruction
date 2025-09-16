import pandas as pd
import numpy as np
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, PolynomialFeatures
from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV, cross_val_score
from sklearn.metrics import roc_auc_score, roc_curve, accuracy_score
import matplotlib.pyplot as plt

# === CONFIG ===
FILE_PATH  = "alex-dataset-dec2024_241019 Bdd Alex coiffe (1).xlsx"
SHEET_NAME = "ARCR Database"
ASES_MCID  = 17.5   # confirmed threshold

# === LOAD & PREP DATA ===
df = pd.read_excel(FILE_PATH, sheet_name=SHEET_NAME)

# keep only rows with the two pre-op features + post-op ASES
df = df.dropna(subset=['Pre_VAS_Pain','Pre_ASES','Post_LFU_ASES']).copy()

# build the binary label
df['Delta_ASES']    = df['Post_LFU_ASES'] - df['Pre_ASES']
df['mcid_hit_ASES'] = (df['Delta_ASES'] >= ASES_MCID).astype(int)

# feature matrix and label
X = df[['Pre_VAS_Pain','Pre_ASES']].values
y = df['mcid_hit_ASES'].values

# === PIPELINE ===
pipe = Pipeline([
    ("scale", StandardScaler()),
    ("poly",  PolynomialFeatures()),  # degree controlled by grid
    ("svc",   SVC(probability=True))
])

# === GRID FOR RBF & POLY ===
param_grid = [
    {   # RBF only (poly degree=1 is just an identity pass)
        "poly__degree": [1],
        "svc__kernel":  ["rbf"],
        "svc__C":       [0.1, 1, 10, 100, 1000],
        "svc__gamma":   ["scale", 0.01, 0.1, 1, 10]
    },
    {   # polynomial expansion + linear SVM
        "poly__degree": [2, 3],
        "svc__kernel":  ["linear"],
        "svc__C":       [0.1, 1, 10, 100]
    }
]

# === GRID SEARCH ===
grid = GridSearchCV(
    pipe,
    param_grid,
    cv=5,
    scoring="roc_auc",
    n_jobs=-1,
    verbose=1
)
grid.fit(X, y)
best_model = grid.best_estimator_

# === REPORT AUC ===
cv_auc = cross_val_score(best_model, X, y, cv=5,
                         scoring="roc_auc", n_jobs=-1).mean()
print(f"SVM (VAS+ASES) — best params: {grid.best_params_}")
print(f"Cross-validated AUC: {cv_auc * 100:.1f}%")

# === ROC PLOT ===
probs = best_model.predict_proba(X)[:,1]
fpr, tpr, thresholds = roc_curve(y, probs)
plt.figure()
plt.plot(fpr, tpr, label=f"AUC = {roc_auc_score(y,probs):.3f}")
plt.plot([0,1],[0,1],"k--")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC – SVM RBF/Poly (VAS+ASES)")
plt.legend()
plt.grid(True)
plt.tight_layout()
plt.show()

# === THRESHOLD SEARCH FOR ACCURACY ===
accs = [accuracy_score(y, probs >= t) for t in thresholds]
best_idx   = np.argmax(accs)
best_thr   = thresholds[best_idx]
best_acc   = accs[best_idx]
sens, spec = tpr[best_idx], 1 - fpr[best_idx]
print(f"\nBest threshold = {best_thr:.2f}")
print(f"Accuracy at this threshold = {best_acc*100:.1f}%")
print(f"Sensitivity = {sens*100:.1f}%, Specificity = {spec*100:.1f}%")



###################
import numpy as np
from sklearn.metrics import accuracy_score, roc_curve

# ---- CONFIGURE YOUR TARGET ----
target_accuracy = 0.90  # e.g. 90%

# ---- PREDICT PROBABILITIES ----
probs = best_model.predict_proba(X)[:, 1]

# ---- GET ROC COMPONENTS ----
fpr, tpr, thresholds = roc_curve(y, probs)

# ---- COMPUTE ACCURACY AT EACH THRESHOLD ----
accuracies = [accuracy_score(y, probs >= t) for t in thresholds]

# ---- FIND THRESHOLD FOR TARGET ACCURACY ----
# find all (acc, thr) pairs where acc>=target
cands = [(acc, thr, tpr_i, 1 - fpr_i) 
         for (acc, thr, tpr_i, fpr_i) 
         in zip(accuracies, thresholds, tpr, fpr) 
         if acc >= target_accuracy]

if cands:
    # pick the smallest threshold that meets the target
    best_acc, best_thr, best_sens, best_spec = min(cands, key=lambda x: x[1])
else:
    # fallback: pick the threshold with max accuracy
    idx = np.argmax(accuracies)
    best_acc = accuracies[idx]
    best_thr = thresholds[idx]
    best_sens = tpr[idx]
    best_spec = 1 - fpr[idx]

# ---- REPORT ----
print(f"Desired accuracy: {target_accuracy*100:.1f}%")
print(f"Selected threshold: {best_thr:.3f}")
print(f"Accuracy at this threshold: {best_acc*100:.1f}%")
print(f"Sensitivity: {best_sens*100:.1f}%")
print(f"Specificity: {best_spec*100:.1f}%")
