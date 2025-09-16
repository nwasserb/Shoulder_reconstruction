import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, roc_auc_score
import matplotlib.pyplot as plt
import seaborn as sns



# Simulate input features
#This will be removed as it is a test for the model trainng and the joint variable graph
###############################################################################
# Simulate data
np.random.seed(42)
n_samples = 500

age = np.random.normal(70, 8, n_samples)  # age in years
agt_distance = np.random.normal(30, 5, n_samples)  # mm
cor_to_acromion = np.random.normal(25, 4, n_samples)  # mm
lateralization = np.random.normal(20, 3, n_samples)  # mm
inclination_angle = np.random.normal(135, 10, n_samples)  # degrees
spine_thickness = np.random.normal(4, 0.5, n_samples)  # mm
bone_density = np.random.normal(-1.5, 1.0, n_samples)  # T-score
# Simulate outcomes
logits = (
    -0.1 * agt_distance +
    0.15 * lateralization +
    -1.0 * bone_density +
    np.random.normal(0, 1, n_samples)
)
prob = 1 / (1 + np.exp(-logits))
fracture = (prob > 0.5).astype(int)
###############################################################################





# Create DataFrame
df = pd.DataFrame({
    "Age": age,
    "AGT_distance": agt_distance,
    "COR_to_acromion": cor_to_acromion,
    "Lateralization": lateralization,
    "Inclination_angle": inclination_angle,
    "Spine_thickness": spine_thickness,
    "Bone_density": bone_density,
    "Fracture": fracture
})

# Split data
X = df.drop("Fracture", axis=1)
y = df["Fracture"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Train models
lr = LogisticRegression(max_iter=1000)
lr.fit(X_train, y_train)
rf = RandomForestClassifier(n_estimators=100, random_state=42)
rf.fit(X_train, y_train)

# Evaluation
lr_pred = lr.predict(X_test)
rf_pred = rf.predict(X_test)
lr_auc = roc_auc_score(y_test, lr.predict_proba(X_test)[:, 1])
rf_auc = roc_auc_score(y_test, rf.predict_proba(X_test)[:, 1])

import matplotlib.pyplot as plt
import seaborn as sns

sns.pairplot(df, hue='Fracture')
plt.show()


# Model performance values
classification_lr = classification_report(y_test, lr_pred, output_dict=True)
classification_rf = classification_report(y_test, rf_pred, output_dict=True)

{
    "LogisticRegression_AUC": lr_auc,
    "RandomForest_AUC": rf_auc,
    "LogisticRegression_Report": classification_lr,
    "RandomForest_Report": classification_rf,
    "Feature_Coefficients": dict(zip(X.columns, lr.coef_[0])),
    "RandomForest_Importances": dict(zip(X.columns, rf.feature_importances_))
}
