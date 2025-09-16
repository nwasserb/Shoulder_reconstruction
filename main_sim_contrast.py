import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, roc_auc_score

# Simulate input features
#This will be removed as it is a test for the model trainng and the joint variable graph
###############################################################################
# Simulate data
np.random.seed(42)
n_samples = 500

# Simulate humeral head intensity (reference bone)
intensity_humeral_head = np.random.normal(170, 10, n_samples)

# Simulate spine intensity (target fracture-prone region)
intensity_spine = np.random.normal(160, 12, n_samples)

# Create a random binary fracture outcome
fracture = np.random.binomial(1, 0.5, n_samples)

# Apply a drop in spine intensity for fracture cases (simulate bone loss)
intensity_spine[fracture == 1] -= np.random.normal(10, 3, sum(fracture))
###############################################################################


# Calculate normalized contrast: spine brightness relative to humeral head
normalized_spine_contrast = intensity_spine / intensity_humeral_head

# Creating the Data frame of the variables
df = pd.DataFrame({
    "Intensity_HH": intensity_humeral_head,
    "Intensity_SP": intensity_spine,
    "Normalized_SP_HH": normalized_spine_contrast,
    "Fracture": fracture
})

# Training
X = df[["Normalized_SP_HH"]]
y = df["Fracture"]
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

model = LogisticRegression()
model.fit(X_train, y_train)

# Evaluate sim values
y_pred = model.predict(X_test)
y_prob = model.predict_proba(X_test)[:, 1]
auc = roc_auc_score(y_test, y_prob)
report = classification_report(y_test, y_pred)

# model performance 
print("AUC:", round(auc, 3))
print("Logistic Regression Coefficient:", round(model.coef_[0][0], 3))
print("\nClassification Report:\n", report)
