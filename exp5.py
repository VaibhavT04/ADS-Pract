# Experiment 5: Handling Class Imbalance with SMOTE
# Install dependencies:
# pip install pandas numpy matplotlib scikit-learn imbalanced-learn

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

from sklearn.preprocessing import LabelEncoder
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report, confusion_matrix

from imblearn.over_sampling import SMOTE

# ----- Load Data -----
df = pd.read_csv("exp5_50_Startups.csv")

print("Dataset Preview:\n")
print(df.head())

print("\nShape:", df.shape)

# ----- Encode Categorical Column -----
le = LabelEncoder()
df["State"] = le.fit_transform(df["State"])

# ----- Create Imbalanced Binary Target -----
# Top 20% profits = Class 1
# Remaining 80% = Class 0

threshold = df["Profit"].quantile(0.80)

df["ProfitClass"] = (df["Profit"] > threshold).astype(int)

# Drop original target
df.drop("Profit", axis=1, inplace=True)

# ----- Features and Target -----
X = df.drop("ProfitClass", axis=1)
y = df["ProfitClass"]

print("\nClass Distribution Before SMOTE:")
print(y.value_counts())

# ----- Train Test Split -----
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# ----- Apply SMOTE -----
smote = SMOTE(random_state=42, k_neighbors=2)

X_resampled, y_resampled = smote.fit_resample(X_train, y_train)

print("\nClass Distribution After SMOTE:")
print(pd.Series(y_resampled).value_counts())

# ----- Train Model Before SMOTE -----
model_before = LogisticRegression(max_iter=1000)

model_before.fit(X_train, y_train)

y_pred_before = model_before.predict(X_test)

# ----- Train Model After SMOTE -----
model_after = LogisticRegression(max_iter=1000)

model_after.fit(X_resampled, y_resampled)

y_pred_after = model_after.predict(X_test)

# ----- Evaluation -----
print("\n--- Performance BEFORE SMOTE ---")
print(classification_report(y_test, y_pred_before, zero_division=0))

print("--- Performance AFTER SMOTE ---")
print(classification_report(y_test, y_pred_after, zero_division=0))

# ----- Confusion Matrix -----
cm = confusion_matrix(y_test, y_pred_after, labels=[0, 1])

# ----- Visualizations -----
fig, axes = plt.subplots(1, 3, figsize=(15, 4))

# Before SMOTE
axes[0].bar(
    ["Class 0", "Class 1"],
    [sum(y == 0), sum(y == 1)]
)
axes[0].set_title("Before SMOTE")
axes[0].set_ylabel("Count")

# After SMOTE
axes[1].bar(
    ["Class 0", "Class 1"],
    [sum(y_resampled == 0), sum(y_resampled == 1)]
)
axes[1].set_title("After SMOTE")
axes[1].set_ylabel("Count")

# Confusion Matrix
axes[2].imshow(cm, cmap="Blues")
axes[2].set_title("Confusion Matrix")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("Actual")
axes[2].set_xticks([0, 1])
axes[2].set_yticks([0, 1])

for i in range(2):
    for j in range(2):
        axes[2].text(
            j,
            i,
            cm[i, j],
            ha="center",
            va="center",
            fontsize=14,
            fontweight="bold"
        )

plt.tight_layout()

plt.savefig("exp5_smote_comparison.png", dpi=150)

plt.show()