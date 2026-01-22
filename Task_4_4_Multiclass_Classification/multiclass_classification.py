
# ---------------------------------------------------------
# Task 4.4 - Multi-class Classification & Evaluation Metrics
# ---------------------------------------------------------

# -------------------------------
# STEP 0 (Setup): Imports + plots folder
# -------------------------------

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_digits
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

from sklearn.linear_model import LogisticRegression
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier

from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix
)

PLOTS_DIR = "Task_4_4_Multiclass_Classification/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


# -------------------------------
# STEP 1: Load digits dataset
# -------------------------------

digits = load_digits()

X = digits.data        # features (64 pixels per image -> 8x8 flattened)
y = digits.target      # labels (0 to 9)

print("\nDigits Dataset Loaded Successfully!")
print("Feature shape (X):", X.shape)
print("Target shape (y):", y.shape)


# -------------------------------
# STEP 2: Split into train and test sets
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

print("\nTrain/Test Split Done!")
print("X_train:", X_train.shape, "| X_test:", X_test.shape)


# -------------------------------
# STEP 3: Scale features
# -------------------------------
# Scaling is important for Logistic Regression and KNN.
# Decision Tree does not strictly need scaling, but we keep it same for fairness.

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

print("\nFeature Scaling Done (StandardScaler).")


# -------------------------------
# STEP 4: Train LogisticRegression with multi_class='ovr'
# -------------------------------

log_reg = LogisticRegression(max_iter=2000, multi_class='ovr')
log_reg.fit(X_train_scaled, y_train)
print("\nLogistic Regression trained.")


# -------------------------------
# STEP 5: Train KNeighborsClassifier
# -------------------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)
print("KNN trained.")


# -------------------------------
# STEP 6: Train DecisionTreeClassifier
# -------------------------------
# Trees work fine without scaling, but using scaled doesn't break it for this task.

dt = DecisionTreeClassifier(random_state=42)
dt.fit(X_train_scaled, y_train)
print("Decision Tree trained.")


# -------------------------------
# STEP 7: Generate predictions for all models
# -------------------------------

y_pred_lr = log_reg.predict(X_test_scaled)
y_pred_knn = knn.predict(X_test_scaled)
y_pred_dt = dt.predict(X_test_scaled)

print("\nPredictions generated for all models.")


# -------------------------------
# STEP 8: Create classification_report for each
# -------------------------------

print("\n--- Classification Report: Logistic Regression ---")
print(classification_report(y_test, y_pred_lr))

print("\n--- Classification Report: KNN ---")
print(classification_report(y_test, y_pred_knn))

print("\n--- Classification Report: Decision Tree ---")
print(classification_report(y_test, y_pred_dt))


# -------------------------------
# STEP 9: Plot confusion matrices side by side
# -------------------------------

cm_lr = confusion_matrix(y_test, y_pred_lr)
cm_knn = confusion_matrix(y_test, y_pred_knn)
cm_dt = confusion_matrix(y_test, y_pred_dt)

fig, axes = plt.subplots(1, 3, figsize=(18, 5))

axes[0].imshow(cm_lr)
axes[0].set_title("Logistic Regression")
axes[0].set_xlabel("Predicted")
axes[0].set_ylabel("Actual")

axes[1].imshow(cm_knn)
axes[1].set_title("KNN (K=5)")
axes[1].set_xlabel("Predicted")
axes[1].set_ylabel("Actual")

axes[2].imshow(cm_dt)
axes[2].set_title("Decision Tree")
axes[2].set_xlabel("Predicted")
axes[2].set_ylabel("Actual")

plt.suptitle("Confusion Matrices Comparison", fontsize=14, fontweight="bold")
plt.tight_layout()

plt.savefig(f"{PLOTS_DIR}/confusion_matrices.png", bbox_inches="tight", dpi=300)
plt.close()

print(f"\nConfusion matrices saved: {PLOTS_DIR}/confusion_matrices.png")


# -------------------------------
# STEP 10: Create bar chart comparing accuracies
# -------------------------------

# acc_lr = accuracy_score(y_test, y_pred_lr)
# acc_knn = accuracy_score(y_test, y_pred_knn)
# acc_dt = accuracy_score(y_test, y_pred_dt)

# accuracy_df = pd.DataFrame({
#     "Model": ["Logistic Regression", "KNN", "Decision Tree"],
#     "Accuracy": [acc_lr, acc_knn, acc_dt]
# })

# print("\nAccuracy Comparison:")
# print(accuracy_df)

# plt.figure(figsize=(8, 5))
# plt.bar(accuracy_df["Model"], accuracy_df["Accuracy"])
# plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
# plt.title("Model Accuracy Comparison (Digits Dataset)", fontsize=14, fontweight="bold")
# plt.xticks(rotation=15)

# # Add values on bars
# for i, v in enumerate(accuracy_df["Accuracy"]):
#     plt.text(i, v + 0.01, f"{v:.3f}", ha="center", fontsize=10)

# plt.grid(True, axis="y", linestyle="--", alpha=0.4)

# plt.savefig(f"{PLOTS_DIR}/accuracy_comparison.png", bbox_inches="tight", dpi=300)
# plt.close()


# -------------------------------
# STEP 10: Create beautiful bar chart comparing accuracies
# -------------------------------

acc_lr = accuracy_score(y_test, y_pred_lr)
acc_knn = accuracy_score(y_test, y_pred_knn)
acc_dt = accuracy_score(y_test, y_pred_dt)

accuracy_df = pd.DataFrame({
    "Model": ["Logistic Regression", "KNN", "Decision Tree"],
    "Accuracy": [acc_lr, acc_knn, acc_dt]
})

print("\nAccuracy Comparison:")
print(accuracy_df)

# ---- Plot starts here ----
plt.figure(figsize=(10, 6))

# Custom colors for each model
colors = ["#4c72b0", "#dd8452", "#55a868"]

bars = plt.bar(
    accuracy_df["Model"],
    accuracy_df["Accuracy"],
    color=colors,
    edgecolor="black",
    linewidth=1.2
)

# Labels & title
plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
plt.xlabel("Model", fontsize=12, fontweight="bold")
plt.title(
    "Model Accuracy Comparison (Digits Dataset)",
    fontsize=14,
    fontweight="bold"
)

# Rotate x labels slightly
plt.xticks(rotation=15, fontsize=11)

# Add accuracy values on top of bars
for bar in bars:
    height = bar.get_height()
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        height + 0.01,
        f"{height:.3f}",
        ha="center",
        va="bottom",
        fontsize=11,
        fontweight="bold"
    )

# Background & grid styling
plt.gca().set_facecolor("#f9f9f9")
plt.grid(True, axis="y", linestyle="--", alpha=0.5)

# Highlight best performing model
best_index = accuracy_df["Accuracy"].idxmax()
bars[best_index].set_edgecolor("darkred")
bars[best_index].set_linewidth(2.5)

# Add annotation INSIDE the best bar
best_acc = accuracy_df.loc[best_index, "Accuracy"]

plt.text(
    bars[best_index].get_x() + bars[best_index].get_width() / 2,
    best_acc - 0.05,          # inside the bar
    "Best Model",
    ha="center",
    va="center",
    fontsize=11,
    color="white",
    fontweight="bold"
)


# Save plot
plt.savefig(
    f"{PLOTS_DIR}/accuracy_comparison.png",
    bbox_inches="tight",
    dpi=300
)
plt.close()


print(f"Accuracy bar chart saved: {PLOTS_DIR}/accuracy_comparison.png")
print("\nTask 4.4 completed successfully ✅")
