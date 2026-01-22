
# ------------------------------------
# Task 4.3 - Decision Tree Classifier 
# ------------------------------------


# -------------------------------
# STEP 1: Choose dataset (e.g., Wine quality or Iris)
# -------------------------------
# We are using Iris dataset because it's simple and perfect for learning.
# It has 3 classes and 4 features.

import os
import pickle

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score




# -------------------------------
# STEP 0 (Setup for GitHub): Create plots folder
# -------------------------------
# This is not a task step, but it keeps the project clean and professional.

PLOTS_DIR = "Task_4_3_Decision_Tree/plots"
os.makedirs(PLOTS_DIR, exist_ok=True)


# -------------------------------
# STEP 1 (continued): Load and explore dataset
# -------------------------------
iris = load_iris()

df = pd.DataFrame(iris.data, columns=iris.feature_names)
df["target"] = iris.target

print("\nDataset Preview (First 5 rows):")
print(df.head())

print("\nDataset Info:")
print(df.info())

print("\nClass Distribution:")
print(df["target"].value_counts())

# -------------------------------
# STEP 2: Import DecisionTreeClassifier
# -------------------------------
# (Already imported above)
# from sklearn.tree import DecisionTreeClassifier


# -------------------------------
# STEP 3 Prepare X (features) and y (labels)
# -------------------------------
X = df[iris.feature_names]
y = df["target"]


# -------------------------------
# STEP 3 (continued): Train-test split
# -------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------------
# STEP 3 (continued): Train and evaluate different depths
# -------------------------------
depth_values = [3, 5, 10, None]

results = []   # store accuracy results
models = {}    # store trained models for each depth

for depth in depth_values:
    clf = DecisionTreeClassifier(max_depth=depth, random_state=42)
    clf.fit(X_train, y_train)

    y_pred = clf.predict(X_test)
    acc = accuracy_score(y_test, y_pred)

    results.append({
        "max_depth": "None" if depth is None else depth,
        "accuracy": acc
    })
    models[depth] = clf

    print(f"max_depth={depth} -> Accuracy={acc:.4f}")


# -------------------------------
# STEP 4: Import plot_tree from sklearn.tree
# -------------------------------
# (Already imported above)
# from sklearn.tree import plot_tree


# -------------------------------
# STEP 5: Visualize the tree: plot_tree(clf, filled=True)
# -------------------------------
# We will visualize trees for each max_depth so you can SEE how tree grows.

feature_names = iris.feature_names
class_names = iris.target_names  # ['setosa', 'versicolor', 'virginica']

for depth in depth_values:
    clf = models[depth]
    depth_label = "None" if depth is None else str(depth)

    plt.figure(figsize=(16, 10))
    plot_tree(
        clf,
        feature_names=feature_names,
        class_names=class_names,
        filled=True,
        rounded=True,
        fontsize=10
    )
    plt.title(f"Decision Tree (max_depth={depth_label})", fontsize=16, fontweight="bold")

    plt.savefig(f"{PLOTS_DIR}/decision_tree_depth{depth_label}.png", bbox_inches="tight", dpi=300)
    plt.close()


# -------------------------------
# STEP 6: Calculate accuracy for each depth
# -------------------------------
# Accuracy already calculated above inside the loop.
# Now we’ll present it in a clean comparison table.

results_df = pd.DataFrame(results)
print("\nAccuracy Comparison Table (Depth vs Accuracy):")
print(results_df)


# -------------------------------
# STEP 7: Plot accuracy vs depth
# -------------------------------
plt.figure(figsize=(8, 5))
plt.plot(results_df["max_depth"].astype(str), results_df["accuracy"], marker="o", linewidth=2)

plt.xlabel("max_depth", fontsize=12, fontweight="bold")
plt.ylabel("Accuracy", fontsize=12, fontweight="bold")
plt.title("Decision Tree Accuracy vs max_depth", fontsize=14, fontweight="bold")
plt.grid(True, linestyle="--", alpha=0.5)

plt.savefig(f"{PLOTS_DIR}/accuracy_vs_depth.png", bbox_inches="tight", dpi=300)
plt.close()


# -------------------------------
# STEP 8: Extract feature importances: clf.feature_importances_
# -------------------------------
# We first need to identify the best depth (highest accuracy).
best_row_idx = results_df["accuracy"].idxmax()
best_depth_value = results_df.loc[best_row_idx, "max_depth"]

best_depth = None if best_depth_value == "None" else int(best_depth_value)
best_model = models[best_depth]

print(f"\nBest max_depth: {best_depth_value}")
print(f"Best Accuracy : {results_df.loc[best_row_idx, 'accuracy']:.4f}")

importances = best_model.feature_importances_


# -------------------------------
# STEP 9: Create bar plot of feature importances
# -------------------------------
importance_df = pd.DataFrame({
    "feature": feature_names,
    "importance": importances
}).sort_values(by="importance", ascending=False)

print("\nFeature Importances (Best Model):")
print(importance_df)

plt.figure(figsize=(8, 5))
plt.bar(importance_df["feature"], importance_df["importance"])
plt.xticks(rotation=45, ha="right")

plt.xlabel("Feature", fontsize=12, fontweight="bold")
plt.ylabel("Importance", fontsize=12, fontweight="bold")
plt.title("Feature Importances (Best Decision Tree)", fontsize=14, fontweight="bold")
plt.grid(True, axis="y", linestyle="--", alpha=0.4)

plt.savefig(f"{PLOTS_DIR}/feature_importance.png", bbox_inches="tight", dpi=300)
plt.close()


# -------------------------------
# STEP 10: Save best model
# -------------------------------
MODEL_PATH = "Task_4_3_Decision_Tree/best_decision_tree_model.pkl"

with open(MODEL_PATH, "wb") as f:
    pickle.dump(best_model, f)

print(f"\nBest model saved at: {MODEL_PATH}")


# -------------------------------
# STEP 11: Export tree as image
# -------------------------------
# We already exported tree images in STEP 5:
# - decision_tree_depth3.png
# - decision_tree_depth5.png
# - decision_tree_depth10.png
# - decision_tree_depthNone.png

print(f"Tree images + plots saved inside: {PLOTS_DIR}")
