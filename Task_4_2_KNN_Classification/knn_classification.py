# -------------------------------
# Task 4.2: KNN Classification on Iris Dataset
# Import required libraries
# -------------------------------

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.neighbors import KNeighborsClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score


# -------------------------------
# STEP 1: Load Iris dataset
# -------------------------------

iris = load_iris()

# Convert to DataFrame for easier handling
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['target'] = iris.target

print("\nData Information")
df.info()

print("\nFirst 5 rows of the dataset:")
print(df.head())

# -------------------------------
# STEP 2: Feature selection
# -------------------------------

# Selecting only two features for visualization
X = df[['sepal length (cm)', 'sepal width (cm)']]
y = df['target']


# -------------------------------
# STEP 3: Train-test split
# -------------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y
)


# -------------------------------
# STEP 4: Feature Scaling
# -------------------------------

scaler = StandardScaler()

X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)


# -------------------------------
# STEP 5: Test different K values (Euclidean)
# -------------------------------

k_values = [1, 3, 5, 7, 11, 15]
accuracies_euclidean = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='euclidean')
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    accuracies_euclidean.append(acc)


# -------------------------------
# STEP 6: Plot Accuracy vs K (Euclidean)
# -------------------------------


plt.figure(figsize=(6, 4))  # Thoda bada plot

# Plot line with markers
plt.plot(
    k_values,
    accuracies_euclidean,
    marker='o',
    markersize=10,
    linewidth=2,
    color='#1f77b4',  # Nice blue
    label='Accuracy'
)

# Add data labels on each point
for x, y in zip(k_values, accuracies_euclidean):
    plt.text(x, y + 0.005, f"{y:.2f}", ha='center', va='bottom', fontsize=10)

# Titles and labels
plt.xlabel("K Value", fontsize=12, fontweight='bold')
plt.ylabel("Accuracy", fontsize=12, fontweight='bold')
plt.title("KNN Accuracy vs K (Euclidean Distance)", fontsize=14, fontweight='bold')

# Grid customization
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(k_values)  # Show all K values explicitly

# Background color
plt.gca().set_facecolor('#f9f9f9')

# Legend
plt.legend(fontsize=10)

# Save plot
plt.savefig("Task_4_2_KNN_Classification/plots/accuracy_vs_k_euclidean.png", bbox_inches="tight")
plt.close()



# -------------------------------
# STEP 7: Manhattan distance comparison
# -------------------------------

accuracies_manhattan = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k, metric='manhattan')
    knn.fit(X_train_scaled, y_train)
    y_pred = knn.predict(X_test_scaled)
    acc = accuracy_score(y_test, y_pred)
    accuracies_manhattan.append(acc)

# ---- Plot starts here ----
plt.figure(figsize=(8, 5))

plt.plot(
    k_values,
    accuracies_manhattan,
    marker='o',
    markersize=10,
    linewidth=2,
    color='#ff7f0e',   # Professional orange
    label='Accuracy'
)

# Add value labels on points
for x, y in zip(k_values, accuracies_manhattan):
    plt.text(x, y + 0.005, f"{y:.2f}", ha='center', va='bottom', fontsize=10)

# Labels & title
plt.xlabel("K Value", fontsize=12, fontweight='bold')
plt.ylabel("Accuracy", fontsize=12, fontweight='bold')
plt.title("KNN Accuracy vs K (Manhattan Distance)", fontsize=14, fontweight='bold')

# Grid & ticks
plt.grid(True, linestyle='--', alpha=0.6)
plt.xticks(k_values)

# Background color
plt.gca().set_facecolor('#f9f9f9')

# Legend
plt.legend(fontsize=10)

# Save plot
plt.savefig(
    "Task_4_2_KNN_Classification/plots/accuracy_vs_k_manhattan.png",
    bbox_inches="tight",
    dpi=300
)
plt.close()

# -------------------------------
# STEP 9: Decision Boundary Visualization (K=5)
# -------------------------------

knn = KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train_scaled, y_train)

# Create mesh grid
x_min, x_max = X_train_scaled[:, 0].min() - 1, X_train_scaled[:, 0].max() + 1
y_min, y_max = X_train_scaled[:, 1].min() - 1, X_train_scaled[:, 1].max() + 1

xx, yy = np.meshgrid(
    np.arange(x_min, x_max, 0.02),
    np.arange(y_min, y_max, 0.02)
)

Z = knn.predict(np.c_[xx.ravel(), yy.ravel()])
Z = Z.reshape(xx.shape)

# ---- Plot starts here ----
plt.figure(figsize=(8, 6))

# Colorful decision regions
plt.contourf(
    xx, yy, Z,
    cmap=plt.cm.Pastel1,
    alpha=0.8
)

# Scatter plot of training points
scatter = plt.scatter(
    X_train_scaled[:, 0],
    X_train_scaled[:, 1],
    c=y_train,
    cmap=plt.cm.Set1,
    edgecolor='black',
    s=70
)

# Labels & title
plt.xlabel("Sepal Length (scaled)", fontsize=12, fontweight='bold')
plt.ylabel("Sepal Width (scaled)", fontsize=12, fontweight='bold')
plt.title("KNN Decision Boundary (K = 5)", fontsize=14, fontweight='bold')

# Legend
plt.legend(
    handles=scatter.legend_elements()[0],
    labels=["Setosa", "Versicolor", "Virginica"],
    title="Flower Class",
    loc="upper right"
)

# Background & grid
plt.gca().set_facecolor('#f7f7f7')
plt.grid(True, linestyle='--', alpha=0.4)

# Save figure
plt.savefig(
    "Task_4_2_KNN_Classification/plots/decision_boundary_k5.png",
    bbox_inches="tight",
    dpi=300
)
plt.close()


# -------------------------------
# STEP 10: Generate comparison table
# -------------------------------

comparison_df = pd.DataFrame({
    "K Value": k_values,
    "Accuracy (Euclidean)": accuracies_euclidean,
    "Accuracy (Manhattan)": accuracies_manhattan
})

print("\nComparison Table (K vs Accuracy):")
print(comparison_df)

# -------------------------------
# STEP 11: Identify optimal K value
# -------------------------------

best_k_euclidean = k_values[int(np.argmax(accuracies_euclidean))]
best_k_manhattan = k_values[int(np.argmax(accuracies_manhattan))]

print(f"\nOptimal K (Euclidean): {best_k_euclidean} with accuracy {max(accuracies_euclidean):.4f}")
print(f"Optimal K (Manhattan): {best_k_manhattan} with accuracy {max(accuracies_manhattan):.4f}")
