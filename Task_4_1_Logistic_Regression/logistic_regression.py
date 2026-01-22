# -------------------------------
# Week 4 - Task 4.1: Logistic Regression for Binary Classification
# Import required libraries
# -------------------------------

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Scikit-learn tools
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    roc_curve,
    auc
)

# To save trained model
import pickle


# -------------------------------
# STEP 1: Load the dataset
# -------------------------------

# Load Breast Cancer dataset from sklearn
data = load_breast_cancer()

# Convert dataset into a pandas DataFrame
df = pd.DataFrame(data.data, columns=data.feature_names)

# Add target column (0 = Benign, 1 = Malignant)
df['target'] = data.target


# -------------------------------
# STEP 2: Explore the dataset
# -------------------------------

# Display first 5 rows
print("First 5 rows of the dataset:")
print(df.head())

# Dataset structure and data types
print("\nDataset information:")
print(df.info())


# ---------------------------------
# STEP 3: Check Class Distribution
# ---------------------------------

# Check class distribution
print("\nClass distribution:")
print(df['target'].value_counts())


# -------------------------------
# STEP 4: Split data into training and testing sets
# -------------------------------

X = df.drop('target', axis=1)  # All input features
y = df['target']               # Output label



X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.2,        # 20% data for testing
    random_state=42,      # Ensures reproducibility
    stratify=y            # Keeps class balance
)


# -------------------------------
# STEP 5: Feature Scaling
# -------------------------------

# Logistic Regression is sensitive to feature scale
scaler = StandardScaler()

# Fit scaler on training data only
X_train_scaled = scaler.fit_transform(X_train)

# Apply same transformation to test data
X_test_scaled = scaler.transform(X_test)



# -------------------------------
# STEP 6: Train Logistic Regression model
# -------------------------------

model = LogisticRegression(max_iter=1000)


# -------------------------------
# STEP 7: Fit Model
# -------------------------------

# Train model on scaled training data
model.fit(X_train_scaled, y_train)


# -------------------------------
# STEP 8: Make predictions
# -------------------------------

y_pred = model.predict(X_test_scaled)
y_pred_proba = model.predict_proba(X_test_scaled)[:, 1]  # Probability of class 1


# -------------------------------
# STEP 9: Model Evaluation
# -------------------------------

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
f1 = f1_score(y_test, y_pred)

print("\nModel Performance Metrics:")
print(f"Accuracy : {accuracy:.4f}")
print(f"Precision: {precision:.4f}")
print(f"Recall   : {recall:.4f}")
print(f"F1 Score : {f1:.4f}")



# -------------------------------
# STEP 10: Confusion Matrix
# -------------------------------

cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, fmt='d', cmap='Blues')
plt.xlabel("Predicted Label")
plt.ylabel("Actual Label")
plt.title("Confusion Matrix")

plt.savefig("Task_4_1_Logistic_Regression/plots/confusion_matrix.png", bbox_inches="tight")
plt.close()


# -------------------------------
# STEP 11: ROC Curve
# -------------------------------

fpr, tpr, thresholds = roc_curve(y_test, y_pred_proba)
roc_auc = auc(fpr, tpr)

plt.figure(figsize=(6, 4))
plt.plot(fpr, tpr, label=f"AUC = {roc_auc:.4f}")
plt.plot([0, 1], [0, 1], linestyle='--')
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve")
plt.legend()

plt.savefig("Task_4_1_Logistic_Regression/plots/roc_curve.png", bbox_inches="tight")
plt.close()


# -------------------------------
# STEP 12: Save the trained model
# -------------------------------

with open("logistic_regression_model.pkl", "wb") as file:
    pickle.dump(model, file)

print("\nModel saved successfully as logistic_regression_model.pkl")
