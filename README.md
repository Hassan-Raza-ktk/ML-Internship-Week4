# ML Internship – Week 4: Classification Algorithms

This week focused on learning and comparing core **classification algorithms**.  
I implemented four tasks using scikit-learn and followed a complete ML workflow: data loading, preprocessing, model training, evaluation, and visualization.

## What I learned this week

- How to build a **full classification pipeline** (dataset → preprocessing → model → evaluation).
- Why **feature scaling** matters (especially for Logistic Regression and KNN).
- How evaluation metrics behave differently:
  - **Accuracy** gives overall correctness.
  - **Precision / Recall / F1** are important when false positives/negatives matter.
  - **ROC-AUC** shows how well a classifier separates classes across thresholds.
- How model behavior changes with hyperparameters:
  - KNN depends heavily on **K** and distance metric.
  - Decision Trees depend heavily on **max_depth** (pruning vs overfitting).
- How to compare multiple models on the same dataset using:
  - **Classification reports**
  - **Confusion matrices**
  - **Accuracy comparison charts**

---

## Repository Structure


---

## Task 4.1: Logistic Regression for Binary Classification

### Objective
Implement **binary classification** on the Breast Cancer Wisconsin dataset using Logistic Regression.  
Evaluate performance using accuracy, precision, recall, F1-score, and ROC-AUC, and visualize results.

### Dataset
- Source: `sklearn.datasets.load_breast_cancer`
- Target classes:
  - `0` = Benign
  - `1` = Malignant
- Class distribution:
  - `1`: 357
  - `0`: 212

### Steps performed (high level)
- Loaded dataset and explored using `df.head()` and `df.info()`
- Performed train-test split with stratification
- Scaled features using `StandardScaler`
- Trained `LogisticRegression(max_iter=1000)`
- Evaluated using accuracy, precision, recall, F1-score
- Generated confusion matrix and ROC curve
- Saved trained model as `.pkl`

### Results
- Accuracy: **0.9825**
- Precision: **0.9861**
- Recall: **0.9861**
- F1 Score: **0.9861**

### Visualizations
<img src="Task_4_1_Logistic_Regression/plots/confusion_matrix.png" width="420" alt="Confusion Matrix">
<img src="Task_4_1_Logistic_Regression/plots/roc_curve.png" width="420" alt="ROC Curve">

### Output files
- `Task_4_1_Logistic_Regression/plots/confusion_matrix.png`
- `Task_4_1_Logistic_Regression/plots/roc_curve.png`
- `Task_4_1_Logistic_Regression/logistic_regression.py`
- `Task_4_1_Logistic_Regression/logistic_regression_model.pkl`

### Key takeaway
Logistic Regression performed extremely well on this dataset after scaling, and ROC-AUC visualization helped confirm strong class separation.

---

## Task 4.2: K-Nearest Neighbors (KNN) Classification

### Objective
Use KNN on the Iris dataset and test different **K values** to see how model performance changes.  
Compare **Euclidean vs Manhattan** distance metrics and visualize the decision boundary for K=5.

### Dataset
- Source: `sklearn.datasets.load_iris`
- For visualization, I used only 2 features:
  - `sepal length (cm)`
  - `sepal width (cm)`

### Steps performed (high level)
- Loaded Iris dataset and explored it
- Selected 2 features for decision boundary visualization
- Train-test split with stratification
- Scaled features using `StandardScaler` (important for distance-based models)
- Tested K values: `[1, 3, 5, 7, 11, 15]`
- Compared Euclidean and Manhattan distances
- Built a comparison table and identified the best K
- Visualized decision boundary for K=5

### Results (Comparison Table)
| K Value | Accuracy (Euclidean) | Accuracy (Manhattan) |
|--------:|----------------------:|----------------------:|
| 1  | 0.7000 | 0.7000 |
| 3  | 0.6667 | 0.6667 |
| 5  | 0.6333 | 0.7000 |
| 7  | 0.7333 | 0.7333 |
| 11 | 0.7667 | 0.7667 |
| 15 | 0.7000 | 0.7000 |

Best K:
- Euclidean: **K = 11** (Accuracy: **0.7667**)
- Manhattan: **K = 11** (Accuracy: **0.7667**)

### Visualizations
<img src="Task_4_2_KNN_Classification/plots/accuracy_vs_k_euclidean.png" width="420" alt="Euclidean Accuracy vs K">
<img src="Task_4_2_KNN_Classification/plots/accuracy_vs_k_manhattan.png" width="420" alt="Manhattan Accuracy vs K">
<br>
<img src="Task_4_2_KNN_Classification/plots/decision_boundary_k5.png" width="520" alt="KNN Decision Boundary K=5">

### Output files
- `Task_4_2_KNN_Classification/knn_classification.py`
- `Task_4_2_KNN_Classification/plots/accuracy_vs_k_euclidean.png`
- `Task_4_2_KNN_Classification/plots/accuracy_vs_k_manhattan.png`
- `Task_4_2_KNN_Classification/plots/decision_boundary_k5.png`

### Key takeaway
KNN performance depends strongly on the value of **K**.  
A medium value of K (here, 11) generalized better than very small or very large K.

---

## Task 4.3: Decision Tree Classifier

### Objective
Train a Decision Tree classifier and understand pruning using different `max_depth` values.  
Compare accuracy across depths, visualize the tree structure, and analyze feature importance.

### Dataset
- Source: `sklearn.datasets.load_iris`

### Steps performed (high level)
- Loaded Iris dataset and split into train/test
- Trained Decision Trees with `max_depth`: `[3, 5, 10, None]`
- Compared accuracy for each depth (pruning effect)
- Visualized tree structure using `plot_tree`
- Extracted and visualized feature importances
- Saved the best model as `.pkl`

### Results (Depth vs Accuracy)
| max_depth | Accuracy |
|----------:|---------:|
| 3    | 0.9667 |
| 5    | 0.9333 |
| 10   | 0.9333 |
| None | 0.9333 |

Best depth:
- **max_depth = 3**
- Best accuracy: **0.9667**

Feature importance (best model):
- `petal length (cm)` = 0.5791  
- `petal width (cm)`  = 0.4209  
- `sepal length (cm)` = 0.0000  
- `sepal width (cm)`  = 0.0000  

### Visualizations
<img src="Task_4_3_Decision_Tree/plots/accuracy_vs_depth.png" width="420" alt="Accuracy vs Depth">
<img src="Task_4_3_Decision_Tree/plots/feature_importance.png" width="420" alt="Feature Importance">

Tree exports (different depths):
<br>
<img src="Task_4_3_Decision_Tree/plots/decision_tree_depth3.png" width="420" alt="Decision Tree Depth 3">
<img src="Task_4_3_Decision_Tree/plots/decision_tree_depth5.png" width="420" alt="Decision Tree Depth 5">
<br>
<img src="Task_4_3_Decision_Tree/plots/decision_tree_depth10.png" width="420" alt="Decision Tree Depth 10">
<img src="Task_4_3_Decision_Tree/plots/decision_tree_depthNone.png" width="420" alt="Decision Tree Depth None">

### Output files
- `Task_4_3_Decision_Tree/decision_tree.py`
- `Task_4_3_Decision_Tree/best_decision_tree_model.pkl`
- `Task_4_3_Decision_Tree/plots/accuracy_vs_depth.png`
- `Task_4_3_Decision_Tree/plots/feature_importance.png`
- `Task_4_3_Decision_Tree/plots/decision_tree_depth*.png`

### Key takeaway
Decision Trees can overfit if depth is too large.  
For this dataset, a smaller depth (3) performed better, and feature importance showed that petal features dominated the decisions.

---

## Task 4.4: Multi-class Classification & Evaluation Metrics

### Objective
Perform multi-class classification on the Digits dataset using:
- Logistic Regression (One-vs-Rest approach)
- KNN
- Decision Tree

Compare all models using classification reports, confusion matrices, and accuracy.

### Dataset
- Source: `sklearn.datasets.load_digits`
- Features:
  - 1797 samples
  - 64 features (8x8 image flattened)
- Train/Test split:
  - Train: 1437
  - Test: 360

### Steps performed (high level)
- Loaded digits dataset
- Train-test split with stratification
- Applied feature scaling (StandardScaler)
- Trained three models:
  - Logistic Regression (OvR)
  - KNN (K=5)
  - Decision Tree
- Generated predictions
- Produced classification reports
- Built confusion matrices and saved a side-by-side visualization
- Created an accuracy comparison bar chart and highlighted the best model

### Results (Accuracy Comparison)
| Model | Accuracy |
|------|----------:|
| Logistic Regression | **0.9694** |
| KNN | 0.9639 |
| Decision Tree | 0.8167 |

Best model:
- **Logistic Regression** achieved the highest accuracy on the Digits dataset.

### Visualizations
<img src="Task_4_4_Multiclass_Classification/plots/confusion_matrices.png" width="520" alt="Confusion Matrices">
<img src="Task_4_4_Multiclass_Classification/plots/accuracy_comparison.png" width="520" alt="Accuracy Comparison">

### Output files
- `Task_4_4_Multiclass_Classification/multiclass_classification.py`
- `Task_4_4_Multiclass_Classification/plots/confusion_matrices.png`
- `Task_4_4_Multiclass_Classification/plots/accuracy_comparison.png`

### Key takeaway
Different models behave very differently on the same dataset.  
Logistic Regression and KNN performed strongly after scaling, while a plain Decision Tree performed lower, showing why model selection and evaluation metrics are necessary.

---

## How to Run (Windows)

Run each task from the Week 4 folder:

```bash
python Task_4_1_Logistic_Regression/logistic_regression.py
python Task_4_2_KNN_Classification/knn_classification.py
python Task_4_3_Decision_Tree/decision_tree.py
python Task_4_4_Multiclass_Classification/multiclass_classification.py


