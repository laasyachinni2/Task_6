# Task 6: K-Nearest Neighbors (KNN) Classification

> **AI & ML Internship — Elevate Labs**

## Objective
Understand and implement KNN for classification problems using the Iris dataset.

---

## Tools & Libraries
| Tool | Purpose |
|------|---------|
| `scikit-learn` | KNN model, preprocessing, evaluation |
| `pandas` | Data loading and exploration |
| `matplotlib` | Visualizations |
| `numpy` | Numerical operations |

---

## Dataset
**Iris Dataset** (built-in via `sklearn.datasets`)
- 150 samples, 4 features, 3 classes
- Features: sepal length, sepal width, petal length, petal width
- Classes: Setosa, Versicolor, Virginica (50 samples each)

---

## Steps Performed

### 1. Data Loading & Exploration
- Loaded Iris dataset using `sklearn.datasets.load_iris()`
- Examined shape, class distribution, and basic statistics

### 2. Feature Normalization
- Applied `StandardScaler` to normalize all features (zero mean, unit variance)
- Essential for KNN since it relies on distance calculations

### 3. Model Training — Experimenting with K
- Trained `KNeighborsClassifier` for K = 1 to 20
- Recorded train and test accuracy for each K
- **Best K = 1** → **Test Accuracy = 96.67%**

### 4. Model Evaluation
- Confusion Matrix
- Classification Report (Precision, Recall, F1-Score)
- Results:

```
              precision    recall  f1-score
    setosa       1.00      1.00      1.00
versicolor       0.91      1.00      0.95
 virginica       1.00      0.90      0.95
  accuracy                           0.97
```

### 5. Visualizations
| File | Description |
|------|-------------|
| `k_vs_accuracy.png` | Train vs Test accuracy across K=1 to 20 |
| `confusion_matrix.png` | Confusion matrix heatmap |
| `decision_boundary.png` | 2D decision boundary (petal features) |
| `feature_distributions.png` | Histogram of all 4 features by class |

---

## Results

| Metric | Value |
|--------|-------|
| Best K | 1 |
| Test Accuracy | **96.67%** |
| Macro F1-Score | **0.97** |

---

## How to Run

```bash
# Clone the repository
git clone https://github.com/YOUR_USERNAME/knn-classification-iris.git
cd knn-classification-iris

# Install dependencies
pip install scikit-learn pandas matplotlib numpy

# Run the script
python knn_classification.py
```

---

## Interview Questions — Answers

**1. How does the KNN algorithm work?**
KNN stores all training data. For a new point, it finds the K nearest neighbors using a distance metric (e.g., Euclidean) and assigns the majority class label among those neighbors.

**2. How do you choose the right K?**
By cross-validation — plotting train/test accuracy for various K values and choosing the K with the best test accuracy. Odd K values are preferred for binary classification to avoid ties.

**3. Why is normalization important in KNN?**
KNN uses distance metrics. Features with larger scales (e.g., 0–1000) would dominate over smaller ones (e.g., 0–1). Normalization ensures all features contribute equally.

**4. What is the time complexity of KNN?**
- Training: O(1) — KNN is lazy; it just stores data.
- Prediction: O(n·d) per query — computes distance to all n training samples with d features.

**5. What are pros and cons of KNN?**
- ✅ Simple, no training phase, naturally handles multi-class
- ❌ Slow prediction on large datasets, sensitive to irrelevant features, requires feature scaling

**6. Is KNN sensitive to noise?**
Yes. Noisy or mislabeled points directly affect predictions since the algorithm relies purely on neighboring samples. Larger K values reduce noise sensitivity.

**7. How does KNN handle multi-class problems?**
Natively — it performs a majority vote among K neighbors across all classes. No modification needed.

**8. What's the role of distance metrics in KNN?**
The distance metric defines "closeness". Common metrics: Euclidean (default), Manhattan, Minkowski, Hamming (for categorical). The choice significantly affects which neighbors are selected and thus the final prediction.

---

## Project Structure
```
knn-classification-iris/
├── knn_classification.py       # Main Python script
├── k_vs_accuracy.png           # K vs Accuracy plot
├── confusion_matrix.png        # Confusion matrix
├── decision_boundary.png       # Decision boundary visualization
├── feature_distributions.png  # Feature distributions
└── README.md                   # This file
```
