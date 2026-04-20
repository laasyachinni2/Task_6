# Task 6: K-Nearest Neighbors (KNN) Classification
# Dataset: Iris Dataset
# Tools: Scikit-learn, Pandas, Matplotlib

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import matplotlib.patches as mpatches
import seaborn as sns
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import (accuracy_score, confusion_matrix,
                             classification_report, ConfusionMatrixDisplay)
from matplotlib.colors import ListedColormap

# ── 1. Load & Explore Dataset ──────────────────────────────────────────────────
iris = load_iris()
df = pd.DataFrame(iris.data, columns=iris.feature_names)
df['species'] = pd.Categorical.from_codes(iris.target, iris.target_names)

print("=" * 55)
print("         IRIS DATASET - KNN CLASSIFICATION")
print("=" * 55)
print(f"\nShape : {df.shape}")
print(f"\nFirst 5 rows:\n{df.head()}")
print(f"\nClass distribution:\n{df['species'].value_counts()}")
print(f"\nBasic statistics:\n{df.describe().round(2)}")

# ── 2. Feature & Target Split + Normalize ─────────────────────────────────────
X = iris.data
y = iris.target

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42, stratify=y)

scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled  = scaler.transform(X_test)

# ── 3. Experiment with Different K Values ──────────────────────────────────────
k_values    = range(1, 21)
train_accs  = []
test_accs   = []

for k in k_values:
    knn = KNeighborsClassifier(n_neighbors=k)
    knn.fit(X_train_scaled, y_train)
    train_accs.append(accuracy_score(y_train, knn.predict(X_train_scaled)))
    test_accs.append(accuracy_score(y_test,  knn.predict(X_test_scaled)))

best_k = k_values[np.argmax(test_accs)]
print(f"\nBest K = {best_k}  →  Test Accuracy = {max(test_accs)*100:.2f}%")

# ── 4. Final Model with Best K ─────────────────────────────────────────────────
knn_best = KNeighborsClassifier(n_neighbors=best_k)
knn_best.fit(X_train_scaled, y_train)
y_pred = knn_best.predict(X_test_scaled)

print("\nClassification Report:")
print(classification_report(y_test, y_pred, target_names=iris.target_names))

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 1 – K vs Accuracy
# ══════════════════════════════════════════════════════════════════════════════
fig1, ax1 = plt.subplots(figsize=(9, 5))
ax1.plot(k_values, [a*100 for a in train_accs], 'o-', color='steelblue',
         label='Train Accuracy', linewidth=2)
ax1.plot(k_values, [a*100 for a in test_accs],  's-', color='tomato',
         label='Test Accuracy',  linewidth=2)
ax1.axvline(best_k, color='green', linestyle='--', linewidth=1.5,
            label=f'Best K = {best_k}')
ax1.set_xlabel('K (Number of Neighbors)', fontsize=12)
ax1.set_ylabel('Accuracy (%)', fontsize=12)
ax1.set_title('KNN: Accuracy vs K Value', fontsize=14, fontweight='bold')
ax1.legend(fontsize=11)
ax1.grid(True, alpha=0.3)
ax1.set_xticks(list(k_values))
plt.tight_layout()
plt.savefig('k_vs_accuracy.png', dpi=150)
plt.close()
print("\n[Saved] k_vs_accuracy.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 2 – Confusion Matrix
# ══════════════════════════════════════════════════════════════════════════════
fig2, ax2 = plt.subplots(figsize=(7, 6))
cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(cm, display_labels=iris.target_names)
disp.plot(ax=ax2, colorbar=False, cmap='Blues')
ax2.set_title(f'Confusion Matrix  (K={best_k})', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('confusion_matrix.png', dpi=150)
plt.close()
print("[Saved] confusion_matrix.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 3 – Decision Boundary (2 features: petal length & petal width)
# ══════════════════════════════════════════════════════════════════════════════
feat_idx  = [2, 3]   # petal length, petal width
feat_names = [iris.feature_names[i] for i in feat_idx]

X2      = iris.data[:, feat_idx]
X2_tr, X2_te, y2_tr, y2_te = train_test_split(
    X2, y, test_size=0.2, random_state=42, stratify=y)

sc2          = StandardScaler()
X2_tr_sc     = sc2.fit_transform(X2_tr)
X2_te_sc     = sc2.transform(X2_te)

knn2 = KNeighborsClassifier(n_neighbors=best_k)
knn2.fit(X2_tr_sc, y2_tr)

# Mesh grid
h       = 0.02
x_min, x_max = X2_tr_sc[:, 0].min() - 1, X2_tr_sc[:, 0].max() + 1
y_min, y_max = X2_tr_sc[:, 1].min() - 1, X2_tr_sc[:, 1].max() + 1
xx, yy  = np.meshgrid(np.arange(x_min, x_max, h),
                      np.arange(y_min, y_max, h))
Z       = knn2.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

colors_bg     = ['#AED6F1', '#A9DFBF', '#F9E79F']
colors_points = ['#1A5276', '#1D8348', '#B7950B']
cmap_bg       = ListedColormap(colors_bg)

fig3, ax3 = plt.subplots(figsize=(9, 7))
ax3.contourf(xx, yy, Z, cmap=cmap_bg, alpha=0.6)
ax3.contour(xx,  yy, Z, colors='grey', linewidths=0.5, alpha=0.5)

for cls, color, name in zip([0, 1, 2], colors_points, iris.target_names):
    mask = y2_tr == cls
    ax3.scatter(X2_tr_sc[mask, 0], X2_tr_sc[mask, 1],
                c=color, label=f'{name} (train)', edgecolors='k',
                linewidths=0.5, s=60, marker='o')
    mask_te = y2_te == cls
    ax3.scatter(X2_te_sc[mask_te, 0], X2_te_sc[mask_te, 1],
                c=color, label=f'{name} (test)', edgecolors='red',
                linewidths=1.2, s=90, marker='^')

ax3.set_xlabel(f'{feat_names[0]} (scaled)', fontsize=12)
ax3.set_ylabel(f'{feat_names[1]} (scaled)', fontsize=12)
ax3.set_title(f'KNN Decision Boundary  (K={best_k})\n'
              f'Features: {feat_names[0]} vs {feat_names[1]}',
              fontsize=13, fontweight='bold')
ax3.legend(loc='upper left', fontsize=9, ncol=2)
plt.tight_layout()
plt.savefig('decision_boundary.png', dpi=150)
plt.close()
print("[Saved] decision_boundary.png")

# ══════════════════════════════════════════════════════════════════════════════
# FIGURE 4 – Feature Distribution (pair plot style using matplotlib)
# ══════════════════════════════════════════════════════════════════════════════
fig4, axes = plt.subplots(2, 2, figsize=(11, 9))
axes = axes.ravel()
palette = ['#1A5276', '#1D8348', '#B7950B']

for idx, feature in enumerate(iris.feature_names):
    ax = axes[idx]
    for cls, color, name in zip([0, 1, 2], palette, iris.target_names):
        ax.hist(iris.data[iris.target == cls, idx],
                bins=15, alpha=0.65, color=color, label=name, edgecolor='white')
    ax.set_title(feature, fontsize=11, fontweight='bold')
    ax.set_xlabel('Value (cm)')
    ax.set_ylabel('Frequency')
    ax.legend(fontsize=8)
    ax.grid(True, alpha=0.25)

fig4.suptitle('Iris Feature Distributions by Class', fontsize=14, fontweight='bold')
plt.tight_layout()
plt.savefig('feature_distributions.png', dpi=150)
plt.close()
print("[Saved] feature_distributions.png")

print("\n✅  All plots saved successfully!")
print(f"\nFinal Summary  |  Best K = {best_k}  |  "
      f"Test Accuracy = {max(test_accs)*100:.2f}%")
