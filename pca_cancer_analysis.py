
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve, classification_report)

# Output directories
FIG_DIR = os.path.join("figures")
os.makedirs(FIG_DIR, exist_ok=True)

# 1) Load dataset
cancer = load_breast_cancer()
X = pd.DataFrame(cancer.data, columns=cancer.feature_names)
y = pd.Series(cancer.target, name="target")

print(f"Dataset shape: {X.shape}; target positives: {y.sum()} / {len(y)}")

# 2) Standardize features
scaler = StandardScaler()
X_scaled = scaler.fit_transform(X)

# 3) PCA to 2 components
pca = PCA(n_components=2, random_state=42)
X_pca = pca.fit_transform(X_scaled)

explained_var = pca.explained_variance_ratio_
print("Explained variance ratio (PC1, PC2):", explained_var)
print("Cumulative explained variance (2 PCs):", explained_var.sum())

# 4) Inspect loadings to identify essential variables
loadings = pd.DataFrame(pca.components_.T,
                        columns=["PC1", "PC2"],
                        index=X.columns)

# Top features by absolute loading per PC
for i, pc in enumerate(["PC1", "PC2"], start=1):
    top = loadings[pc].abs().sort_values(ascending=False).head(8)
    print(f"\nTop features influencing {pc} (by |loading|):")
    for feat, val in top.items():
        print(f"  {feat:30s} {val:.4f}")

# 5) Visualization: scatter plot in PCA space
pc_df = pd.DataFrame(X_pca, columns=["PC1", "PC2"]).assign(target=y.map({0:"malignant", 1:"benign"}))
plt.figure(figsize=(8,6))
sns.scatterplot(data=pc_df, x="PC1", y="PC2", hue="target", palette="Set1", alpha=0.8)
plt.title("Breast Cancer Dataset: PCA (2 Components)")
plt.xlabel(f"PC1 ({explained_var[0]*100:.1f}% var)")
plt.ylabel(f"PC2 ({explained_var[1]*100:.1f}% var)")
plt.legend(title="Class")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "pca_scatter.png"), dpi=160)
plt.close()

# 6) Visualization: loadings heatmap
plt.figure(figsize=(8, max(6, len(loadings)/3)))
order = loadings.abs().sum(axis=1).sort_values(ascending=False).index
sns.heatmap(loadings.loc[order], cmap="coolwarm", center=0, annot=False)
plt.title("PCA Loadings for PC1 and PC2")
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "pca_loadings_heatmap.png"), dpi=160)
plt.close()

# 7) Bonus: Logistic Regression on 2 PCs
X_train, X_test, y_train, y_test = train_test_split(X_pca, y, test_size=0.25, random_state=42, stratify=y)
clf = LogisticRegression(max_iter=500, random_state=42)
clf.fit(X_train, y_train)

probs = clf.predict_proba(X_test)[:,1]
preds = (probs >= 0.5).astype(int)

acc = accuracy_score(y_test, preds)
prec = precision_score(y_test, preds)
rec = recall_score(y_test, preds)
f1 = f1_score(y_test, preds)
roc_auc = roc_auc_score(y_test, probs)

print("\nLogistic Regression on 2 PCs (test set):")
print(f"  Accuracy : {acc:.4f}")
print(f"  Precision: {prec:.4f}")
print(f"  Recall   : {rec:.4f}")
print(f"  F1-score : {f1:.4f}")
print(f"  ROC-AUC  : {roc_auc:.4f}")

# Optional ROC curve plot
fpr, tpr, _ = roc_curve(y_test, probs)
plt.figure(figsize=(7,5))
plt.plot(fpr, tpr, label=f"LogReg (AUC={roc_auc:.3f})")
plt.plot([0,1],[0,1], 'k--', label="Chance")
plt.xlabel("False Positive Rate")
plt.ylabel("True Positive Rate")
plt.title("ROC Curve on PCA Components")
plt.legend()
plt.tight_layout()
plt.savefig(os.path.join(FIG_DIR, "roc_curve.png"), dpi=160)
plt.close()

print("\nArtifacts saved to:")
print(f"  - {os.path.join(FIG_DIR, 'pca_scatter.png')}")
print(f"  - {os.path.join(FIG_DIR, 'pca_loadings_heatmap.png')}")
print(f"  - {os.path.join(FIG_DIR, 'roc_curve.png')}")
