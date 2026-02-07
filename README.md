
# Milestone – PCA & Logistic Regression Assignment
**Course:** Data Analytics / Machine Learning Foundations
**Student:** Charles Orji
**Institution:** Anderson Cancer Center / Nextford University
**Date:** February 2026
---

## Assignment Overview
This project applies **Principal Component Analysis (PCA)** to the Breast Cancer dataset from `sklearn.datasets` to identify essential variables that may support donor‑funding insights at the Anderson Cancer Center. The dataset is reduced to **2 principal components**, and an optional **Logistic Regression** classifier is implemented to evaluate predictive capability after dimensionality reduction.
---

## Requirements Checklist

Requirement | Status | Notes
------------|--------|-------
Implement PCA using cancer dataset | Completed | PCA applied on 30 standardized features
Reduce dataset to 2 PCA components | Completed | PC1 and PC2 extracted
Identify essential variables | Completed | Based on PCA loadings
Visualize PCA & loadings | Completed | Scatter + heatmap plots generated 
Bonus: Logistic Regression model | Completed | High accuracy and ROC-AUC
Create README + submission files | Completed | This README included

---

## Project Structure
```
pca_cancer_project/
│
├── pca_cancer_analysis.py        # Main analysis script
├── requirements.txt              # Dependencies
├── figures/                      # Generated plots
│     ├── pca_scatter.png
│     ├── pca_loadings_heatmap.png
│     └── roc_curve.png
└── README_PCA.md                 # Generated README file
```
---

## 1) Load & Inspect Data
```
Dataset shape: (569, 30)
Target distribution: 357 benign / 212 malignant
```
Dataset is numeric, containing diagnostic imaging metrics.

---

## 2) Standardization
All 30 features were standardized using **StandardScaler** to ensure proper PCA performance.

---

## 3) PCA – 2 Components
**Explained Variance:**
- PC1: 44.27%
- PC2: 18.97%
- **Total:** 63.24%

### Top Features Contributing to Each Component
#### PC1 (Shape irregularity & size)
- mean concave points
- mean concavity
- worst concave points
- mean compactness
- worst perimeter
- worst concavity
- worst radius
- mean perimeter

#### PC2 (Texture & structural complexity)
- mean fractal dimension
- fractal dimension error
- worst fractal dimension
- mean radius
- compactness error
- mean area
- worst radius
- worst area

These represent the **essential variables** for donor‑funding analysis based on variance contribution.

---

## 4) Visualizations
Generated and saved automatically:
- **pca_scatter.png** – 2D PCA projection
- **pca_loadings_heatmap.png** – Feature contribution heatmap
- **roc_curve.png** – ROC curve for logistic regression

---

## 5) Bonus – Logistic Regression Results
Using only the 2 PCA components:
```
Accuracy : 0.9510
Precision: 0.9560
Recall   : 0.9667
F1-score : 0.9613
ROC-AUC  : 0.9908
```
This shows that **dimensionality reduction retains strong predictive power**, confirming PCA effectiveness.

---

## Conclusion
This milestone successfully implemented PCA for essential variable extraction and reduced the dataset to two principal components. Both visual and quantitative assessments confirm the validity of PCA for donor‑funding analytics. The optional logistic regression demonstrated outstanding model performance even after dimensionality reduction.

All assignment requirements were fully satisfied.


