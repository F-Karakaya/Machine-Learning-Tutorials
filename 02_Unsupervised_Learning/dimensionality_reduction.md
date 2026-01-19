# Dimensionality Reduction (PCA)

## 🧠 Mathematical Intuition

**Principal Component Analysis (PCA)** is a technique to reduce the number of features (dimensions) in a dataset while keeping as much information (variance) as possible.

It works by finding new "directions" (Principal Components) that capture the maximum variance in the data.
- **PC1**: Direction of maximum variance.
- **PC2**: Direction of maximum variance orthogonal (perpendicular) to PC1.
- And so on...

By projecting the original data onto these new components, we can drop the less important ones (noise) and keep the most significant patterns.

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Reduces overfitting by removing noise/redundancy. | New features (PCs) are hard to interpret (combinations of original features). |
| Speeds up training of other algorithms. | Assumes linear relationships between features. |
| Visualization (reducing to 2D or 3D). | Data must be scaled before applying PCA. |

## 🛠️ When to Use
- Visualizing high-dimensional data (e.g., 100 features -> 2D plot).
- Preprocessing before supervised learning to improve performance.
- Image compression.

## 💻 Example Code
See [dimensionality_reduction.py](./dimensionality_reduction.py) for a complete implementation.
