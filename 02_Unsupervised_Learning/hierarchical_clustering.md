# Hierarchical Clustering

## 🧠 Mathematical Intuition

**Hierarchical Clustering** creates a tree of clusters called a **dendrogram**. Unlike k-Means, it does not require you to specify the number of clusters $k$ beforehand.

There are two main types:
1. **Agglomerative (Bottom-Up)**: Start with $n$ clusters (one for each data point) and merge the two closest clusters iteratively until only one remains.
2. **Divisive (Top-Down)**: Start with one cluster containing all points and recursively split them.

**Agglomerative** is more common. The "distance" between clusters is defined by a **Linkage Criterion**:
- **Ward**: Minimize variance within clusters.
- **Complete**: Visualize maximum distance between points in clusters.
- **Average**: Average distance between points.

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| No need to specify $k$ in advance. | Computationally expensive ($O(n^3)$ or $O(n^2)$). |
| Produces a dendrogram (great visualization). | Sensitive to noise and outliers. |
| Captures hierarchical structure. | |

## 🛠️ When to Use
- Taxonomies (biological classification).
- Social network analysis.
- When the number of clusters is unknown.

## 💻 Example Code
See [hierarchical_clustering.py](./hierarchical_clustering.py) for a complete implementation.
