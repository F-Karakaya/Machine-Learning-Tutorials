# k-Means Clustering

## 🧠 Mathematical Intuition

**k-Means** is an iterative algorithm that partitions a dataset into **$k$** pre-defined distinct non-overlapping subgroups (clusters) where each data point belongs to the cluster with the nearest mean.

The algorithm works as follows:
1. **Initialize**: Randomly select $k$ centroids.
2. **Assignment**: Assign each data point to the nearest centroid (Euclidean distance).
3. **Update**: Calculate the new mean of each cluster and move the centroid to that mean.
4. **Repeat**: Repeat steps 2 and 3 until convergence (centroids stop moving).

$$ J = \sum_{j=1}^{k} \sum_{i=1}^{n} ||x_i^{(j)} - c_j||^2 $$
(Minimizes the within-cluster sum of squares).

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Simple and fast for large datasets. | You must specify $k$ in advance. |
| Easy to interpret results. | Sensitive to initial centroid placement (random initialization). |
| | Sensitive to outliers and scales (requires scaling). |
| | Assumes spherical clusters. |

## 🛠️ When to Use
- Customer segmentation (grouping customers by behavior).
- Image compression (color quantization).
- Document clustering.

## 💻 Example Code
See [kmeans.py](./kmeans.py) for a complete implementation.
