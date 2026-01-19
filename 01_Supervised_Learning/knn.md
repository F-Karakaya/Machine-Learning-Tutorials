# k-Nearest Neighbors (k-NN)

## 🧠 Mathematical Intuition

**k-Nearest Neighbors (k-NN)** is a simple, instance-based learning algorithm used for both classification and regression. It doesn't "learn" a model (it's "lazy"); instead, it memorizes the training dataset.

To make a prediction for a new data point:
1. It calculates the **distance** between the new point and all points in the training set (usually using Euclidean distance).
2. It identifies the **k** closest points (neighbors).
3. **For Classification**: It assigns the most common class among the neighbors (voting).
4. **For Regression**: It calculates the average value of the neighbors.

$$ Distance(p, q) = \sqrt{\sum_{i=1}^{n} (q_i - p_i)^2} $$

## ⚖️ Choosing 'k'

- **Small k**: Sensitive to noise/outliers (can lead to overfitting).
- **Large k**: Smoother decision boundary, but may include points from other classes (can lead to underfitting).
- `k` is usually chosen to be an odd number to avoid ties in binary classification.

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| No training period (lazy). | Slow prediction (must calculate distance to all points). |
| Easy to understand and implement. | Sensitive to the scale of data (normalization is critical!). |
| Naturally handles multi-class cases. | "Curse of Dimensionality" - performs poorly with many features. |

## 🛠️ When to Use
- Recommender systems (finding similar items).
- Pattern recognition with small datasets.
- Anomaly detection.

## 💻 Example Code
See [knn.py](./knn.py) for a complete implementation.
