# Random Forests

## 🧠 Mathematical Intuition

**Random Forest** is an **ensemble learning** method. Instead of relying on one decision tree (which might overfit), it builds a "forest" of many decision trees and merges their predictions.

It uses two key concepts:
1. **Bagging (Bootstrap Aggregating)**: Each tree is trained on a random sample of the data (with replacement).
2. **Feature Randomness**: At each split in a tree, only a random subset of features is considered.

The final prediction is the **majority vote** (classification) or **average** (regression) of all the trees.

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Very high accuracy; often state-of-the-art for tabular data. | Harder to interpret than a single tree (black-box). |
| Handles high-dimensional data well. | Slower to train and predict than simple linear models. |
| Robust to outliers and noise. | |

## 🛠️ When to Use
- Use as a default "go-to" algorithm effectively for almost any tabular dataset.
- When accuracy is more important than interpretability.

## 💻 Example Code
See [random_forest.py](./random_forest.py) for a complete implementation.
