# Decision Trees

## 🧠 Mathematical Intuition

A **Decision Tree** is a flowchart-like structure where an internal node represents a "test" on an attribute (e.g., whether a coin flip comes up heads or tails), each branch represents the outcome of the test, and each leaf node represents a class label (decision taken after computing all attributes).

The core algorithm splits data to maximize the "purity" of the resulting groups. Common metrics for splitting include:
- **Gini Impurity**: Measures how often a randomly chosen element from the set would be incorrectly labeled.
- **Entropy / Information Gain**: Measures the reduction in uncertainty (entropy) about the class labels.

$$ Entropy(S) = - \sum p_i \log_2 p_i $$

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Easy to interpret and visualize (white-box model). | Prone to overfitting (creating overly complex trees). |
| Handles both numerical and categorical data. | Uncertain stability (small data changes = different tree). |
| Requires little data preprocessing (no scaling needed). | |

## 🛠️ When to Use
- When interpretability is key (e.g., medical diagnosis rules).
- When data has a mix of feature types.
- As a baseline before using Random Forests or Gradient Boosting.

## 💻 Example Code
See [decision_trees.py](./decision_trees.py) for a complete implementation.
