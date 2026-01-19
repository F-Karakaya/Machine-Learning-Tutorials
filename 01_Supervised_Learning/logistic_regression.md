# Logistic Regression

## 🧠 Mathematical Intuition

Despite its name, **Logistic Regression** is used for **classification**, not regression. It is used to predict the probability that an instance belongs to a specific class (e.g., Email is Spam vs. Not Spam).

Instead of fitting a straight line, it fits an "S-shaped" curve called the **Sigmoid Function**:

$$ \sigma(z) = \frac{1}{1 + e^{-z}} $$

Where $z = w \cdot x + b$ (the linear combination of inputs).

The output of the sigmoid function is always between 0 and 1, which represents the probability $P(y=1|x)$.
- If $P \ge 0.5$, classify as Class 1.
- If $P < 0.5$, classify as Class 0.

## 📉 Loss Function: Log Loss (Binary Cross-Entropy)

We cannot use MSE for classification because the prediction is a probability. Instead, we use **Log Loss**:

$$ J(w) = - \frac{1}{N} \sum_{i=1}^{N} [y_i \log(\hat{y}_i) + (1 - y_i) \log(1 - \hat{y}_i)] $$

This penalizes confident wrong predictions heavily.

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Probabilistic interpretation of results. | Assumes linear decision boundary. |
| Less prone to overfitting on low-dimensional datasets. | Can struggle with complex, non-linear relationships. |
| Efficient and easy to update with new data. | |

## 🛠️ When to Use
- Predicting if a customer will churn (Yes/No).
- Diagnosing a disease (Positive/Negative).
- Credit card fraud detection.

## 💻 Example Code
See [logistic_regression.py](./logistic_regression.py) for a complete implementation.
