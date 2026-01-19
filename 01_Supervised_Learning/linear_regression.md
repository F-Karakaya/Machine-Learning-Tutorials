# Linear Regression

## 🧠 Mathematical Intuition

Linear Regression is one of the simplest and most fundamental algorithms in Machine Learning. It assumes a linear relationship between the input variables (features, $X$) and the single output variable (target, $y$).

The formula for simple linear regression (one feature) is:

$$y = mx + b$$

Where:
- $y$ is the predicted value.
- $x$ is the input feature.
- $m$ is the slope (weight/coefficient) that determines the direction and steepness of the line.
- $b$ is the y-intercept (bias) where the line crosses the y-axis.

For multiple features (Multiple Linear Regression), the equation generalizes to:

$$y = w_0 + w_1x_1 + w_2x_2 + ... + w_nx_n$$

The goal of training is to find the best values for $w$ (weights) that minimize the error between the predicted $y$ and the actual $y$.

## 📉 Loss Function: Mean Squared Error (MSE)

To find the "best fit" line, we measure the error using **Mean Squared Error (MSE)**:

$$MSE = \frac{1}{N} \sum_{i=1}^{N} (y_i - \hat{y}_i)^2$$

Where $y_i$ is the actual value and $\hat{y}_i$ is the predicted value. The algorithm tries to minimize this value.

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Simple to implement and interpret. | assumes a linear relationship (often too simple for real world). |
| Very fast to train. | Sensitive to outliers. |
| Good baseline for regression tasks. | Prone to underfitting if data is complex. |

## 🛠️ When to Use
- Predicting house prices based on square footage.
- Forecasting sales based on ad spend.
- Analyzing the strength of the relationship between variables.

## 💻 Example Code
See [linear_regression.py](./linear_regression.py) for a complete implementation using `scikit-learn`.
