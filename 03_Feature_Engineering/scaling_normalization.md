# Scaling and Normalization

## 🧠 Why Scale Data?

Many machine learning algorithms (like **k-NN**, **SVM**, and **Gradient Descent**-based models) are sensitive to the scale of input features.
If one feature has a range of 0-1 and another 0-1000, the larger one will dominate the distance calculations or gradients.

## 📏 Common Techniques

### 1. Standardization (Z-score Normalization)
$$ z = \frac{x - \mu}{\sigma} $$
- Rescales data to have **Mean ($\mu$) = 0** and **Standard Deviation ($\sigma$) = 1**.
- Best for algorithms that assume a Gaussian distribution (SVM, Logistic Regression).

### 2. Min-Max Normalization (Scaling)
$$ x_{scaled} = \frac{x - x_{min}}{x_{max} - x_{min}} $$
- Rescales data to a fixed range, usually **[0, 1]**.
- Valid when you know the strict bounds of your data.
- Sensitive to outliers.

## ✅ Summary Table

| Method | Range | Sensitive to Outliers? | Best For |
| :--- | :--- | :--- | :--- |
| **StandardScaler** | Unbounded | Less sensitive | SVM, Regression, k-Means |
| **MinMaxScaler** | [0, 1] | Yes | Image Data, Neural Networks |

## 💻 Example Code
See [scaling_normalization.py](./scaling_normalization.py) for a complete implementation.
