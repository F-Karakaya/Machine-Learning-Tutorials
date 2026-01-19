# Support Vector Machines (SVM)

## 🧠 Mathematical Intuition

**Support Vector Machines (SVM)** are strong classifiers that try to find the **optimal hyperplane** that best separates the classes in a high-dimensional space.

The "optimal" hyperplane is the one that maximizes the **margin**—the distance between the hyperplane and the nearest data points from either class. These nearest points are called "support vectors."

For non-linear data, SVM uses the **Kernel Trick**, mapping the data into a higher-dimensional space where it *is* linearly separable.

$$ \min \frac{1}{2} ||w||^2 \text{ subject to } y_i(w \cdot x_i + b) \ge 1 $$

## ✅ Strengths & Weaknesses

| Strengths | Weaknesses |
| :--- | :--- |
| Effective in high-dimensional spaces (e.g., text, images). | Not suitable for very large datasets (slow training). |
| Memory efficient (uses only support vectors). | Sensitive to noise and overlapping classes. |
| Versatile due to different kernels (Linear, RBF, Poly). | Requires feature scaling. |

## 🛠️ When to Use
- Text classification (Spam vs Ham).
- Image recognition.
- Handwriting identification.

## 💻 Example Code
See [svm.py](./svm.py) for a complete implementation.
