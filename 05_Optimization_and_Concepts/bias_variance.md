# Bias-Variance Tradeoff

## ⚖️ The Balancing Act

The **Bias-Variance Tradeoff** is the central problem in Supervised Learning. It describes two competing sources of error that prevent models from generalizing perfectly.

### 1. Bias (Underfitting)
- **Error due to overly simple assumptions.**
- The model cannot capture the underlying pattern.
- High Bias = High Training Error, High Test Error.
- **Analogy**: Trying to use a straight line to describe a parabola.

### 2. Variance (Overfitting)
- **Error due to sensitivity to small fluctuations in the training set.**
- The model memorizes noise instead of the signal.
- High Variance = Low Training Error, High Test Error.
- **Analogy**: Connecting every single dot in a scatter plot with a squiggle line.

## 🎯 The Sweet Spot
We want **Low Bias** and **Low Variance**.
- As model complexity increases (e.g., deeper trees, higher degree polynomials), Bias decreases but Variance increases.
- The goal is to find the optimal complexity where Total Error (Bias + Variance + Noise) is minimized.

## 🩺 Improving Models
- **High Bias?** Make model more complex, add features, train longer.
- **High Variance?** Get more data, use regularization, simplifiy model.
