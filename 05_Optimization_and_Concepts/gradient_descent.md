# Gradient Descent

## 🧠 Mathematical Intuition

**Gradient Descent** is an optimization algorithm used to minimize a function (the **Loss Function**).

Imagine you are on top of a mountain (high error) blindfolded and want to reach the valley (lowest error).
1. You feel the slope of the ground around you.
2. You take a step in the direction of the steepest descent.
3. You repeat this until you reach the bottom (convergence).

The update rule for a weight $w$ is:
$$ w_{new} = w_{old} - \alpha \times \frac{\partial J}{\partial w} $$
Where:
- $\alpha$ (Alpha) is the **Learning Rate** (size of the step).
- $\frac{\partial J}{\partial w}$ is the **Gradient** (slope).

## 🏃 Variants

1. **Batch Gradient Descent**: Uses the entire dataset to calculate the gradient for one step. Accurate but slow.
2. **Stochastic Gradient Descent (SGD)**: Uses one random sample for each step. Fast but noisy.
3. **Mini-Batch GD**: Uses a clear batch (e.g., 32 samples). Best of both worlds.

## 💻 Example Code
See [gradient_descent.py](./gradient_descent.py) for a complete implementation from scratch.
