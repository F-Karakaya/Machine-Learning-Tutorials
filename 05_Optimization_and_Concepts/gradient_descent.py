import numpy as np
import matplotlib.pyplot as plt

def run_gradient_descent_demo():
    print("--- Gradient Descent Demo ---")

    # 1. Generate Synthetic Data
    # y = 2x + 5 + noise
    np.random.seed(42)
    X = 2 * np.random.rand(100, 1)
    y = 4 + 3 * X + np.random.randn(100, 1)

    # 2. Gradient Descent Implementation
    # Hyperparameters
    learning_rate = 0.1
    n_iterations = 50
    m = len(X) # Number of samples

    # Initialization (Random weights)
    theta = np.random.randn(2, 1) 
    
    # Add bias term (x0 = 1) to X
    X_b = np.c_[np.ones((m, 1)), X]

    print(f"Initial Weights: {theta.ravel()}")

    # Store history for visualization
    theta_history = []
    
    # Training Loop
    for iteration in range(n_iterations):
        gradients = 2/m * X_b.T.dot(X_b.dot(theta) - y)
        theta = theta - learning_rate * gradients
        theta_history.append(theta)

    print(f"Final Weights: {theta.ravel()}")
    print("Exact Equation: y = 3x + 4")

    # 3. Visualize the "Learning"
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color='blue', alpha=0.5, label='Data')
    
    # Plot data
    X_new = np.array([[0], [2]])
    X_new_b = np.c_[np.ones((2, 1)), X_new]
    
    # Plot initial line
    y_predict = X_new_b.dot(theta_history[0])
    plt.plot(X_new, y_predict, "r--", linewidth=1, label="Start")

    # Plot simplified steps
    for i in range(1, len(theta_history), 5): # Plot every 5th step
        y_predict = X_new_b.dot(theta_history[i])
        plt.plot(X_new, y_predict, "g-", alpha=0.3)

    # Plot final line
    y_predict = X_new_b.dot(theta_history[-1])
    plt.plot(X_new, y_predict, "k-", linewidth=3, label="Final")
    
    plt.title(f"Gradient Descent Steps (Learning Rate = {learning_rate})")
    plt.xlabel("x")
    plt.ylabel("y")
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    plt.savefig('gradient_descent_plot.png')
    print("Plot saved to 'gradient_descent_plot.png'")

if __name__ == "__main__":
    run_gradient_descent_demo()
