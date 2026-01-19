import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error, r2_score

def run_linear_regression_demo():
    """
    Demonstration of Linear Regression using synthetic data.
    """
    print("--- Linear Regression Demo ---")

    # 1. Generate synthetic data
    # We create a simple linear relationship: y = 2.5 * x + 10 + noise
    np.random.seed(42)  # For reproducibility
    X = 2 * np.random.rand(100, 1)        # 100 random numbers between 0 and 2
    y = 4 + 3 * X + np.random.randn(100, 1) # y = 4 + 3x + Gaussian noise

    print(f"Generated {len(X)} data points.")

    # 2. Split data into training and testing sets
    # standard 80/20 split
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    # 3. Initialize and Train the Model
    model = LinearRegression()
    model.fit(X_train, y_train)

    print("Model Training Complete.")
    print(f"Learned Intercept (bias): {model.intercept_[0]:.2f}")
    print(f"Learned Coefficient (weight): {model.coef_[0][0]:.2f}")

    # 4. Make Predictions
    y_pred = model.predict(X_test)

    # 5. Evaluate the Model
    mse = mean_squared_error(y_test, y_pred)
    r2 = r2_score(y_test, y_pred)

    print(f"Mean Squared Error: {mse:.2f}")
    print(f"R^2 Score: {r2:.2f}")

    # 6. Visualize the Results
    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color='blue', alpha=0.5, label='Data Points')
    plt.plot(X, model.predict(X), color='red', linewidth=2, label='Regression Line')
    plt.title('Linear Regression: Synthetic Data')
    plt.xlabel('X (Feature)')
    plt.ylabel('y (Target)')
    plt.legend()
    plt.grid(True, alpha=0.3)
    
    # Save the plot instead of showing it (better for headless environments/repos)
    # But for a tutorial, plt.show() is often expected if running locally. 
    # We will save it to a file for the tutorial artifact.
    plt.savefig('linear_regression_plot.png')
    print("Plot saved to 'linear_regression_plot.png'")
    # plt.show() 

if __name__ == "__main__":
    run_linear_regression_demo()
