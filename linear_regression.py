import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

# 1. Load the California Housing Dataset
data = fetch_california_housing()
X = data.data  # Features
y = data.target.reshape(-1, 1)  # Target (House Price)

# 2. Train-Test Split (as per your notes: ~16,512 train, 4,128 test)
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

# Feature Scaling (Crucial for Gradient Descent)
scaler = StandardScaler()
X_train_scaled = scaler.fit_transform(X_train)
X_test_scaled = scaler.transform(X_test)

# Add Bias Term (The +1 feature mentioned in your notes)
X_b_train = np.c_[np.ones((X_train_scaled.shape[0], 1)), X_train_scaled]
X_b_test = np.c_[np.ones((X_test_scaled.shape[0], 1)), X_test_scaled]


# --- METHOD 1: NORMAL EQUATION ---
# θ = (Xᵀ · X)⁻¹ · Xᵀ · y
def normal_equation(X, y):
    # (X.T @ X) is the Gram Matrix / Summary Map
    theta_best = np.linalg.inv(X.T @ X) @ X.T @ y
    return theta_best


# --- METHOD 2: GRADIENT DESCENT ---
# θ_new = θ_old - (Learning Rate * Gradient)
def gradient_descent(X, y, learning_rate=0.1, n_iterations=1000):
    m = len(y)
    theta = np.random.randn(X.shape[1], 1)  # Random initialization

    for iteration in range(n_iterations):
        # Your derived gradient: (2/m) * Xᵀ * (Xθ - y)
        gradients = 2 / m * X.T @ (X @ theta - y)
        theta = theta - learning_rate * gradients
    return theta


# Execute both methods
theta_ne = normal_equation(X_b_train, y_train)
theta_gd = gradient_descent(X_b_train, y_train)

print("Weights (Normal Equation) first 3:\n", theta_ne[:3])
print("\nWeights (Gradient Descent) first 3:\n", theta_gd[:3])

# 3. Prediction (y_hat = X · θ)
y_predict = X_b_test @ theta_gd
mse = np.mean((y_predict - y_test) ** 2)
print(f"\nMean Squared Error on Test Set: {mse:.4f}")