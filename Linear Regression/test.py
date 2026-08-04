import numpy as np
import matplotlib.pyplot as plt

from LinearRegression import *

# ====================================================
# TEST 1 : y = 2*x + 5
# ====================================================
print("="*50)
print("TEST 1 : y = 2*x + 5 (avec un peu de bruit)")
print("="*50)

np.random.seed(42)
X_1d = np.linspace(0, 10, 100).reshape(-1, 1)
y_1d = 2 * X_1d.flatten() + 5 + np.random.randn(100) * 0.5

model_1d = LinearRegression(learning_rate=0.02, n_iterations=2000)
model_1d.fit(X_1d, y_1d)
y_pred_1d = model_1d.predict(X_1d)

print(f"[OK] Poids (a) trouve : {model_1d._LinearRegression__weights[0]:.4f}")
print(f"[OK] Biais (b) trouve  : {model_1d._LinearRegression__bias:.4f}")

plt.figure(figsize=(10, 4))
plt.subplot(1, 2, 1)
plt.scatter(X_1d, y_1d, label="Donnees reelles", alpha=0.6, s=30)
plt.plot(X_1d, y_pred_1d, color='red', linewidth=2, label="Prediction")
plt.xlabel("x")
plt.ylabel("y")
plt.title("Regression Lineaire (1 variable)")
plt.legend()
plt.grid(True, alpha=0.3)

# ====================================================
# TEST 2 : y = 3*x1 + 4*x2 + 2
# ====================================================
print("\n" + "="*50)
print("TEST 2 : y = 3*x1 + 4*x2 + 2")
print("="*50)

np.random.seed(123)
X_2d = np.random.randn(100, 2)
y_2d = 3 * X_2d[:, 0] + 4 * X_2d[:, 1] + 2 + np.random.randn(100) * 0.3

model_2d = LinearRegression(learning_rate=0.01, n_iterations=1500)
model_2d.fit(X_2d, y_2d)

print(f"[OK] Poids trouves : {model_2d._LinearRegression__weights}")
print(f"[OK] Biais trouve   : {model_2d._LinearRegression__bias:.4f}")

y_pred_2d = model_2d.predict(X_2d)
u = np.sum((y_2d - y_pred_2d)**2)
v = np.sum((y_2d - np.mean(y_2d))**2)
r2 = 1 - u/v
print(f"[OK] Score R² : {r2:.4f}")

plt.subplot(1, 2, 2)
plt.scatter(X_2d[:, 0], y_2d, label="Donnees reelles", alpha=0.6, s=30)
plt.scatter(X_2d[:, 0], y_pred_2d, color='red', alpha=0.6, s=30, label="Predictions")
plt.xlabel("x1")
plt.ylabel("y")
plt.title("Regression Lineaire (2 variables)")
plt.legend()
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.show()
