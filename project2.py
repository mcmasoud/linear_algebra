import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import mean_squared_error, mean_absolute_error, r2_score


df = pd.read_csv('dataset.csv')

feature_cols = ['a1', 'a2', 'a3', 'a4', 'a5', 'a6', 'a7', 'a8']
A = df[feature_cols].values
b = df['b'].values

print(f"Matrix A shape: {A.shape}")
print(f"Vector b shape: {b.shape}\n")

x_ls, residuals, rank, s = np.linalg.lstsq(A, b, rcond=None)
b_pred_ls = A @ x_ls

reg_model = LinearRegression()
reg_model.fit(A, b)
b_pred_reg = reg_model.predict(A)

mse_ls = mean_squared_error(b, b_pred_ls)
mae_ls = mean_absolute_error(b, b_pred_ls)

mse_reg = mean_squared_error(b, b_pred_reg)
mae_reg = mean_absolute_error(b, b_pred_reg)
r2_reg = r2_score(b, b_pred_reg)

print("=" * 45)
print(" Performance Evaluation & Comparison ")
print("=" * 45)
print(f"■ Least Squares Method:")
print(f"   - Mean Squared Error (MSE) : {mse_ls:.4f}")
print(f"   - Mean Absolute Error (MAE): {mae_ls:.4f}")
print("-" * 45)
print(f"■ Linear Regression Method:")
print(f"   - Mean Squared Error (MSE) : {mse_reg:.4f}")
print(f"   - Mean Absolute Error (MAE): {mae_reg:.4f}")
print(f"   - R-squared Score (R²)     : {r2_reg:.4f}")
print("=" * 45)


plt.figure(figsize=(10, 5))
indices = np.arange(len(b))

plt.plot(indices, b, 'o-', label='Real Values (b)', color='black', linewidth=2)
plt.plot(indices, b_pred_ls, 's--', label='Least Squares Preds', color='blue', alpha=0.7)
plt.plot(indices, b_pred_reg, '^:', label='Linear Regression Preds', color='red', alpha=0.7)

plt.title('Comparison of Least Squares vs Linear Regression', fontsize=12)
plt.xlabel('Sample Index', fontsize=10)
plt.ylabel('Target Value (b)', fontsize=10)
plt.legend()
plt.grid(True, linestyle='--', alpha=0.6)
plt.tight_layout()
plt.show()