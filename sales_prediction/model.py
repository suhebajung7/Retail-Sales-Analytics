
import pandas as pd
import time
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# Load preprocessed data
df = pd.read_csv("suheba_dataset.csv", encoding="latin1")

# Drop unnecessary columns (same as preprocessing)
drop_cols = [
    "Row ID",
    "Order ID",
    "Customer ID",
    "Customer Name",
    "Product ID",
    "Product Name",
    "Order Date",
    "Ship Date",
    "Postal Code"
]

df = df.drop(columns=drop_cols)

# One-hot encoding
df = pd.get_dummies(df, drop_first=True)

# Split features and target
X = df.drop(columns=["Sales"])
y = df["Sales"]

# Train-test split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

print("Training set:", X_train.shape)
print("Testing set:", X_test.shape)

# =========================
# Linear Regression Model
# =========================

from sklearn.linear_model import LinearRegression

start_time = time.time()

lr = LinearRegression()
lr.fit(X_train, y_train)

lr_train_time = time.time() - start_time

y_pred_lr = lr.predict(X_test)

mae_lr = mean_absolute_error(y_test, y_pred_lr)
rmse_lr = np.sqrt(mean_squared_error(y_test, y_pred_lr))
r2_lr = r2_score(y_test, y_pred_lr)

print("\n--- Linear Regression ---")
print("Efficiency (Training Time):", round(lr_train_time, 4), "seconds")
print("Accuracy -> MAE:", mae_lr)
print("Accuracy -> RMSE:", rmse_lr)
print("Efficacy -> R² Score:", r2_lr)

# =========================
# Random Forest Regressor
# =========================

from sklearn.ensemble import RandomForestRegressor

start_time = time.time()

rf = RandomForestRegressor(
    n_estimators=100,
    random_state=42,
    n_jobs=-1
)

rf.fit(X_train, y_train)

rf_train_time = time.time() - start_time

y_pred_rf = rf.predict(X_test)

mae_rf = mean_absolute_error(y_test, y_pred_rf)
rmse_rf = np.sqrt(mean_squared_error(y_test, y_pred_rf))
r2_rf = r2_score(y_test, y_pred_rf)

print("\n--- Random Forest Regressor ---")
print("Efficiency (Training Time):", round(rf_train_time, 4), "seconds")
print("Accuracy -> MAE:", mae_rf)
print("Accuracy -> RMSE:", rmse_rf)
print("Efficacy -> R² Score:", r2_rf)

# =========================
# XGBoost Regressor
# =========================

from xgboost import XGBRegressor

xgb_model = XGBRegressor(objective='reg:squarederror', n_estimators=100, random_state=42)
xgb_model.fit(X_train, y_train)
start_time = time.time()

xgb = XGBRegressor(
    n_estimators=300,
    learning_rate=0.05,
    max_depth=6,
    subsample=0.8,
    colsample_bytree=0.8,
    random_state=42,
    n_jobs=-1
)

xgb.fit(X_train, y_train)

xgb_train_time = time.time() - start_time

y_pred_xgb = xgb.predict(X_test)

mae_xgb = mean_absolute_error(y_test, y_pred_xgb)
rmse_xgb = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
r2_xgb = r2_score(y_test, y_pred_xgb)

print("\n--- XGBoost Regressor ---")
print("Efficiency (Training Time):", round(xgb_train_time, 4), "seconds")
print("Accuracy -> MAE:", mae_xgb)
print("Accuracy -> RMSE:", rmse_xgb)
print("Efficacy -> R² Score:", r2_xgb)

# =========================
# Model Comparison Table
# =========================

comparison_df = pd.DataFrame({
    "Model": [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],
    "Training Time (seconds)": [
        round(lr_train_time, 4),
        round(rf_train_time, 4),
        round(xgb_train_time, 4)
    ],
    "MAE": [
        mae_lr,
        mae_rf,
        mae_xgb
    ],
    "RMSE": [
        rmse_lr,
        rmse_rf,
        rmse_xgb
    ],
    "R2 Score (Efficacy)": [
        r2_lr,
        r2_rf,
        r2_xgb
    ]
})

print("\n=== FINAL MODEL COMPARISON TABLE ===")
print(comparison_df)

# Save to CSV (for report / submission)
comparison_df.to_csv("model_comparison.csv", index=False)
print("\nComparison table saved as model_comparison.csv")

import matplotlib.pyplot as plt
import seaborn as sns

sns.set(style="whitegrid")
plt.figure(figsize=(18, 5))

# Create a common range for perfect prediction line
min_val = y_test.min()
max_val = y_test.max()

# 1️⃣ Linear Regression Predictions
plt.subplot(1, 3, 1)
# Actual values as black dots
plt.scatter(y_test, y_test, color='black', label='Actual Sales', alpha=0.6)
# Predicted values as pink dots
plt.scatter(y_test, y_pred_lr, color='pink', label='Predicted Sales', alpha=0.6)
plt.plot([min_val, max_val], [min_val, max_val], 'r--')  # perfect prediction line
plt.title("Linear Regression: Actual vs Predicted")
plt.xlabel("Actual Sales")
plt.ylabel("Sales")
plt.legend()

# 2️⃣ Random Forest Predictions
plt.subplot(1, 3, 2)
plt.scatter(y_test, y_test, color='black', label='Actual Sales', alpha=0.6)
plt.scatter(y_test, y_pred_rf, color='lightblue', label='Predicted Sales', alpha=0.6)
plt.plot([min_val, max_val], [min_val, max_val], 'r--')
plt.title("Random Forest: Actual vs Predicted")
plt.xlabel("Actual Sales")
plt.ylabel("Sales")
plt.legend()

# 3️⃣ XGBoost Predictions
plt.subplot(1, 3, 3)
plt.scatter(y_test, y_test, color='black', label='Actual Sales', alpha=0.6)
plt.scatter(y_test, y_pred_xgb, color='yellow', label='Predicted Sales', alpha=0.6)
plt.plot([min_val, max_val], [min_val, max_val], 'r--')
plt.title("XGBoost: Actual vs Predicted")
plt.xlabel("Actual Sales")
plt.ylabel("Sales")
plt.legend()

plt.tight_layout()
plt.show()