# app.py

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from xgboost import XGBRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score

# ----------------------------
# Streamlit Page Settings
# ----------------------------

sns.set(style="whitegrid")

st.set_page_config(
    page_title="Sales Prediction Dashboard",
    layout="wide"
)

st.title("📊 Intelligent Retail Sales Analytics Dashboard")

st.markdown("""
This dashboard predicts retail sales using:
- Linear Regression
- Random Forest
- XGBoost

It also supports:
- Custom dataset uploads
- Dynamic model selection
- Model comparison
""")

# ----------------------------
# Upload or Use Default Dataset
# ----------------------------

uploaded_file = st.file_uploader(
    "📂 Upload Your Retail Sales Dataset",
    type=["csv"]
)

try:
    if uploaded_file is not None:
        df = pd.read_csv(uploaded_file, encoding="latin1")
        st.success("✅ Uploaded dataset loaded successfully!")

    else:
        df = pd.read_csv("suheba_dataset.csv", encoding="latin1")
        st.info("💡 Using default dataset: suheba_dataset.csv")

    df.columns = df.columns.str.strip()

except FileNotFoundError:
    st.error("❌ Default dataset not found.")
    st.stop()

# ----------------------------
# Dataset Preview
# ----------------------------

st.subheader("📄 Dataset Preview")
st.write(df.head())

st.subheader("📊 Dataset Information")

col1, col2 = st.columns(2)

with col1:
    st.metric("Rows", df.shape[0])

with col2:
    st.metric("Columns", df.shape[1])

# ----------------------------
# Drop Unnecessary Columns
# ----------------------------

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

df = df.drop(
    columns=[col for col in drop_cols if col in df.columns]
)

# ----------------------------
# Check Target Column
# ----------------------------

if "Sales" not in df.columns:
    st.error("❌ Dataset must contain a 'Sales' column.")
    st.stop()

# ----------------------------
# Convert Categorical Columns
# ----------------------------

df = pd.get_dummies(df, drop_first=True)

# ----------------------------
# Features and Target
# ----------------------------

X = df.drop(columns=["Sales"])
y = df["Sales"]

# ----------------------------
# Train Test Split
# ----------------------------

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42
)

# ----------------------------
# Model Selection
# ----------------------------

st.subheader("🤖 Model Training & Predictions")

selected_models = st.multiselect(
    "Select Models to Train",
    [
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ],
    default=[
        "Linear Regression",
        "Random Forest",
        "XGBoost"
    ]
)

if len(selected_models) == 0:
    st.warning("⚠ Please select at least one model.")
    st.stop()

# ----------------------------
# Store Predictions & Metrics
# ----------------------------

predictions = {}
metrics_list = []

# ----------------------------
# Linear Regression
# ----------------------------

if "Linear Regression" in selected_models:

    lr = LinearRegression()

    lr.fit(X_train, y_train)

    y_pred_lr = lr.predict(X_test)

    predictions["Linear Regression"] = y_pred_lr

    mae = mean_absolute_error(y_test, y_pred_lr)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_lr))
    r2 = r2_score(y_test, y_pred_lr)

    metrics_list.append([
        "Linear Regression",
        mae,
        rmse,
        r2
    ])

# ----------------------------
# Random Forest
# ----------------------------

if "Random Forest" in selected_models:

    rf = RandomForestRegressor(
        n_estimators=100,
        random_state=42,
        n_jobs=-1
    )

    rf.fit(X_train, y_train)

    y_pred_rf = rf.predict(X_test)

    predictions["Random Forest"] = y_pred_rf

    mae = mean_absolute_error(y_test, y_pred_rf)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_rf))
    r2 = r2_score(y_test, y_pred_rf)

    metrics_list.append([
        "Random Forest",
        mae,
        rmse,
        r2
    ])

# ----------------------------
# XGBoost
# ----------------------------

if "XGBoost" in selected_models:

    xgb = XGBRegressor(
        n_estimators=300,
        learning_rate=0.05,
        max_depth=6,
        subsample=0.8,
        colsample_bytree=0.8,
        random_state=42,
        n_jobs=-1,
        objective='reg:squarederror'
    )

    xgb.fit(X_train, y_train)

    y_pred_xgb = xgb.predict(X_test)

    predictions["XGBoost"] = y_pred_xgb

    mae = mean_absolute_error(y_test, y_pred_xgb)
    rmse = np.sqrt(mean_squared_error(y_test, y_pred_xgb))
    r2 = r2_score(y_test, y_pred_xgb)

    metrics_list.append([
        "XGBoost",
        mae,
        rmse,
        r2
    ])

st.success("✅ Selected models trained successfully!")

# ----------------------------
# Metrics Table
# ----------------------------

metrics_df = pd.DataFrame(
    metrics_list,
    columns=[
        "Model",
        "MAE",
        "RMSE",
        "R2 Score"
    ]
)

st.subheader("📋 Model Comparison Table")

st.dataframe(metrics_df)

# ----------------------------
# Actual vs Predicted Graphs
# ----------------------------

st.subheader("📈 Actual vs Predicted Sales")

fig, axes = plt.subplots(
    1,
    len(predictions),
    figsize=(6 * len(predictions), 5)
)

if len(predictions) == 1:
    axes = [axes]

min_val = y_test.min()
max_val = y_test.max()

colors = {
    "Linear Regression": "pink",
    "Random Forest": "lightblue",
    "XGBoost": "yellow"
}

for ax, (model_name, y_pred) in zip(
    axes,
    predictions.items()
):

    ax.scatter(
        y_test,
        y_test,
        color='black',
        label='Actual Sales',
        alpha=0.6
    )

    ax.scatter(
        y_test,
        y_pred,
        color=colors[model_name],
        label='Predicted Sales',
        alpha=0.6
    )

    ax.plot(
        [min_val, max_val],
        [min_val, max_val],
        'r--'
    )

    ax.set_title(model_name)

    ax.set_xlabel("Actual Sales")

    ax.set_ylabel("Sales")

    ax.legend()

plt.tight_layout()

st.pyplot(fig)

# ----------------------------
# Final Message
# ----------------------------

st.success("🎉 Sales prediction dashboard loaded successfully!")