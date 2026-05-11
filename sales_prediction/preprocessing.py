# preprocessing.py

import pandas as pd

# Load dataset
df = pd.read_csv("suheba_dataset.csv", encoding="latin1")

# Drop unnecessary columns
drop_cols = [
    "Row ID",
    "Order ID",
    "Customer ID",
    "Customer Name",
    "Product ID",
    "Product Name",
    "Order Date",
    "Ship Date"
]

df = df.drop(columns=drop_cols)
df = df.drop(columns=["Postal Code"])

# Check result
print("Shape after dropping columns:", df.shape)
print(df.head())
print(df.info())
# One-hot encode categorical columns
df_encoded = pd.get_dummies(df, drop_first=True)

print("Shape after encoding:", df_encoded.shape)
print(df_encoded.head())
print(df_encoded.info())
# Separate features and target
X = df_encoded.drop(columns=["Sales"])
y = df_encoded["Sales"]

print("X shape:", X.shape)
print("y shape:", y.shape)