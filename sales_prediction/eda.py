# eda.py

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

# Display settings
pd.set_option('display.max_columns', None)

# Load dataset
df = pd.read_csv("suheba_dataset.csv", encoding="latin1")
# Drop column with too many missing values
df = df.drop(columns=["Postal Code"])
# Convert date columns to datetime
df["Order Date"] = pd.to_datetime(df["Order Date"], dayfirst=True)
df["Ship Date"] = pd.to_datetime(df["Ship Date"], dayfirst=True)
# Delivery time in days
df["Delivery Time"] = (df["Ship Date"] - df["Order Date"]).dt.days

print("Shape:", df.shape)
print(df.head())
print(df.info())
print(df.describe())
print("\nMissing values per column:")
print(df.isnull().sum())