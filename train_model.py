import pandas as pd
import numpy as np
import joblib

from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder
from sklearn.pipeline import Pipeline
from sklearn.ensemble import RandomForestRegressor
# Load dataset
data = pd.read_csv("Housing.csv")
df = data.copy()
#convert text columns to normal python strings
for col in df.columns:
    if isinstance(df[col].dtype, pd.StringDtype):
        df[col] = df[col].astype(object)

# Handle missing values
df = df.replace({pd.NA: np.nan})

# Target column
X = df.drop("price", axis=1)
y = df["price"]

# Convert text columns
for col in X.columns:
    if X[col].dtype == "object" or str(X[col].dtype) == "string":
        X[col] = X[col].fillna("Unknown").astype(str)

# Identify columns
categorical = X.select_dtypes(include=["object","string", "category"]).columns
numerical = X.select_dtypes(include=["number"]).columns
X[categorical] = X[categorical].astype("object")

# Preprocessing
preprocessor = ColumnTransformer([
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
    ("num", "passthrough", numerical)
])

# Create model
model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(n_estimators=100, random_state=42))
])

# Train model
model.fit(X, y)

# Save model
joblib.dump(model, "house_model.pkl")
joblib.dump(list(X.columns), "columns.pkl")

print("Model trained and saved successfully!")