import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder
from sklearn.impute import SimpleImputer
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import joblib

INPUT = "electricity_raw.csv"
OUTPUT = "electricity_clean.csv"
MODEL = "energy_model.joblib"

df = pd.read_csv(INPUT)
df["timestamp"] = pd.to_datetime(df["timestamp"], errors="coerce")

# Remove exact duplicate rows
df = df.drop_duplicates()

# Convert numeric columns safely
numeric_cols = ["voltage_v", "current_a", "power_factor",
                "temperature_c", "usage_hours", "energy_kwh"]
for col in numeric_cols:
    df[col] = pd.to_numeric(df[col], errors="coerce")

# Basic range validation
df.loc[(df["voltage_v"] < 150) | (df["voltage_v"] > 270), "voltage_v"] = np.nan
df.loc[(df["power_factor"] <= 0) | (df["power_factor"] > 1), "power_factor"] = np.nan
df.loc[df["usage_hours"] <= 0, "usage_hours"] = np.nan
df.loc[df["energy_kwh"] <= 0, "energy_kwh"] = np.nan

# Fill missing values
for col in ["voltage_v", "current_a", "power_factor", "temperature_c", "usage_hours", "energy_kwh"]:
    df[col] = df[col].fillna(df[col].median())

df["appliance"] = df["appliance"].fillna("Unknown")
df["hour"] = df["timestamp"].dt.hour
df["day_of_week"] = df["timestamp"].dt.dayofweek
df["month"] = df["timestamp"].dt.month
df["is_peak_hour"] = df["hour"].between(18, 22).astype(int)

df.to_csv(OUTPUT, index=False)

# Model: predict energy consumption
features = ["appliance", "voltage_v", "current_a", "power_factor",
            "temperature_c", "usage_hours", "hour", "day_of_week",
            "month", "is_peak_hour"]
target = "energy_kwh"

X = df[features]
y = df[target]

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

cat = ["appliance"]
num = [c for c in features if c not in cat]

preprocessor = ColumnTransformer([
    ("cat", Pipeline([
        ("imputer", SimpleImputer(strategy="most_frequent")),
        ("onehot", OneHotEncoder(handle_unknown="ignore"))
    ]), cat),
    ("num", Pipeline([
        ("imputer", SimpleImputer(strategy="median"))
    ]), num)
])

model = Pipeline([
    ("preprocessor", preprocessor),
    ("regressor", RandomForestRegressor(
        n_estimators=150, random_state=42, max_depth=12
    ))
])

model.fit(X_train, y_train)
pred = model.predict(X_test)

mae = mean_absolute_error(y_test, pred)
rmse = mean_squared_error(y_test, pred) ** 0.5
r2 = r2_score(y_test, pred)

print(f"MAE  : {mae:.4f} kWh")
print(f"RMSE : {rmse:.4f} kWh")
print(f"R2   : {r2:.4f}")

joblib.dump(model, MODEL)
print(f"Saved: {OUTPUT}, {MODEL}")