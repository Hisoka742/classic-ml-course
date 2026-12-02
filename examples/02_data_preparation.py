"""Lesson 02: EDA, preprocessing and a leak-free ColumnTransformer pipeline."""

import numpy as np
import pandas as pd
from _common import header
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.model_selection import cross_val_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

header("02 - Data preparation on a synthetic flat-price dataset")
rng = np.random.default_rng(0)
n = 600
df = pd.DataFrame({
    "area": rng.uniform(25, 120, n),
    "rooms": rng.integers(1, 5, n),
    "floor": rng.integers(1, 25, n),
    "district": rng.choice(["center", "north", "south"], n, p=[0.3, 0.4, 0.3]),
})
district_bonus = df["district"].map({"center": 4.0, "north": 0.0, "south": 1.0})
df["price"] = 0.12 * df["area"] + 0.3 * df["rooms"] + district_bonus + rng.normal(0, 1, n)
df.loc[rng.choice(n, 40, replace=False), "floor"] = np.nan  # realistic missing values

print(df.head(), "\n")
print("missing values per column:\n", df.isna().sum().to_string(), "\n")
print(df.describe().round(2).to_string(), "\n")

X, y = df.drop(columns="price"), df["price"]
numeric, categorical = ["area", "rooms", "floor"], ["district"]

preprocess = ColumnTransformer([
    ("num", Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())]), numeric),
    ("cat", OneHotEncoder(handle_unknown="ignore"), categorical),
])
model = Pipeline([("prep", preprocess), ("reg", Ridge(alpha=1.0))])

# preprocessing is re-fitted inside every CV fold -> no information leaks from validation folds
scores = cross_val_score(model, X, y, cv=5, scoring="r2")
print(f"5-fold R^2: {scores.mean():.3f} +/- {scores.std():.3f}")

model.fit(X, y)
names = model.named_steps["prep"].get_feature_names_out()
for name, w in zip(names, model.named_steps["reg"].coef_):
    print(f"  {name:<22s} {w:+.3f}")
