"""Shared preprocessing and feature engineering for the churn project.

Everything here is used both by train.py and by the Streamlit app, so a raw
customer record goes through exactly the same transformations at inference
time as during training.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

# The source file stores categories as integer codes. Mapping inferred from the
# group sizes and churn rates, which match the well-known European bank dataset
# (Germany ~32% churn, female ~25% churn).
GEOGRAPHY_MAP = {1: "France", 2: "Spain", 3: "Germany"}
GENDER_MAP = {0: "Male", 1: "Female"}

TARGET = "Exited"
DROP_COLS = ["Year", "CustomerId", "Surname"]  # non-informative identifiers / constant

RAW_NUMERIC = [
    "CreditScore", "Age", "Tenure", "Balance", "NumOfProducts",
    "HasCrCard", "IsActiveMember", "EstimatedSalary",
]
CATEGORICAL = ["Geography", "Gender"]
RAW_FEATURES = ["CreditScore", "Geography", "Gender", "Age", "Tenure", "Balance",
                "NumOfProducts", "HasCrCard", "IsActiveMember", "EstimatedSalary"]

ENGINEERED = [
    "BalanceSalaryRatio",   # wealth held at the bank relative to income
    "ProductDensity",       # products per year of relationship
    "EngagementProduct",    # active member x number of products
    "AgeTenure",            # age x tenure interaction
    "TenureAgeRatio",       # share of adult life spent with the bank
    "ZeroBalance",          # no deposits held
]
NUMERIC = RAW_NUMERIC + ENGINEERED


def load_raw(path: str) -> pd.DataFrame:
    df = pd.read_csv(path)
    df = df.drop(columns=[c for c in DROP_COLS if c in df.columns])
    df["Geography"] = df["Geography"].map(GEOGRAPHY_MAP).fillna(df["Geography"].astype(str))
    df["Gender"] = df["Gender"].map(GENDER_MAP).fillna(df["Gender"].astype(str))
    return df


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    X = X.copy()
    X["BalanceSalaryRatio"] = X["Balance"] / X["EstimatedSalary"].clip(lower=1.0)
    X["ProductDensity"] = X["NumOfProducts"] / (X["Tenure"] + 1)
    X["EngagementProduct"] = X["IsActiveMember"] * X["NumOfProducts"]
    X["AgeTenure"] = X["Age"] * X["Tenure"]
    X["TenureAgeRatio"] = X["Tenure"] / X["Age"].clip(lower=18)
    X["ZeroBalance"] = (X["Balance"] == 0).astype(int)
    return X


def make_preprocessor() -> Pipeline:
    encode = ColumnTransformer(
        [
            ("num", Pipeline([("impute", SimpleImputer(strategy="median")),
                              ("scale", StandardScaler())]), NUMERIC),
            ("cat", Pipeline([("impute", SimpleImputer(strategy="most_frequent")),
                              ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False))]),
             CATEGORICAL),
        ],
        verbose_feature_names_out=False,
    )
    return Pipeline([
        ("engineer", FunctionTransformer(add_features, validate=False)),
        ("encode", encode),
    ])


def feature_names(preprocessor: Pipeline) -> list[str]:
    return list(preprocessor.named_steps["encode"].get_feature_names_out())


def risk_band(p: float) -> str:
    if p >= 0.6:
        return "High"
    if p >= 0.3:
        return "Medium"
    return "Low"


def clean(df: pd.DataFrame) -> pd.DataFrame:
    """Missing-value handling at the data level (imputers also run inside the pipeline)."""
    df = df.drop_duplicates()
    df = df.dropna(subset=[TARGET])
    return df
