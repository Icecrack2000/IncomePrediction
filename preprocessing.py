# -*- coding: utf-8 -*-
"""
Preprocess 'einkommen.train' with explicit, aligned feature names.
Exports:
- einkommen_known_preprocessed.csv  (features + target + weights)
- einkommen_unknown_preprocessed.csv (features + Einkommen='?')
"""

import numpy as np
import pandas as pd
from pathlib import Path
from sklearn.preprocessing import OneHotEncoder, StandardScaler, FunctionTransformer, OrdinalEncoder
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer

# -------------------------------
# 0) Paths & constants
# -------------------------------
DATA_PATH = Path("einkommen.train")  # adjust if needed

EDU_ORDER = [
    "Preschool", "1st-4th", "5th-6th", "7th-8th", "9th", "10th", "11th", "12th",
    "HS-grad", "Some-college", "Assoc-voc", "Assoc-acdm", "Bachelors",
    "Prof-school", "Masters", "Doctorate"
]

COLNAMES = [
    "Alter", "Beschaeftigungsverhaeltnis", "Gewichtungsfaktor",
    "Bildungsgrad", "Schuljahre", "Familienstand",
    "Beruf", "Partnerschaft", "Ethnie",
    "Geschlecht", "Kapitalgewinn", "Kapitalverlust",
    "Wochenarbeitszeit", "Geburtsland", "Einkommen"
]

# -------------------------------
# 1) Read & clean
# -------------------------------
df = pd.read_csv(
    DATA_PATH,
    header=None,
    names=COLNAMES,
    sep=",",
    na_values=["?", " ?"],
    skipinitialspace=True
)

# strip strings
for c in df.select_dtypes(include="object").columns:
    df[c] = df[c].str.strip()

# ensure numerics
num_all = ["Alter", "Gewichtungsfaktor", "Schuljahre", "Kapitalgewinn", "Kapitalverlust", "Wochenarbeitszeit"]
for c in num_all:
    df[c] = pd.to_numeric(df[c], errors="coerce")

# split known / unknown
known = df[df["Einkommen"].notna()].copy()
unknown = df[df["Einkommen"].isna()].copy()

# target to 0/1
label_map = {"<=50K": 0, ">50K": 1}
known["Einkommen"] = known["Einkommen"].map(label_map).astype("Int64")

# keep weights separate
weights_known = known["Gewichtungsfaktor"].copy()
weights_unknown = unknown["Gewichtungsfaktor"].copy()

# -------------------------------
# 2) Feature groups (without Gewichtungsfaktor!)
# -------------------------------
num_plain_cols = ["Alter", "Schuljahre", "Wochenarbeitszeit"]
num_log_cols   = ["Kapitalgewinn", "Kapitalverlust"]
cat_nominal_cols = [
    "Beschaeftigungsverhaeltnis", "Familienstand", "Beruf",
    "Partnerschaft", "Ethnie", "Geschlecht", "Geburtsland"
]
edu_col = ["Bildungsgrad"]

feature_cols = num_plain_cols + num_log_cols + cat_nominal_cols + edu_col

# -------------------------------
# 3) Transformers
# -------------------------------
def _safe_log1p(X):
    return np.log1p(np.clip(X, a_min=0, a_max=None))

num_plain = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("scale", StandardScaler())
])

num_log = Pipeline([
    ("impute", SimpleImputer(strategy="median")),
    ("log1p", FunctionTransformer(_safe_log1p)),
    ("scale", StandardScaler())
])

try:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse_output=False)
except TypeError:
    ohe = OneHotEncoder(handle_unknown="ignore", sparse=False)

cat_nom = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ohe", ohe)
])

edu = Pipeline([
    ("impute", SimpleImputer(strategy="most_frequent")),
    ("ord", OrdinalEncoder(
        categories=[EDU_ORDER],
        handle_unknown="use_encoded_value",
        unknown_value=-1
    ))
])

preprocess = ColumnTransformer([
    ("num_plain", num_plain, num_plain_cols),
    ("num_log",   num_log,   num_log_cols),
    ("cat_nom",   cat_nom,   cat_nominal_cols),
    ("edu",       edu,       edu_col),
])

# -------------------------------
# 4) Fit & transform
# -------------------------------
X_known   = known[feature_cols].copy()
y_known   = known["Einkommen"].astype("Int64").copy()
X_unknown = unknown[feature_cols].copy()

preprocess.fit(X_known)
X_known_proc   = preprocess.transform(X_known)
X_unknown_proc = preprocess.transform(X_unknown)

# -------------------------------
# 5) Feature names
# -------------------------------
feature_names = []
feature_names += [f"{c}_z" for c in num_plain_cols]
feature_names += [f"{c}_log_z" for c in num_log_cols]

ohe = preprocess.named_transformers_["cat_nom"].named_steps["ohe"]
try:
    cat_names = ohe.get_feature_names_out(cat_nominal_cols).tolist()
except AttributeError:
    cat_names = ohe.get_feature_names(cat_nominal_cols).tolist()
feature_names += cat_names
feature_names += ["Bildungsgrad_ord"]

# -------------------------------
# 6) Export
# -------------------------------
X_known_df   = pd.DataFrame(X_known_proc, columns=feature_names, index=X_known.index)
X_known_df["Einkommen"] = y_known.values
X_known_df["Gewichtungsfaktor"] = weights_known.values  # add weights as separate column

X_unknown_df = pd.DataFrame(X_unknown_proc, columns=feature_names, index=X_unknown.index)
X_unknown_df["Einkommen"] = "?"
X_unknown_df["Gewichtungsfaktor"] = weights_unknown.values

X_known_df.to_csv("einkommen_known_preprocessed.csv", index=False)
X_unknown_df.to_csv("einkommen_unknown_preprocessed.csv", index=False)
