
from pathlib import Path
import json

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]

DATA_PATH = ROOT / "data" / "raw" / "loans_granting_model_dataset.csv"
LABELS_PATH = ROOT / "data" / "processed" / "kmeans_labels.npy"
TARGET_PATH = ROOT / "data" / "processed" / "default_target.npy"
OUTPUT_PATH = ROOT / "dashboard" / "dashboard_data.json"

columns = [
    "revenue",
    "dti_n",
    "loan_amnt",
    "fico_n",
    "emp_length",
    "purpose",
    "home_ownership_n",
    "addr_state"
]

df = pd.read_csv(DATA_PATH, usecols=columns)
labels = np.load(LABELS_PATH)
targets = np.load(TARGET_PATH)

sample_indices = np.random.default_rng(42).choice(
    len(df),
    size=len(labels),
    replace=False
)

data = df.iloc[sample_indices].copy()
data["Cluster"] = labels.astype(str)
data["Default"] = targets[sample_indices]

cluster_summary = data.groupby("Cluster").agg(
    Borrowers=("Cluster", "size"),
    Default_Rate=("Default", "mean"),
    Average_Revenue=("revenue", "mean"),
    Average_DTI=("dti_n", "mean"),
    Average_Loan=("loan_amnt", "mean"),
    Average_FICO=("fico_n", "mean")
).reset_index()

cluster_summary["Default_Rate"] *= 100
cluster_summary["Portfolio_Share"] = (
    cluster_summary["Borrowers"] / len(data) * 100
)

category_profiles = {}

for category in [
    "emp_length",
    "purpose",
    "home_ownership_n",
    "addr_state"
]:
    profile = (
        data.groupby(["Cluster", category], dropna=False)
        .size()
        .reset_index(name="Borrowers")
    )

    profile["Percentage"] = (
        profile["Borrowers"]
        / profile.groupby("Cluster")["Borrowers"].transform("sum")
        * 100
    )

    profile[category] = profile[category].fillna("Unknown").astype(str)

    category_profiles[category] = profile.to_dict(orient="records")

default_counts = (
    data.groupby(["Cluster", "Default"])
    .size()
    .reset_index(name="Borrowers")
)

result = {
    "total_borrowers": len(data),
    "overall_revenue": float(data["revenue"].mean()),
    "overall_loan": float(data["loan_amnt"].mean()),
    "overall_default_rate": float(data["Default"].mean() * 100),
    "cluster_summary": cluster_summary.to_dict(orient="records"),
    "category_profiles": category_profiles,
    "default_counts": default_counts.to_dict(orient="records")
}

with open(OUTPUT_PATH, "w", encoding="utf-8") as file:
    json.dump(result, file, indent=2)

print("Dashboard data prepared successfully!")
print("Borrowers:", len(data))
print("Clusters:", len(cluster_summary))
print("Output:", OUTPUT_PATH)
print("File size:", round(OUTPUT_PATH.stat().st_size / 1024, 2), "KB")
