import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))  # parent folder holds the shared modules
import rdata
import pandas as pd
from pathlib import Path
import matplotlib.pyplot as plt
import seaborn as sns


from load_data import CANDIDATES
file_path = next(p for p in CANDIDATES if p.exists())

data = rdata.read_rda(file_path)

print(data.keys())

for name, obj in data.items():
    print(name, type(obj))
    if name != "phy":
        df=data[name]

        # Basic structure
        print(f"\nDataFrame: {name}")
        print("Dimensions:", df.shape)
        print("\nColumn names:")
        print(df.columns.tolist())

        print("\nData types:")
        print(df.dtypes)

        print("\nFirst rows:")
        print(df.head())

        print("\nStatistical summary:")
        print(df.describe(include="all").T)

#missing values in tra_edd and mor_ton

for name in ["tra_edd", "mor_ton"]:
    df = data[name]
    missing_values = df.isnull().sum()
    print(f"\nMissing values in {name}:")
    print(missing_values)

# showing histograms for numerical columns(mor_ton) and distribution for categorical columns(tra_edd):
mor_ton = data["mor_ton"]
tra_edd = data["tra_edd"]
col = mor_ton.select_dtypes(include=["number"]).columns
mor_ton[col].hist(bins=15, figsize=(15, 6))
plt.suptitle("Histograms for Numerical Columns in mor_ton")
plt.tight_layout()
plt.show()


cat_cols = tra_edd.select_dtypes(
    include=["object", "category", "string"]
).columns
for col in cat_cols:
    counts = tra_edd[col].fillna("Missing").value_counts().head(15)

    plt.figure(figsize=(10, 5))
    sns.barplot(x=counts.values, y=counts.index)

    plt.title(f"Distribution of {col}")
    plt.xlabel("Frequency")
    plt.ylabel(col)
    plt.tight_layout()
    plt.show()

# Correlation matrix for numerical columns in mor_ton
mor_ton = data["mor_ton"]
numeric_cols = mor_ton.select_dtypes(include=["number"])

corr_matrix = numeric_cols.corr(method="pearson")

# Define threshold for critical correlations
threshold = 0.7

# Flag strongly correlated pairs (excluding diagonal and duplicates)
critical_pairs = corr_matrix.where(
    (corr_matrix.abs() >= threshold) &
    (corr_matrix.abs() < 1)
).stack().reset_index()

critical_pairs.columns = ["Variable 1", "Variable 2", "Correlation"]

# Keep each pair only once
critical_pairs = critical_pairs[
    critical_pairs["Variable 1"] < critical_pairs["Variable 2"]
]

print(f"\nStrong correlations (|r| >= {threshold}):")
if critical_pairs.empty:
    print("No critical correlations found.")
else:
    print(critical_pairs.to_string(index=False))

# Heatmap
plt.figure(figsize=(12, 10))
sns.heatmap(
    corr_matrix,
    annot=True,
    cmap="coolwarm",
    vmin=-1,
    vmax=1,
    center=0,
    fmt=".2f",
    square=True
)
plt.title("Correlation Matrix for mor_ton")
plt.tight_layout()
plt.show()