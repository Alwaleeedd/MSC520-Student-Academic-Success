
from pathlib import Path

import pandas as pd
import matplotlib.pyplot as plt

# Define project paths
ROOT = Path(__file__).resolve().parents[1]
DATA_PATH = ROOT / "data" / "data.csv"
RESULTS_DIR = ROOT / "results"
FIGURES_DIR = RESULTS_DIR / "figures"

FIGURES_DIR.mkdir(parents=True, exist_ok=True)

# Load the dataset
df = pd.read_csv(DATA_PATH, sep=";")
df.columns = df.columns.str.strip()

# Dataset overview
print("=" * 60)
print("DATASET OVERVIEW")
print("=" * 60)

print("Number of students:", df.shape[0])
print("Number of features:", df.shape[1] - 1)
print("Missing values:", df.isnull().sum().sum())
print("Duplicate rows:", df.duplicated().sum())

# Target class distribution
print("\nTARGET DISTRIBUTION")
target_counts = df["Target"].value_counts()
target_percentages = df["Target"].value_counts(normalize=True) * 100

distribution = pd.DataFrame({
    "Count": target_counts,
    "Percentage": target_percentages.round(2)
})

print(distribution)

# Display dataset features
print("\nDATASET FEATURES")

for index, column in enumerate(df.columns, start=1):
    print(f"{index}. {column}")

# Save dataset statistics
distribution.to_csv(RESULTS_DIR / "class_distribution.csv")

# Plot target class distribution
fig, ax = plt.subplots(figsize=(8, 5))

bars = ax.bar(
    target_counts.index,
    target_counts.values,
    color=["#287271", "#E76F51", "#457B9D"]
)

ax.bar_label(bars, padding=4)
ax.set_title("Distribution of Student Academic Outcomes")
ax.set_xlabel("Academic Outcome")
ax.set_ylabel("Number of Students")
ax.set_ylim(0, target_counts.max() * 1.15)

fig.tight_layout()
fig.savefig(
    FIGURES_DIR / "class_distribution.png",
    dpi=300,
    bbox_inches="tight"
)

plt.close(fig)

print("\nData analysis completed successfully.")
print("Results saved in the results directory.")
