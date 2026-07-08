"""
EDA Analysis Script for ISCROS Capstone Project

Generates visual outputs for preprocessing and exploratory data analysis.

Outputs:
    outputs/eda/target_distribution.png
    outputs/eda/freight_distribution.png
    outputs/eda/correlation_heatmap.png
    outputs/eda/distance_vs_delay.png
    outputs/eda/monthly_order_trends.png
"""

from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


DATA_PATH = Path("data/processed/modeling_dataset.csv")
OUTPUT_DIR = Path("outputs/eda")


def load_data():
    if not DATA_PATH.exists():
        raise FileNotFoundError(
            f"{DATA_PATH} not found. Run preprocessing/feature engineering first."
        )

    df = pd.read_csv(DATA_PATH)
    print("EDA dataset loaded:", df.shape)
    return df


def save_target_distribution(df):
    counts = df["is_delayed"].value_counts().sort_index()

    labels = ["On Time", "Delayed"]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, counts.values)
    plt.title("Delivery Status Distribution")
    plt.xlabel("Delivery Status")
    plt.ylabel("Number of Orders")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "target_distribution.png", dpi=300)
    plt.close()


def save_freight_distribution(df):
    plt.figure(figsize=(7, 5))
    plt.hist(df["freight_value"].dropna(), bins=40)
    plt.title("Freight Value Distribution")
    plt.xlabel("Freight Value")
    plt.ylabel("Frequency")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "freight_distribution.png", dpi=300)
    plt.close()


def save_correlation_heatmap(df):
    numeric_cols = [
        "freight_value",
        "freight_value_normalized",
        "distance_km",
        "delivery_time_days",
        "purchase_month",
        "purchase_day",
        "purchase_hour",
        "is_delayed",
    ]

    available_cols = [col for col in numeric_cols if col in df.columns]
    corr = df[available_cols].corr()

    plt.figure(figsize=(9, 7))
    plt.imshow(corr, aspect="auto")
    plt.colorbar(label="Correlation")
    plt.xticks(range(len(corr.columns)), corr.columns, rotation=45, ha="right")
    plt.yticks(range(len(corr.columns)), corr.columns)

    for i in range(len(corr.columns)):
        for j in range(len(corr.columns)):
            plt.text(j, i, f"{corr.iloc[i, j]:.2f}", ha="center", va="center")

    plt.title("Correlation Heatmap")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "correlation_heatmap.png", dpi=300)
    plt.close()


def save_distance_vs_delay(df):
    if "distance_km" not in df.columns or "is_delayed" not in df.columns:
        print("Skipping distance_vs_delay.png because required columns are missing.")
        return

    summary = df.groupby("is_delayed")["distance_km"].mean()

    labels = ["On Time", "Delayed"]

    plt.figure(figsize=(7, 5))
    plt.bar(labels, summary.values)
    plt.title("Average Distance by Delivery Status")
    plt.xlabel("Delivery Status")
    plt.ylabel("Average Distance (km)")
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "distance_vs_delay.png", dpi=300)
    plt.close()


def save_monthly_order_trends(df):
    if "purchase_month" not in df.columns:
        print("Skipping monthly_order_trends.png because purchase_month is missing.")
        return

    monthly_counts = df["purchase_month"].value_counts().sort_index()

    plt.figure(figsize=(8, 5))
    plt.plot(monthly_counts.index, monthly_counts.values, marker="o")
    plt.title("Monthly Order Trends")
    plt.xlabel("Purchase Month")
    plt.ylabel("Number of Orders")
    plt.xticks(monthly_counts.index)
    plt.tight_layout()
    plt.savefig(OUTPUT_DIR / "monthly_order_trends.png", dpi=300)
    plt.close()


def main():
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

    df = load_data()

    save_target_distribution(df)
    save_freight_distribution(df)
    save_correlation_heatmap(df)
    save_distance_vs_delay(df)
    save_monthly_order_trends(df)

    print("EDA visualizations generated successfully.")
    print(f"Saved outputs to: {OUTPUT_DIR}")


if __name__ == "__main__":
    main()