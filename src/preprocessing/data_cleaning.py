# data_cleaning.py
# TG-54 — Convert Dates
# TG-55 — Remove Duplicates
# TG-56 — Handle Missing Values
# TG-57 — Standardize Data
# TG-58 — Save Cleaned Dataset
# US5 — Data Cleaning | ISCROS Capstone Project

import pandas as pd
import os
import sys
import sqlite3

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from data_loader import load_olist, load_brunel

BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
OUTPUT_PATH = os.path.join(BASE_DIR, '../../data/processed/')
DB_PATH     = os.path.join(BASE_DIR, '../../data/processed/iscros_cleaned.db')

# ── TG-54 — Convert Dates ─────────────────────────────
def convert_dates(olist):
    """Convert timestamp columns to datetime and extract features."""

    timestamp_cols = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date',
    ]

    for col in timestamp_cols:
        if col in olist['orders'].columns:
            olist['orders'][col] = pd.to_datetime(olist['orders'][col])
            print(f"Converted: {col}")

    olist['orders']['purchase_month'] = olist['orders']['order_purchase_timestamp'].dt.month
    olist['orders']['purchase_day']   = olist['orders']['order_purchase_timestamp'].dt.day
    olist['orders']['purchase_hour']  = olist['orders']['order_purchase_timestamp'].dt.hour

    print()
    print("Extracted: purchase_month, purchase_day, purchase_hour")

    return olist

# ── TG-55 — Remove Duplicates (Olist + Brunel) ────────
def remove_duplicates(olist, brunel):
    """Identify and remove duplicate rows from Olist and Brunel tables."""

    print("DUPLICATE CHECK — OLIST")
    print("=" * 45)
    for name, df in olist.items():
        before = len(df)
        olist[name] = df.drop_duplicates()
        after = len(olist[name])
        removed = before - after
        print(f"{name:<20} before: {before}  after: {after}  removed: {removed}")

    print()
    print("DUPLICATE CHECK — BRUNEL")
    print("=" * 45)
    for name, df in brunel.items():
        before = len(df)
        brunel[name] = df.drop_duplicates()
        after = len(brunel[name])
        removed = before - after
        print(f"{name:<20} before: {before}  after: {after}  removed: {removed}")

    return olist, brunel

# ── TG-56 — Handle Missing Values ─────────────────────
def handle_missing_values(olist, brunel):
    """Identify missing values and apply strategies for both datasets."""

    print("MISSING VALUES BEFORE CLEANING — OLIST")
    print("=" * 45)
    for name, df in olist.items():
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            print(f"\n{name}:")
            print(missing)

    before = len(olist['orders'])
    olist['orders'] = olist['orders'].dropna(
        subset=['order_delivered_customer_date']
    )
    after = len(olist['orders'])
    print(f"\nAssumption 1: Dropped {before - after} undelivered orders")

    olist['reviews']['review_comment_title'] = \
        olist['reviews']['review_comment_title'].fillna('')
    olist['reviews']['review_comment_message'] = \
        olist['reviews']['review_comment_message'].fillna('')
    print("Assumption 2: Filled missing review comments with empty string")

    dim_cols = ['product_weight_g', 'product_length_cm',
                'product_height_cm', 'product_width_cm']
    for col in dim_cols:
        median_val = olist['products'][col].median()
        olist['products'][col] = olist['products'][col].fillna(median_val)
        print(f"Assumption 3: Filled {col} with median: {median_val:.2f}")

    print()
    print("MISSING VALUES AFTER CLEANING — OLIST")
    print("=" * 45)
    for name, df in olist.items():
        missing = df.isnull().sum().sum()
        print(f"{name:<20} {missing} missing values remaining")

    print()
    print("MISSING VALUES BEFORE CLEANING — BRUNEL")
    print("=" * 45)
    for name, df in brunel.items():
        missing = df.isnull().sum()
        missing = missing[missing > 0]
        if not missing.empty:
            print(f"\n{name}:")
            print(missing)

    for name, df in brunel.items():
        for col in df.select_dtypes(include='number').columns:
            if df[col].isnull().sum() > 0:
                median_val = df[col].median()
                brunel[name][col] = df[col].fillna(median_val)
                print(f"Assumption 4: Filled {name}.{col} with median: {median_val:.2f}")

    for name, df in brunel.items():
        for col in df.select_dtypes(include='object').columns:
            if df[col].isnull().sum() > 0:
                brunel[name][col] = df[col].fillna('unknown')
                print(f"Assumption 5: Filled {name}.{col} with 'unknown'")

    print()
    print("MISSING VALUES AFTER CLEANING — BRUNEL")
    print("=" * 45)
    for name, df in brunel.items():
        missing = df.isnull().sum().sum()
        print(f"{name:<25} {missing} missing values remaining")

    return olist, brunel

# ── TG-57 — Standardize Data (Olist + Brunel) ─────────
def standardize_data(olist, brunel):
    """Normalize column formats for both Olist and Brunel."""

    # ── OLIST ──────────────────────────────────────────
    olist['customers']['customer_city'] = \
        olist['customers']['customer_city'].str.lower().str.strip()
    olist['customers']['customer_state'] = \
        olist['customers']['customer_state'].str.upper().str.strip()
    print("Normalized customer city to lowercase")
    print("Normalized customer state to uppercase")

    olist['sellers']['seller_city'] = \
        olist['sellers']['seller_city'].str.lower().str.strip()
    olist['sellers']['seller_state'] = \
        olist['sellers']['seller_state'].str.upper().str.strip()
    print("Normalized seller city to lowercase")
    print("Normalized seller state to uppercase")

    olist['orders']['order_status'] = \
        olist['orders']['order_status'].str.lower().str.strip()
    print("Normalized order_status to lowercase")

    olist['payments']['payment_value'] = \
        olist['payments']['payment_value'].round(2)
    olist['order_items']['price'] = \
        olist['order_items']['price'].round(2)
    olist['order_items']['freight_value'] = \
        olist['order_items']['freight_value'].round(2)
    print("Rounded payment_value, price and freight_value to 2 decimal places")

    # ── BRUNEL ─────────────────────────────────────────
    for name, df in brunel.items():
        for col in df.select_dtypes(include='object').columns:
            brunel[name][col] = df[col].str.strip()
        print(f"Stripped whitespace from string columns in {name}")

    brunel['OrderList'].columns = \
        brunel['OrderList'].columns.str.strip().str.replace(' ', '_')
    print("Normalized Brunel OrderList column names")

    return olist, brunel

# ── TG-58 — Save Cleaned Dataset ──────────────────────
def save_cleaned_data(olist, brunel):
    """Save cleaned tables as CSV and SQLite database."""

    os.makedirs(OUTPUT_PATH, exist_ok=True)

    # ── SAVE CSV ───────────────────────────────────────
    print("SAVING OLIST CLEANED CSV FILES")
    print("=" * 45)
    for name, df in olist.items():
        filename = f"cleaned_{name}.csv"
        filepath = os.path.join(OUTPUT_PATH, filename)
        df.to_csv(filepath, index=False)
        print(f"Saved: {filename}  ({len(df)} rows)")

    print()
    print("SAVING BRUNEL CLEANED CSV FILES")
    print("=" * 45)
    for name, df in brunel.items():
        filename = f"cleaned_brunel_{name}.csv"
        filepath = os.path.join(OUTPUT_PATH, filename)
        df.to_csv(filepath, index=False)
        print(f"Saved: {filename}  ({len(df)} rows)")

    # ── SAVE SQLITE ────────────────────────────────────
    print()
    print("SAVING TO SQLITE DATABASE")
    print("=" * 45)
    conn = sqlite3.connect(DB_PATH)

    for name, df in olist.items():
        # Convert datetime columns to string for SQLite
        df_copy = df.copy()
        for col in df_copy.select_dtypes(include='datetime64').columns:
            df_copy[col] = df_copy[col].astype(str)
        df_copy.to_sql(f"olist_{name}", conn,
                       if_exists='replace', index=False)
        print(f"Saved to DB: olist_{name}  ({len(df_copy)} rows)")

    for name, df in brunel.items():
        df_copy = df.copy()
        for col in df_copy.select_dtypes(include='datetime64').columns:
            df_copy[col] = df_copy[col].astype(str)
        df_copy.to_sql(f"brunel_{name}", conn,
                       if_exists='replace', index=False)
        print(f"Saved to DB: brunel_{name}  ({len(df_copy)} rows)")

    conn.close()
    print()
    print(f"All tables saved to SQLite: {DB_PATH}")

# ── MAIN ──────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("Loading datasets...")
    print("=" * 50)
    olist = load_olist()
    brunel = load_brunel()

    print()
    print("=" * 50)
    print("TG-54 Converting Dates...")
    print("=" * 50)
    olist = convert_dates(olist)

    print()
    print("=" * 50)
    print("TG-55 Removing Duplicates...")
    print("=" * 50)
    olist, brunel = remove_duplicates(olist, brunel)

    print()
    print("=" * 50)
    print("TG-56 Handling Missing Values...")
    print("=" * 50)
    olist, brunel = handle_missing_values(olist, brunel)

    print()
    print("=" * 50)
    print("TG-57 Standardizing Data...")
    print("=" * 50)
    olist, brunel = standardize_data(olist, brunel)

    print()
    print("=" * 50)
    print("TG-58 Saving Cleaned Dataset...")
    print("=" * 50)
    save_cleaned_data(olist, brunel)

    print()
    print("All cleaning steps completed successfully.")