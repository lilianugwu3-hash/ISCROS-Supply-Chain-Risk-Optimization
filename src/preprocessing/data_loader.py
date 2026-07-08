# data_loader.py
# TG-51 — Write Loading Code
# TG-52 — Load Datasets
# TG-53 — Verify Structure
# US4 — Load Dataset | ISCROS Capstone Project

import pandas as pd
import os

# ── PATH SETUP ────────────────────────────────────────
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
RAW_PATH = os.path.join(BASE_DIR, '../../data/raw/')

# ── OLIST LOADER ──────────────────────────────────────
def load_olist():
    """Load all Olist CSV files into DataFrames."""
    files = {
        'orders':       'olist_orders_dataset.csv',
        'order_items':  'olist_order_items_dataset.csv',
        'customers':    'olist_customers_dataset.csv',
        'products':     'olist_products_dataset.csv',
        'sellers':      'olist_sellers_dataset.csv',
        'payments':     'olist_order_payments_dataset.csv',
        'reviews':      'olist_order_reviews_dataset.csv',
        'geolocation':  'olist_geolocation_dataset.csv',
        'translations': 'product_category_name_translation.csv',
    }
    olist = {}
    for name, filename in files.items():
        path = os.path.join(RAW_PATH, filename)
        olist[name] = pd.read_csv(path, encoding='utf-8')
        print(f"Loaded {name}: {olist[name].shape}")
    return olist

# ── BRUNEL LOADER ─────────────────────────────────────
def load_brunel():
    """Load all Brunel Excel sheets into DataFrames."""
    path = os.path.join(RAW_PATH, 'Supply_chain_logisitcs_problem.xlsx')
    sheets = [
        'OrderList',
        'FreightRates',
        'WhCosts',
        'WhCapacities',
        'ProductsPerPlant',
        'VmiCustomers',
        'PlantPorts',
    ]
    brunel = {}
    for sheet in sheets:
        brunel[sheet] = pd.read_excel(path, sheet_name=sheet)
        print(f"Loaded {sheet}: {brunel[sheet].shape}")
    return brunel

# ── TG-52 — Load Datasets ─────────────────────────────
def print_shapes(olist, brunel):
    """Print shapes of all loaded datasets."""
    print()
    print("OLIST DATASET SHAPES")
    print("=" * 45)
    for name, df in olist.items():
        print(f"{name:<20} {str(df.shape)}")
    print()
    print("BRUNEL DATASET SHAPES")
    print("=" * 45)
    for name, df in brunel.items():
        print(f"{name:<25} {str(df.shape)}")

# ── TG-53 — Verify Structure ──────────────────────────
def verify_structure(olist, brunel):
    """Check data types, missing values and primary keys."""
    print()
    print("ORDERS — Data Types")
    print("=" * 45)
    print(olist['orders'].dtypes)
    print()
    print("MISSING VALUES — OLIST")
    print("=" * 45)
    for name, df in olist.items():
        missing = df.isnull().sum().sum()
        if missing > 0:
            print(f"{name}: {missing} missing values")
    print()
    print("MISSING VALUES — BRUNEL")
    print("=" * 45)
    for name, df in brunel.items():
        missing = df.isnull().sum().sum()
        if missing > 0:
            print(f"{name}: {missing} missing values")
    print()
    print("PRIMARY KEY UNIQUENESS CHECK")
    print("=" * 45)
    print("order_id unique:   ", olist['orders']['order_id'].nunique())
    print("order_id rows:     ", len(olist['orders']))
    print()
    print("customer_id unique:", olist['customers']['customer_id'].nunique())
    print("customer rows:     ", len(olist['customers']))
    print()
    print("Duplicate orders:  ", olist['orders'].duplicated().sum())
    print()
    print("OLIST TABLE PREVIEW")
    print("=" * 45)
    for name, df in olist.items():
        print(f"\n--- {name} ---")
        print(df.head(2))
    print()
    print("BRUNEL TABLE PREVIEW")
    print("=" * 45)
    for name, df in brunel.items():
        print(f"\n--- {name} ---")
        print(df.head(2))

# ── MAIN ──────────────────────────────────────────────
if __name__ == '__main__':
    print("=" * 50)
    print("Loading Olist Dataset...")
    print("=" * 50)
    olist = load_olist()

    print()
    print("=" * 50)
    print("Loading Brunel Dataset...")
    print("=" * 50)
    brunel = load_brunel()

    print()
    print("=" * 50)
    print("Printing Shapes...")
    print("=" * 50)
    print_shapes(olist, brunel)

    print()
    print("=" * 50)
    print("Verifying Structure...")
    print("=" * 50)
    verify_structure(olist, brunel)

    print()
    print("All datasets loaded and verified successfully.")