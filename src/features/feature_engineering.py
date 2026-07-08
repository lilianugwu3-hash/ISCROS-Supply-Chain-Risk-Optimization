# feature_engineering.py
# Reference: TG-59, TG-60, TG-61, TG-62, TG-63
# US6 — Feature Engineering | ISCROS Capstone Project
#
# NOTE: This script loads cleaned data from SQLite (iscros_cleaned.db)
# instead of raw files. Cleaning is handled in data_cleaning.py.
# Pipeline: data_loader -> data_cleaning -> feature_engineering

import pandas as pd
import numpy as np
import sqlite3
import os

# paths
BASE_DIR    = os.path.dirname(os.path.abspath(__file__))
DB_PATH     = os.path.join(BASE_DIR, '../../data/processed/iscros_cleaned.db')
OUTPUT_PATH = os.path.join(BASE_DIR, '../../data/processed/')


def load_from_db():
    # load cleaned tables from sqlite
    conn = sqlite3.connect(DB_PATH)

    orders      = pd.read_sql("SELECT * FROM olist_orders",      conn)
    order_items = pd.read_sql("SELECT * FROM olist_order_items", conn)
    customers   = pd.read_sql("SELECT * FROM olist_customers",   conn)
    sellers     = pd.read_sql("SELECT * FROM olist_sellers",     conn)
    geolocation = pd.read_sql("SELECT * FROM olist_geolocation", conn)

    conn.close()

    # convert datetime columns back from string
    datetime_cols = [
        'order_purchase_timestamp',
        'order_approved_at',
        'order_delivered_carrier_date',
        'order_delivered_customer_date',
        'order_estimated_delivery_date',
    ]
    for col in datetime_cols:
        if col in orders.columns:
            orders[col] = pd.to_datetime(orders[col], errors='coerce')

    print("Loaded from SQLite:")
    print(f"  orders:      {orders.shape}")
    print(f"  order_items: {order_items.shape}")
    print(f"  customers:   {customers.shape}")
    print(f"  sellers:     {sellers.shape}")
    print(f"  geolocation: {geolocation.shape}")

    return orders, order_items, customers, sellers, geolocation


def create_delay_variable(orders):
    # compute how many days late and a 1/0 flag
    orders['delay_days'] = (
        orders['order_delivered_customer_date'] -
        orders['order_estimated_delivery_date']
    ).dt.days

    # 1 = late, 0 = on time or early
    orders['is_delayed'] = (orders['delay_days'] > 0).astype(int)

    print("Delay variable created")
    print(f"  Total orders:  {len(orders)}")
    print(f"  Delayed:       {orders['is_delayed'].sum()}")
    print(f"  On time:       {(orders['is_delayed'] == 0).sum()}")
    print(f"  Delay rate:    {orders['is_delayed'].mean():.2%}")

    return orders


def compute_delivery_time(orders):
    # how many days from purchase to delivery
    orders['delivery_time_days'] = (
        orders['order_delivered_customer_date'] -
        orders['order_purchase_timestamp']
    ).dt.days

    print("Delivery time computed")
    print(f"  Average: {orders['delivery_time_days'].mean():.2f} days")
    print(f"  Min:     {orders['delivery_time_days'].min()} days")
    print(f"  Max:     {orders['delivery_time_days'].max()} days")

    return orders


def calculate_freight_cost(order_items):
    # normalize freight value using min-max
    min_val = order_items['freight_value'].min()
    max_val = order_items['freight_value'].max()

    order_items['freight_value_normalized'] = (
        (order_items['freight_value'] - min_val) / (max_val - min_val)
    )

    print("Freight cost normalized")
    print(f"  Min:    {min_val:.2f}")
    print(f"  Max:    {max_val:.2f}")
    print(f"  Mean:   {order_items['freight_value'].mean():.2f}")

    return order_items


def estimate_distance(orders, order_items, customers, sellers, geolocation):
    # calculate km between customer and seller using haversine

    def haversine(lat1, lon1, lat2, lon2):
        R = 6371  # earth radius in km
        lat1, lon1, lat2, lon2 = map(np.radians, [lat1, lon1, lat2, lon2])
        dlat = lat2 - lat1
        dlon = lon2 - lon1
        a = np.sin(dlat/2)**2 + np.cos(lat1) * np.cos(lat2) * np.sin(dlon/2)**2
        return R * 2 * np.arcsin(np.sqrt(a))

    # average coordinates per zip code
    geo = geolocation.groupby('geolocation_zip_code_prefix').agg(
        lat=('geolocation_lat', 'mean'),
        lng=('geolocation_lng', 'mean')
    ).reset_index()

    # add customer coordinates
    customers = customers.merge(
        geo, left_on='customer_zip_code_prefix',
        right_on='geolocation_zip_code_prefix', how='left'
    ).rename(columns={'lat': 'customer_lat', 'lng': 'customer_lng'})

    # add seller coordinates
    sellers = sellers.merge(
        geo, left_on='seller_zip_code_prefix',
        right_on='geolocation_zip_code_prefix', how='left'
    ).rename(columns={'lat': 'seller_lat', 'lng': 'seller_lng'})

    # merge everything into order_items
    items = order_items.merge(
        orders[['order_id', 'customer_id']], on='order_id', how='left'
    )
    items = items.merge(
        customers[['customer_id', 'customer_lat', 'customer_lng']],
        on='customer_id', how='left'
    )
    items = items.merge(
        sellers[['seller_id', 'seller_lat', 'seller_lng']],
        on='seller_id', how='left'
    )

    # calculate distance
    items['distance_km'] = haversine(
        items['customer_lat'], items['customer_lng'],
        items['seller_lat'],   items['seller_lng']
    )

    print("Distance estimated")
    print(f"  Average: {items['distance_km'].mean():.2f} km")
    print(f"  Min:     {items['distance_km'].min():.2f} km")
    print(f"  Max:     {items['distance_km'].max():.2f} km")
    print(f"  Missing: {items['distance_km'].isnull().sum()}")

    return items


def save_feature_dataset(orders, order_items):
    # save engineered features to csv and sqlite

    os.makedirs(OUTPUT_PATH, exist_ok=True)
    conn = sqlite3.connect(DB_PATH)

    # convert datetime to string for storage
    orders_save = orders.copy()
    for col in orders_save.select_dtypes(include='datetime64').columns:
        orders_save[col] = orders_save[col].astype(str)

    # build final modeling dataset by merging orders and item features
    modeling_df = orders_save.merge(
        order_items[['order_id', 'freight_value',
                     'freight_value_normalized',
                     'distance_km']].groupby('order_id').mean().reset_index(),
        on='order_id', how='left'
    )

    # save csv
    orders_save.to_csv(
        os.path.join(OUTPUT_PATH, 'features_orders.csv'), index=False)
    order_items.to_csv(
        os.path.join(OUTPUT_PATH, 'features_order_items.csv'), index=False)
    modeling_df.to_csv(
        os.path.join(OUTPUT_PATH, 'modeling_dataset.csv'), index=False)

    # save to sqlite so downstream models can join easily
    orders_save.to_sql('features_orders', conn, if_exists='replace', index=False)
    order_items.to_sql('features_order_items', conn, if_exists='replace', index=False)
    modeling_df.to_sql('modeling_dataset', conn, if_exists='replace', index=False)

    conn.close()

    print("Dataset saved")
    print(f"  features_orders:      {orders_save.shape}")
    print(f"  features_order_items: {order_items.shape}")
    print(f"  modeling_dataset:     {modeling_df.shape}")
    print("  Saved to CSV and SQLite.")


if __name__ == '__main__':

    print("=" * 50)
    print("Loading cleaned data from SQLite...")
    print("=" * 50)
    orders, order_items, customers, sellers, geolocation = load_from_db()

    print()
    print("=" * 50)
    print("Creating Delay Variable...")
    print("=" * 50)
    orders = create_delay_variable(orders)

    print()
    print("=" * 50)
    print("Computing Delivery Time...")
    print("=" * 50)
    orders = compute_delivery_time(orders)

    print()
    print("=" * 50)
    print("Calculating Freight Cost...")
    print("=" * 50)
    order_items = calculate_freight_cost(order_items)

    print()
    print("=" * 50)
    print("Estimating Distance...")
    print("=" * 50)
    order_items = estimate_distance(
        orders, order_items, customers, sellers, geolocation
    )

    print()
    print("=" * 50)
    print("Saving Feature Dataset...")
    print("=" * 50)
    save_feature_dataset(orders, order_items)

    print()
    print("All feature engineering completed successfully.")