# Preprocessing

# Preprocessing Module

This folder contains the preprocessing scripts used to load, verify, clean, and prepare the Olist and Brunel datasets for the ISCROS Capstone Project.

---

# Files in This Folder

| File | Purpose |
|---|---|
| `data_loader.py` | Loads and verifies raw datasets |
| `data_cleaning.py` | Cleans, standardizes, and saves processed datasets |
| `README.md` | Documentation for preprocessing pipeline |

---

# Project Context

This preprocessing module supports:

- Exploratory Data Analysis (EDA)
- Feature Engineering
- Predictive Modeling
- Hypothesis Testing
- Optimization Modeling
- Dashboard Development

The preprocessing workflow prepares both datasets for downstream analytics and machine learning tasks.

---

# Datasets Used

## 1. Olist E-Commerce Dataset

Loaded CSV tables include:

- orders
- order_items
- customers
- products
- sellers
- payments
- reviews
- geolocation
- translations

---

## 2. Brunel Supply Chain Dataset

Loaded Excel sheets include:

- OrderList
- FreightRates
- WhCosts
- WhCapacities
- ProductsPerPlant
- VmiCustomers
- PlantPorts

---

# Data Loading Pipeline (`data_loader.py`)

This script handles dataset loading and structure verification.

---

## User Stories and Tasks Covered

### US4 — Load Dataset

| Task ID | Task Name | Description |
|---|---|---|
| TG-51 | Write Loading Code | Create reusable loading functions |
| TG-52 | Load Datasets | Load Olist CSV files and Brunel Excel sheets |
| TG-53 | Verify Structure | Verify dataset shapes, missing values, data types, and primary keys |

---

# Loading Features

## 1. Load Olist CSV Files

The script loads all Olist CSV datasets into pandas DataFrames using:

```python
pd.read_csv()

Each table is stored in a dictionary for easy access.

Example: 
olist['orders']
olist['customers']

2. Load Brunel Excel Sheets

The script loads all Brunel Excel sheets using:
pd.read_excel()

Each sheet is stored as a DataFrame inside a dictionary.

Example:
brunel['OrderList']
brunel['FreightRates']

3. Verify Dataset Structure

The verification process includes:

dataset shape validation
missing value checks
duplicate checks
primary key uniqueness checks
data type inspection
dataset previews

Structure Validation Performed
Olist Validation
order_id uniqueness
customer_id uniqueness
duplicate row checks
missing value summaries
Brunel Validation
missing value summaries
table previews
sheet structure verification

Data Cleaning Pipeline (data_cleaning.py)

This script cleans and standardizes both datasets before modeling and analysis.

User Stories and Tasks Covered
US5 — Data Cleaning
| Task ID | Task Name             | Description                                          |
| ------- | --------------------- | ---------------------------------------------------- |
| TG-54   | Convert Dates         | Convert timestamp columns into datetime format       |
| TG-55   | Remove Duplicates     | Remove duplicate rows from Olist and Brunel datasets |
| TG-56   | Handle Missing Values | Apply missing-value handling strategies              |
| TG-57   | Standardize Data      | Normalize labels, formats, and numeric values        |
| TG-58   | Save Cleaned Dataset  | Save cleaned outputs as CSV and SQLite database      |

## Cleaning Steps Performed
1. Convert Date Columns

The script converts Olist timestamp columns into datetime format.

Columns include:

order_purchase_timestamp
order_approved_at
order_delivered_carrier_date
order_delivered_customer_date
order_estimated_delivery_date

Additional derived features include:

purchase_month
purchase_day
purchase_hour

2. Remove Duplicate Records

Duplicate rows are identified and removed from:

all Olist tables
all Brunel tables

The script prints:

rows before cleaning
rows after cleaning
number of duplicates removed

3. Handle Missing Values

The script identifies missing values and applies cleaning strategies.

Olist Strategies
| Strategy          |Description                                           |
| ----------------- | ----------------------------------------------------- |
| Drop              | Remove undelivered orders with missing delivery dates |
| Fill              | Replace missing review comments with empty strings    |
| Median Imputation | Replace missing product dimensions with median values |

Brunel Strategies
| Strategy          | Description                                  |
| ----------------- | -------------------------------------------- |
| Median Imputation | Fill missing numeric values                  |
| Label Replacement | Replace missing text values with `"unknown"` |

4. Standardize Data

The script standardizes formats for consistency.

Olist Standardization
lowercase city names
uppercase state abbreviations
lowercase order status labels
rounded monetary values
Brunel Standardization
trimmed whitespace
cleaned column names
normalized formatting

5. Save Cleaned Outputs

The cleaned datasets are saved in:
data/processed/

## Output Formats
CSV Outputs
Examples: cleaned_orders.csv
cleaned_customers.csv
cleaned_brunel_OrderList.csv

## SQLite Database
The script also saves cleaned tables into:
data/processed/iscros_cleaned.db

SQLite was added to support:
easier table joins
scalable downstream analysis
optimization modeling
machine learning workflows

## Folder Structure
src/preprocessing/
├── data_loader.py
├── data_cleaning.py
└── README.md

## Expected Processed Outputs
data/processed/
├── cleaned_orders.csv
├── cleaned_order_items.csv
├── cleaned_customers.csv
├── cleaned_products.csv
├── cleaned_sellers.csv
├── cleaned_reviews.csv
├── cleaned_payments.csv
├── cleaned_geolocation.csv
├── cleaned_brunel_OrderList.csv
├── cleaned_brunel_FreightRates.csv
├── cleaned_brunel_WhCosts.csv
├── cleaned_brunel_WhCapacities.csv
├── cleaned_brunel_ProductsPerPlant.csv
├── cleaned_brunel_VmiCustomers.csv
├── cleaned_brunel_PlantPorts.csv
└── iscros_cleaned.db

## How to Run
Run Data Loader
python src/preprocessing/data_loader.py

Run Data Cleaning
python src/preprocessing/data_cleaning.py

Run Using Makefile
make clean

## Important Notes
Raw datasets should remain unchanged inside data/raw/
Cleaned datasets should only be generated through scripts
Large datasets are excluded from GitHub using .gitignore
Placeholder files and documentation are maintained for repository consistency

## Dependencies

Main libraries used:

pandas
sqlite3
os
openpyxl

Install dependencies using:
pip install -r requirements.txt

ISCROS Capstone Project
This preprocessing module was developed as part of the ISCROS Capstone Project for:
supply chain analytics
delivery delay prediction
logistics optimization
machine learning analysis
operational performance improvement

# EDA Summary

This document summarizes the Exploratory Data Analysis outputs generated during preprocessing for the ISCROS Capstone Project.

---

## Purpose

The purpose of the EDA stage is to understand the structure, patterns, and potential data issues in the modeling dataset before machine learning and optimization.

EDA supports:

- delivery delay analysis
- feature selection
- hypothesis testing
- model development
- supply chain optimization

---

## Generated Visualizations

All EDA visualizations are saved in:

```text
outputs/eda/
