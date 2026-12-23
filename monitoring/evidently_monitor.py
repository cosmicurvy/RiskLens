"""Data quality, drift and prediction monitoring for RiskLens.

Run from the project folder:  python evidently_monitor.py
"""
import os
import sqlite3

import pandas as pd
from evidently import DataDefinition, Dataset, Report
from evidently.presets import DataDriftPreset

DATABASE_PATH = "fraud_data.db"
TRAINING_DATA_PATH = "data/upi_transactions.csv"
REPORT_DIRECTORY = "monitoring/reports"
MAX_ROWS = 10_000          # latest production rows to monitor

NUMERIC = ["amount", "device_distinct_users_seen_so_far"]
FLAGS = ["device_is_new_for_user", "location_mismatch"]
CATEGORICAL = ["merchant_category", "transaction_type", "upi_app", "location"] + FLAGS
FEATURES = NUMERIC + CATEGORICAL


def read_latest(table, columns):
    """Latest MAX_ROWS rows of a table, by insertion order."""
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        query = f"SELECT {', '.join(columns)} FROM {table} ORDER BY rowid DESC LIMIT {MAX_ROWS}"
        return pd.read_sql(query, connection)
    finally:
        connection.close()


def to_dataset(df):
    df = df[FEATURES].copy()
    for column in FLAGS:                       # True/False in CSV, 1/0 in SQLite
        df[column] = df[column].astype(int)
    df[CATEGORICAL] = df[CATEGORICAL].astype(str)
    definition = DataDefinition(numerical_columns=NUMERIC, categorical_columns=CATEGORICAL)
    return Dataset.from_pandas(df, data_definition=definition)


def quality_checks(df):
    print("\nData quality checks")
    print("-" * 50)
    missing = df.isnull().sum()
    print("Missing values:", missing[missing > 0].to_dict() or "none")
    print("Duplicate transaction IDs:", df.transaction_id.duplicated().sum())
    print("Negative amounts:", (df.amount < 0).sum())


def prediction_summary():
    df = read_latest("fraud_log", ["timestamp", "transaction_id", "amount",
                                   "fraud_probability", "scenario", "decision"])
    if df.empty:
        print("\nNo predictions available.")
        return
    df.to_csv(os.path.join(REPORT_DIRECTORY, "latest_predictions.csv"), index=False)
    print("\nPrediction monitoring")
    print("-" * 50)
    print("Average fraud score:", round(df.fraud_probability.mean(), 4))
    print("Maximum fraud score:", round(df.fraud_probability.max(), 4))
    print(df.decision.value_counts(normalize=True).round(4).to_string())
    print(df.scenario.value_counts().to_string())


def main():
    os.makedirs(REPORT_DIRECTORY, exist_ok=True)
    training = pd.read_csv(TRAINING_DATA_PATH)
    reference = training.sample(n=min(MAX_ROWS, len(training)), random_state=42)
    production = read_latest("raw_transactions", ["transaction_id"] + FEATURES)
    print(f"Reference rows: {len(reference)} | Production rows: {len(production)}")
    if production.empty:
        print("No production transactions to monitor.")
        return

    quality_checks(production)

    # order is (current, reference)
    snapshot = Report([DataDriftPreset()]).run(to_dataset(production), to_dataset(reference))
    path = os.path.join(REPORT_DIRECTORY, "data_drift.html")
    snapshot.save_html(path)
    print(f"\nDrift report saved to {path}")

    prediction_summary()


if __name__ == "__main__":
    main()