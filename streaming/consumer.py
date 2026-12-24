import sqlite3
import os
import json
import pandas as pd
from kafka import KafkaConsumer, KafkaProducer
from src.artifacts import load_encoders, load_models
from src.risk_engine import UPIRiskEngine, Decision
from src.preprocessing import (convert_into_datetime_obj, extract_features, drop_columns)

TOPIC = "transactions"
KAFKA_BOOTSTRAP_SERVERS = os.getenv("KAFKA_BOOTSTRAP_SERVERS", "localhost:9092")
DATABASE_PATH = os.getenv("DATABASE_PATH", "fraud_data.db")

ENCODER_PATH = "models/ordinal_encoder.joblib"


FRAUD_MODEL_PATH = "models/xgb_fraud_model.joblib"
SCENARIO_MODEL_PATH = "models/xgb_scenario_model.joblib" 

APPROVED_TOPIC = "tx-approved"
REVIEW_TOPIC = "tx-review"
BLOCKED_TOPIC = "tx-blocked"

# Load encoders and models
encoder = load_encoders(ENCODER_PATH)
fraud_model, scenario_model = load_models(FRAUD_MODEL_PATH, SCENARIO_MODEL_PATH)
print("Encoders and Models loaded successfully.")

# Database Setup
try:
    db_conn = sqlite3.connect(DATABASE_PATH, check_same_thread=False)
    cursor = db_conn.cursor()
    
    # Final Risk evaluation log 
    cursor.execute("""CREATE TABLE IF NOT EXISTS fraud_log (
    transaction_id TEXT PRIMARY KEY,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP,
    amount REAL,
    fraud_probability REAL,
    risk_score REAL,
    scenario TEXT,
    decision TEXT,
    triggers TEXT,
    action_notes TEXT,
    device_is_new INTEGER,
    location_mismatch INTEGER)"""
                   )

    
    # Raw transactions used for historical context
    cursor.execute("""CREATE TABLE IF NOT EXISTS raw_transactions (
        transaction_id TEXT PRIMARY KEY,
        user_id TEXT,
        merchant_id TEXT,
        merchant_category TEXT,
        timestamp DATETIME,
        amount REAL,
        transaction_type TEXT,
        upi_app TEXT,
        device_id TEXT,
        device_is_new_for_user INTEGER,
        device_distinct_users_seen_so_far INTEGER,
        location TEXT,
        location_mismatch INTEGER,
        account_created_date DATETIME)""")
    
    # Helpful for user/time-window lookups
    cursor.execute("""
                   CREATE INDEX IF NOT EXISTS idx_raw_user_timestamp
                   ON raw_transactions(user_id, timestamp)""")
    
    db_conn.commit()
    print("SQLite database created and connected successfully.")

except Exception as e:
    print(f"Database setup failed: {e}")
    raise SystemExit(1)

# Initialize Risk engine
risk_engine = UPIRiskEngine(block_threshold=0.554, review_threshold=0.101, high_amount_threshold=25000)
print("Risk engine initialized.")

# Kafka Consumer
consumer = KafkaConsumer(TOPIC,
                         bootstrap_servers= KAFKA_BOOTSTRAP_SERVERS,
                         auto_offset_reset="latest",
                         enable_auto_commit = True,
                         value_deserializer=lambda value: json.loads(value.decode("utf-8")))

# Kafka Producer
producer = KafkaProducer(bootstrap_servers=KAFKA_BOOTSTRAP_SERVERS,
                         value_serializer=lambda v: json.dumps(v).encode("utf-8"))

print("Risk engine is active.")

# Helper Functions
def get_historical_transactions(event, connection) -> pd.DataFrame:
    """
    Retrieve the user's transactions from the previous hour.
    These transactions are used to create contextual/time-based
    features for the current transaction.
    """
    query = """SELECT * FROM raw_transactions
               WHERE user_id = ? AND timestamp <= ? AND transaction_id != ?
               ORDER BY timestamp"""
    return pd.read_sql(query, connection, params=(event["user_id"], 
                                                  event["timestamp"], 
                                                  event["transaction_id"]))


def store_raw_transaction(event: dict, connection: sqlite3.Connection):
    """Store the current transaction so that future transactions
    can use it as historical context."""

    query = """INSERT OR REPLACE INTO raw_transactions (transaction_id, user_id, merchant_id, 
    merchant_category, timestamp, amount, transaction_type, upi_app, device_id, device_is_new_for_user,
    device_distinct_users_seen_so_far, location, location_mismatch, account_created_date)
    
    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)"""

    values = (event.get("transaction_id"),
              event.get("user_id"),
              event.get("merchant_id"),
              event.get("merchant_category"),
              event.get("timestamp"),
              event.get("amount"),
              event.get("transaction_type"),
              event.get("upi_app"),
              event.get("device_id"),
              int(event.get("device_is_new_for_user", 0)),
              int(event.get("device_distinct_users_seen_so_far", 0)),
              event.get("location"),
              int(event.get("location_mismatch", 0)),
              event.get("account_created_date"))

    connection.execute(query, values)
    connection.commit()


def log_evaluation(evaluation, amount, connection, event):
    """Store the final risk evaluation in fraud_log."""
    row = {
        "transaction_id": evaluation.transaction_id,
        "amount": amount,
        "fraud_probability": float(evaluation.fraud_probability),
        "risk_score": float(evaluation.risk_score),
        "scenario": str(evaluation.predicted_scenario),
        "decision": evaluation.decision.value,
        "triggers": json.dumps(evaluation.triggers),
        "action_notes": evaluation.action_notes,
        "device_is_new": int(bool(event.get("device_is_new_for_user", 0))),
        "location_mismatch": int(bool(event.get("location_mismatch", 0))),
    }
    columns = ", ".join(row)
    placeholders = ", ".join("?" * len(row))   # always matches the columns
    connection.execute(
        f"INSERT OR REPLACE INTO fraud_log ({columns}) VALUES ({placeholders})",
        tuple(row.values()))
    connection.commit()

def publish_decision(evaluation, producer: KafkaProducer):
    """
    Publish the final decision to the appropriate Kafka topic.
    """

    output_payload = {"transaction_id": evaluation.transaction_id,
                      "decision": evaluation.decision.value,
                      "risk_score": round(evaluation.risk_score, 2),
                      "fraud_probability": round(evaluation.fraud_probability, 4),
                      "scenario": evaluation.predicted_scenario,
                      "triggers": evaluation.triggers,
                      "action_notes": evaluation.action_notes}

    if evaluation.decision == Decision.BLOCK:
        topic = BLOCKED_TOPIC
        print(f"[BLOCK] {evaluation.transaction_id} | "
              f"Score: {evaluation.risk_score:.1f} | "
              f"Triggers: {evaluation.triggers}")

    elif evaluation.decision == Decision.REVIEW:
        topic = REVIEW_TOPIC
        print(f"[REVIEW] {evaluation.transaction_id} | "
              f"Score: {evaluation.risk_score:.1f} | "
              f"Triggers: {evaluation.triggers}")

    else:
        topic = APPROVED_TOPIC
        print(f"[ALLOW] {evaluation.transaction_id} | "
              f"Score: {evaluation.risk_score:.1f} | "
              f"Fast-track approved")

    producer.send(topic, value=output_payload)
    return output_payload



# Streaming Loop
for message in consumer:
    try:
        # Read Kafka event
        event = message.value

        txn_id = event.get("transaction_id", "UNKNOWN")
        user_id = event.get("user_id")
        amount = float(event.get('amount', 0.0))

        print(f"\nProcessing Transaction: {txn_id}")

        # Retrieve historical transaction
        historical_data = get_historical_transactions(event, db_conn)
        
        # Create live dataframe
        df_live = pd.DataFrame([event])

        # combine historical + current transaction
        if not historical_data.empty:
            df_context = pd.concat([historical_data, df_live], ignore_index=True)
        else:
            df_context = df_live.copy()

        # Convert datetime features
        df_context['timestamp'] = convert_into_datetime_obj(df_context, feature='timestamp')
        df_context['account_created_date'] = convert_into_datetime_obj(df_context, feature='account_created_date')

        # Ensures contextual flags are integers
        df_context['device_is_new_for_user'] = df_context['device_is_new_for_user'].astype(int)
        df_context['location_mismatch'] = df_context['location_mismatch'].astype(int)
        
        # feature engineering
        df_context = extract_features(df_context)
        
        # select only current transaction
        df_live_features = df_context.iloc[[-1]].copy()

        # remove columns that are not used by models
        df_live_features = drop_columns(df_live_features)
 
        # encode categorical features
        cols_to_encode= ['merchant_category', 'transaction_type', 'upi_app', 'location']
        df_live_features[cols_to_encode] = encoder.transform(df_live_features[cols_to_encode])
        
        X = df_live_features.drop(columns=['merchant_id', 'device_id'], errors='ignore')
        X = X[fraud_model.feature_names_in_]          # same order as training
        
        fraud_prob = float(fraud_model.predict_proba(X)[0, 1])

        # scenario prediction
        if fraud_prob >= risk_engine.review_threshold:
            code = int(scenario_model.predict(X)[0])
            mapped_fs = {0: "velocity_abuse", 1: "suspicious_device", 2: "account_takeover", 3: "unusual_amount"}
            final_scenario = mapped_fs[code]
        else: 
            final_scenario = "unclear"  


        # Risk evaluation
        evaluation = risk_engine.evaluate(transaction_id=txn_id, amount=amount, fraud_prob=fraud_prob, 
                                          predicted_scenario=final_scenario,
                                          device_is_new=bool(event.get("device_is_new_for_user", 0)),
                                          location_mismatch=bool(event.get("location_mismatch", 0)))

        # Publish ALLOW/REVIEW/BLOCK
        publish_decision(evaluation=evaluation, producer=producer)

        # Log final evaluation
        log_evaluation(evaluation=evaluation, amount=amount, connection=db_conn, event = event)

        # Store current transaction for future context
        store_raw_transaction(event=event, connection=db_conn)
        print(f"Transaction {txn_id} processed successfully.")

    except Exception as e:
        print(f"Error processing transaction: {e}")
        continue # continue processing the next kafka event

# Cleanup
producer.flush()
consumer.close()
db_conn.close()
