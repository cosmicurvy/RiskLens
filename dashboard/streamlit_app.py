import json
import sqlite3
import os
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

DATABASE_PATH = os.getenv("DATABASE_PATH", "fraud_data.db")
COLORS = {"ALLOW": "#00c04b", "REVIEW": "#ffa421", "BLOCK": "#ff4b4b"}

st.set_page_config(page_title="RiskLens", layout="wide")

@st.cache_data(ttl=5)
def query(sql, params=()):
    connection = sqlite3.connect(DATABASE_PATH)
    try:
        return pd.read_sql(sql, connection, params=params)
    finally:
        connection.close()


def load_data(hours, min_amount, decisions):
    try:
        df = query("SELECT * FROM fraud_log WHERE timestamp >= datetime('now', ?) "
                   "ORDER BY timestamp DESC", (f"-{hours} hours",))
    except Exception as e:
        st.error(f"Database error: {e}")
        st.stop()
    # SQLite stores UTC; show Indian time
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True).dt.tz_convert("Asia/Kolkata")
    return df[(df.amount >= min_amount) & df.decision.isin(decisions)]


def chart(fig):
    st.plotly_chart(fig, width="stretch")


def overview(df):
    flagged = df[df.decision != "ALLOW"]
    c = st.columns(5)
    c[0].metric("Transactions", f"{len(df):,}")
    c[1].metric("Blocked", f"{(df.decision == 'BLOCK').sum():,}")
    c[2].metric("Under review", f"{(df.decision == 'REVIEW').sum():,}")
    c[3].metric("Flag rate", f"{len(flagged) / len(df):.1%}")
    c[4].metric("Value flagged", f"₹{flagged.amount.sum():,.0f}")

    left, right = st.columns(2)
    with left:
        st.subheader("Decisions")
        chart(px.pie(df, names="decision", hole=0.45, color="decision",
                     color_discrete_map=COLORS))
    with right:
        st.subheader("Fraud scenarios (flagged only)")
        counts = flagged.scenario.value_counts().rename_axis("scenario").reset_index(name="count")
        if counts.empty:
            st.info("Nothing flagged.")
        else:
            chart(px.bar(counts, x="count", y="scenario", orientation="h"))

    st.subheader("Live transaction feed")
    columns = ["timestamp", "transaction_id", "amount", "fraud_probability", "scenario", "decision"]
    st.dataframe(
        df[columns].head(50), width="stretch", hide_index=True,
        column_config={
            "amount": st.column_config.NumberColumn(format="₹%.2f"),
            "fraud_probability": st.column_config.ProgressColumn(
                "fraud score", min_value=0.0, max_value=1.0),
        })
    st.download_button("Download flagged transactions", flagged.to_csv(index=False),
                       "flagged.csv", "text/csv")


def monitoring(df):
    for title, x in [("Fraud score over time", "timestamp"), ("Amount vs fraud score", "amount")]:
        st.subheader(title)
        fig = px.scatter(df, x=x, y="fraud_probability", color="decision",
                         color_discrete_map=COLORS,
                         hover_data=["transaction_id", "amount", "scenario"])
        fig.update_yaxes(tickformat=".0%")
        chart(fig)
    st.subheader("Fraud score distribution")
    chart(px.histogram(df, x="fraud_probability", color="decision", nbins=30,
                       color_discrete_map=COLORS))


def inspector(df):
    if st.toggle("Flagged transactions only", value=True):
        df = df[df.decision != "ALLOW"]
    txn_id = st.selectbox("Transaction ID (type to search)", df.transaction_id,
                          index=None, placeholder="Choose a transaction")
    if not txn_id:
        return
    txn = df[df.transaction_id == txn_id].iloc[0]
    color = COLORS[txn.decision]
    st.markdown(f"<h2 style='color:{color}'>{txn.decision}</h2>", unsafe_allow_html=True)

    left, right = st.columns(2)
    with left:
        st.write(f"**Time:** {txn.timestamp:%d %b %Y, %H:%M:%S}")
        st.write(f"**Amount:** ₹{txn.amount:,.2f}")
        st.write(f"**Scenario:** {txn.scenario}")
        st.write(f"**New device:** {'Yes' if txn.device_is_new else 'No'}")
        st.write(f"**Location mismatch:** {'Yes' if txn.location_mismatch else 'No'}")
    with right:
        fig = go.Figure(go.Indicator(
            mode="gauge+number", value=txn.risk_score, title={"text": "Risk score"},
            gauge={"axis": {"range": [0, 100]}, "bar": {"color": color}}))
        fig.update_layout(height=260)
        chart(fig)

    st.subheader("Why this decision")
    for trigger in json.loads(txn.triggers or "[]"):
        st.write(f"• {trigger}")
    st.info(txn.action_notes)


st.title("RiskLens: Real-Time Fraud Monitoring Platform")
st.caption("Kafka → XGBoost → Risk engine → Dashboard")

view = st.sidebar.radio("Navigation", ["Overview", "Risk monitoring", "Transaction inspector"])
hours = st.sidebar.selectbox("Time window (hours)", [1, 6, 12, 24], index=3)
min_amount = st.sidebar.number_input("Minimum amount (₹)", min_value=0.0, step=500.0)
decisions = st.sidebar.multiselect("Decision", list(COLORS), default=list(COLORS))
live = st.sidebar.toggle("Auto-refresh every 5 s", value=True)

pages = {"Overview": overview, "Risk monitoring": monitoring,
         "Transaction inspector": inspector}


def render():
    df = load_data(hours, min_amount, decisions)
    if df.empty:
        st.info("No transactions for these filters yet.")
    else:
        pages[view](df)


# the inspector stays still, so a selection isn't disturbed while reading
refresh = 5 if live and view != "Transaction inspector" else None
st.fragment(run_every=refresh)(render)()