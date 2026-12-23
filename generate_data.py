"""Synthetic UPI transaction generator (behaviour-first fraud simulation).

Fraud is simulated as attacker behaviour (episodes), then labelled.
Run:  python generate_data.py        ->  upi_transactions.csv       (train, Jan-Jun)
      python generate_data.py test   ->  upi_transactions_test.csv  (Jul 1 - Aug 15)

The test file has its own seed, users, merchants, devices and transaction IDs.
"""
import sys

import numpy as np
import pandas as pd

TEST = sys.argv[1:] == ["test"]
SEED = 43 if TEST else 42
N_ROWS, N_USERS, N_MERCHANTS = (10_000, 1_000, 200) if TEST else (100_000, 10_000, 2_000)
FRAUD_RATE = 0.035
START = pd.Timestamp("2025-07-01" if TEST else "2025-01-01")
END = pd.Timestamp("2025-08-16" if TEST else "2025-07-01")     # exclusive

# offsets keep every test ID different from every training ID
USER_0, MERCHANT_0, DEVICE_0, TXN_0 = (20_001, 5_001, 100_000, 100_001) if TEST else (1, 1, 1, 1)
OUTPUT = "data/upi_transactions_test.csv" if TEST else "data/upi_transactions.csv"
SCENARIOS = {"unusual_amount": .376, "account_takeover": .208,
             "suspicious_device": .162, "unknown": .143, "velocity_abuse": .111}

CITIES = ["Delhi", "Mumbai", "Bengaluru", "Hyderabad", "Chennai", "Kolkata", "Pune",
          "Ahmedabad", "Jaipur", "Lucknow", "Surat", "Patna", "Kochi", "Indore",
          "Nagpur", "Chandigarh", "Coimbatore"]
APPS = ["PhonePe", "Google Pay", "Paytm", "BHIM", "Amazon Pay", "Cred Pay", "WhatsApp Pay"]
APP_P = [.40, .34, .11, .05, .04, .03, .03]
# category: (share, typical amount in rupees)
CATEGORIES = {
    "P2P Transfer": (.30, 450), "Grocery": (.11, 300), "Food Delivery": (.09, 280),
    "Utilities": (.09, 600), "Recharge & Bill Payments": (.07, 250),
    "E-commerce": (.08, 700), "Apparel": (.05, 800), "Travel & Transit": (.05, 600),
    "Entertainment": (.04, 400), "Fuel": (.04, 600), "Pharmacy": (.03, 350),
    "Gaming": (.02, 300), "Education": (.02, 1500), "Financial Services": (.01, 2500)}
CAT = list(CATEGORIES)
CAT_P = np.array([v[0] for v in CATEGORIES.values()])
CAT_P /= CAT_P.sum()
HOUR_P = np.array([1, .6, .4, .4, .5, 1, 2, 3.5, 6, 7, 7, 6.5,
                   6, 5.5, 5, 5, 5.5, 6.5, 8, 8.5, 7.5, 5.5, 3.5, 2])
HOUR_P /= HOUR_P.sum()

rng = np.random.default_rng(SEED)


def zipf_weights(n, a):
    w = 1 / np.arange(1, n + 1) ** a
    return rng.permutation(w / w.sum())


# ---------- entities ----------
users = np.array([f"U{i:06d}" for i in range(USER_0, USER_0 + N_USERS)])
merchants = np.array([f"M{i:06d}" for i in range(MERCHANT_0, MERCHANT_0 + N_MERCHANTS)])
merchant_cat = rng.choice(CAT[1:], N_MERCHANTS, p=CAT_P[1:] / CAT_P[1:].sum())
merchant_w = zipf_weights(N_MERCHANTS, 0.9)
by_cat = {}
for c in CAT[1:]:
    ids = np.where(merchant_cat == c)[0]
    by_cat[c] = (merchants[ids], merchant_w[ids] / merchant_w[ids].sum())

home = rng.choice(len(CITIES), N_USERS)
app = rng.choice(APPS, N_USERS, p=APP_P)
spend = rng.lognormal(0, 0.45, N_USERS)          # personal spending level
activity = rng.lognormal(0, 1.0, N_USERS)
activity /= activity.sum()

new_account = rng.random(N_USERS) < 0.10
old_days = rng.integers(0, (START - pd.Timestamp("2022-01-01")).days, N_USERS)
new_days = rng.integers(-30, (END - START).days - 11, N_USERS)       # around / inside the window
created = np.where(new_account,
                   START.to_datetime64() + new_days.astype("timedelta64[D]"),
                   np.datetime64("2022-01-01") + old_days.astype("timedelta64[D]"))
created = pd.to_datetime(created)

device_no = iter(rng.permutation(np.arange(DEVICE_0, DEVICE_0 + 89_999)))
new_device = lambda: f"DEV-{next(device_no):07d}"
own_device = [new_device() for _ in range(N_USERS)]
mule_devices = [new_device() for _ in range(N_USERS * 15 // 1000)]     # reused by fraudsters
family_devices = [new_device() for _ in range(N_USERS * 3 // 100)]   # innocent sharing
mule_payees = rng.choice(users, N_USERS // 50, replace=False)
contacts = [rng.choice(users, 5, replace=False) for _ in range(N_USERS)]


# ---------- helpers ----------
def random_time(u):
    first_day = max(0, (created[u] - START).days + 1)
    day = int(rng.integers(first_day, (END - START).days))
    return START + pd.Timedelta(days=day, hours=int(rng.choice(24, p=HOUR_P)),
                                seconds=int(rng.integers(3600)))


def base_txn(u, when):
    """An ordinary transaction for user u."""
    category = rng.choice(CAT, p=CAT_P)
    if category == "P2P Transfer":
        payee = rng.choice(contacts[u]) if rng.random() < .7 else rng.choice(users)
        kind = "P2P"
    else:
        ids, p = by_cat[category]
        payee = rng.choice(ids, p=p)
        kind = "P2M"
        if category == "Utilities":
            kind = rng.choice(["Bill Payment", "Recharge", "P2M"])
        elif category == "Recharge & Bill Payments":
            kind = "Recharge"
    city = home[u] if rng.random() > .08 else rng.integers(len(CITIES))   # travel
    return dict(u=u, merchant_id=payee, merchant_category=category, timestamp=when,
                amount=CATEGORIES[category][1] * spend[u] * rng.lognormal(0, .5),
                transaction_type=kind, upi_app=app[u], device_id=own_device[u],
                location=CITIES[city], is_fraud=0, fraud_scenario="")


def send_to_mule(t):
    t.update(merchant_id=rng.choice(mule_payees), merchant_category="P2P Transfer",
             transaction_type="P2P")


def away_city(u):
    return CITIES[(home[u] + rng.integers(1, len(CITIES))) % len(CITIES)]


# ---------- fraud episodes ----------
def fraud_episode(scenario):
    u = int(rng.choice(N_USERS, p=activity)) if rng.random() < .5 else int(rng.integers(N_USERS))
    when = random_time(u)
    size = {"account_takeover": rng.integers(1, 5), "velocity_abuse": rng.integers(4, 10),
            "suspicious_device": rng.integers(1, 4)}.get(scenario, 1)
    device, city, payee_is_mule = own_device[u], None, rng.random() < .4

    if scenario == "account_takeover":
        if rng.random() < .85:
            device = new_device() if rng.random() < .7 else rng.choice(mule_devices)
        if rng.random() < .65:
            city = away_city(u)
    elif scenario == "suspicious_device":
        device = rng.choice(mule_devices)
        if rng.random() < .25:
            city = away_city(u)

    rows = []
    for _ in range(size):
        t = base_txn(u, when)
        t["device_id"] = device
        if city:
            t["location"] = city
        if scenario != "unknown" and payee_is_mule:
            send_to_mule(t)
        if scenario == "unusual_amount":
            t["amount"] = 450 * spend[u] * rng.lognormal(np.log(6), .6)
        elif scenario == "account_takeover":
            t["amount"] *= rng.lognormal(np.log(2.5), .6)
        elif scenario == "suspicious_device":
            t["amount"] *= rng.lognormal(np.log(1.5), .6)
        t.update(is_fraud=1, fraud_scenario=scenario)
        rows.append(t)
        gap = 90 if scenario == "velocity_abuse" else 600   # mean seconds
        when = min(when + pd.Timedelta(seconds=int(rng.exponential(gap)) + 5),
                   END - pd.Timedelta(seconds=1))
    return rows


n_fraud = round(N_ROWS * FRAUD_RATE)
targets = {s: int(n_fraud * p) for s, p in SCENARIOS.items()}
targets["unusual_amount"] += n_fraud - sum(targets.values())

rows = []
for scenario, target in targets.items():
    made = []
    while len(made) < target:
        made += fraud_episode(scenario)
    rows += made[:target]

# ---------- legitimate traffic (with innocent look-alikes) ----------
legit = []
n_legit = N_ROWS - n_fraud
while len(legit) < n_legit:
    u = int(rng.choice(N_USERS, p=activity))
    when = random_time(u)
    r = rng.random()
    if r < .0015:                                  # genuine burst of payments
        for _ in range(int(rng.integers(3, 7))):
            legit.append(base_txn(u, when))
            when = min(when + pd.Timedelta(seconds=int(rng.exponential(120)) + 5),
                       END - pd.Timedelta(seconds=1))
        continue
    t = base_txn(u, when)
    r = rng.random()
    if r < .02:                                    # borrowed or replacement phone
        t["device_id"] = new_device()
        if rng.random() < .3:                      # permanent upgrade
            own_device[u] = t["device_id"]
    elif r < .04:                                  # family device
        t["device_id"] = family_devices[u % len(family_devices)]
    if rng.random() < .012:                        # genuine big payment
        t["amount"] *= rng.lognormal(np.log(6), .5)
    if rng.random() < .003:                        # mule accounts get normal money too
        send_to_mule(t)
    legit.append(t)
rows += legit[:n_legit]

# ---------- assemble, then derive history features in time order ----------
df = pd.DataFrame(rows).sort_values("timestamp", kind="stable").reset_index(drop=True)

known = {u: {own} for u, own in enumerate(own_device)}
# first phone of users who upgraded later must also count as known
for u, dev in df.loc[df.is_fraud == 0].groupby("u")["device_id"].first().items():
    known[u] = {dev}
seen_users, is_new, others = {}, [], []
for u, dev in zip(df.u, df.device_id):
    is_new.append(dev not in known[u])
    known[u].add(dev)
    s = seen_users.setdefault(dev, set())
    others.append(len(s - {u}))
    s.add(u)

df["device_is_new_for_user"] = is_new
df["device_distinct_users_seen_so_far"] = others
df["location_mismatch"] = df.location.to_numpy() != np.array(CITIES)[home[df.u]]
df["user_id"] = users[df.u]
df["account_created_date"] = created[df.u].strftime("%Y-%m-%d")
df["transaction_id"] = [f"TXN{i:08d}" for i in range(TXN_0, TXN_0 + len(df))]
df["amount"] = df.amount.clip(10, 100_000).round(2)

COLUMNS = ["transaction_id", "user_id", "merchant_id", "merchant_category", "timestamp",
           "amount", "transaction_type", "upi_app", "device_id", "device_is_new_for_user",
           "device_distinct_users_seen_so_far", "location", "location_mismatch",
           "account_created_date", "is_fraud", "fraud_scenario"]
df = df[COLUMNS]

assert len(df) == N_ROWS
assert (df.timestamp >= pd.to_datetime(df.account_created_date)).all()
df.to_csv(OUTPUT, index=False)
print(df.shape, f"fraud rate = {df.is_fraud.mean():.2%}")
print(df.loc[df.is_fraud == 1, "fraud_scenario"].value_counts())