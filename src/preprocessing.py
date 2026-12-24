import pandas as pd
import numpy as np

def convert_into_datetime_obj(data, feature):
    """Converts a feature into datetime object."""
    data[feature] = pd.to_datetime(data[feature])
    return data[feature]

def extract_features(raw):
    df = raw.copy()
    for c in ['timestamp', 'account_created_date']:
        df[c] = pd.to_datetime(df[c])
    df = df.sort_values(['user_id', 'timestamp']).reset_index(drop=True)

    df['trans_hour'] = df.timestamp.dt.hour
    df['day_of_week'] = df.timestamp.dt.dayofweek
    df['is_night_trans'] = ((df.trans_hour >= 19) | (df.trans_hour < 6)).astype(int)
    df['account_age_days'] = (df.timestamp.dt.normalize() - df.account_created_date).dt.days

    df['user_avg_amt'] = df.groupby('user_id').amount.transform(
        lambda x: x.expanding().mean().shift(1)).fillna(0)
    df['amt_to_avg_ratio'] = np.where(df.user_avg_amt > 0, df.amount / df.user_avg_amt, 1.0)
    df['is_high_amount'] = (df.amount > df.user_avg_amt * 2).astype(int)

    g = df.set_index('timestamp').groupby('user_id')['amount']
    df['user_trans_count_1h'] = g.rolling('1h', closed='left').count().fillna(0).values
    df['user_trans_count_5min'] = g.rolling('5min', closed='left').count().fillna(0).values
    df['user_trans_sum_1h'] = g.rolling('1h', closed='left').sum().fillna(0).values

    for c in ['device_is_new_for_user', 'location_mismatch']:
        df[c] = df[c].astype(int)
    df['time_since_last_min'] = (df.groupby('user_id').timestamp.diff()
                                 .dt.total_seconds() / 60).fillna(0)
    return df


def drop_columns(data):
    """Drop columns that are no longer needed for model training."""
    cols_to_drop = ['transaction_id','user_id', 'timestamp', 'account_created_date', 'merchant_id', 'device_id']
    data.drop(columns=cols_to_drop, inplace=True)
    return data
