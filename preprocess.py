# preprocess.py
import numpy as np
import pandas as pd
import math

# Exact feature list from the training phase
FEATURE_COLS =[
    'Hour_sin', 'Hour_cos', 'Month_sin', 'Month_cos', 'DOW_sin', 'DOW_cos',
    'IsWeekend', 'Session', 'Grid_Code', 'Voltage_V',
    'Lag_1h', 'Lag_2h', 'Lag_3h', 'Lag_6h', 'Lag_12h', 'Lag_24h', 'Lag_48h', 'Lag_168h',
    'Roll_mean_3h', 'Roll_mean_6h', 'Roll_mean_12h', 'Roll_mean_24h',
    'Roll_std_3h', 'Roll_std_6h'
]

def prepare_live_features(date, time, grid_status, voltage, lags):
    """
    Transforms raw UI inputs into the exact 24-column DataFrame expected by the model.
    """
    # Time Extractions
    hour = time.hour
    month = date.month
    dow = date.weekday()  # Monday=0, Sunday=6

    # Cyclical Time Features
    hour_sin = math.sin(2 * math.pi * hour / 24)
    hour_cos = math.cos(2 * math.pi * hour / 24)
    month_sin = math.sin(2 * math.pi * month / 12)
    month_cos = math.cos(2 * math.pi * month / 12)
    dow_sin = math.sin(2 * math.pi * dow / 7)
    dow_cos = math.cos(2 * math.pi * dow / 7)

    is_weekend = 1 if dow >= 5 else 0

    # Session: 1=Night(0-5), 2=Morning(6-11), 3=Afternoon(12-17), 4=Evening(18-23)
    if 0 <= hour < 6:
        session = 1
    elif 6 <= hour < 12:
        session = 2
    elif 12 <= hour < 18:
        session = 3
    else:
        session = 4

    # Grid_Code Mapping
    # Assuming standard mapping: Normal=1, Load Shedding=2, Blackout=0
    grid_map = {"Normal": 1, "Load Shedding": 2, "Blackout": 0}
    grid_code = grid_map.get(grid_status, 1)

    # Extract specific lags
    l1 = lags.get('1h', 0)
    l2 = lags.get('2h', 0)
    l3 = lags.get('3h', 0)
    l6 = lags.get('6h', 0)
    l12 = lags.get('12h', 0)
    l24 = lags.get('24h', 0)
    l48 = lags.get('48h', 0)
    l168 = lags.get('168h', 0)

    # Approximate Rolling Statistics based on provided lag points
    arr_3h =[l1, l2, l3]
    arr_6h =[l1, l2, l3, l6]
    arr_12h =[l1, l2, l3, l6, l12]
    arr_24h =[l1, l2, l3, l6, l12, l24]

    r_mean_3h = np.mean(arr_3h) if arr_3h else 0
    r_mean_6h = np.mean(arr_6h) if arr_6h else 0
    r_mean_12h = np.mean(arr_12h) if arr_12h else 0
    r_mean_24h = np.mean(arr_24h) if arr_24h else 0

    r_std_3h = np.std(arr_3h) if arr_3h else 0
    r_std_6h = np.std(arr_6h) if arr_6h else 0

    # Construct the final feature array exactly in order
    features =[
        hour_sin, hour_cos, month_sin, month_cos, dow_sin, dow_cos,
        is_weekend, session, grid_code, voltage,
        l1, l2, l3, l6, l12, l24, l48, l168,
        r_mean_3h, r_mean_6h, r_mean_12h, r_mean_24h,
        r_std_3h, r_std_6h
    ]

    # Return as DataFrame
    return pd.DataFrame([features], columns=FEATURE_COLS)