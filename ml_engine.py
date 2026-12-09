import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.cluster import KMeans
import xgboost as xgb

MODEL_PATH = "models/xgb_restaurant_model.json"

def train_and_forecast(csv_path, target_day, target_slot):
    os.makedirs("models", exist_ok=True)
    df = pd.read_csv(csv_path)

    # Clean missing or invalid labels/numbers so XGBoost never crashes
    df['quantity_sold'] = pd.to_numeric(df['quantity_sold'], errors='coerce')
    df['price'] = pd.to_numeric(df['price'], errors='coerce').fillna(0)
    df = df.dropna(subset=['quantity_sold', 'item_name', 'day_of_week', 'time_slot']).copy()
    df = df[np.isfinite(df['quantity_sold'])]

    df['date'] = pd.to_datetime(df['date'], errors='coerce')
    df = df.dropna(subset=['date']).sort_values(['item_name', 'date', 'time_slot'])

    if 'category' not in df.columns:
        df['category'] = 'General Menu'
    if 'is_signature' not in df.columns:
        df['is_signature'] = False

    # 1. Feature Engineering for XGBoost
    df['lag_1_wk'] = df.groupby(['item_name', 'day_of_week', 'time_slot'])['quantity_sold'].shift(1)
    df['rolling_3_wk'] = df.groupby(['item_name', 'day_of_week', 'time_slot'])['quantity_sold'].transform(
        lambda x: x.shift(1).rolling(3, min_periods=1).mean()
    )
    train_df = df.dropna(subset=['lag_1_wk']).copy()
    if len(train_df) == 0:
        train_df = df.fillna(0).copy()

    for col in ['day_of_week', 'time_slot', 'item_name']:
        train_df[col] = train_df[col].astype('category')

    features = ['day_of_week', 'time_slot', 'item_name', 'price', 'lag_1_wk', 'rolling_3_wk']

    # 2. Train XGBoost Model & Save Artifact
    model = xgb.XGBRegressor(
        n_estimators=120,
        learning_rate=0.08,
        max_depth=4,
        enable_categorical=True,
        random_state=42
    )
    model.fit(train_df[features], train_df['quantity_sold'])
    model.save_model(MODEL_PATH)

    # 3. Predict Demand for Target Day & Time Slot
    all_items = df.groupby('item_name').agg(
        category=('category', 'last'),
        price=('price', 'last'),
        is_signature=('is_signature', 'last')
    ).reset_index()

    slot_history = df[(df['day_of_week'] == target_day) & (df['time_slot'] == target_slot)]
    slot_avg = slot_history.groupby('item_name')['quantity_sold'].agg(
        avg_qty='mean', std_qty='std', last_qty='last'
    ).reset_index().fillna(0)

    merged = pd.merge(all_items, slot_avg, on='item_name', how='left').fillna(0)

    pred_input = pd.DataFrame({
        'day_of_week': pd.Series([target_day] * len(merged), dtype=train_df['day_of_week'].dtype),
        'time_slot': pd.Series([target_slot] * len(merged), dtype=train_df['time_slot'].dtype),
        'item_name': pd.Series(merged['item_name'], dtype=train_df['item_name'].dtype),
        'price': merged['price'],
        'lag_1_wk': merged['last_qty'],
        'rolling_3_wk': merged['avg_qty']
    })

    merged['predicted_qty'] = np.round(np.maximum(0, model.predict(pred_input))).astype(int)

    # 4. K-Means Classification: Cook More vs Cook Lowest
    if len(merged) >= 3 and merged['predicted_qty'].sum() > 0:
        scaler = StandardScaler()
        scaled = scaler.fit_transform(merged[['predicted_qty', 'avg_qty']])
        kmeans = KMeans(n_clusters=3, random_state=42, n_init=10)
        merged['cluster'] = kmeans.fit_predict(scaled)

        order = merged.groupby('cluster')['predicted_qty'].mean().sort_values().index
        action_map = {
            order[0]: '🔴 Cook Lowest / On-Order (High Waste Risk)',
            order[1]: '🟡 Standard Prep (Normal Demand)',
            order[2]: '🟢 Cook More / Bulk Prep (Peak Demand)'
        }
        merged['kitchen_action'] = merged['cluster'].map(action_map)
    else:
        merged['kitchen_action'] = '🟡 Standard Prep (Normal Demand)'

    merged['avg_qty'] = merged['avg_qty'].round(1)
    return merged.sort_values(by='predicted_qty', ascending=False)
