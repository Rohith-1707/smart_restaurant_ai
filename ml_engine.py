import os
import streamlit as st
import pandas as pd
import numpy as np
import xgboost as xgb
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

@st.cache_data(show_spinner=False)
def train_and_forecast(csv_path, target_day, target_slot):
    # 1. Load & Clean POS Data
    df = pd.read_csv(csv_path).dropna(subset=['date', 'day_of_week', 'time_slot', 'item_name', 'quantity_sold'])
    df['date'] = pd.to_datetime(df['date'])
    df = df.sort_values(['item_name', 'day_of_week', 'time_slot', 'date'])

    # 2. Time-Series Lag Feature Engineering
    df['lag_1_wk'] = df.groupby(['item_name', 'day_of_week', 'time_slot'])['quantity_sold'].shift(1)
    df['rolling_3_wk'] = df.groupby(['item_name', 'day_of_week', 'time_slot'])['quantity_sold'].transform(
        lambda s: s.rolling(3, min_periods=1).mean().shift(1)
    )
    df['lag_1_wk'] = df['lag_1_wk'].fillna(df['quantity_sold'])
    df['rolling_3_wk'] = df['rolling_3_wk'].fillna(df['quantity_sold'])

    # 3. Supervised Learning: Train XGBoost Regressor
    cat_cols = ['day_of_week', 'time_slot', 'item_name']
    for col in cat_cols:
        df[col] = df[col].astype('category')

    features = ['day_of_week', 'time_slot', 'item_name', 'price', 'lag_1_wk', 'rolling_3_wk']
    model = xgb.XGBRegressor(
        n_estimators=120,
        learning_rate=0.08,
        max_depth=5,
        enable_categorical=True,
        random_state=42
    )
    model.fit(df[features], df['quantity_sold'])

    os.makedirs("models", exist_ok=True)
    model.save_model("models/xgb_restaurant_model.json")

    # 4. Predict Shift Demand for Target Day & Time Slot
    menu_df = df[['item_name', 'category', 'price']].drop_duplicates(subset=['item_name']).copy()
    slot_hist = df[(df['day_of_week'] == target_day) & (df['time_slot'] == target_slot)]
    avg_map = slot_hist.groupby('item_name', observed=False)['quantity_sold'].mean().to_dict()
    overall_avg = df.groupby('item_name', observed=False)['quantity_sold'].mean().to_dict()

    menu_df['avg_qty'] = menu_df['item_name'].map(avg_map).fillna(menu_df['item_name'].map(overall_avg)).round(1)
    menu_df['day_of_week'] = pd.Categorical([target_day] * len(menu_df), categories=df['day_of_week'].cat.categories)
    menu_df['time_slot'] = pd.Categorical([target_slot] * len(menu_df), categories=df['time_slot'].cat.categories)
    menu_df['item_name_cat'] = pd.Categorical(menu_df['item_name'], categories=df['item_name'].cat.categories)
    menu_df['lag_1_wk'] = menu_df['avg_qty']
    menu_df['rolling_3_wk'] = menu_df['avg_qty']

    pred_df = menu_df[['day_of_week', 'time_slot', 'item_name_cat', 'price', 'lag_1_wk', 'rolling_3_wk']].rename(
        columns={'item_name_cat': 'item_name'}
    )
    menu_df['predicted_qty'] = np.maximum(1, np.round(model.predict(pred_df))).astype(int)

    # 5. Unsupervised Learning: K-Means Clustering for Kitchen Prep Tiers
    n_clusters = min(3, len(menu_df))
    if n_clusters >= 2:
        scaler = StandardScaler()
        scaled_feats = scaler.fit_transform(menu_df[['predicted_qty', 'avg_qty']])
        kmeans = KMeans(n_clusters=n_clusters, random_state=42, n_init=10)
        menu_df['cluster'] = kmeans.fit_predict(scaled_feats)

        cluster_order = menu_df.groupby('cluster')['predicted_qty'].mean().sort_values(ascending=False).index.tolist()
        tier_labels = {
            cluster_order[0]: "🟢 Cook More (Peak Demand)",
            cluster_order[-1]: "🔴 Cook Lowest / On-Order (High Waste Risk)"
        }
        if len(cluster_order) == 3:
            tier_labels[cluster_order[1]] = "🟡 Standard Prep (Steady Demand)"
        menu_df['prep_action'] = menu_df['cluster'].map(tier_labels)
    else:
        menu_df['prep_action'] = "🟡 Standard Prep"

    return menu_df.sort_values('predicted_qty', ascending=False).reset_index(drop=True)
