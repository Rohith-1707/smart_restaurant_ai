import os
import socket
from io import BytesIO
import streamlit as st
import pandas as pd
import plotly.express as px
import qrcode
from ml_engine import train_and_forecast

# Page Config & Clean Webpage Styling
st.set_page_config(page_title="TasteBuds • Restaurant", page_icon="🍽️", layout="wide")
st.markdown("""
    <style>
    #MainMenu {visibility: hidden;}
    footer {visibility: hidden;}
    .stDeployButton {display: none;}
    [data-testid="stToolbarActions"] {display: none;}  <-- NEW LINE
    .block-container {
        padding-top: 1.5rem;
        padding-bottom: 1.5rem;
    }
    </style>
""", unsafe_allow_html=True)


CSV_PATH = "data/uploaded_sales.csv"
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

# ==========================================
# VIEW 1: CUSTOMER QR DIGITAL MENU (?view=menu)
# ==========================================
if st.query_params.get("view") == "menu":
    st.markdown("<style>section[data-testid='stSidebar'] {display: none;}</style>", unsafe_allow_html=True)
    st.markdown("<h1 style='text-align: center;'>🍽️ TasteBuds Royal Kitchen</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Live AI-Curated Digital Menu • Freshly Prepared to Order</p>", unsafe_allow_html=True)
    st.divider()

    if not os.path.exists(CSV_PATH):
        st.info("👨‍🍳 Our kitchen is currently updating today's live menu. Please check back in a moment!")
        st.stop()

    col_d, col_t = st.columns(2)
    with col_d:
        cust_day = st.selectbox("Select Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    with col_t:
        cust_slot = st.selectbox("Select Dining Time", ["Morning", "Afternoon", "Evening", "Night"])

    forecast_df = train_and_forecast(CSV_PATH, cust_day, cust_slot)
    raw_df = pd.read_csv(CSV_PATH)

    st.subheader(f"🔥 Chef's Live Recommendations ({cust_day} • {cust_slot})")
    top_picks = forecast_df.head(3)
    rec_cols = st.columns(3)
    for idx, (_, row) in enumerate(top_picks.iterrows()):
        with rec_cols[idx]:
            st.success(f"**{row['item_name']}**\n\nCategory: {row['category']}\n\n**₹{int(row['price'])}** • *Most Ordered Now*")

    st.divider()

    sig_df = raw_df[raw_df['is_signature'] == True][['item_name', 'category', 'price']].drop_duplicates(subset=['item_name'])
    if not sig_df.empty:
        st.subheader("👨‍🍳 House Signature & Specialty Dishes")
        sig_cols = st.columns(min(len(sig_df), 3))
        for idx, (_, row) in enumerate(sig_df.iterrows()):
            with sig_cols[idx % 3]:
                st.info(f"**{row['item_name']}** ⭐\n\n{row['category']} • **₹{int(row['price'])}**")
        st.divider()

    st.subheader("📖 Full Menu")
    full_menu = raw_df[['item_name', 'category', 'price']].drop_duplicates(subset=['item_name'])
    for cat, group in full_menu.groupby('category'):
        st.markdown(f"### {cat}")
        for _, item in group.iterrows():
            c1, c2 = st.columns([4, 1])
            c1.write(f"**{item['item_name']}**")
            c2.write(f"**₹{int(item['price'])}**")

    st.stop()

# ==========================================
# VIEW 2: UPLOAD SCREEN WHEN NO CSV EXISTS YET
# ==========================================
if not os.path.exists(CSV_PATH):
    st.title("🍽️TasteBuds  — Restaurant Kitchen & QR Menu Platform")
    st.info("📤 Upload your restaurant's POS Sales CSV file below to train the XGBoost & K-Means models and launch your dashboard.")

    uploaded_init = st.file_uploader("Upload POS Sales CSV", type=["csv"])
    if uploaded_init is not None:
        df_init = pd.read_csv(uploaded_init)
        if 'is_signature' not in df_init.columns:
            df_init['is_signature'] = False
        df_init.to_csv(CSV_PATH, index=False)
        st.rerun()
    st.stop()

# ==========================================
# VIEW 3: FULL RESTAURANT ADMIN DASHBOARD
# ==========================================
st.sidebar.title("👨‍🍳 TasteBuds")

page = st.sidebar.radio(
    "Navigate Section",
    [
        "🍳 1. Kitchen Prep & Waste Dashboard",
        "🧾 2. POS Upload & Auto-Train XGBoost",
        "👨‍🍳 3. Menu & Signature Dish Manager",
        "📷 4. Table QR Code Generator"
    ]
)

st.sidebar.divider()
if st.sidebar.button("🗑️ Upload New / Reset CSV"):
    if os.path.exists(CSV_PATH):
        os.remove(CSV_PATH)
    st.rerun()

# --- SECTION 1: KITCHEN PREP & WASTE DASHBOARD ---
if page == "🍳 1. Kitchen Prep & Waste Dashboard":
    st.title("🍳 Smart Kitchen Prep & Food Wastage Control")

    c1, c2 = st.columns(2)
    with c1:
        sel_day = st.selectbox("Select Target Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    with c2:
        sel_slot = st.selectbox("Select Shift / Time Slot", ["Morning", "Afternoon", "Evening", "Night"])

        forecast_df = train_and_forecast(CSV_PATH, sel_day, sel_slot)

    # Auto-detect the K-Means action column name from ml_engine.py
    known_cols = {'item_name', 'category', 'price', 'avg_qty', 'predicted_qty', 'cluster', 'day_of_week', 'time_slot'}
    action_col = 'prep_action' if 'prep_action' in forecast_df.columns else next((c for c in forecast_df.columns if c not in known_cols), forecast_df.columns[-1])

    m1, m2, m3 = st.columns(3)
    m1.metric("Total Expected Plates", int(forecast_df['predicted_qty'].sum()))
    m2.metric("High-Demand Dishes (Cook More)", int((forecast_df[action_col].astype(str).str.contains("Cook More", case=False)).sum()))
    m3.metric("High Waste Risk (Cook Lowest)", int((forecast_df[action_col].astype(str).str.contains("Lowest|On-Order|Reduce", case=False)).sum()))

    st.divider()

    st.subheader(f"Smart Kitchen Prep Plan: Expected Plates vs. Usual Sales ({sel_day} - {sel_slot})")
    chart_df = forecast_df.rename(columns={
        'predicted_qty': 'Target Prep (AI Forecast)',
        'avg_qty': 'Usual Past Average'
    })
    fig = px.bar(
        chart_df,
        x='item_name',
        y=['Target Prep (AI Forecast)', 'Usual Past Average'],
        barmode='group',
        labels={'value': 'Plates', 'item_name': 'Dish Name', 'variable': 'Legend'},
        color_discrete_sequence=['#00CC96', '#636EFA']
    )
    fig.update_layout(
        xaxis_tickangle=-45,
        width=max(900, len(chart_df) * 45),
        height=480
    )
    st.plotly_chart(fig, use_container_width=False)

    st.subheader("📋 Shift Kitchen Preparation Sheet")
    display_df = forecast_df[['item_name', 'category', 'price', 'avg_qty', 'predicted_qty', action_col]].rename(columns={
        'item_name': 'Dish Name',
        'category': 'Category',
        'price': 'Price (₹)',
        'avg_qty': 'Usual Avg',
        'predicted_qty': 'Target Prep',
        action_col: 'Kitchen Action'
    })
    st.dataframe(display_df, use_container_width=True, hide_index=True)

    st.title("🧾 POS Billing Upload & Live AI Retraining")
    st.write("Append new daily/weekly POS sales or log a shift manually to retrain the XGBoost model.")

    uploaded_file = st.file_uploader("Upload Additional POS Sales CSV", type=["csv"])
    if uploaded_file is not None:
        new_df = pd.read_csv(uploaded_file)
        if 'is_signature' not in new_df.columns:
            new_df['is_signature'] = False
        old_df = pd.read_csv(CSV_PATH)
        combined_df = pd.concat([old_df, new_df], ignore_index=True)
        combined_df.to_csv(CSV_PATH, index=False)
        with st.spinner("Retraining XGBoost & K-Means models..."):
            train_and_forecast(CSV_PATH, "Monday", "Morning")
        st.success(f"✅ Appended {len(new_df)} records and retrained the AI model!")

    st.divider()
    st.subheader("✍️ Quick Manual Shift Entry")
    raw_df = pd.read_csv(CSV_PATH)
    with st.form("manual_entry"):
        mc1, mc2, mc3 = st.columns(3)
        m_date = mc1.date_input("Date")
        m_day = mc2.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
        m_slot = mc3.selectbox("Time Slot", ["Morning", "Afternoon", "Evening", "Night"])

        mc4, mc5, mc6 = st.columns(3)
        m_item = mc4.selectbox("Dish Name", sorted(raw_df['item_name'].unique()))
        item_info = raw_df[raw_df['item_name'] == m_item].iloc[0]
        m_qty = mc5.number_input("Plates Sold", min_value=1, max_value=500, value=25)
        mc6.text_input("Category", value=item_info['category'], disabled=True)

        if st.form_submit_button("Save Entry & Retrain AI"):
            new_row = pd.DataFrame([{
                'date': str(m_date),
                'day_of_week': m_day,
                'time_slot': m_slot,
                'item_name': m_item,
                'category': item_info['category'],
                'price': item_info['price'],
                'quantity_sold': m_qty,
                'is_signature': item_info['is_signature']
            }])
            pd.concat([raw_df, new_row], ignore_index=True).to_csv(CSV_PATH, index=False)
            train_and_forecast(CSV_PATH, m_day, m_slot)
            st.success("✅ Shift record saved and XGBoost model updated!")

# --- SECTION 3: MENU & SIGNATURE DISH MANAGER ---
elif page == "👨‍🍳 3. Menu & Signature Dish Manager":
    st.title("👨‍🍳 Menu & House Signature Dish Manager")
    st.write("Select which dishes should be highlighted as **House Signature Specials** on the Customer QR Menu.")

    raw_df = pd.read_csv(CSV_PATH)
    menu_items = raw_df[['item_name', 'category', 'price', 'is_signature']].drop_duplicates(subset=['item_name']).reset_index(drop=True)

    edited_menu = st.data_editor(
        menu_items,
        column_config={
            "item_name": st.column_config.TextColumn("Dish Name", disabled=True),
            "category": st.column_config.TextColumn("Category", disabled=True),
            "price": st.column_config.NumberColumn("Price (₹)", format="₹%d"),
            "is_signature": st.column_config.CheckboxColumn("House Signature Dish ⭐")
        },
        use_container_width=True,
        hide_index=True
    )

    if st.button("💾 Save Menu & Signature Updates"):
        sig_map = dict(zip(edited_menu['item_name'], edited_menu['is_signature']))
        price_map = dict(zip(edited_menu['item_name'], edited_menu['price']))
        raw_df['is_signature'] = raw_df['item_name'].map(sig_map)
        raw_df['price'] = raw_df['item_name'].map(price_map)
        raw_df.to_csv(CSV_PATH, index=False)
        st.success("✅ Menu & Signature Dishes updated! Changes are live on the Customer QR Menu.")

# --- SECTION 4: TABLE QR CODE GENERATOR ---
elif page == "📷 4. Table QR Code Generator":
    st.title("📷 Table QR Code Generator")
    st.write("Print and place this QR code on restaurant tables so customers can view live AI dish recommendations.")

    host = st.context.headers.get("Host", "")
    if host and "localhost" not in host and "127.0.0.1" not in host:
        default_url = f"https://{host}/?view=menu"
    else:
        default_url = f"http://{get_local_ip()}:8501/?view=menu"

    menu_url = st.text_input(
        "Live Customer Digital Menu URL:",
        value=default_url
    )

    qr = qrcode.QRCode(version=1, box_size=10, border=4)
    qr.add_data(menu_url)
    qr.make(fit=True)
    img = qr.make_image(fill_color="black", back_color="white")

    buf = BytesIO()
    img.save(buf, format="PNG")
    byte_im = buf.getvalue()

    col_q1, col_q2 = st.columns([1, 2])
    with col_q1:
        st.image(byte_im, caption="Scan to Open Live Digital Menu", width=260)
        st.download_button("⬇️ Download QR Code (PNG)", data=byte_im, file_name="table_qr_menu.png", mime="image/png")
    with col_q2:
        st.success(f"**Working Customer Menu Link:**\n\n[{menu_url}]({menu_url})")
        st.info("Scan the QR code with your phone camera or click the link above to open the live customer menu.")
