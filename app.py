import streamlit as st
import pandas as pd
import plotly.express as px
import qrcode
from io import BytesIO
from datetime import datetime
import socket
from ml_engine import train_and_forecast

CSV_PATH = "data/sales_history_2.csv"
st.set_page_config(page_title="Rohith AI", page_icon="🍽️", layout="wide")

def get_current_slot():
    hour = datetime.now().hour
    if 5 <= hour < 12:
        return "Morning"
    elif 12 <= hour < 16:
        return "Afternoon"
    elif 16 <= hour < 20:
        return "Evening"
    else:
        return "Night"

def get_local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"

# Check if opened via QR code (?view=menu)
query_params = st.query_params
is_customer_menu = query_params.get("view") == "menu"

# ==============================================================================
# VIEW 1: CUSTOMER DIGITAL MENU (OPENS WHEN QR CODE IS SCANNED)
# ==============================================================================
if is_customer_menu:
    st.markdown("<h1 style='text-align: center;'>🍽️ The Royal Spice Kitchen</h1>", unsafe_allow_html=True)
    st.markdown("<p style='text-align: center; color: gray;'>Smart Digital Menu • Powered by Live Kitchen AI</p>", unsafe_allow_html=True)
    st.divider()

    days_list = ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday']
    slots_list = ['Morning', 'Afternoon', 'Evening', 'Night']
    live_day = datetime.now().strftime('%A')
    live_slot = get_current_slot()

    with st.expander("🕒 Preview Menu at a Different Day/Time (For Testing)"):
        c1, c2 = st.columns(2)
        live_day = c1.selectbox("Day", days_list, index=days_list.index(live_day))
        live_slot = c2.selectbox("Time Slot", slots_list, index=slots_list.index(live_slot))

    menu_df = train_and_forecast(CSV_PATH, live_day, live_slot)

    # SECTION A: AI RECOMMENDED FOR CURRENT DAY & TIME
    st.subheader(f"🔥 Chef's Live Recommendations for {live_day} {live_slot}")
    st.caption("Most loved dishes right now based on time & day trends")
    top_recs = menu_df.head(3)
    rec_cols = st.columns(3)
    for idx, (_, row) in enumerate(top_recs.iterrows()):
        with rec_cols[idx]:
            st.success(f"**#{idx+1} {row['item_name']}**\n\n₹{row['price']} • *{row['category']}*")

    st.divider()

    # SECTION B: SIGNATURE & SPECIALTY DISHES
    st.subheader("👨‍🍳 House Signature & Specialty Dishes")
    sig_df = menu_df[menu_df['is_signature'] == True]
    if not sig_df.empty:
        sig_cols = st.columns(min(len(sig_df), 4))
        for idx, (_, row) in enumerate(sig_df.iterrows()):
            with sig_cols[idx % 4]:
                st.warning(f"**👑 {row['item_name']}**\n\n₹{row['price']} • *{row['category']}*")
    else:
        st.write("Ask our server for today's chef specials!")

    st.divider()

    # SECTION C: COMPLETE MENU BY CATEGORY
    st.subheader("📖 Complete Restaurant Menu")
    for category, group in menu_df.groupby('category'):
        st.markdown(f"### {category}")
        for _, item in group.iterrows():
            badge = " 👨‍🍳 Signature" if item['is_signature'] else ""
            col_name, col_price = st.columns([4, 1])
            col_name.write(f"**{item['item_name']}**{badge}")
            col_price.write(f"**₹{item['price']}**")
        st.markdown("---")

# ==============================================================================
# VIEW 2: RESTAURANT OWNER & KITCHEN MANAGEMENT PORTAL (ADMIN ONLY)
# ==============================================================================
else:
    st.sidebar.title("👨‍🍳 Rohith Restaurant")
    st.sidebar.caption("Restaurant Operations & Waste Control")
    page = st.sidebar.radio(
        "Navigate Section",
        [
            "🍳 1. Kitchen Prep & Waste Dashboard",
            "🧾 2. POS Upload & Auto-Train XGBoost",
            "👨‍🍳 3. Menu & Signature Dish Manager",
            "🔗 4. Table QR Code Generator"
        ]
    )

    # --- SECTION 1: CLASSIFIED DASHBOARD ---
    if page == "🍳 1. Kitchen Prep & Waste Dashboard":
        st.title("📊 Kitchen Prep & Food Wastage Control Dashboard")
        
        c1, c2 = st.columns(2)
        sel_day = c1.selectbox("Select Target Day", ['Monday', 'Tuesday', 'Wednesday', 'Thursday', 'Friday', 'Saturday', 'Sunday'])
        sel_slot = c2.selectbox("Select Shift / Time Slot", ['Morning', 'Afternoon', 'Evening', 'Night'])

        forecast_df = train_and_forecast(CSV_PATH, sel_day, sel_slot)

        cook_more = forecast_df[forecast_df['kitchen_action'].str.contains("Cook More")]
        cook_lowest = forecast_df[forecast_df['kitchen_action'].str.contains("Cook Lowest")]

        # KPI Metrics Row
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("Total Plates to Prep", f"{forecast_df['predicted_qty'].sum()} Plates")
        m2.metric("🟢 Cook More (Peak Items)", f"{len(cook_more)} Dishes")
        m3.metric("🔴 Cook Lowest (Waste Risk)", f"{len(cook_lowest)} Dishes")
        m4.metric("Top Dish This Shift", cook_more.iloc[0]['item_name'] if not cook_more.empty else "N/A")

        st.divider()

        # Classified Action Columns: Cook More vs Cook Lowest
        col_high, col_low = st.columns(2)
        with col_high:
            st.subheader("🟢 Cook More (Highest Demand)")
            st.caption("Prepare bulk batches before shift starts")
            st.dataframe(cook_more[['item_name', 'predicted_qty', 'avg_qty']], use_container_width=True, hide_index=True)

        with col_low:
            st.subheader("🔴 Cook Lowest / On-Order (Prevent Waste)")
            st.caption("Do NOT pre-cook in bulk; prepare only when ordered")
            st.dataframe(cook_lowest[['item_name', 'predicted_qty', 'avg_qty']], use_container_width=True, hide_index=True)

        # Interactive Plotly Chart
        st.subheader(f"📈 Shift Demand Pulse: Today's Target vs. Past Average ({sel_day} - {sel_slot})")
        fig = px.bar(
            forecast_df,
            x='item_name',
            y=['predicted_qty', 'avg_qty'],
            barmode='group',
            labels={'value': 'Plates', 'item_name': 'Dish Name', 'variable': 'Metric'},
            color_discrete_sequence=['#00CC96', '#636EFA']
        )
        st.plotly_chart(fig, use_container_width=True)

        # Full Classified Table
        st.subheader("📋 Complete Shift Prep Classification Table")
        st.dataframe(
            forecast_df[['item_name', 'category', 'price', 'avg_qty', 'predicted_qty', 'kitchen_action']],
            use_container_width=True,
            hide_index=True
        )

    # --- SECTION 2: POS CSV UPLOAD & AUTO-TRAINING ---
    elif page == "🧾 2. POS Upload & Auto-Train XGBoost":
        st.title("🧾 POS Billing Sync & XGBoost Model Retraining")
        
        col1, col2 = st.columns(2)
        with col1:
            st.subheader("Upload POS Billing CSV")
            st.info("Required columns: `date`, `day_of_week`, `time_slot`, `item_name`, `price`, `quantity_sold`")
            uploaded = st.file_uploader("Drop POS Export CSV here", type=["csv"])
            if uploaded is not None:
                new_df = pd.read_csv(uploaded)
                new_df['source'] = 'POS_Upload'
                existing = pd.read_csv(CSV_PATH)
                combined = pd.concat([existing, new_df], ignore_index=True)
                combined.to_csv(CSV_PATH, index=False)
                
                with st.spinner("Retraining XGBoost Regressor & K-Means models on new POS data..."):
                    train_and_forecast(CSV_PATH, "Monday", "Morning")
                st.success(f"✅ Uploaded {len(new_df)} billing rows and retrained XGBoost model (`models/xgb_restaurant_model.json`)!")

        with col2:
            st.subheader("Manual Shift Entry (No POS System)")
            with st.form("manual_form"):
                d_date = st.date_input("Date", datetime.today())
                d_slot = st.selectbox("Time Slot", ["Morning", "Afternoon", "Evening", "Night"])
                d_item = st.text_input("Dish Name", "Masala Dosa")
                d_cat = st.selectbox("Category", ["South Indian Tiffin", "Main Course", "Starters & Snacks", "Breads", "Beverages", "Desserts"])
                d_price = st.number_input("Price (₹)", min_value=5, value=85)
                d_qty = st.number_input("Quantity Sold", min_value=0, value=30)
                d_sig = st.checkbox("Mark as Signature / Specialty Dish")
                if st.form_submit_button("Save & Retrain Model"):
                    row = pd.DataFrame([[
                        d_date.strftime('%Y-%m-%d'), d_date.strftime('%A'), d_slot, d_item, d_cat, d_price, d_qty, d_sig, 'Manual_Entry'
                    ]], columns=['date', 'day_of_week', 'time_slot', 'item_name', 'category', 'price', 'quantity_sold', 'is_signature', 'source'])
                    existing = pd.read_csv(CSV_PATH)
                    pd.concat([existing, row], ignore_index=True).to_csv(CSV_PATH, index=False)
                    train_and_forecast(CSV_PATH, d_date.strftime('%A'), d_slot)
                    st.success(f"✅ Saved {d_qty}x {d_item} and updated XGBoost model!")

        # --- SECTION 3: SIGNATURE DISH MANAGER ---
    elif page == "👨‍🍳 3. Menu & Signature Dish Manager":
        st.title("👨‍🍳 Signature & Specialty Dish Manager")
        st.caption("Select which items appear in the 'House Signature & Specialty' section on the Customer QR Menu.")

        df = pd.read_csv(CSV_PATH)
        unique_items = df[['item_name', 'category', 'price', 'is_signature']].drop_duplicates(subset=['item_name'], keep='last')

        edited_df = st.data_editor(
            unique_items,
            column_config={"is_signature": st.column_config.CheckboxColumn("Signature Dish 👨‍🍳")},
            disabled=["item_name", "category", "price"],
            hide_index=True,
            use_container_width=True
        )
        if st.button("Save Signature Dishes"):
            sig_map = dict(zip(edited_df['item_name'], edited_df['is_signature']))
            df['is_signature'] = df['item_name'].map(sig_map)
            df.to_csv(CSV_PATH, index=False)
            st.success("✅ Updated Signature Dishes! The QR Customer Menu will reflect this immediately.")

    # --- SECTION 4: QR CODE GENERATOR ---
    elif page == "🔗 4. Table QR Code Generator":
        st.title("🔗 Table QR Code for Customer Digital Menu")
        st.write("Print and place this QR code on restaurant tables. Scanning it opens only the Customer Digital Menu with live Day/Time AI Recommendations and Signature Dishes.")

        local_ip = get_local_ip()
        menu_url = f"http://{local_ip}:8501/?view=menu"
        localhost_url = "http://localhost:8501/?view=menu"

        qr = qrcode.QRCode(version=1, box_size=10, border=4)
        qr.add_data(menu_url)
        qr.make(fit=True)
        img = qr.make_image(fill_color="black", back_color="white")
        buf = BytesIO()
        img.save(buf, format="PNG")

        c1, c2 = st.columns([1, 2])
        with c1:
            st.image(buf.getvalue(), caption="Scan with Phone Camera (Same Wi-Fi)", width=260)
            st.download_button("⬇️ Download QR Code PNG", data=buf.getvalue(), file_name="restaurant_menu_qr.png", mime="image/png")
        with c2:
            st.subheader("How to Test Right Now:")
            st.markdown(f"1. **On your PC Browser:** Click here to open the live QR Menu view → [**Open Customer QR Menu**]({localhost_url})")
            st.markdown(f"2. **On your Mobile Phone:** Connect your phone to the **same Wi-Fi** as your laptop and scan the QR code on the left (`{menu_url}`).")
            st.markdown("3. Notice that customers **cannot** see your Kitchen Prep, Food Waste, or POS Upload sections!")
