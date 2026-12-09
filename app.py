import os
import socket
from io import BytesIO

import pandas as pd
import plotly.express as px
import qrcode
import streamlit as st

from ml_engine import train_and_forecast

# -------------------- SETUP --------------------
st.set_page_config(page_title="TasteBuds • Restaurant", page_icon="🍽️", layout="wide")

st.markdown("""
<style>
#MainMenu, footer, .stDeployButton {visibility: hidden;}
[data-testid="stToolbarActions"] {display: none;}
.block-container {padding-top: 1.5rem; padding-bottom: 1.5rem;}
</style>
""", unsafe_allow_html=True)

CSV_PATH = "data/uploaded_sales.csv"
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)


def local_ip():
    try:
        s = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
        s.connect(("8.8.8.8", 80))
        ip = s.getsockname()[0]
        s.close()
        return ip
    except Exception:
        return "localhost"


def add_signature_column(df):
    if "is_signature" not in df.columns:
        df["is_signature"] = False
    return df


# -------------------- CUSTOMER QR MENU --------------------
if st.query_params.get("view") == "menu":
    st.markdown("<style>section[data-testid='stSidebar']{display:none;}</style>", unsafe_allow_html=True)
    st.title("🍽️ TasteBuds Royal Kitchen")
    st.caption("Live AI-Curated Digital Menu • Freshly Prepared to Order")

    if not os.path.exists(CSV_PATH):
        st.info("Our kitchen is updating today's menu. Please check back soon.")
        st.stop()

    day = st.selectbox("Select Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    slot = st.selectbox("Select Dining Time", ["Morning", "Afternoon", "Evening", "Night"])

    try:
        forecast = train_and_forecast(CSV_PATH, day, slot)
        sales = pd.read_csv(CSV_PATH)

        st.subheader(f"🔥 Chef's Live Recommendations ({day} • {slot})")
        picks = forecast.head(3)
        cols = st.columns(max(1, min(len(picks), 3)))
        for i, (_, item) in enumerate(picks.iterrows()):
            with cols[i % len(cols)]:
                st.success(f"**{item['item_name']}**\n\n{item['category']}\n\n**₹{int(item['price'])}**")

        signatures = sales[sales["is_signature"].astype(bool)][["item_name", "category", "price"]].drop_duplicates("item_name")
        if not signatures.empty:
            st.subheader("👨‍🍳 House Signature Dishes")
            cols = st.columns(min(len(signatures), 3))
            for i, (_, item) in enumerate(signatures.iterrows()):
                with cols[i % 3]:
                    st.info(f"**{item['item_name']}** ⭐\n\n{item['category']} • **₹{int(item['price'])}**")

        st.subheader("📖 Full Menu")
        menu = sales[["item_name", "category", "price"]].drop_duplicates("item_name")
        for category, items in menu.groupby("category"):
            st.markdown(f"### {category}")
            for _, item in items.iterrows():
                left, right = st.columns([4, 1])
                left.write(f"**{item['item_name']}**")
                right.write(f"**₹{int(item['price'])}**")
    except Exception as e:
        st.error(f"Could not load the menu: {e}")
    st.stop()


# -------------------- FIRST CSV UPLOAD --------------------
if not os.path.exists(CSV_PATH):
    st.title("🍽️ TasteBuds — Restaurant Kitchen & QR Menu Platform")
    st.info("Upload your restaurant POS Sales CSV to start the dashboard.")
    uploaded = st.file_uploader("Upload POS Sales CSV", type=["csv"], key="initial_csv")
    if uploaded:
        try:
            add_signature_column(pd.read_csv(uploaded)).to_csv(CSV_PATH, index=False)
            st.success("CSV uploaded successfully.")
            st.rerun()
        except Exception as e:
            st.error(f"Invalid CSV: {e}")
    st.stop()


# -------------------- NAVIGATION --------------------
st.sidebar.title("👨‍🍳 TasteBuds")
page = st.sidebar.radio("Navigate Section", [
    "🍳 1. Kitchen Prep & Waste Dashboard",
    "🧾 2. POS Upload & Auto-Train XGBoost",
    "👨‍🍳 3. Menu & Signature Dish Manager",
    "📷 4. Table QR Code Generator"
])

if st.sidebar.button("🗑️ Upload New / Reset CSV"):
    os.remove(CSV_PATH)
    st.rerun()


# -------------------- SECTION 1: KITCHEN DASHBOARD --------------------
if page.startswith("🍳 1."):
    st.title("🍳 Smart Kitchen Prep & Food Wastage Control")
    c1, c2 = st.columns(2)
    day = c1.selectbox("Select Target Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
    slot = c2.selectbox("Select Shift / Time Slot", ["Morning", "Afternoon", "Evening", "Night"])

    try:
        forecast = train_and_forecast(CSV_PATH, day, slot)
        known = {"item_name", "category", "price", "avg_qty", "predicted_qty", "cluster", "day_of_week", "time_slot"}
        action = "prep_action" if "prep_action" in forecast.columns else next((c for c in forecast.columns if c not in known), None)

        if forecast.empty:
            st.warning("No forecast results were returned.")
        elif action is None:
            st.error("No kitchen-action column was returned by ml_engine.py.")
            st.dataframe(forecast, use_container_width=True)
        else:
            m1, m2, m3 = st.columns(3)
            m1.metric("Total Expected Plates", int(forecast["predicted_qty"].sum()))
            m2.metric("High-Demand Dishes", int(forecast[action].astype(str).str.contains("Cook More", case=False, na=False).sum()))
            m3.metric("High Waste Risk", int(forecast[action].astype(str).str.contains("Lowest|On-Order|Reduce", case=False, na=False).sum()))

            st.divider()
            st.subheader(f"Smart Kitchen Prep Plan ({day} - {slot})")
            chart = forecast.rename(columns={"predicted_qty": "Target Prep (AI Forecast)", "avg_qty": "Usual Past Average"})
            fig = px.bar(chart, x="item_name", y=["Target Prep (AI Forecast)", "Usual Past Average"], barmode="group",
                         labels={"value": "Plates", "item_name": "Dish Name", "variable": "Legend"})
            fig.update_layout(xaxis_tickangle=-45, height=480)
            st.plotly_chart(fig, use_container_width=True)

            st.subheader("📋 Shift Kitchen Preparation Sheet")
            display = forecast[["item_name", "category", "price", "avg_qty", "predicted_qty", action]].rename(columns={
                "item_name": "Dish Name", "category": "Category", "price": "Price (₹)",
                "avg_qty": "Usual Avg", "predicted_qty": "Target Prep", action: "Kitchen Action"
            })
            st.dataframe(display, use_container_width=True, hide_index=True)
    except Exception as e:
        st.error(f"Kitchen dashboard error: {e}")


# -------------------- SECTION 2: POS UPLOAD --------------------
elif page.startswith("🧾 2."):
    st.title("🧾 POS Billing Upload & Live AI Retraining")
    st.write("Upload additional POS sales or enter a shift manually to update the AI model.")

    uploaded = st.file_uploader("Upload Additional POS Sales CSV", type=["csv"], key="additional_csv")
    if uploaded and st.button("Append CSV & Retrain AI"):
        try:
            new_data = add_signature_column(pd.read_csv(uploaded))
            old_data = pd.read_csv(CSV_PATH)
            pd.concat([old_data, new_data], ignore_index=True).to_csv(CSV_PATH, index=False)
            with st.spinner("Retraining XGBoost & K-Means..."):
                train_and_forecast(CSV_PATH, "Monday", "Morning")
            st.success(f"Added {len(new_data)} records and retrained the model.")
            st.rerun()
        except Exception as e:
            st.error(f"CSV upload failed: {e}")

    st.divider()
    st.subheader("✍️ Quick Manual Shift Entry")
    sales = pd.read_csv(CSV_PATH)
    if sales.empty or "item_name" not in sales.columns:
        st.warning("No dish records are available for manual entry.")
    else:
        with st.form("manual_entry"):
            a, b, c = st.columns(3)
            date = a.date_input("Date")
            day = b.selectbox("Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])
            slot = c.selectbox("Time Slot", ["Morning", "Afternoon", "Evening", "Night"])
            a, b, c = st.columns(3)
            dish = a.selectbox("Dish Name", sorted(sales["item_name"].dropna().unique()))
            info = sales[sales["item_name"] == dish].iloc[0]
            qty = b.number_input("Plates Sold", min_value=1, max_value=500, value=25)
            c.text_input("Category", value=str(info["category"]), disabled=True)
            save = st.form_submit_button("Save Entry & Retrain AI")

        if save:
            try:
                row = pd.DataFrame([{
                    "date": str(date), "day_of_week": day, "time_slot": slot,
                    "item_name": dish, "category": info["category"], "price": info["price"],
                    "quantity_sold": qty, "is_signature": info.get("is_signature", False)
                }])
                pd.concat([sales, row], ignore_index=True).to_csv(CSV_PATH, index=False)
                with st.spinner("Updating AI model..."):
                    train_and_forecast(CSV_PATH, day, slot)
                st.success("Shift record saved and AI model updated.")
            except Exception as e:
                st.error(f"Manual entry failed: {e}")



# -------------------- SECTION 3: MENU MANAGER --------------------
elif page.startswith("👨‍🍳 3."):
    st.title("👨‍🍳 Menu & House Signature Dish Manager")
    sales = add_signature_column(pd.read_csv(CSV_PATH))
    items = sales[["item_name", "category", "price", "is_signature"]].drop_duplicates("item_name").reset_index(drop=True)

    edited = st.data_editor(items, column_config={
        "item_name": st.column_config.TextColumn("Dish Name", disabled=True),
        "category": st.column_config.TextColumn("Category", disabled=True),
        "price": st.column_config.NumberColumn("Price (₹)", format="₹%d"),
        "is_signature": st.column_config.CheckboxColumn("House Signature Dish ⭐")
    }, use_container_width=True, hide_index=True)

    if st.button("💾 Save Menu & Signature Updates"):
        signature_map = dict(zip(edited["item_name"], edited["is_signature"]))
        price_map = dict(zip(edited["item_name"], edited["price"]))
        sales["is_signature"] = sales["item_name"].map(signature_map)
        sales["price"] = sales["item_name"].map(price_map)
        sales.to_csv(CSV_PATH, index=False)
        st.success("Menu and signature dish updates saved.")


# -------------------- SECTION 4: QR CODE GENERATOR --------------------
elif page.startswith("📷 4."):
    st.title("📷 Table QR Code Generator")
    host = st.context.headers.get("Host", "")
    default_url = f"https://{host}/?view=menu" if host and "localhost" not in host and "127.0.0.1" not in host else f"http://{local_ip()}:8501/?view=menu"
    menu_url = st.text_input("Live Customer Digital Menu URL:", value=default_url)

    qr = qrcode.QRCode(version=1, box_size=10, border=4)
    qr.add_data(menu_url)
    qr.make(fit=True)
    image = qr.make_image(fill_color="black", back_color="white")

    buffer = BytesIO()
    image.save(buffer, format="PNG")
    qr_bytes = buffer.getvalue()

    left, right = st.columns([1, 2])
    with left:
        st.image(qr_bytes, caption="Scan to Open Live Digital Menu", width=260)
        st.download_button("⬇️ Download QR Code (PNG)", qr_bytes, "table_qr_menu.png", "image/png")
    with right:
        st.success(f"**Customer Menu Link:**\n\n[{menu_url}]({menu_url})")
        st.info("Scan the QR code with your phone camera to open the customer menu.")
