import os
import socket
import uuid
from datetime import datetime
from io import BytesIO

import pandas as pd
import plotly.express as px
import qrcode
import streamlit as st

from ml_engine import train_and_forecast
from rules_engine import (
    RULES_CACHE_PATH,
    TRANSACTIONS_PATH,
    build_basket_matrix,
    compute_and_cache_rules,
    get_cached_rules,
    get_top_rules,
    load_rules_cache,
    load_transactions,
    prep_pairing_hints,
    recommend_for_cart,
    recommend_for_dish,
    suggest_combos,
    validate_transactions_df,
)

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
UPLOADED_TX_PATH = "data/uploaded_transactions.csv"
ORDER_FILE = "data/customer_orders.csv"
os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)


def get_active_transactions_path():
    """Return (path, is_demo) for the active bill-level transactions dataset."""
    if os.path.exists(UPLOADED_TX_PATH):
        return UPLOADED_TX_PATH, False
    if os.path.exists(TRANSACTIONS_PATH):
        return TRANSACTIONS_PATH, True
    return "", True


def get_file_mtime(path: str) -> float:
    return os.path.getmtime(path) if path and os.path.exists(path) else 0.0


def load_menu_rules() -> pd.DataFrame:
    """Load precomputed rules from cache; populate once from active transactions if needed."""
    rules = load_rules_cache(RULES_CACHE_PATH)
    if not rules.empty:
        return rules
    tx_path, _ = get_active_transactions_path()
    if tx_path:
        try:
            return compute_and_cache_rules(tx_path, RULES_CACHE_PATH)
        except Exception:
            return pd.DataFrame()
    return pd.DataFrame()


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
        menu_df = sales[["item_name", "category", "price"]].drop_duplicates("item_name")
        price_map = dict(zip(menu_df["item_name"], menu_df["price"]))
        rules = load_menu_rules()
        st.session_state.setdefault("qr_cart", [])

        if st.session_state.get("qr_last_order"):
            st.success("🎉 Order placed successfully!")
            st.subheader(f"Main Order ID: {st.session_state['qr_last_order']}")
            st.info("Your order has been sent for preparation.")
            if st.button("Start New Order"):
                del st.session_state["qr_last_order"]
                st.rerun()

        st.subheader(f"🔥 Chef's Live Recommendations ({day} • {slot})")
        picks = forecast.head(3)
        cols = st.columns(max(1, min(len(picks), 3)))
        for i, (_, item) in enumerate(picks.iterrows()):
            with cols[i % len(cols)]:
                st.success(f"**{item['item_name']}**\n\n{item['category']}\n\n**₹{int(item['price'])}**")
                recs = recommend_for_dish(item["item_name"], rules, top_k=2)
                if recs:
                    paired_names = ", ".join(r["dish"] for r in recs)
                    st.caption(f"Goes well with: {paired_names}")

        if not rules.empty:
            combos = suggest_combos(rules, price_map=price_map, max_combos=3)
            if not combos.empty:
                st.subheader("🎁 Combo Deals")
                c_cols = st.columns(min(len(combos), 3))
                for idx, (_, combo) in enumerate(combos.iterrows()):
                    with c_cols[idx % len(c_cols)]:
                        price_line = (
                            f"~~₹{int(combo['original_price'])}~~ **₹{int(combo['combo_price'])}** (Save {combo['discount_pct']}%)"
                            if pd.notna(combo["combo_price"])
                            else f"**Save {combo['discount_pct']}%**"
                        )
                        st.warning(f"**{combo['items']}**\n\n{price_line}")

            top_pairings = get_top_rules(rules, n=4, sort_by="lift")
            if not top_pairings.empty:
                st.subheader("✨ Frequently Ordered Together")
                p_cols = st.columns(min(len(top_pairings), 2))
                for idx, (_, rule_row) in enumerate(top_pairings.iterrows()):
                    with p_cols[idx % len(p_cols)]:
                        st.caption(f"🍽️ **{rule_row['antecedents']}** + **{rule_row['consequents']}** ({rule_row['confidence']:.0%} of orders)")

        signatures = sales[sales["is_signature"].astype(bool)][["item_name", "category", "price"]].drop_duplicates("item_name")
        if not signatures.empty:
            st.subheader("👨‍🍳 House Signature Dishes")
            cols = st.columns(min(len(signatures), 3))
            for i, (_, item) in enumerate(signatures.iterrows()):
                with cols[i % 3]:
                    st.info(f"**{item['item_name']}** ⭐\n\n{item['category']} • **₹{int(item['price'])}**")

        if st.session_state["qr_cart"]:
            st.divider()
            st.subheader("🛒 Build Your Meal Cart")
            cart_items = st.session_state["qr_cart"]
            cart_total = sum(float(price_map.get(c, 0)) for c in cart_items)
            st.write(f"**Selected ({len(cart_items)}):** {', '.join(cart_items)} — **Total: ₹{int(cart_total)}**")

            upsells = recommend_for_cart(cart_items, rules, top_k=3)
            if upsells:
                st.markdown("**💡 Complete your meal with:**")
                u_cols = st.columns(len(upsells))
                for idx, upsell in enumerate(upsells):
                    dish_name = upsell["dish"]
                    dish_price = int(price_map.get(dish_name, 0))
                    label = f"+ {dish_name} (₹{dish_price})" if dish_price else f"+ {dish_name}"
                    if u_cols[idx].button(label, key=f"upsell_{dish_name}"):
                        st.session_state["qr_cart"].append(dish_name)
                        st.rerun()

            # -------- CHECKOUT SECTION --------
            st.divider()
            st.subheader("🧾 Proceed to Checkout")

            order_summary = pd.Series(cart_items).value_counts()

            with st.expander("Review Your Order", expanded=True):
                for sub_idx, (dish, quantity) in enumerate(order_summary.items(), start=1):
                    price = float(price_map.get(dish, 0))
                    st.write(f"**Sub-Order #{sub_idx}:** {dish} × {quantity} = ₹{price * quantity:.2f}")

                st.markdown(f"### Main Order Total: ₹{cart_total:.2f}")

            with st.form("checkout_form"):
                customer_name = st.text_input("Customer Name")
                customer_phone = st.text_input("Mobile Number")
                table_number = st.text_input("Table Number")

                payment = st.selectbox(
                    "Payment Method",
                    ["Pay at Counter", "UPI at Counter"]
                )

                place_order = st.form_submit_button(
                    "Proceed & Place Order",
                    type="primary",
                    use_container_width=True
                )

                if place_order:
                    if not customer_name.strip():
                        st.error("Enter customer name.")
                    elif not customer_phone.isdigit() or len(customer_phone) != 10:
                        st.error("Enter a valid 10-digit mobile number.")
                    else:
                        main_order_id = "ORD-" + uuid.uuid4().hex[:8].upper()
                        now_str = datetime.now().strftime("%Y-%m-%d %H:%M:%S")
                        records = []

                        for sub_idx, (dish, quantity) in enumerate(order_summary.items(), start=1):
                            price = float(price_map.get(dish, 0))
                            records.append({
                                "Order ID": main_order_id,
                                "Sub Order": f"{main_order_id}-{sub_idx}",
                                "Customer": customer_name,
                                "Phone": customer_phone,
                                "Table": table_number,
                                "Dish": dish,
                                "Quantity": int(quantity),
                                "Price": price,
                                "Sub Total": price * int(quantity),
                                "Order Total": float(cart_total),
                                "Payment": payment,
                                "Time": now_str,
                                "Status": "Pending"
                            })

                        new_orders = pd.DataFrame(records)
                        if os.path.exists(ORDER_FILE):
                            new_orders.to_csv(ORDER_FILE, mode="a", header=False, index=False)
                        else:
                            new_orders.to_csv(ORDER_FILE, index=False)

                        st.session_state["qr_last_order"] = main_order_id
                        st.session_state["qr_cart"] = []
                        st.rerun()

            if st.button("🗑️ Clear Cart", key="clear_qr_cart"):
                st.session_state["qr_cart"] = []
                st.rerun()

        st.subheader("📖 Full Menu")
        for category, items in menu_df.groupby("category"):
            st.markdown(f"### {category}")
            for _, item in items.iterrows():
                left, mid, right = st.columns([3, 1, 1])
                dish_name = item["item_name"]
                recs = recommend_for_dish(dish_name, rules, top_k=2) if not rules.empty else []
                if recs:
                    paired = ", ".join(r["dish"] for r in recs)
                    left.markdown(f"**{dish_name}**  \n<small>Goes well with: {paired}</small>", unsafe_allow_html=True)
                else:
                    left.write(f"**{dish_name}**")
                mid.write(f"**₹{int(item['price'])}**")
                if right.button("+ Add", key=f"add_{dish_name}"):
                    st.session_state["qr_cart"].append(dish_name)
                    st.rerun()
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
    "📷 4. Table QR Code Generator",
    "🔗 5. Combo & Pairing Insights",
    "🛎️ 6. Live Customer Orders",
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

    st.divider()
    st.subheader("🔗 Upload Bill-Level POS Transactions (Market Basket Analysis)")
    st.caption("Required columns: `order_id` (or `bill_no`), `dish` (or `item_name`), `quantity`. Optional: `date`, `day`, `time_slot`, `table_no`.")
    tx_uploaded = st.file_uploader("Upload Bill-Level POS CSV", type=["csv"], key="bill_level_csv")
    if tx_uploaded and st.button("Upload Bill Data & Re-Mine Rules"):
        try:
            tx_raw = pd.read_csv(tx_uploaded)
            is_valid, err_msg = validate_transactions_df(tx_raw)
            if not is_valid:
                st.error(err_msg)
            else:
                tx_raw.to_csv(UPLOADED_TX_PATH, index=False)
                with st.spinner("Mining association rules and updating QR menu cache..."):
                    mined = compute_and_cache_rules(UPLOADED_TX_PATH, RULES_CACHE_PATH)
                    if os.path.exists(CSV_PATH):
                        train_and_forecast(CSV_PATH, "Monday", "Morning")
                st.success(f"Uploaded {len(tx_raw)} bill line items and cached {len(mined)} association rules.")
                st.rerun()
        except Exception as e:
            st.error(f"Bill-level CSV upload failed: {e}")

    if os.path.exists(UPLOADED_TX_PATH):
        if st.button("♻️ Revert to Demo Transactions"):
            os.remove(UPLOADED_TX_PATH)
            if os.path.exists(TRANSACTIONS_PATH):
                compute_and_cache_rules(TRANSACTIONS_PATH, RULES_CACHE_PATH)
            st.rerun()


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


# -------------------- SECTION 5: COMBO & PAIRING INSIGHTS --------------------
elif page.startswith("🔗 5."):
    st.title("🔗 Combo & Pairing Insights (Market Basket Analysis)")
    tx_path, is_demo = get_active_transactions_path()

    if not tx_path:
        st.warning("No bill-level transaction file found (`data/transactions.csv`). Run `generate_demo_transactions.py` or upload a bill-level POS CSV in Section 2.")
        st.stop()

    if is_demo:
        st.info("📊 **Demo data** (`data/transactions.csv`) is currently active. Upload real POS bill-level CSVs in **Section 2** to analyze live restaurant orders.")
    else:
        st.success(f"✅ Analyzing **Live POS bill-level data** (`{tx_path}`).")

    st.sidebar.divider()
    st.sidebar.subheader("⚙️ Market Basket Controls")
    algo = st.sidebar.selectbox("Mining Algorithm", ["fpgrowth", "apriori"], format_func=lambda x: "FP-Growth" if x == "fpgrowth" else "Apriori")
    min_support = st.sidebar.slider("Min Support", min_value=0.005, max_value=0.25, value=0.02, step=0.005)
    min_confidence = st.sidebar.slider("Min Confidence", min_value=0.10, max_value=0.95, value=0.30, step=0.05)
    min_lift = st.sidebar.slider("Min Lift", min_value=1.0, max_value=5.0, value=1.2, step=0.1)
    slot_filter = st.sidebar.selectbox("Time Slot Filter", ["All", "Morning", "Afternoon", "Evening", "Night"])
    day_filter = st.sidebar.selectbox("Day Filter", ["All", "Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"])

    tx_mtime = get_file_mtime(tx_path)
    tx_df = load_transactions(tx_path)
    matrix = build_basket_matrix(tx_df, time_slot=slot_filter, day=day_filter)
    rules = get_cached_rules(
        tx_path,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        algo=algo,
        time_slot=slot_filter,
        day=day_filter,
        file_mtime=tx_mtime,
    )

    k1, k2, k3, k4 = st.columns(4)
    k1.metric("Orders Analyzed", int(len(matrix)))
    k2.metric("Unique Dishes", int(matrix.shape[1]) if not matrix.empty else 0)
    k3.metric("Rules Found", int(len(rules)))
    k4.metric("Strongest Lift", f"{rules['lift'].max():.2f}x" if not rules.empty else "—")

    if rules.empty:
        st.warning("No frequent itemsets or association rules matched your current thresholds. Try lowering **Min Support**, **Min Confidence**, or **Min Lift** in the sidebar.")
        st.stop()

    st.divider()
    st.subheader("📋 Top Association Rules")
    f1, f2 = st.columns([2, 1])
    search_dish = f1.text_input("Search rules by dish name", placeholder="e.g. Butter Naan, Filter Coffee...")
    sort_metric = f2.selectbox("Sort by", ["lift", "confidence", "support", "leverage", "conviction"])

    filtered_rules = get_top_rules(rules, n=len(rules), sort_by=sort_metric)
    if search_dish.strip():
        q = search_dish.strip().lower()
        mask = (
            filtered_rules["antecedents"].str.lower().str.contains(q, na=False)
            | filtered_rules["consequents"].str.lower().str.contains(q, na=False)
        )
        filtered_rules = filtered_rules[mask]

    if filtered_rules.empty:
        st.info("No rules matched your dish search filter.")
    else:
        for _, r in filtered_rules.head(5).iterrows():
            st.markdown(f"- {r['rule_text']}")
        display_rules = filtered_rules[["antecedents", "consequents", "support", "confidence", "lift", "leverage", "conviction"]].copy()
        st.dataframe(display_rules, use_container_width=True, hide_index=True)

    st.divider()
    st.subheader("📊 Visual Pairing Analytics")
    v1, v2 = st.columns(2)

    with v1:
        fig_scatter = px.scatter(
            rules,
            x="support",
            y="confidence",
            size="lift",
            color="lift",
            hover_data=["antecedents", "consequents", "leverage", "conviction"],
            title="Support vs Confidence (Bubble Size = Lift)",
            labels={"support": "Support", "confidence": "Confidence", "lift": "Lift"},
        )
        fig_scatter.update_layout(height=420)
        st.plotly_chart(fig_scatter, use_container_width=True)

    with v2:
        pair_rules = rules.copy()
        pair_rules["pair_label"] = pair_rules["antecedents"] + " → " + pair_rules["consequents"]
        top_bars = pair_rules.head(12).sort_values("lift", ascending=True)
        fig_bar = px.bar(
            top_bars,
            x="lift",
            y="pair_label",
            orientation="h",
            color="confidence",
            title="Strongest Dish Pairings (Top 12 by Lift)",
            labels={"lift": "Lift", "pair_label": "Rule", "confidence": "Confidence"},
        )
        fig_bar.update_layout(height=420)
        st.plotly_chart(fig_bar, use_container_width=True)

    if not matrix.empty:
        top_dishes = matrix.sum(axis=0).sort_values(ascending=False).head(15).index.tolist()
        heat_df = pd.DataFrame(1.0, index=top_dishes, columns=top_dishes)
        single_rules = rules[
            (~rules["antecedents"].str.contains(",")) & (~rules["consequents"].str.contains(","))
        ]
        for _, r in single_rules.iterrows():
            a, c = r["antecedents"], r["consequents"]
            if a in heat_df.index and c in heat_df.columns:
                heat_df.loc[a, c] = max(heat_df.loc[a, c], float(r["lift"]))

        fig_heat = px.imshow(
            heat_df,
            text_auto=".2f",
            aspect="auto",
            title="Dish-to-Dish Lift Matrix (Top 15 Dishes)",
            labels={"x": "Consequent (Also Ordered)", "y": "Antecedent (Ordered First)", "color": "Lift"},
        )
        fig_heat.update_layout(height=500)
        st.plotly_chart(fig_heat, use_container_width=True)

    st.divider()
    st.subheader("🎁 Suggested Combo Bundles")
    price_map = {}
    if os.path.exists(CSV_PATH):
        sales_ref = pd.read_csv(CSV_PATH)
        if {"item_name", "price"}.issubset(sales_ref.columns):
            price_map = dict(zip(sales_ref["item_name"], sales_ref["price"]))

    combos_df = suggest_combos(rules, price_map=price_map, min_lift=min_lift, max_combos=10)
    if combos_df.empty:
        st.info("No combo bundles met the current lift threshold.")
    else:
        st.dataframe(combos_df, use_container_width=True, hide_index=True)
        st.download_button(
            "⬇️ Download Suggested Combos (CSV)",
            combos_df.to_csv(index=False).encode("utf-8"),
            file_name="suggested_combos.csv",
            mime="text/csv",
        )

    st.divider()
    st.subheader("🍳 Kitchen Prep Pairing (Linked to Demand Forecast)")
    p1, p2 = st.columns(2)
    prep_day = p1.selectbox("Forecast Day", ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"], key="prep_pair_day")
    prep_slot = p2.selectbox("Forecast Shift", ["Morning", "Afternoon", "Evening", "Night"], key="prep_pair_slot")
    try:
        forecast_df = train_and_forecast(CSV_PATH, prep_day, prep_slot)
        shift_rules = get_cached_rules(
            tx_path,
            min_support=min_support,
            min_confidence=min_confidence,
            min_lift=min_lift,
            algo=algo,
            time_slot=prep_slot,
            day="All",
            file_mtime=tx_mtime,
        )
        hints_df = prep_pairing_hints(shift_rules if not shift_rules.empty else rules, forecast_df, top_k=8)
        if hints_df.empty:
            st.info("No direct prep pairing hints matched the forecasted dishes for this shift.")
        else:
            for _, h in hints_df.iterrows():
                st.markdown(f"- {h['hint_text']}")
    except Exception as e:
        st.warning(f"Could not link prep pairing hints to forecast: {e}")

    st.divider()
    st.subheader("🕒 Shift-Wise Pairing Segmentation (Morning / Afternoon / Evening / Night)")
    shift_tabs = st.tabs(["Morning", "Afternoon", "Evening", "Night"])
    for tab, shift_name in zip(shift_tabs, ["Morning", "Afternoon", "Evening", "Night"]):
        with tab:
            s_rules = get_cached_rules(
                tx_path,
                min_support=min_support,
                min_confidence=min_confidence,
                min_lift=min_lift,
                algo=algo,
                time_slot=shift_name,
                day="All",
                file_mtime=tx_mtime,
            )
            if s_rules.empty:
                st.caption(f"No rules found for {shift_name} at the current thresholds.")
            else:
                st.dataframe(
                    s_rules[["antecedents", "consequents", "support", "confidence", "lift"]].head(8),
                    use_container_width=True,
                    hide_index=True,
                )


# -------------------- SECTION 6: LIVE CUSTOMER ORDERS --------------------
elif page.startswith("🛎️ 6."):
    st.title("🛎️ Live Customer QR Orders")
    if not os.path.exists(ORDER_FILE):
        st.info("No customer orders placed yet via the QR menu.")
    else:
        orders_df = pd.read_csv(ORDER_FILE)
        if orders_df.empty:
            st.info("The customer order sheet is currently empty.")
        else:
            total_col = "Sub Total" if "Sub Total" in orders_df.columns else "Total"
            o1, o2, o3 = st.columns(3)
            o1.metric("Main Orders", int(orders_df["Order ID"].nunique()))
            o2.metric("Pending Sub-Items", int((orders_df["Status"] == "Pending").sum()))
            o3.metric("Total Revenue", f"₹{orders_df[total_col].sum():,.2f}")

            st.divider()
            status_filter = st.selectbox("Filter by Status", ["All", "Pending", "Preparing", "Served", "Cancelled"])
            view_df = orders_df if status_filter == "All" else orders_df[orders_df["Status"] == status_filter]

            st.subheader("📦 Grouped Main Orders & Sub-Items")
            for main_id, group in view_df.groupby("Order ID", sort=False):
                first = group.iloc[0]
                order_tot = group["Order Total"].iloc[0] if "Order Total" in group.columns else group[total_col].sum()
                with st.expander(f"Main Order: {main_id} • {first['Customer']} (Phone: {first['Phone']} • Table: {first['Table'] or 'N/A'}) — ₹{float(order_tot):.2f}"):
                    sub_cols = [c for c in ["Sub Order", "Dish", "Quantity", "Price", "Sub Total", "Payment", "Time", "Status"] if c in group.columns]
                    st.dataframe(group[sub_cols], use_container_width=True, hide_index=True)

            st.divider()
            st.subheader("📋 Full Order Sheet & Status Manager")
            edited_orders = st.data_editor(
                view_df,
                column_config={
                    "Status": st.column_config.SelectboxColumn("Status", options=["Pending", "Preparing", "Served", "Cancelled"], required=True),
                },
                disabled=[c for c in orders_df.columns if c != "Status"],
                use_container_width=True,
                hide_index=True,
            )

            col_save, col_dl, col_clear = st.columns(3)
            if col_save.button("💾 Save Order Statuses", use_container_width=True):
                orders_df.update(edited_orders)
                orders_df.to_csv(ORDER_FILE, index=False)
                st.success("Order statuses updated.")
                st.rerun()

            col_dl.download_button(
                "⬇️ Download Orders Sheet (CSV)",
                orders_df.to_csv(index=False).encode("utf-8"),
                file_name=f"customer_orders_{datetime.now().strftime('%Y%m%d_%H%M')}.csv",
                mime="text/csv",
                use_container_width=True,
            )

            if col_clear.button("🗑️ Clear All Orders", use_container_width=True):
                os.remove(ORDER_FILE)
                st.rerun()
