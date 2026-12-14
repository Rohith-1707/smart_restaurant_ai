# smart_restaurant_ai

# 🍽️ DineSense AI — Smart Restaurant Kitchen Prep & QR Digital Menu System

An end-to-end **Machine Learning & Web Application** built with **Python, Streamlit, XGBoost, and K-Means Clustering** to forecast shift-wise food demand, reduce kitchen food wastage, and serve live AI-recommended digital menus via scannable table QR codes.

---
## Access  the web page using the below link 
https://tastebuds-restaurant.streamlit.app/

---

## 🚀 Core Features

* **Kitchen Prep & Wastage Control:** Forecasts exact plate demand (`XGBoost`) by Day and Time Slot (`Morning, Afternoon, Evening, Night`) and segments dishes via **K-Means Clustering** into **Cook More (Peak Demand)** vs. **Cook Lowest / On-Order (High Waste Risk)**.
* **POS CSV Upload & Auto-Retraining:** Accepts new POS billing CSV exports or manual shift entries and retrains the XGBoost model automatically.
* **Signature Dish Manager:** Allows restaurant staff to toggle and save House Signature Dishes directly to the dataset.
* **Scannable Table QR Menu (`?view=menu`):** Generates downloadable table QR codes linking customers to a clean digital menu with live Day/Time AI Recommendations, Signature Specials, **Combo Deals**, **"Frequently ordered together"** pairings, and a **"Build your meal"** cart with live upsells.
* **Association Rule Mining (Market Basket Analysis):** Uses **FP-Growth / Apriori** (`mlxtend`) on bill-level POS orders to discover dish pairings, suggest combo bundles with 5–10% discounts, link pairings to kitchen prep forecasts, and segment combos by shift.

---

## 🛠️ Tech Stack

* **Frontend & Server:** Streamlit, Plotly
* **Machine Learning:** XGBoost, Scikit-Learn (`KMeans`, `StandardScaler`), `mlxtend` (FP-Growth & Apriori), Pandas, NumPy
* **QR Generation:** `qrcode`, `Pillow`

---

## 📂 Repository Structure

```text
smart_restaurant_ai/
├── app.py                        # Streamlit Admin Dashboard & Customer QR Menu (?view=menu)
├── ml_engine.py                  # Feature engineering, XGBoost forecasting & K-Means clustering
├── rules_engine.py               # Market Basket Analysis (FP-Growth/Apriori), combos & upsells
├── generate_data.py              # Generates aggregated shift-level sales_history.csv
├── generate_demo_transactions.py # Generates synthetic bill-level transactions.csv (3,600+ orders)
├── data/
│   ├── sales_history.csv         # Aggregated shift-level POS sales dataset
│   ├── transactions.csv          # Demo bill-level POS orders (order_id, dish, quantity, ...)
│   └── rules_cache.csv           # Precomputed association rules for instant QR menu loading
├── tests/
│   └── test_rules_engine.py      # Unit tests for association rule mining & recommendations
├── requirements.txt              # Required Python packages
├── .gitignore                    # Ignores local virtual environments and cache files
└── README.md                     # Project documentation
```

---

## ⚙️ Quick Setup & Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Generate demo data (optional, if starting fresh):**
   ```bash
   python generate_data.py
   python generate_demo_transactions.py
   ```

3. **Run the web app:**
   ```bash
   streamlit run app.py
   ```

4. **Run unit tests:**
   ```bash
   pytest tests/test_rules_engine.py -v
   ```

---

## 🧾 POS Bill-Level Export Format (for Market Basket Analysis)

Because aggregated shift totals (`sales_history.csv`) do not show which dishes were ordered together on the same table bill, upload a **bill-level POS export** in **Section 2** with one row per item per order:

| Column | Required | Description | Example |
| :--- | :--- | :--- | :--- |
| `order_id` (or `bill_no`) | Yes | Unique bill / receipt identifier | `ORD-00124` |
| `dish` (or `item_name`) | Yes | Dish name | `Paneer Butter Masala` |
| `quantity` | Recommended | Plates/units ordered (defaults to `1`) | `2` |
| `date` | Optional | Order date (`YYYY-MM-DD`) | `2026-12-14` |
| `day` | Optional | Day of week | `Monday` |
| `time_slot` | Optional | Shift (`Morning`, `Afternoon`, `Evening`, `Night`) | `Night` |
| `table_no` | Optional | Table identifier | `T04` |

Until a real bill-level POS CSV is uploaded, the app uses `data/transactions.csv` and labels it clearly as **Demo data**.

---

## 📖 Understanding Support, Confidence & Lift (Plain Restaurant Language)

* **Support:** *How often does this combo show up across all bills?*  
  Example: A support of `0.15` (15%) for *Butter Naan + Paneer Butter Masala* means 15 out of every 100 orders contain both.
* **Confidence:** *When a customer orders Dish A, how often do they also order Dish B?*  
  Example: A confidence of `0.62` (62%) for *Chicken Dum Biryani → Gulab Jamun* means 62% of tables that order Biryani also order Gulab Jamun.
* **Lift:** *How much more likely are these dishes ordered together compared to pure coincidence?*  
  `Lift = 1.0` means unrelated; `Lift > 1.2` means a genuine pairing. A lift of `2.4` means customers who order Dish A are **2.4× more likely** to order Dish B.

### Tuning Thresholds
* **Too few or no rules?** Lower **Min Support** (e.g. `0.01` for large menus) or **Min Confidence** (e.g. `0.20`).
* **Too many noisy/obvious rules?** Raise **Min Lift** (e.g. `1.5+`) or **Min Confidence** (e.g. `0.45+`).
