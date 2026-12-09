# smart_restaurant_ai

# 🍽️ DineSense AI — Smart Restaurant Kitchen Prep & QR Digital Menu System

An end-to-end **Machine Learning & Web Application** built with **Python, Streamlit, XGBoost, and K-Means Clustering** to forecast shift-wise food demand, reduce kitchen food wastage, and serve live AI-recommended digital menus via scannable table QR codes.

---

## 🚀 Core Features

* **Kitchen Prep & Wastage Control:** Forecasts exact plate demand (`XGBoost`) by Day and Time Slot (`Morning, Afternoon, Evening, Night`) and segments dishes via **K-Means Clustering** into **Cook More (Peak Demand)** vs. **Cook Lowest / On-Order (High Waste Risk)**.
* **POS CSV Upload & Auto-Retraining:** Accepts new POS billing CSV exports or manual shift entries and retrains the XGBoost model automatically.
* **Signature Dish Manager:** Allows restaurant staff to toggle and save House Signature Dishes directly to the dataset.
* **Scannable Table QR Menu (`?view=menu`):** Generates downloadable table QR codes linking customers to a clean digital menu with live Day/Time AI Recommendations and Signature Specials.

---

## 🛠️ Tech Stack

* **Frontend & Server:** Streamlit, Plotly
* **Machine Learning:** XGBoost, Scikit-Learn (`KMeans`, `StandardScaler`), Pandas, NumPy
* **QR Generation:** `qrcode`, `Pillow`

---

## 📂 Repository Structure

```text
smart_restaurant_ai/
├── app.py                   # Streamlit Admin Dashboard & Customer QR Menu (?view=menu)
├── ml_engine.py             # Feature engineering, XGBoost forecasting & K-Means clustering
├── data/
│   └── sales_history.csv    # Restaurant POS sales dataset
├── requirements.txt         # Required Python packages
├── .gitignore               # Ignores local virtual environments and cache files
└── README.md                # Project documentation
```

---

## ⚙️ Quick Setup & Run

1. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

2. **Run the web app:**
   ```bash
   streamlit run app.py
   ```

3. **Open portals:**
   * **Admin Dashboard:** `http://localhost:8501`
   * **Customer QR Menu:** `http://localhost:8501/?view=menu`

---

## 👨‍💻 Author

* **Rohith H M** — Department of Robotics and Artificial Intelligence, Bangalore Institute of Technology (BIT), Bengaluru
