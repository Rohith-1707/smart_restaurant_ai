"""Generate realistic synthetic bill-level POS transactions for DineSense AI.

Reads dish names and time slots from ``data/sales_history.csv`` when available
(falling back to the default TasteBuds menu) and creates ``data/transactions.csv``
with 3,600+ multi-item and single-item orders containing planted shift-wise
pairing patterns for Market Basket Analysis.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd

DEFAULT_SLOTS = ["Morning", "Afternoon", "Evening", "Night"]
DEFAULT_DISHES = [
    "Masala Dosa",
    "Idli Vada",
    "Filter Coffee",
    "South Indian Meals",
    "Chicken Dum Biryani",
    "Paneer Butter Masala",
    "Gobi Manchurian",
    "Samosa & Masala Chai",
    "Butter Naan",
    "Gulab Jamun",
]

# Planted basket templates per shift: (dishes_tuple, weight)
SHIFT_PATTERNS: Dict[str, List[Tuple[Tuple[str, ...], float]]] = {
    "Morning": [
        (("Masala Dosa", "Filter Coffee"), 0.34),
        (("Idli Vada", "Filter Coffee"), 0.24),
        (("Masala Dosa", "Idli Vada", "Filter Coffee"), 0.14),
        (("Masala Dosa",), 0.10),
        (("Idli Vada",), 0.08),
        (("Filter Coffee",), 0.10),
    ],
    "Afternoon": [
        (("Chicken Dum Biryani", "Gulab Jamun"), 0.24),
        (("South Indian Meals", "Filter Coffee"), 0.22),
        (("Paneer Butter Masala", "Butter Naan"), 0.18),
        (("Gobi Manchurian", "Chicken Dum Biryani"), 0.12),
        (("South Indian Meals",), 0.12),
        (("Chicken Dum Biryani",), 0.12),
    ],
    "Evening": [
        (("Samosa & Masala Chai", "Gobi Manchurian"), 0.28),
        (("Masala Dosa", "Filter Coffee"), 0.26),
        (("Samosa & Masala Chai", "Gulab Jamun"), 0.16),
        (("Gobi Manchurian", "Filter Coffee"), 0.10),
        (("Samosa & Masala Chai",), 0.12),
        (("Filter Coffee",), 0.08),
    ],
    "Night": [
        (("Paneer Butter Masala", "Butter Naan"), 0.28),
        (("Paneer Butter Masala", "Butter Naan", "Gulab Jamun"), 0.18),
        (("Chicken Dum Biryani", "Gobi Manchurian", "Gulab Jamun"), 0.18),
        (("Chicken Dum Biryani", "Gulab Jamun"), 0.14),
        (("Gobi Manchurian", "Paneer Butter Masala", "Butter Naan"), 0.10),
        (("Chicken Dum Biryani",), 0.12),
    ],
}


def load_menu_metadata(sales_csv: str = "data/sales_history.csv") -> Tuple[List[str], List[str]]:
    """Return available dishes and time slots from sales_history.csv if present."""
    if os.path.exists(sales_csv):
        df = pd.read_csv(sales_csv)
        dishes = sorted(df["item_name"].dropna().astype(str).unique().tolist())
        slots = [s for s in DEFAULT_SLOTS if s in set(df["time_slot"].dropna().astype(str))]
        if dishes and slots:
            return dishes, slots
    return DEFAULT_DISHES, DEFAULT_SLOTS


def generate_transactions(
    output_path: str = "data/transactions.csv",
    n_orders: int = 3600,
    seed: int = 42,
    sales_csv: str = "data/sales_history.csv",
) -> pd.DataFrame:
    """Generate synthetic bill-level POS transactions and save to CSV."""
    rng = np.random.default_rng(seed)
    dishes, slots = load_menu_metadata(sales_csv)
    dish_set = set(dishes)

    start_date = datetime.now() - timedelta(days=56)
    tables = [f"T{i:02d}" for i in range(1, 17)]
    slot_probs = np.array([0.24, 0.28, 0.22, 0.26])
    if len(slots) != 4:
        slot_probs = np.ones(len(slots)) / len(slots)

    rows = []
    for order_idx in range(1, n_orders + 1):
        day_offset = int(rng.integers(0, 56))
        order_dt = start_date + timedelta(days=day_offset)
        date_str = order_dt.strftime("%Y-%m-%d")
        day_name = order_dt.strftime("%A")
        slot = str(rng.choice(slots, p=slot_probs))
        table_no = str(rng.choice(tables))
        order_id = f"ORD-{order_idx:05d}"

        patterns = SHIFT_PATTERNS.get(slot, [])
        valid_patterns = [
            (items, w) for items, w in patterns if all(item in dish_set for item in items)
        ]

        if valid_patterns:
            weights = np.array([w for _, w in valid_patterns], dtype=float)
            weights /= weights.sum()
            chosen_idx = int(rng.choice(len(valid_patterns), p=weights))
            basket = list(valid_patterns[chosen_idx][0])
        else:
            k = int(rng.integers(1, min(4, len(dishes) + 1)))
            basket = rng.choice(dishes, size=k, replace=False).tolist()

        # Occasional organic add-on (12% chance) to avoid overly rigid rules
        if rng.random() < 0.12 and len(dishes) > len(basket):
            candidates = [d for d in dishes if d not in basket]
            if candidates:
                basket.append(str(rng.choice(candidates)))

        for dish in basket:
            qty = int(rng.choice([1, 1, 1, 2, 3], p=[0.60, 0.15, 0.10, 0.10, 0.05]))
            rows.append(
                {
                    "order_id": order_id,
                    "date": date_str,
                    "day": day_name,
                    "time_slot": slot,
                    "dish": dish,
                    "quantity": qty,
                    "table_no": table_no,
                }
            )

    tx_df = pd.DataFrame(rows)
    os.makedirs(os.path.dirname(output_path) or ".", exist_ok=True)
    tx_df.to_csv(output_path, index=False)
    return tx_df


if __name__ == "__main__":
    df = generate_transactions()
    n_orders = df["order_id"].nunique()
    print(f"Generated data/transactions.csv: {len(df)} line items across {n_orders} orders.")
