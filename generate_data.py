import os
import pandas as pd
import numpy as np
from datetime import datetime, timedelta

os.makedirs("data", exist_ok=True)
os.makedirs("models", exist_ok=True)

slots = ['Morning', 'Afternoon', 'Evening', 'Night']
# (Item Name, Category, Price in INR, Is_Signature)
menu = [
    ('Masala Dosa', 'South Indian Tiffin', 85, True),
    ('Idli Vada', 'South Indian Tiffin', 60, False),
    ('Filter Coffee', 'Beverages', 35, True),
    ('South Indian Meals', 'Main Course', 150, False),
    ('Chicken Dum Biryani', 'Main Course', 250, True),
    ('Paneer Butter Masala', 'Main Course', 220, False),
    ('Gobi Manchurian', 'Starters & Snacks', 130, False),
    ('Samosa & Masala Chai', 'Starters & Snacks', 55, False),
    ('Butter Naan', 'Breads', 45, False),
    ('Gulab Jamun', 'Desserts', 65, True)
]

np.random.seed(42)
records = []
start_date = datetime.now() - timedelta(days=56)

for day_offset in range(56):
    current_date = start_date + timedelta(days=day_offset)
    day_name = current_date.strftime('%A')
    date_str = current_date.strftime('%Y-%m-%d')
    is_weekend = 1 if day_name in ['Saturday', 'Sunday'] else 0

    for slot in slots:
        for item, cat, price, is_sig in menu:
            base = 8
            if slot == 'Morning' and item in ['Masala Dosa', 'Idli Vada', 'Filter Coffee']:
                base = 50 if day_name != 'Monday' else 68
            elif slot == 'Afternoon' and item in ['South Indian Meals', 'Chicken Dum Biryani']:
                base = 55 if not is_weekend else 80
            elif slot == 'Evening' and item in ['Samosa & Masala Chai', 'Gobi Manchurian', 'Filter Coffee']:
                base = 45
            elif slot == 'Night' and item in ['Chicken Dum Biryani', 'Paneer Butter Masala', 'Butter Naan', 'Gulab Jamun']:
                base = 60 if is_weekend else 40
            else:
                base = np.random.randint(1, 6)  # Lowest demand items for this shift

            qty = max(0, int(np.random.normal(base, base * 0.15)))
            records.append([date_str, day_name, slot, item, cat, price, qty, is_sig, 'POS_System'])

cols = ['date', 'day_of_week', 'time_slot', 'item_name', 'category', 'price', 'quantity_sold', 'is_signature', 'source']
df = pd.DataFrame(records, columns=cols)
df.to_csv("data/sales_history.csv", index=False)
print("Generated data/sales_history.csv with", len(df), "records!")
