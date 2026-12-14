"""Association Rule Mining (Market Basket Analysis) engine for DineSense AI.

Builds one-hot order-by-dish basket matrices from bill-level POS transactions,
mines frequent itemsets using FP-Growth or Apriori (via ``mlxtend``), and
produces menu recommendations, combo bundles, and kitchen prep pairing hints.
"""

from __future__ import annotations

import logging
import os
import re
from typing import Any, Dict, Iterable, List, Optional, Sequence, Set, Tuple

import pandas as pd
import streamlit as st
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth

logger = logging.getLogger(__name__)

RULES_CACHE_PATH = "data/rules_cache.csv"
TRANSACTIONS_PATH = "data/transactions.csv"

RULE_COLUMNS = [
    "antecedents",
    "consequents",
    "antecedent_support",
    "consequent_support",
    "support",
    "confidence",
    "lift",
    "leverage",
    "conviction",
    "rule_length",
    "rule_text",
]

COLUMN_ALIASES: Dict[str, List[str]] = {
    "order_id": ["order_id", "bill_no", "bill_id", "invoice_no", "receipt_id", "transaction_id"],
    "dish": ["dish", "item_name", "item", "menu_item", "product"],
    "quantity": ["quantity", "qty", "quantity_sold", "count"],
    "date": ["date", "order_date", "bill_date"],
    "day": ["day", "day_of_week", "weekday"],
    "time_slot": ["time_slot", "shift", "slot", "meal_period"],
    "table_no": ["table_no", "table", "table_id"],
}


def normalize_dish_name(name: Any) -> str:
    """Strip whitespace and collapse repeated internal spaces in a dish name."""
    if pd.isna(name):
        return ""
    cleaned = re.sub(r"\s+", " ", str(name).strip())
    return cleaned


def _parse_items(value: Any) -> List[str]:
    """Convert a string, frozenset, set, or sequence into a sorted list of dish names."""
    if isinstance(value, (frozenset, set, list, tuple)):
        return sorted({normalize_dish_name(v) for v in value if normalize_dish_name(v)})
    if pd.isna(value):
        return []
    text = str(value).strip()
    if not text:
        return []
    return sorted({normalize_dish_name(part) for part in text.split(",") if normalize_dish_name(part)})


def standardize_transaction_columns(df: pd.DataFrame) -> pd.DataFrame:
    """Rename common POS bill-level column aliases to the canonical schema."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["order_id", "date", "day", "time_slot", "dish", "quantity", "table_no"])

    renamed = df.copy()
    lower_map = {col.strip().lower(): col for col in renamed.columns}
    rename_dict: Dict[str, str] = {}

    for canonical, aliases in COLUMN_ALIASES.items():
        if canonical in renamed.columns:
            continue
        for alias in aliases:
            if alias in lower_map:
                rename_dict[lower_map[alias]] = canonical
                break

    if rename_dict:
        renamed = renamed.rename(columns=rename_dict)

    if "quantity" not in renamed.columns:
        renamed["quantity"] = 1
    if "day" not in renamed.columns and "date" in renamed.columns:
        parsed_dates = pd.to_datetime(renamed["date"], errors="coerce")
        renamed["day"] = parsed_dates.dt.day_name().fillna("Unknown")

    return renamed


def validate_transactions_df(df: pd.DataFrame) -> Tuple[bool, str]:
    """Validate that a DataFrame has the required bill-level transaction columns."""
    if df is None or df.empty:
        return False, "The uploaded transaction CSV is empty."

    standardized = standardize_transaction_columns(df)
    missing = [col for col in ("order_id", "dish") if col not in standardized.columns]
    if missing:
        return (
            False,
            f"Missing required bill-level column(s): {', '.join(missing)}. "
            "Expected at least `order_id` (or `bill_no`) and `dish` (or `item_name`).",
        )

    valid_rows = standardized.dropna(subset=["order_id", "dish"])
    if valid_rows.empty:
        return False, "No valid rows remain after removing missing `order_id` or `dish` values."

    return True, "OK"


def load_transactions(csv_path: str = TRANSACTIONS_PATH) -> pd.DataFrame:
    """Load and normalize a bill-level transaction CSV."""
    if not os.path.exists(csv_path):
        return pd.DataFrame(columns=["order_id", "date", "day", "time_slot", "dish", "quantity", "table_no"])
    df = pd.read_csv(csv_path)
    return standardize_transaction_columns(df)


def clean_transactions(
    df: pd.DataFrame,
    time_slot: Optional[str] = None,
    day: Optional[str] = None,
) -> pd.DataFrame:
    """Clean, normalize, deduplicate, and optionally filter transaction line items."""
    if df is None or df.empty:
        return pd.DataFrame(columns=["order_id", "dish"])

    cleaned = standardize_transaction_columns(df)
    if "order_id" not in cleaned.columns or "dish" not in cleaned.columns:
        return pd.DataFrame(columns=["order_id", "dish"])

    cleaned = cleaned.dropna(subset=["order_id", "dish"]).copy()
    cleaned["order_id"] = cleaned["order_id"].astype(str).str.strip()
    cleaned["dish"] = cleaned["dish"].map(normalize_dish_name)
    cleaned = cleaned[(cleaned["order_id"] != "") & (cleaned["dish"] != "")]

    if "quantity" in cleaned.columns:
        cleaned["quantity"] = pd.to_numeric(cleaned["quantity"], errors="coerce").fillna(1)
        cleaned = cleaned[cleaned["quantity"] > 0]

    if time_slot and time_slot != "All" and "time_slot" in cleaned.columns:
        cleaned = cleaned[cleaned["time_slot"].astype(str).str.strip().str.lower() == time_slot.strip().lower()]

    if day and day != "All" and "day" in cleaned.columns:
        cleaned = cleaned[cleaned["day"].astype(str).str.strip().str.lower() == day.strip().lower()]

    if cleaned.empty:
        return cleaned

    cleaned = cleaned.drop_duplicates(subset=["order_id", "dish"])
    return cleaned.reset_index(drop=True)


def build_basket_matrix(
    df: pd.DataFrame,
    time_slot: Optional[str] = None,
    day: Optional[str] = None,
) -> pd.DataFrame:
    """Build a boolean one-hot basket matrix (orders x dishes).

    Single-item orders are retained in the matrix so support denominators reflect
    all orders in the slice, while mining functions filter multi-item baskets
    when checking whether itemset mining is viable.
    """
    cleaned = clean_transactions(df, time_slot=time_slot, day=day)
    if cleaned.empty:
        return pd.DataFrame()

    cleaned["_present"] = True
    basket = (
        cleaned.pivot_table(
            index="order_id",
            columns="dish",
            values="_present",
            aggfunc="any",
            fill_value=False,
        )
        .astype(bool)
    )
    basket.columns.name = None
    return basket


def _format_rule_text(antecedents: str, consequents: str, confidence: float, lift: float) -> str:
    """Create a human-readable summary sentence for a single association rule."""
    return (
        f"Customers who order **{antecedents}** also order **{consequents}** "
        f"(confidence {confidence:.0%}, lift {lift:.2f})"
    )


def mine_rules(
    matrix: pd.DataFrame,
    min_support: float = 0.02,
    min_confidence: float = 0.30,
    min_lift: float = 1.2,
    algo: str = "fpgrowth",
    max_len: int = 3,
) -> pd.DataFrame:
    """Mine association rules from a boolean one-hot basket matrix.

    Single-item baskets are excluded from candidate multi-item mining checks
    while keeping the full order count as the support denominator.
    """
    if matrix is None or matrix.empty or matrix.shape[1] < 2:
        return pd.DataFrame(columns=RULE_COLUMNS)

    bool_matrix = matrix.astype(bool)
    multi_item_baskets = int((bool_matrix.sum(axis=1) >= 2).sum())
    if multi_item_baskets == 0:
        logger.info("No multi-item baskets available for rule mining.")
        return pd.DataFrame(columns=RULE_COLUMNS)

    algo_key = algo.strip().lower().replace("-", "").replace("_", "")
    if algo_key == "apriori":
        frequent = apriori(
            bool_matrix,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    elif algo_key == "fpgrowth":
        frequent = fpgrowth(
            bool_matrix,
            min_support=min_support,
            use_colnames=True,
            max_len=max_len,
        )
    else:
        raise ValueError(f"Unsupported algorithm '{algo}'. Choose 'fpgrowth' or 'apriori'.")

    if frequent.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    # Ensure at least one multi-item frequent itemset exists before generating rules
    if not (frequent["itemsets"].map(len) >= 2).any():
        return pd.DataFrame(columns=RULE_COLUMNS)

    raw_rules = association_rules(
        frequent,
        num_itemsets=len(bool_matrix),
        metric="confidence",
        min_threshold=min_confidence,
    )
    if raw_rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    raw_rules = raw_rules[raw_rules["lift"] >= min_lift].copy()
    if raw_rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    raw_rules["rule_length"] = raw_rules["antecedents"].map(len) + raw_rules["consequents"].map(len)
    raw_rules = raw_rules[raw_rules["rule_length"] <= max_len].copy()
    if raw_rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)

    raw_rules["antecedents"] = raw_rules["antecedents"].map(lambda fs: ", ".join(sorted(fs)))
    raw_rules["consequents"] = raw_rules["consequents"].map(lambda fs: ", ".join(sorted(fs)))
    raw_rules = raw_rules.rename(
        columns={
            "antecedent support": "antecedent_support",
            "consequent support": "consequent_support",
        }
    )
    raw_rules["rule_text"] = [
        _format_rule_text(ant, con, conf, lft)
        for ant, con, conf, lft in zip(
            raw_rules["antecedents"],
            raw_rules["consequents"],
            raw_rules["confidence"],
            raw_rules["lift"],
        )
    ]

    result = (
        raw_rules[RULE_COLUMNS]
        .sort_values(["lift", "confidence", "support"], ascending=[False, False, False])
        .reset_index(drop=True)
    )
    return result


def get_top_rules(rules: pd.DataFrame, n: int = 20, sort_by: str = "lift") -> pd.DataFrame:
    """Return the top ``n`` rules sorted descending by ``sort_by``."""
    if rules is None or rules.empty:
        return pd.DataFrame(columns=RULE_COLUMNS)
    sort_col = sort_by if sort_by in rules.columns else "lift"
    return rules.sort_values([sort_col, "confidence", "support"], ascending=False).head(n).reset_index(drop=True)


def recommend_for_dish(
    dish: str,
    rules: pd.DataFrame,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Return 'Frequently ordered together' recommendations for a single dish."""
    target = normalize_dish_name(dish).lower()
    if not target or rules is None or rules.empty:
        return []

    best_by_dish: Dict[str, Dict[str, Any]] = {}
    for _, row in rules.iterrows():
        ant_items = _parse_items(row["antecedents"])
        con_items = _parse_items(row["consequents"])
        ant_lower = [item.lower() for item in ant_items]
        if target not in ant_lower:
            continue

        # Prefer single-item antecedent rules when scoring ties
        exact_match_bonus = 1 if len(ant_items) == 1 else 0
        lift_val = float(row["lift"])
        conf_val = float(row["confidence"])
        supp_val = float(row["support"])

        for con_item in con_items:
            if con_item.lower() == target:
                continue
            score = (exact_match_bonus, lift_val, conf_val)
            existing = best_by_dish.get(con_item)
            if existing is None or score > existing["_score"]:
                best_by_dish[con_item] = {
                    "dish": con_item,
                    "confidence": conf_val,
                    "lift": lift_val,
                    "support": supp_val,
                    "rule_text": row.get("rule_text", ""),
                    "_score": score,
                }

    ranked = sorted(best_by_dish.values(), key=lambda x: x["_score"], reverse=True)[:top_k]
    for item in ranked:
        item.pop("_score", None)
    return ranked


def recommend_for_cart(
    cart_items: Sequence[str],
    rules: pd.DataFrame,
    top_k: int = 3,
) -> List[Dict[str, Any]]:
    """Return rule-based upsell recommendations for a list of cart dishes."""
    normalized_cart = [normalize_dish_name(c) for c in cart_items if normalize_dish_name(c)]
    if not normalized_cart or rules is None or rules.empty:
        return []

    cart_lower: Set[str] = {c.lower() for c in normalized_cart}
    best_by_dish: Dict[str, Dict[str, Any]] = {}

    for _, row in rules.iterrows():
        ant_items = _parse_items(row["antecedents"])
        con_items = _parse_items(row["consequents"])
        ant_lower = {item.lower() for item in ant_items}
        if not ant_lower:
            continue

        overlap = ant_lower & cart_lower
        if not overlap:
            continue

        # Full antecedent match ranks above partial overlap
        full_match = 1 if ant_lower.issubset(cart_lower) else 0
        lift_val = float(row["lift"])
        conf_val = float(row["confidence"])
        supp_val = float(row["support"])

        for con_item in con_items:
            if con_item.lower() in cart_lower:
                continue
            score = (full_match, len(overlap), lift_val, conf_val)
            existing = best_by_dish.get(con_item)
            if existing is None or score > existing["_score"]:
                best_by_dish[con_item] = {
                    "dish": con_item,
                    "confidence": conf_val,
                    "lift": lift_val,
                    "support": supp_val,
                    "based_on": ", ".join(ant_items),
                    "_score": score,
                }

    ranked = sorted(best_by_dish.values(), key=lambda x: x["_score"], reverse=True)[:top_k]
    for item in ranked:
        item.pop("_score", None)
    return ranked


def suggest_combos(
    rules: pd.DataFrame,
    price_map: Optional[Dict[str, float]] = None,
    min_lift: float = 1.2,
    max_combos: int = 8,
) -> pd.DataFrame:
    """Turn high-lift association rules into deduplicated, named combo bundles."""
    combo_cols = [
        "combo_name",
        "items",
        "item_count",
        "support",
        "confidence",
        "lift",
        "discount_pct",
        "original_price",
        "combo_price",
        "savings",
    ]
    if rules is None or rules.empty:
        return pd.DataFrame(columns=combo_cols)

    filtered = rules[rules["lift"] >= min_lift].sort_values(
        ["lift", "confidence", "support"], ascending=False
    )
    if filtered.empty:
        return pd.DataFrame(columns=combo_cols)

    seen_sets: Set[Tuple[str, ...]] = set()
    combos: List[Dict[str, Any]] = []

    for _, row in filtered.iterrows():
        items = sorted(set(_parse_items(row["antecedents"]) + _parse_items(row["consequents"])))
        if len(items) < 2:
            continue
        key = tuple(item.lower() for item in items)
        if key in seen_sets:
            continue
        seen_sets.add(key)

        lift_val = float(row["lift"])
        conf_val = float(row["confidence"])
        supp_val = float(row["support"])

        if lift_val >= 2.0:
            discount_pct = 10
            tier = "Chef's Power Combo"
        elif lift_val >= 1.5:
            discount_pct = 8
            tier = "Popular Pairing"
        else:
            discount_pct = 5
            tier = "Smart Meal Deal"

        combo_name = f"{tier}: {' + '.join(items)}"
        orig_price = None
        combo_price = None
        savings = None
        if price_map:
            prices = [float(price_map[item]) for item in items if item in price_map]
            if len(prices) == len(items):
                orig_price = round(sum(prices), 2)
                combo_price = round(orig_price * (1.0 - discount_pct / 100.0), 2)
                savings = round(orig_price - combo_price, 2)

        combos.append(
            {
                "combo_name": combo_name,
                "items": " + ".join(items),
                "item_count": len(items),
                "support": round(supp_val, 4),
                "confidence": round(conf_val, 4),
                "lift": round(lift_val, 2),
                "discount_pct": discount_pct,
                "original_price": orig_price,
                "combo_price": combo_price,
                "savings": savings,
            }
        )
        if len(combos) >= max_combos:
            break

    return pd.DataFrame(combos, columns=combo_cols)


def prep_pairing_hints(
    rules: pd.DataFrame,
    forecast_df: pd.DataFrame,
    top_k: int = 10,
) -> pd.DataFrame:
    """Estimate expected plates of paired dishes from forecasted anchor dish demand."""
    hint_cols = [
        "source_dish",
        "source_forecast",
        "paired_dish",
        "confidence",
        "lift",
        "expected_paired_plates",
        "paired_forecast",
        "hint_text",
    ]
    if rules is None or rules.empty or forecast_df is None or forecast_df.empty:
        return pd.DataFrame(columns=hint_cols)

    if "item_name" not in forecast_df.columns or "predicted_qty" not in forecast_df.columns:
        return pd.DataFrame(columns=hint_cols)

    forecast_map: Dict[str, int] = {
        normalize_dish_name(row["item_name"]).lower(): int(row["predicted_qty"])
        for _, row in forecast_df.iterrows()
    }
    display_map: Dict[str, str] = {
        normalize_dish_name(row["item_name"]).lower(): normalize_dish_name(row["item_name"])
        for _, row in forecast_df.iterrows()
    }

    seen_pairs: Set[Tuple[str, str]] = set()
    hints: List[Dict[str, Any]] = []

    for _, row in rules.sort_values(["lift", "confidence"], ascending=False).iterrows():
        ant_items = _parse_items(row["antecedents"])
        con_items = _parse_items(row["consequents"])
        if len(ant_items) != 1 or len(con_items) != 1:
            continue

        src = ant_items[0]
        dst = con_items[0]
        src_key = src.lower()
        dst_key = dst.lower()

        if src_key not in forecast_map or (src_key, dst_key) in seen_pairs:
            continue
        seen_pairs.add((src_key, dst_key))

        src_qty = forecast_map[src_key]
        conf = float(row["confidence"])
        lift_val = float(row["lift"])
        expected_dst = max(1, int(round(src_qty * conf)))
        dst_forecast = forecast_map.get(dst_key)
        src_display = display_map.get(src_key, src)
        dst_display = display_map.get(dst_key, dst)

        hints.append(
            {
                "source_dish": src_display,
                "source_forecast": src_qty,
                "paired_dish": dst_display,
                "confidence": round(conf, 4),
                "lift": round(lift_val, 2),
                "expected_paired_plates": expected_dst,
                "paired_forecast": dst_forecast,
                "hint_text": (
                    f"If you cook {src_qty} plates of {src_display}, expect ~{expected_dst} plates "
                    f"of {dst_display} ({conf:.0%} pairing rate, lift {lift_val:.2f})."
                ),
            }
        )
        if len(hints) >= top_k:
            break

    return pd.DataFrame(hints, columns=hint_cols)


def save_rules_cache(rules: pd.DataFrame, cache_path: str = RULES_CACHE_PATH) -> None:
    """Persist mined association rules to CSV for fast QR menu loading."""
    os.makedirs(os.path.dirname(cache_path) or ".", exist_ok=True)
    if rules is None or rules.empty:
        pd.DataFrame(columns=RULE_COLUMNS).to_csv(cache_path, index=False)
    else:
        rules.to_csv(cache_path, index=False)


def load_rules_cache(cache_path: str = RULES_CACHE_PATH) -> pd.DataFrame:
    """Load persisted association rules from CSV if available."""
    if not os.path.exists(cache_path):
        return pd.DataFrame(columns=RULE_COLUMNS)
    try:
        df = pd.read_csv(cache_path)
        if df.empty:
            return pd.DataFrame(columns=RULE_COLUMNS)
        return df
    except Exception as exc:
        logger.warning("Failed to load rules cache from %s: %s", cache_path, exc)
        return pd.DataFrame(columns=RULE_COLUMNS)


@st.cache_data(show_spinner=False)
def get_cached_rules(
    csv_path: str,
    min_support: float = 0.02,
    min_confidence: float = 0.30,
    min_lift: float = 1.2,
    algo: str = "fpgrowth",
    time_slot: Optional[str] = None,
    day: Optional[str] = None,
    file_mtime: Optional[float] = None,
) -> pd.DataFrame:
    """Load transactions, mine rules, and cache the result with Streamlit."""
    _ = file_mtime  # Included in cache key so uploads invalidate cached rules automatically
    tx_df = load_transactions(csv_path)
    matrix = build_basket_matrix(tx_df, time_slot=time_slot, day=day)
    return mine_rules(
        matrix,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        algo=algo,
    )


def compute_and_cache_rules(
    csv_path: str = TRANSACTIONS_PATH,
    cache_path: str = RULES_CACHE_PATH,
    min_support: float = 0.02,
    min_confidence: float = 0.30,
    min_lift: float = 1.2,
    algo: str = "fpgrowth",
) -> pd.DataFrame:
    """Re-mine rules from bill-level transactions and persist to ``rules_cache.csv``."""
    tx_df = load_transactions(csv_path)
    matrix = build_basket_matrix(tx_df)
    rules = mine_rules(
        matrix,
        min_support=min_support,
        min_confidence=min_confidence,
        min_lift=min_lift,
        algo=algo,
    )
    save_rules_cache(rules, cache_path)
    return rules
