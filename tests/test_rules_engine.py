"""Unit tests for the DineSense AI association rules engine."""

from __future__ import annotations

import pandas as pd
import pytest

from rules_engine import (
    build_basket_matrix,
    get_top_rules,
    mine_rules,
    prep_pairing_hints,
    recommend_for_cart,
    recommend_for_dish,
    suggest_combos,
    validate_transactions_df,
)


def _sample_transactions() -> pd.DataFrame:
    """Create a tiny synthetic transaction set with known support, confidence, and lift.

    Orders (N = 4):
      1: A, B
      2: A, B   (includes duplicate A with extra whitespace to test cleaning)
      3: A      (single-item basket kept in support denominator)
      4: C
    Expected for A -> B:
      support(A, B) = 2 / 4 = 0.50
      support(A)    = 3 / 4 = 0.75
      support(B)    = 2 / 4 = 0.50
      confidence(A -> B) = (2/4) / (3/4) = 2/3
      lift(A -> B)       = (2/3) / (2/4) = 4/3
    """
    rows = [
        {"order_id": "1", "day": "Monday", "time_slot": "Morning", "dish": "A", "quantity": 1},
        {"order_id": "1", "day": "Monday", "time_slot": "Morning", "dish": "B", "quantity": 1},
        {"order_id": "2", "day": "Monday", "time_slot": "Morning", "dish": "  A  ", "quantity": 1},
        {"order_id": "2", "day": "Monday", "time_slot": "Morning", "dish": "A", "quantity": 2},
        {"order_id": "2", "day": "Monday", "time_slot": "Morning", "dish": "B", "quantity": 1},
        {"order_id": "3", "day": "Tuesday", "time_slot": "Evening", "dish": "A", "quantity": 1},
        {"order_id": "4", "day": "Tuesday", "time_slot": "Evening", "dish": "C", "quantity": 1},
    ]
    return pd.DataFrame(rows)


@pytest.mark.parametrize("algo", ["fpgrowth", "apriori"])
def test_known_rule_metrics(algo: str) -> None:
    df = _sample_transactions()
    matrix = build_basket_matrix(df)
    assert matrix.shape == (4, 3)

    rules = mine_rules(matrix, min_support=0.4, min_confidence=0.6, min_lift=1.2, algo=algo)
    assert not rules.empty

    a_to_b = rules[(rules["antecedents"] == "A") & (rules["consequents"] == "B")]
    assert len(a_to_b) == 1
    row = a_to_b.iloc[0]
    assert row["support"] == pytest.approx(0.5, rel=1e-4)
    assert row["confidence"] == pytest.approx(2.0 / 3.0, rel=1e-4)
    assert row["lift"] == pytest.approx(4.0 / 3.0, rel=1e-4)


def test_time_slot_and_day_filtering() -> None:
    df = _sample_transactions()
    morning = build_basket_matrix(df, time_slot="Morning")
    assert len(morning) == 2

    tuesday = build_basket_matrix(df, day="Tuesday")
    assert len(tuesday) == 2


def test_recommendations_and_unknown_dish() -> None:
    df = _sample_transactions()
    rules = mine_rules(build_basket_matrix(df), min_support=0.4, min_confidence=0.6, min_lift=1.2)

    recs = recommend_for_dish("A", rules, top_k=3)
    assert len(recs) == 1
    assert recs[0]["dish"] == "B"

    # Already in cart -> should not recommend A or B again
    assert recommend_for_cart(["A", "B"], rules, top_k=3) == []
    assert recommend_for_cart(["A"], rules, top_k=3)[0]["dish"] == "B"

    # Unknown dish returns empty list cleanly
    assert recommend_for_dish("NonExistentDish", rules) == []


def test_suggest_combos_and_prep_hints() -> None:
    df = _sample_transactions()
    rules = mine_rules(build_basket_matrix(df), min_support=0.4, min_confidence=0.6, min_lift=1.2)

    combos = suggest_combos(rules, price_map={"A": 100.0, "B": 50.0}, min_lift=1.2)
    assert len(combos) == 1  # A->B and B->A deduplicated into one combo
    assert combos.iloc[0]["original_price"] == 150.0
    assert combos.iloc[0]["discount_pct"] == 5
    assert combos.iloc[0]["combo_price"] == 142.5

    forecast_df = pd.DataFrame([{"item_name": "A", "predicted_qty": 60}, {"item_name": "B", "predicted_qty": 35}])
    hints = prep_pairing_hints(rules, forecast_df)
    assert not hints.empty
    a_hint = hints[hints["source_dish"] == "A"].iloc[0]
    assert a_hint["expected_paired_plates"] == 40  # round(60 * 2/3)


def test_edge_cases_empty_and_single_items() -> None:
    empty_df = pd.DataFrame()
    assert build_basket_matrix(empty_df).empty
    assert mine_rules(pd.DataFrame()).empty
    assert get_top_rules(pd.DataFrame()).empty

    # Single-item baskets only -> no rules can be mined
    single_df = pd.DataFrame(
        [
            {"order_id": "1", "dish": "A"},
            {"order_id": "2", "dish": "B"},
        ]
    )
    single_matrix = build_basket_matrix(single_df)
    assert mine_rules(single_matrix, min_support=0.1, min_confidence=0.1, min_lift=1.0).empty

    # Validation helper
    ok, msg = validate_transactions_df(pd.DataFrame([{"foo": 1}]))
    assert not ok
    assert "order_id" in msg
