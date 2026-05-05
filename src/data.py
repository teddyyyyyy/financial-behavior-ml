import numpy as np
import pandas as pd


FEATURE_COLS = [
    "claimed_income",
    "item_price",
    "context_friend",
    "context_family",
    "context_date",
]

LYING_RATIO_THRESHOLD = 1.35
BIG_PURCHASE_RATIO = 0.10
CONTEXTS = ["friend", "family", "date"]


def generate_data(n=1000):
    np.random.seed(42)

    claimed_income = np.random.randint(50000, 100000, n)
    item_price = np.random.randint(1000, 120000, n)
    contexts = np.random.choice(CONTEXTS, n)

    def income_multiplier(c):
        return {"friend": 0.65, "family": 0.85, "date": 0.75}[c]

    def saving_multiplier(c):
        return {"friend": 0.4, "family": 0.6, "date": 0.45}[c]

    income_m = np.array([income_multiplier(c) for c in contexts])
    saving_m = np.array([saving_multiplier(c) for c in contexts])

    actual_income = claimed_income * income_m + np.random.normal(0, 10000, n)
    savings = item_price * saving_m + np.random.normal(0, 5000, n)

    actual_income = np.maximum(actual_income, 0)
    savings = np.maximum(savings, 0)

    income_exaggerated = claimed_income > actual_income * LYING_RATIO_THRESHOLD
    purchase_pressure = item_price > actual_income * BIG_PURCHASE_RATIO
    is_lying = (income_exaggerated & purchase_pressure).astype(int)

    return pd.DataFrame({
        "claimed_income": claimed_income,
        "item_price": item_price,
        "context": contexts,
        "actual_income": actual_income,
        "savings": savings,
        "income_exaggerated": income_exaggerated.astype(int),
        "purchase_pressure": purchase_pressure.astype(int),
        "is_lying": is_lying
    })
