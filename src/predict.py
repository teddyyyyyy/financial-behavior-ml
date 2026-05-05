import pandas as pd

from src.data import BIG_PURCHASE_RATIO, FEATURE_COLS, LYING_RATIO_THRESHOLD


def predict_chongxuan(
    rf_reg,
    rf_save,
    rf_clf,
    claimed_income_value,
    item_price_value,
    context_value,
    threshold=0.5,
):

    # Create data
    new_data = pd.DataFrame({
        "claimed_income": [claimed_income_value],
        "item_price": [item_price_value],
        "context": [context_value]
    })

    model_feature_cols = getattr(rf_reg, "feature_names_in_", FEATURE_COLS)
    new_data = pd.get_dummies(new_data)
    new_data = new_data.reindex(columns=model_feature_cols, fill_value=0)

    # Predict
    pred_income = rf_reg.predict(new_data)[0]
    pred_savings = rf_save.predict(new_data)[0]

    lying_prob = rf_clf.predict_proba(new_data)[0][1]

    income_exaggeration = claimed_income_value > pred_income * LYING_RATIO_THRESHOLD
    purchase_pressure = item_price_value > pred_income * BIG_PURCHASE_RATIO
    final_lying = int(lying_prob >= threshold)

    print("\n===== New Prediction =====")
    print(f"Context: {context_value}")
    print(f"Claimed income: {claimed_income_value:,.0f}")
    print(f"Item price: {item_price_value:,.0f}")
    print(f"Predicted actual income: {pred_income:,.0f}")
    print(f"Predicted savings: {pred_savings:,.0f}")
    print(f"Income exaggerated: {'Yes' if income_exaggeration else 'No'}")
    print(f"Purchase pressure: {'Yes' if purchase_pressure else 'No'}")
    print(f"Classification threshold: {threshold:.2f}")
    print(f"Bluffing: {'Yes' if final_lying == 1 else 'No'}")
    print(f"Bluffing probability: {lying_prob:.2%}")

    return {
        "context": context_value,
        "claimed_income": claimed_income_value,
        "item_price": item_price_value,
        "predicted_actual_income": pred_income,
        "predicted_savings": pred_savings,
        "income_exaggerated": bool(income_exaggeration),
        "purchase_pressure": bool(purchase_pressure),
        "threshold": threshold,
        "bluffing": bool(final_lying),
        "bluffing_probability": lying_prob,
    }
