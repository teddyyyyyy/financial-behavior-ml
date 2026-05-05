from src.data import generate_data
from src.train import train_models
from src.predict import predict_chongxuan

# 1. Generate data
df = generate_data()

# 2. Train three models, use a notebook to find the best threshold
rf_reg, rf_save, rf_clf, best_threshold, threshold_df = train_models(df)

print("===== Best Classification Threshold =====")
print(best_threshold)

# 3. Full predictive analysis 
predict_chongxuan(
    rf_reg,
    rf_save,
    rf_clf,
    claimed_income_value=70000,
    item_price_value=1000,
    context_value="friend",
    threshold=best_threshold
)
