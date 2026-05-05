from src.data import generate_data
from src.train import train_models
from src.predict import predict_chongxuan

# 1. 產生資料
df = generate_data()

# 2. 訓練三個模型，並用 notebook 的方式找最佳分類 threshold
rf_reg, rf_save, rf_clf, best_threshold, threshold_df = train_models(df)

print("===== Best Classification Threshold =====")
print(best_threshold)

# 3. 做完整預測分析
predict_chongxuan(
    rf_reg,
    rf_save,
    rf_clf,
    claimed_income_value=70000,
    item_price_value=1000,
    context_value="friend",
    threshold=best_threshold
)
