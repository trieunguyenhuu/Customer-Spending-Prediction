import pandas as pd
import numpy as np
import os
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.ensemble import RandomForestRegressor
import joblib

# Xác định đường dẫn gốc của dự án (Lùi lại 1 cấp từ thư mục src)
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Thiết lập các đường dẫn cụ thể
DATA_PATH = os.path.join(BASE_DIR, 'src', 'ml_dataset_ready.csv')
REPORTS_DIR = os.path.join(BASE_DIR, 'reports')
MODELS_DIR = os.path.join(BASE_DIR, 'models')

# Tự động tạo thư mục nếu chưa có
os.makedirs(REPORTS_DIR, exist_ok=True)
os.makedirs(MODELS_DIR, exist_ok=True)

print("1. Đang đọc dữ liệu từ thư mục src...")
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"[!] Lỗi: Không tìm thấy file dữ liệu tại {DATA_PATH}")
    exit()

print("2. Phân chia Train/Test theo chuỗi thời gian...")
train_df = df[df['Year'] <= 2024]
test_df = df[df['Year'] == 2025]

features = [
    'Is_Credit_Card', 'Age', 'Gender_Code', 'Location_Score', 'Tenure_Days',
    'Month', 'Quarter', 'Total_Monthly_Spend', 'Frequency_Total',
    'Days_Since_Last_Trans', 'Pct_Night_Trans', 'Pct_Food', 'Pct_Shopping',
    'Pct_Entertainment', 'Pct_Transport', 'Pct_Utilities', 
    'Spend_Lag_1M', 'Spend_Lag_2M', 'Spend_Lag_3M', 'Freq_Lag_1M', 'Avg_Spend_3M'
]
target = 'Target_Next_Month_Spend'

X_train = train_df[features]
y_train = train_df[target]
X_test = test_df[features]
y_test = test_df[target]

print(f"Kích thước tập Train: {X_train.shape[0]} dòng")
print(f"Kích thước tập Test : {X_test.shape[0]} dòng")

print("3. Bắt đầu huấn luyện mô hình Random Forest...")
rf_model = RandomForestRegressor(
    n_estimators=100,
    max_depth=8,
    random_state=42,
    n_jobs=-1
)
rf_model.fit(X_train, y_train)

print("4. Dự đoán và Đánh giá hiệu suất...")
y_pred = rf_model.predict(X_test)

mae = mean_absolute_error(y_test, y_pred)
baseline_pred = X_test['Total_Monthly_Spend']
baseline_mae = mean_absolute_error(y_test, baseline_pred)

print("-" * 40)
print(f"Baseline MAE (Dự báo ngây thơ) : {baseline_mae:,.0f} VNĐ")
print(f"Model MAE (Random Forest)      : {mae:,.0f} VNĐ")
print(f"Mức độ cải thiện so với Baseline: {baseline_mae - mae:,.0f} VNĐ")
print("-" * 40)

print("5. Phân tích mức độ quan trọng của đặc trưng (Feature Importance)...")
importances = rf_model.feature_importances_
feature_imp_df = pd.DataFrame({'Feature': features, 'Importance': importances})
feature_imp_df = feature_imp_df.sort_values('Importance', ascending=False)

# Xuất báo cáo ra thư mục reports/
report_path = os.path.join(REPORTS_DIR, 'feature_importances_report.csv')
feature_imp_df.to_csv(report_path, index=False)
print(f"=> Đã lưu báo cáo phân tích vào: {report_path}")

# Xuất mô hình ra thư mục models/
model_path = os.path.join(MODELS_DIR, 'rf_model.pkl')
joblib.dump(rf_model, model_path)
print(f"=> Đã lưu mô hình thành công vào: {model_path}")