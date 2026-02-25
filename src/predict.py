import pandas as pd
import joblib
import warnings
import os

warnings.filterwarnings('ignore')

# Xác định đường dẫn gốc của dự án
BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

# Thiết lập đường dẫn tìm file
MODEL_PATH = os.path.join(BASE_DIR, 'models', 'rf_model.pkl')
DATA_PATH = os.path.join(BASE_DIR, 'src', 'ml_dataset_ready.csv')

print("--- HỆ THỐNG DỰ BÁO CHI TIÊU KHÁCH HÀNG ---")
print("1. Đang tải mô hình học máy từ thư mục models...")
try:
    model = joblib.load(MODEL_PATH)
except FileNotFoundError:
    print(f"[!] Lỗi: Không tìm thấy mô hình tại {MODEL_PATH}")
    print("Vui lòng chạy file train_model.py trước!")
    exit()

print("2. Đang tải cơ sở dữ liệu khách hàng từ thư mục src...")
try:
    df = pd.read_csv(DATA_PATH)
except FileNotFoundError:
    print(f"[!] Lỗi: Không tìm thấy file dữ liệu tại {DATA_PATH}")
    exit()

features = [
    'Is_Credit_Card', 'Age', 'Gender_Code', 'Location_Score', 'Tenure_Days',
    'Month', 'Quarter', 'Total_Monthly_Spend', 'Frequency_Total',
    'Days_Since_Last_Trans', 'Pct_Night_Trans', 'Pct_Food', 'Pct_Shopping',
    'Pct_Entertainment', 'Pct_Transport', 'Pct_Utilities', 
    'Spend_Lag_1M', 'Spend_Lag_2M', 'Spend_Lag_3M', 'Freq_Lag_1M', 'Avg_Spend_3M'
]

print("-> Hệ thống đã sẵn sàng!\n")

while True:
    try:
        acc_input = input("Nhập Account_Key để dự báo (hoặc gõ 'x' để thoát): ")
        if acc_input.lower() == 'x':
            print("Đã thoát chương trình.")
            break
            
        acc_key = int(acc_input)
        
        customer_data = df[df['Account_Key'] == acc_key]
        
        if customer_data.empty:
            print(f"[!] Không tìm thấy lịch sử giao dịch của Account_Key: {acc_key}\n")
            continue
            
        latest_record = customer_data.sort_values(by=['Year', 'Month']).iloc[-1:]
        
        latest_year = latest_record['Year'].values[0]
        latest_month = latest_record['Month'].values[0]
        current_spend = latest_record['Total_Monthly_Spend'].values[0]
        
        X_input = latest_record[features]
        predicted_spend = model.predict(X_input)[0]
        
        print("-" * 50)
        print(f"KHÁCH HÀNG: {acc_key}")
        print(f"Dựa trên hành vi đến tháng: {latest_month}/{latest_year}")
        print(f"Chi tiêu tháng hiện tại     : {current_spend:,.0f} VNĐ")
        print(f"DỰ BÁO THÁNG TIẾP THEO      : {predicted_spend:,.0f} VNĐ")
        print("-" * 50 + "\n")
        
    except ValueError:
        print("[!] Vui lòng nhập một số nguyên hợp lệ.\n")