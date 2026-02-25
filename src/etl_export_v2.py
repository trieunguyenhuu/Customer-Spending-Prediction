import pandas as pd
import sqlalchemy
import urllib.parse
import sys
import itertools
import warnings
warnings.filterwarnings('ignore')

# ==============================================================================
# 1. KẾT NỐI CƠ SỞ DỮ LIỆU
# ==============================================================================
DRIVER = '{ODBC Driver 18 for SQL Server}'
SERVER_NAME = 'localhost'
DATABASE_NAME = 'DW_Bank'
USERNAME = 'sa'
PASSWORD = 'yourpass'

print("--- Đang kết nối DW... ---")
try:
    connection_string = f"DRIVER={DRIVER};SERVER={SERVER_NAME};DATABASE={DATABASE_NAME};UID={USERNAME};PWD={PASSWORD};Encrypt=no;"
    quoted_conn_str = urllib.parse.quote_plus(connection_string)
    engine = sqlalchemy.create_engine(f"mssql+pyodbc:///?odbc_connect={quoted_conn_str}")
    print("-> Kết nối Database Thành công!")
except Exception as e:
    print(f"Lỗi kết nối: {e}")
    sys.exit(1)

# ==============================================================================
# 2. TẠO KHUNG DỮ LIỆU (SKELETON) - CHỈ LẤY CÁC ĐẶC TRƯNG CẦN CHO ML
# ==============================================================================
print("-> Đang lấy đặc trưng tĩnh của khách hàng...")

# Lấy các thông tin demographic và chuẩn hóa luôn trong SQL
sql_accounts = """
SELECT 
    da.Account_Key,
    CASE WHEN da.Account_Type = 'Credit' THEN 1 ELSE 0 END AS Is_Credit_Card,
    2025 - YEAR(dc.BirthDate) AS Age,
    CASE WHEN dc.Gender = 'Male' THEN 1 ELSE 0 END AS Gender_Code,
    CASE WHEN dc.City IN (N'Hà Nội', N'Hồ Chí Minh') THEN 3 ELSE 1 END AS Location_Score,
    DATEDIFF(day, da.Account_Open_Date, '2025-12-31') AS Tenure_Days
FROM Dim_Account da
JOIN tbl_Accounts ta ON da.AccountID_Source = ta.AccountID 
JOIN Dim_Customer dc ON ta.CustomerID = dc.CustomerID_Source 
"""
df_accounts = pd.read_sql(sql_accounts, engine)

print("-> Đang tạo trục thời gian (01/2022 -> 12/2025)...")
END_YEAR = 2025
years = list(range(2022, END_YEAR + 1)) 
months = range(1, 13)
time_frame = pd.DataFrame(list(itertools.product(years, months)), columns=['Year', 'Month'])
time_frame['Quarter'] = (time_frame['Month'] - 1) // 3 + 1

# Cross Join tạo bộ khung hoàn chỉnh
df_skeleton = df_accounts.merge(time_frame, how='cross')

# ==============================================================================
# 3. LẤY DỮ LIỆU GIAO DỊCH LỊCH SỬ TỪ FACT
# ==============================================================================
print("-> Đang tổng hợp hành vi chi tiêu từ Fact_Spending...")

sql_spending = """
SELECT 
    f.Account_Key, 
    d.Year,
    d.Quarter,
    d.Month,
    
    CAST(SUM(f.Amount_Spent) AS DECIMAL(18,2)) AS Total_Monthly_Spend,
    COUNT(f.Transaction_Count) AS Frequency_Total,
    
    CAST(SUM(CASE WHEN m.Category LIKE N'%Giải trí%' OR m.Category LIKE N'%Du lịch%' THEN f.Amount_Spent ELSE 0 END) AS DECIMAL(18,2)) AS Amt_Entertainment,
    CAST(SUM(CASE WHEN m.Category LIKE N'%Ăn uống%' THEN f.Amount_Spent ELSE 0 END) AS DECIMAL(18,2)) AS Amt_Food,
    CAST(SUM(CASE WHEN m.Category LIKE N'%Mua sắm%' THEN f.Amount_Spent ELSE 0 END) AS DECIMAL(18,2)) AS Amt_Shopping,
    CAST(SUM(CASE WHEN m.Category LIKE N'%Di chuyển%' THEN f.Amount_Spent ELSE 0 END) AS DECIMAL(18,2)) AS Amt_Transport,
    CAST(SUM(CASE WHEN m.Category LIKE N'%Hóa đơn%' OR m.Category LIKE N'%Tạp hóa%' THEN f.Amount_Spent ELSE 0 END) AS DECIMAL(18,2)) AS Amt_Utilities,

    DATEDIFF(day, MAX(d.Full_Date), EOMONTH(MAX(d.Full_Date))) AS Days_Since_Last_Trans,
    CAST(SUM(CASE WHEN d.Hour_Of_Day >= 22 OR d.Hour_Of_Day <= 5 THEN 1 ELSE 0 END) * 1.0 / COUNT(*) AS DECIMAL(5,4)) AS Pct_Night_Trans

FROM Fact_Spending f
JOIN Dim_Date d ON f.Date_Key = d.Date_Key
JOIN Dim_Merchant m ON f.Merchant_Key = m.Merchant_Key
GROUP BY f.Account_Key, d.Year, d.Quarter, d.Month
"""
df_spend = pd.read_sql(sql_spending, engine)

# ==============================================================================
# 4. GHÉP DỮ LIỆU & TÍNH TOÁN ĐẶC TRƯNG TỶ TRỌNG
# ==============================================================================
print("-> Đang xử lý Missing Data và tính phần trăm chi tiêu...")

df_final = pd.merge(df_skeleton, df_spend, on=['Account_Key', 'Year', 'Month', 'Quarter'], how='left')

# Điền 0 cho các tháng không phát sinh giao dịch
cols_to_fill_zero = [
    'Total_Monthly_Spend', 'Frequency_Total', 
    'Amt_Entertainment', 'Amt_Food', 'Amt_Shopping', 
    'Amt_Transport', 'Amt_Utilities', 'Pct_Night_Trans'
]
df_final[cols_to_fill_zero] = df_final[cols_to_fill_zero].fillna(0)
df_final['Days_Since_Last_Trans'] = df_final['Days_Since_Last_Trans'].fillna(30)

# Tránh lỗi chia cho 0 khi tính phần trăm
temp_total = df_final['Total_Monthly_Spend'].replace(0, 1)

# Tính tỷ trọng từng nhóm danh mục (rất quan trọng cho mô hình ML học thói quen)
df_final['Pct_Food'] = df_final['Amt_Food'] / temp_total
df_final['Pct_Shopping'] = df_final['Amt_Shopping'] / temp_total
df_final['Pct_Entertainment'] = df_final['Amt_Entertainment'] / temp_total
df_final['Pct_Transport'] = df_final['Amt_Transport'] / temp_total
df_final['Pct_Utilities'] = df_final['Amt_Utilities'] / temp_total

# Chuẩn hóa lại tỷ trọng về 0 đối với các tháng thực sự không chi tiêu
pct_cols = ['Pct_Food', 'Pct_Shopping', 'Pct_Entertainment', 'Pct_Transport', 'Pct_Utilities']
for col in pct_cols:
    df_final.loc[df_final['Total_Monthly_Spend'] == 0, col] = 0

# ==============================================================================
# 5. FEATURE ENGINEERING DÀNH RIÊNG CHO MACHINE LEARNING
# ==============================================================================
print("-> Đang khởi tạo Target (Nhãn dự báo) và Lag Features (Đặc trưng lịch sử)...")

# Bắt buộc phải sắp xếp đúng thời gian trước khi dùng hàm shift()
df_final = df_final.sort_values(by=['Account_Key', 'Year', 'Month']).reset_index(drop=True)

# 1. BIẾN MỤC TIÊU (y): Số tiền sẽ chi trong tháng T+1
df_final['Target_Next_Month_Spend'] = df_final.groupby('Account_Key')['Total_Monthly_Spend'].shift(-1)

# 2. ĐẶC TRƯNG LỊCH SỬ (Lag Features): Quá khứ ảnh hưởng tới tương lai
df_final['Spend_Lag_1M'] = df_final.groupby('Account_Key')['Total_Monthly_Spend'].shift(1)
df_final['Spend_Lag_2M'] = df_final.groupby('Account_Key')['Total_Monthly_Spend'].shift(2)
df_final['Spend_Lag_3M'] = df_final.groupby('Account_Key')['Total_Monthly_Spend'].shift(3)
df_final['Freq_Lag_1M'] = df_final.groupby('Account_Key')['Frequency_Total'].shift(1)

# 3. ĐẶC TRƯNG XU HƯỚNG (Rolling Features): Trung bình 3 tháng gần nhất
df_final['Avg_Spend_3M'] = df_final.groupby('Account_Key')['Total_Monthly_Spend'].transform(
    lambda x: x.rolling(window=3, min_periods=1).mean()
)

# Xử lý các giá trị Null do phép toán trượt thời gian sinh ra
df_final = df_final.dropna(subset=['Target_Next_Month_Spend']) # Bỏ dòng tháng 12/2025 vì không biết target tháng 1/2026
lag_cols = ['Spend_Lag_1M', 'Spend_Lag_2M', 'Spend_Lag_3M', 'Freq_Lag_1M']
df_final[lag_cols] = df_final[lag_cols].fillna(0)

# ==============================================================================
# 6. DỌN DẸP LẠI DATASET VÀ XUẤT FILE ML-READY
# ==============================================================================
print("-> Đang tối ưu hóa kích thước dữ liệu...")

# Loại bỏ các cột số tiền rời rạc (đã được thay thế bằng tỷ trọng Pct_ để tránh nhiễu/Multicollinearity)
drop_cols = ['Amt_Entertainment', 'Amt_Food', 'Amt_Shopping', 'Amt_Transport', 'Amt_Utilities']
df_final = df_final.drop(columns=drop_cols)

# Xuất ra file CSV
output_file = 'ml_dataset_ready.csv'
df_final.to_csv(output_file, index=False, encoding='utf-8-sig')

print(f"-> HOÀN TẤT! Dữ liệu xuất ra file: {output_file}")
print(f"-> Tổng số dòng (mẫu huấn luyện): {len(df_final)}")
print("--- SẴN SÀNG CHO BƯỚC TRAIN MODEL ---")