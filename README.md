# Mô hình Machine Learning Dự báo Hành vi Chi tiêu Khách hàng

## Tổng quan
Dự án ứng dụng Học máy (Machine Learning) để phân tích lịch sử giao dịch và dự báo chính xác số tiền chi tiêu của từng khách hàng trong tháng tiếp theo. Bằng việc khai thác dữ liệu từ Data Warehouse, dự án tập trung vào Kỹ nghệ đặc trưng chuỗi thời gian (Time-series Feature Engineering) để khám phá thói quen tiêu dùng, từ đó phục vụ các chiến lược Marketing cá nhân hóa và quản trị rủi ro tín dụng.

## Công nghệ sử dụng
- **Ngôn ngữ:** Python 3.10+
- **Xử lý dữ liệu:** Pandas, NumPy
- **Machine Learning:** Scikit-Learn (Random Forest Regressor)
- **Triển khai Model:** Joblib
- **Cơ sở dữ liệu:** Kết nối SQL Server qua SQLAlchemy & PyODBC

## Các tính năng và thành tựu cốt lõi
- **Kỹ nghệ Đặc trưng (Feature Engineering):** Trích xuất thành công các đặc trưng có giá trị dự báo cao như: tỷ trọng chi tiêu theo danh mục (Ăn uống, Mua sắm...), độ trễ lịch sử (Lag 1M, 2M, 3M) và trung bình trượt (Rolling Average 3 tháng).
- **Phân chia Dữ liệu Chuẩn xác (Chronological Split):** Phân chia tập Huấn luyện (2022-2024) và tập Kiểm thử (2025) theo thời gian thực tế, loại bỏ hoàn toàn hiện tượng Rò rỉ dữ liệu (Data Leakage).
- **Hiệu suất Mô hình:** Giảm đáng kể Sai số tuyệt đối trung bình (MAE) từ **19 triệu VNĐ** (Baseline - Dự báo ngây thơ) xuống còn **15.2 triệu VNĐ**, tương đương mức độ cải thiện gần 20%.
- **Hệ thống Suy luận (Inference System):** Xây dựng ứng dụng dự báo theo thời gian thực (Real-time). Chỉ cần nhập `Account_Key`, hệ thống tự động trích xuất lịch sử tháng gần nhất và đưa ra con số dự báo cho tháng tiếp theo.

## Cấu trúc Dự án
```text
├── models/                                
│   └── rf_model.pkl                       # Mô hình Random Forest đã được huấn luyện
├── src/                                   
│   ├── etl_export.py                      # Script tiền xử lý và tạo Lag Features
│   ├── train_model.py                     # Script huấn luyện và đánh giá mô hình
│   ├── predict.py                         # Ứng dụng dự báo chi tiêu qua Account_Key
│   └── ml_dataset_ready.csv               # Dữ liệu đã qua Feature Engineering
├── reports/                               
│   └── feature_importances.csv            # Phân tích mức độ quan trọng của đặc trưng
├── requirements.txt                       
└── README.md                              
```

## Hướng dẫn Cài đặt & Chạy dự án

### 1. Thiết lập Môi trường
Mở Terminal tại thư mục gốc của dự án và chạy các lệnh sau:

```bash
# Tạo môi trường ảo
python -m venv venv

# Kích hoạt môi trường (Linux/Mac)
source venv/bin/activate
# Kích hoạt môi trường (Windows)
.\venv\Scripts\activate

# Cài đặt các thư viện cần thiết
pip install pandas numpy scikit-learn sqlalchemy pyodbc joblib
```

### 2. Tiền xử lý Dữ liệu (ETL cho ML)
Hệ thống sẽ kết nối vào Data Warehouse, lấy dữ liệu và tạo ra các đặc trưng tính toán chuỗi thời gian (Lag & Rolling features), xuất ra file `ml_dataset_ready.csv`.
```bash
python src/etl_export.py
```

### 3. Huấn luyện Mô hình
Chạy script huấn luyện. Script này sẽ đọc file dữ liệu đã xử lý, tiến hành Train/Test Split, huấn luyện bằng `RandomForestRegressor`, in ra các chỉ số đánh giá (MAE, RMSE) và lưu mô hình vào thư mục `models/`.
```bash
python src/train_model.py
```

### 4. Chạy Ứng dụng Dự báo Thực tế
Sau khi đã có mô hình `.pkl`, bạn có thể chạy ứng dụng dự báo. Giao diện Terminal sẽ yêu cầu bạn nhập vào một `Account_Key` và ngay lập tức trả về số tiền dự báo khách hàng đó sẽ tiêu trong tháng tới.
```bash
python src/predict.py
```

---

## Liên hệ
- **Nguyễn Hữu Triệu** - [nguyenhuutrieu2004@gmail.com](mailto:nguyenhuutrieu2004@gmail.com)
- **Link github:** [https://github.com/trieunguyenhuu](https://github.com/trieunguyenhuu)