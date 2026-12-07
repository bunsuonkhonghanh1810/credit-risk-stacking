# Tổng hợp Kiến thức Dự án: Hệ thống Chấm điểm Tín dụng & Dự đoán Rủi ro Vỡ nợ (Stacking Ensemble)

Tài liệu này tổng hợp toàn bộ kiến thức từ phân tích dữ liệu (EDA), ý nghĩa & số liệu từng trường dữ liệu gốc, lý do và công thức tạo 8 đặc trưng mới, đến tiền xử lý tách nhánh, kiến trúc Stacking 2 tầng, tối ưu ngưỡng và triển khai Backend API.

---

## 1. Tổng quan Bài toán & Bộ dữ liệu

- **Bài toán:** Phân lớp nhị phân (Binary Classification) dự đoán khả năng khách hàng phát sinh nợ xấu nghiêm trọng trong vòng 2 năm tới (`SeriousDlqin2yrs`: `0` = An toàn, `1` = Rủi ro vỡ nợ).
- **Bộ dữ liệu:** *Give Me Some Credit*:
  - `data/cs-training.csv`: **`150.000`** hồ sơ, `12` cột (`Unnamed: 0`, nhãn `SeriousDlqin2yrs`, và `10` đặc trưng đầu vào dạng số). Có `609` bản ghi trùng lặp.
  - `data/cs-test.csv`: **`101.503`** hồ sơ không có nhãn (`SeriousDlqin2yrs` toàn bộ là `NaN`), dùng cho suy luận thực tế.
- **Mất cân bằng lớp (Class Imbalance):**
  - Nhãn `0` (An toàn): **`139.974`** hồ sơ (**`93.32%`**).
  - Nhãn `1` (Nợ xấu): **`10.026`** hồ sơ (**`6.68%`**).
  - **Hệ quả:** Không dùng `Accuracy` làm thước đo chính; ưu tiên **`F1-score`**, **`Precision`**, **`Recall`**, **`ROC-AUC`**, và **`PR-AUC`**.

---

## 2. Phân tích chi tiết từng Trường dữ liệu gốc

### 2.1. Nhãn mục tiêu (Target)
| Tên trường | Kiểu | Ý nghĩa | Phân bố thực tế |
| :--- | :---: | :--- | :--- |
| `SeriousDlqin2yrs` | `0` / `1` | Khách hàng từng trễ hạn thanh toán từ 90 ngày trở lên (hoặc xấu hơn) trong 2 năm tới. | `0`: `139.974` (`93.32%`)<br>`1`: `10.026` (`6.68%`) |

### 2.2. 10 Đặc trưng đầu vào (`RAW_FEATURES`)

| STT | Tên trường | Ý nghĩa nghiệp vụ | Min | Median (50%) | Phân vị 99% | Max | Vấn đề dữ liệu & Tín hiệu rủi ro |
| :---: | :--- | :--- | :---: | :---: | :---: | :---: | :--- |
| 1 | `RevolvingUtilizationOfUnsecuredLines` | Tỷ lệ sử dụng hạn mức tín dụng quay vòng không tài sản đảm bảo (tổng dư nợ thẻ/tín chấp chia tổng hạn mức). | `0.0` | `0.1542` | `1.093` | `50.708` | Phân phối lệch phải cực mạnh; ngoại lai lớn gấp ~46.000 lần phân vị 99%. |
| 2 | `age` | Tuổi của người vay (năm). | `0.0` | `52.0` | `87.0` | `109.0` | Có **`1`** bản ghi lỗi `age = 0`. |
| 3 | `NumberOfTime30-59DaysPastDueNotWorse` | Số lần trễ hạn 30–59 ngày (chưa nặng hơn) trong 2 năm qua. | `0.0` | `0.0` | `4.0` | `98.0` | Có **`269`** bản ghi mang mã lỗi hệ thống `96` hoặc `98`. |
| 4 | `DebtRatio` | Tỷ lệ tổng chi phí trả nợ & sinh hoạt hàng tháng chia tổng thu nhập hàng tháng. | `0.0` | `0.3665` | `4.979,04` | `329.664` | Ngoại lai cực lớn khi thu nhập bằng `0` hoặc rất nhỏ. |
| 5 | `MonthlyIncome` | Thu nhập gộp hàng tháng của người vay. | `0.0` | `5.400` | `25.000` | `3.008.750` | Thiếu **`29.731`** dòng (**`19.82%`**). Nhóm thiếu thu nhập có tỷ lệ vỡ nợ **`5.61%`**, khác nhóm khai báo (**`6.95%`**). |
| 6 | `NumberOfOpenCreditLinesAndLoans` | Tổng số khoản vay đang mở (trả góp, thế chấp) và thẻ tín dụng. | `0.0` | `8.0` | `24.0` | `58.0` | Giá trị sạch, không thiếu. |
| 7 | `NumberOfTimes90DaysLate` | Số lần người vay trễ hạn thanh toán $\ge 90$ ngày. | `0.0` | `0.0` | `3.0` | `98.0` | Có **`269`** dòng mã lỗi `96`/`98`. Nhóm có giá trị `> 0` có tỷ lệ vỡ nợ **`41.64%`** (so với **`4.63%`** ở nhóm `= 0`). |
| 8 | `NumberRealEstateLoansOrLines` | Số lượng khoản vay hoặc hạn mức thế chấp bất động sản. | `0.0` | `1.0` | `4.0` | `54.0` | Giá trị sạch, không thiếu. |
| 9 | `NumberOfTime60-89DaysPastDueNotWorse` | Số lần trễ hạn 60–89 ngày (chưa nặng hơn) trong 2 năm qua. | `0.0` | `0.0` | `2.0` | `98.0` | Có **`269`** dòng mã lỗi `96`/`98`. |
| 10 | `NumberOfDependents` | Số người phụ thuộc trong gia đình (không tính người vay). | `0.0` | `0.0` | `4.0` | `20.0` | Thiếu **`3.924`** dòng (**`2.62%`**). |

---

## 3. Chi tiết 8 Đặc trưng được tạo mới (`ENGINEERED_FEATURES`)

Toàn bộ logic nằm trong lớp `CreditFeatureEngineer` (`src/feature_engineering.py`), đặt ở đầu `Pipeline` để **Train và API `/predict` dùng chung một quy trình** và **chống Data Leakage** (mọi `median` và phân vị cắt ngưỡng chỉ học trên tập Train trong `fit()`).

| STT | Tên đặc trưng mới | Kết hợp từ trường nào / Tiêu chí tạo | Ý nghĩa & Lý do cần tạo |
| :---: | :--- | :--- | :--- |
| 1 | `is_income_missing` | `MonthlyIncome.isna().astype(int)` | **Giữ tín hiệu thiếu có chủ đích:** Tránh việc sau khi điền `median` (`5.400`), mô hình đánh đồng người không khai báo thu nhập (`19.82%` dữ liệu, tỷ lệ vỡ nợ `5.61%`) với người thực sự thu nhập `5.400`. |
| 2 | `is_dependents_missing` | `NumberOfDependents.isna().astype(int)` | Tương tự trên: giữ lại thông tin hành vi của `2.62%` hồ sơ bỏ trống số người phụ thuộc trước khi điền khuyết. |
| 3 | `monthly_debt` | `DebtRatio` (đã cắt ngưỡng `99%`) $\times$ `income_filled` | **Đo quy mô nợ tuyệt đối:** `DebtRatio` chỉ là tỷ lệ tương đối. Cùng `DebtRatio = 0.4`, người thu nhập `50.000` có dư địa tài chính rất khác người thu nhập `2.000`. |
| 4 | `income_per_dependent` | `income_filled / (dependents_filled + 1.0)` | **Đo sức chịu đựng tài chính bình quân đầu người:** Thu nhập `5.000` sống độc thân (`0` phụ thuộc) khác hoàn toàn với nuôi `4` người phụ thuộc. Cộng `+ 1.0` để tính cả bản thân người vay và tránh chia cho `0`. |
| 5 | `total_delinquencies` | `p30 + p60 + p90` (sau khi đã loại mã lỗi `96`/`98`) | **Gom tần suất vi phạm:** Giúp các mô hình tuyến tính (`LinearSVC`) và xác suất (`GaussianNB`) nhìn thấy ngay tổng số lần trễ hạn thay vì rời rạc ở 3 cột. |
| 6 | `weighted_delinquency` | `p30 * 1.0 + p60 * 2.0 + p90 * 3.0` | **Phân cấp mức độ nghiêm trọng:** Trễ `90+` ngày nguy hiểm hơn nhiều so với `30–59` ngày. Trọng số giúp mô hình phạt nặng hơn cho các vi phạm nghiêm trọng. |
| 7 | `has_90_days_late` | `(p90 > 0).astype(int)` | **Tách nhóm rủi ro cực cao:** Nhóm từng trễ $\ge 90$ ngày có tỷ lệ vỡ nợ **`41.64%`**, gấp gần `9` lần nhóm còn lại (`4.63%`). Biến cờ nhị phân giúp cây quyết định và mô hình tuyến tính tách nhanh nhóm này. |
| 8 | `utilization_clipped` | Cắt ngưỡng `RevolvingUtilizationOfUnsecuredLines` về `[0, phân vị 99.5%]` | **Khống chế ngoại lai cực đoan:** Giữ nguyên tín hiệu "vượt hạn mức (`> 1.0`)" trong khi loại bỏ nhiễu từ giá trị `50.708`, giúp `GaussianNB` và `LinearSVC` không bị kéo lệch thang đo. |

*(Lưu ý: Trước khi tính các đặc trưng trên, `CreditFeatureEngineer` cũng làm sạch `age <= 0` thành `age_median_`, chuyển mã lỗi `96`/`98` ở 3 cột trễ hạn thành `NaN` rồi điền `delinq_medians_`, và cắt `DebtRatio` ở phân vị `99%`.)*

### 3.1. Chi tiết cấu trúc & luồng xử lý của `src/feature_engineering.py`

Lớp `CreditFeatureEngineer(BaseEstimator, TransformerMixin)` gồm 4 phương thức chính:

1. **`__init__(self, util_quantile=0.995, debt_quantile=0.99)`:**
   - Khởi tạo 2 tham số phân vị trần để cắt ngoại lai (`99.5%` cho `RevolvingUtilizationOfUnsecuredLines` và `99%` cho `DebtRatio`).
2. **`_to_dataframe(self, X)`:**
   - Chuẩn hóa đầu vào (`DataFrame` hoặc mảng `numpy`) về đúng `10` cột `RAW_FEATURES` (tự động bỏ qua cột ID `Unnamed: 0` vì đây chỉ là số thứ tự dòng, không mang thông tin rủi ro).
   - Ép kiểu số bằng `pd.to_numeric(..., errors="coerce")` để giá trị `None` từ JSON API chuyển sạch thành `np.nan` dạng `float`.
3. **`fit(self, X, y=None)` *(chỉ học trên tập Train để chống Data Leakage)*:**
   - `age_median_`: Trung vị của các dòng `age > 0` trên tập Train (thực tế bằng **`52.0`**; giá trị `45.0` chỉ là dự phòng nếu không có dòng nào `> 0`).
   - `income_median_`, `dependents_median_`: Trung vị của `MonthlyIncome` (`5.400`) và `NumberOfDependents` (`0.0`).
   - `util_upper_`, `debt_ratio_upper_`: Ngưỡng trần tại phân vị `99.5%` và `99%`.
   - `delinq_medians_`: Trung vị của 3 cột trễ hạn sau khi đã loại bỏ mã lỗi hệ thống `96`/`98` (thực tế bằng **`0.0`**).
4. **`transform(self, X)` *(áp dụng đồng nhất cho Train, Val, Test và API `/predict`)*:**
   - **Tạo cờ thiếu dữ liệu:** Sinh `is_income_missing` và `is_dependents_missing` trước khi điền khuyết.
   - **Sửa lỗi dữ liệu:** Gán `age <= 0` thành `age_median_` (`52.0`); chuyển mã lỗi `96`/`98` (269 dòng lỗi ghi nhận ở 3 cột trễ hạn) thành `NaN` rồi điền `delinq_medians_` (`0.0`).
   - **Winsorizing / Quantile Clipping (không dùng IQR, không xóa dòng):** Ép giá trị `< 0` lên `0.0` và ép các giá trị vượt ngưỡng trần (`50.708` ở Utilization, `329.664` ở DebtRatio) về đúng `util_upper_` / `debt_ratio_upper_`. Cách làm này giữ lại toàn bộ 150.000 hồ sơ (không làm mất các ca vỡ nợ thực tế) nhưng ngăn ngoại lai cực đoan kéo lệch `GaussianNB` và `LinearSVC`.
   - **Tính 6 đặc trưng tài chính & trễ hạn còn lại:** Dùng biến tạm `income_filled`, `dependents_filled` để tính `monthly_debt`, `income_per_dependent`, sau đó tính `total_delinquencies`, `weighted_delinquency`, `has_90_days_late`, và trả về đúng `18` cột `ALL_FEATURES`.

---

## 4. Tiền xử lý tách nhánh & Chống rò rỉ dữ liệu

1. **Chia tập Stratified Split (`src/train.py`):**
   - **Train:** `105.000` mẫu (`70%`)
   - **Validation:** `22.500` mẫu (`15%`)
   - **Test:** `22.500` mẫu (`15%`)
   - Giữ nguyên tỷ lệ nhãn `1` (`~6.68%`) ở cả 3 tập.
2. **Hai nhánh tiền xử lý theo bản chất thuật toán (`src/preprocessing.py`):**
   - **Nhánh Cây (`build_tree_preprocessor`):** `SimpleImputer(strategy="median")` — giữ nguyên thang đo tự nhiên cho `Decision Tree` và `XGBoost`.
   - **Nhánh Chuẩn hóa (`build_scaled_preprocessor`):** `SimpleImputer(strategy="median")` $\rightarrow$ `PowerTransformer(method="yeo-johnson")` (giảm độ lệch phải) $\rightarrow$ `RobustScaler()` (kháng outliers) — dùng cho `GaussianNB` và `LinearSVC`.

### 4.1. Chi tiết từng hàm trong `src/preprocessing.py`

1. **`build_tree_preprocessor()` *(Nhánh Cây — `Decision Tree` & `XGBoost`)*:**
   - Gồm 1 bước `SimpleImputer(strategy="median")`: chỉ học trung vị trên Train và điền các giá trị `NaN` còn sót lại (như `MonthlyIncome`, `NumberOfDependents` gốc).
   - **Không chuẩn hóa thang đo:** Vì mô hình cây chia nhánh theo ngưỡng (`>` / `<=`), bất biến với phép co giãn đơn điệu; giữ nguyên đơn vị gốc giúp cây dễ diễn giải.
2. **`build_scaled_preprocessor()` *(Nhánh Chuẩn hóa — `GaussianNB` & `LinearSVC`)*:**
   - **Bước 1 (`SimpleImputer(strategy="median")`):** Điền khuyết bằng trung vị vì `PowerTransformer`, `RobustScaler`, `GaussianNB` và `LinearSVC` không nhận `NaN`.
   - **Bước 2 (`PowerTransformer(method="yeo-johnson")`):** Kéo các phân phối lệch phải nặng về gần phân phối chuẩn (phù hợp với giả định của `GaussianNB`). Chọn `yeo-johnson` thay vì `box-cox` vì dữ liệu tài chính có nhiều giá trị `0`.
   - **Bước 3 (`RobustScaler()`):** Chuẩn hóa theo `(x - median) / IQR`, giúp `LinearSVC` kháng tốt với các điểm ngoại lai ở đuôi phân phối thay vì bị kéo lệch bởi `mean`/`std` như `StandardScaler`.
3. **`build_raw_scaled_preprocessor()` *(Nhánh đối chứng Ablation Study)*:**
   - Gồm `SimpleImputer(strategy="median")` $\rightarrow$ `StandardScaler()`, chỉ dùng cho mô hình baseline dữ liệu thô (`use_feature_engineering=False`) để đối chứng hiệu năng.

---

## 5. Kiến trúc Mô hình Stacking 2 tầng (`src/model_builder.py`)

Sử dụng `StackingClassifier` của `scikit-learn` với **Out-of-Fold Cross-Validation (`cv=5`, `stack_method="predict_proba"`)** để ngăn rò rỉ dữ liệu giữa Tầng 1 và Tầng 2:

- **Tầng 1 (4 Base Models đa dạng bản chất):**
  1. `decision_tree`: `DecisionTreeClassifier(max_depth=6, min_samples_leaf=50, class_weight="balanced")`
  2. `naive_bayes`: `GaussianNB()`
  3. `svm`: `CalibratedClassifierCV(LinearSVC(class_weight="balanced", max_iter=2000), cv=3, method="sigmoid")`
  4. `xgboost` *(mở rộng)*: `XGBClassifier(n_estimators=200, max_depth=4, learning_rate=0.05, subsample=0.8, colsample_bytree=0.8, scale_pos_weight=13.96)`
- **Tầng 2 (Meta-Model):**
  - `MLPClassifier(hidden_layer_sizes=(16, 8), activation="relu", max_iter=300, early_stopping=True)` nhận vector 4 xác suất từ Tầng 1 để học trọng số kết hợp phi tuyến.

---

## 6. Tối ưu Ngưỡng & Kết quả Thực nghiệm (`artifacts/evaluation_report.json`)

- **Threshold Tuning trên Validation (`22.500` mẫu):** Quét ngưỡng `0.05` $\rightarrow$ `0.95` tìm được ngưỡng tối ưu **`0.24`** (thay vì `0.50`).

### Bảng 1 — Ablation Study trên tập Test (`22.500` mẫu)
| Phiên bản | Ngưỡng | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: |
| Raw Stacking (không FE/Preproc) | `0.50` | `0.6265` | `0.1416` | `0.2310` | `0.8702` | `0.3981` |
| Preprocessed + FE Stacking | `0.50` | `0.5990` | `0.1669` | `0.2611` | `0.8704` | `0.3985` |
| **Preprocessed + FE Stacking (Tuned)** | **`0.24`** | **`0.3709`** | **`0.5359`** | **`0.4384`** | **`0.8704`** | **`0.3985`** |

### Bảng 2 — So sánh từng mô hình thành phần vs Stacking trên tập Test
| Mô hình | Precision | Recall | F1-score | ROC-AUC | PR-AUC |
| :--- | :---: | :---: | :---: | :---: | :---: |
| `decision_tree` (`0.50`) | `0.1982` | `0.7939` | `0.3173` | `0.8574` | `0.3710` |
| `naive_bayes` (`0.50`) | `0.2829` | `0.6144` | `0.3874` | `0.8493` | `0.3456` |
| `svm` (`0.50`) | `0.5565` | `0.0918` | `0.1575` | `0.8583` | `0.3598` |
| `xgboost` (`0.50`) | `0.2166` | `0.7793` | `0.3390` | `0.8710` | `0.4043` |
| **Stacking Ensemble (`0.24`)** | **`0.3709`** | **`0.5359`** | **`0.4384`** | **`0.8704`** | **`0.3985`** |

---

## 7. Backend API (`app.py`) & Phân tầng Rủi ro

- `GET /health`: Kiểm tra trạng thái service và nạp model/config.
- `GET /metrics`: Trả về toàn bộ báo cáo `evaluation_report.json`.
- `POST /predict`: Validate 10 trường đầu vào bằng Pydantic, chạy qua `stacking_model.joblib`, áp ngưỡng `0.24` để ra `prediction` (`0`/`1`), phân tầng `risk_level` (`Low < 0.30`, `0.30 <= Medium < 0.60`, `High >= 0.60`), và trích xuất `component_probabilities` của 4 mô hình Tầng 1 thông qua `named_estimators_`.

---

## 8. Cấu hình Trung tâm (`src/config.py`)

`src/config.py` quản lý toàn bộ hằng số dùng chung cho huấn luyện, đánh giá và Backend API:

1. **Đường dẫn (`BASE_DIR`, `DATA_PATH`, `TEST_DATA_PATH`, `ARTIFACTS_DIR`, `MODEL_PATH`, `EVALUATION_REPORT_PATH`, `THRESHOLD_CONFIG_PATH`):**
   - Dùng `Path(__file__).resolve().parent.parent` để lấy thư mục gốc dự án một cách độc lập với hệ điều hành/thư mục chạy lệnh.
2. **Định nghĩa cột (`TARGET_COL`, `RAW_FEATURES`, `DELINQUENCY_COLS`, `ENGINEERED_FEATURES`, `ALL_FEATURES`):**
   - Cố định thứ tự `10` cột gốc và `8` cột tạo mới (`18` cột tổng cộng) để `CreditFeatureEngineer`, `src/train.py` và `app.py` luôn khớp hoàn toàn.
3. **Tham số chia tập & Cross-Validation (`RANDOM_STATE = 42`, `TEST_SIZE = 0.15`, `VAL_SIZE = 0.15`, `CV_FOLDS = 5`):**
   - **Tại sao vẫn chia `TEST_SIZE` và `VAL_SIZE` dù đã có `cs-test.csv`?** Vì `cs-test.csv` (`101.503` dòng) không có nhãn (`SeriousDlqin2yrs` toàn bộ là `NaN`), không thể tính các độ đo đánh giá. Do đó cần tách `cs-training.csv` (`150.000` dòng có nhãn) thành: `Train` (`70%` = `105.000`) để học mô hình, `Validation` (`15%` = `22.500`) để tìm ngưỡng tối ưu mà không làm rò rỉ thông tin sang Test, và `Test` (`15%` = `22.500`) để đánh giá khách quan.
   - `CV_FOLDS = 5`: Dùng cho Out-of-Fold Cross-Validation trong `StackingClassifier`.
4. **Phân biệt 2 loại ngưỡng (Thresholds):**
   - **Ngưỡng quyết định nhị phân (`optimal_threshold = 0.24` trong `artifacts/threshold_config.json`):** Quy đổi xác suất vỡ nợ (`default_probability`) thành nhãn `prediction` (`>= 0.24` $\rightarrow$ `1`, `< 0.24` $\rightarrow$ `0`). Hạ từ `0.50` xuống `0.24` giúp khắc phục mất cân bằng lớp (`6.68%` nhãn `1`) và tăng `F1-score` lên `0.4384`.
   - **Ngưỡng phân tầng rủi ro nghiệp vụ (`RISK_THRESHOLDS = {"low_max": 0.30, "medium_max": 0.60}` trong `src/config.py`):** Dùng trong `classify_risk_level()` ở `app.py` để phân loại hồ sơ thành `Low` (`< 0.30`), `Medium` (`0.30 – < 0.60`) và `High` (`>= 0.60`).
