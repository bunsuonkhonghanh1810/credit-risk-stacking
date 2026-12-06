# Đề án Cuối kỳ Học máy cơ bản: Hệ thống Chấm điểm Tín dụng & Dự đoán Rủi ro Vỡ nợ (Stacking Ensemble)

## 1. Bối cảnh & Yêu cầu bài thi
- **Bài toán:** Phân lớp nhị phân (Binary Classification) — Dự đoán khả năng khách hàng phát sinh nợ xấu nghiêm trọng trong vòng 2 năm tới (`SeriousDlqin2yrs`: `0` = An toàn, `1` = Rủi ro vỡ nợ).
- **Yêu cầu thuật toán:** Kết hợp ít nhất 2 thuật toán đã học trong học phần (*Decision Tree, Naïve Bayes, SVM, Neural Network*) cùng thuật toán mở rộng (*XGBoost / LightGBM*) thành **một mô hình tổng hợp thống nhất**.
- **Tiêu chí chấm điểm trọng tâm:** Đóng góp trong phân tích dữ liệu (EDA), xử lý dữ liệu (Data Preprocessing), xử lý đặc trưng (Feature Engineering) và phát triển/đánh giá mô hình.
- **Yêu cầu triển khai & quy định:**
  - Chuẩn bị 1 máy chứa **code Backend** chạy trực tiếp mô hình để demo và vấn đáp (Practise + Q&A).
  - **Không được sử dụng comment (`#`) hoặc docstring (`"""`) trong toàn bộ mã nguồn.**

---

## 2. Mục đích & Bộ dữ liệu
- **Mục đích nghiệp vụ:** Hỗ trợ tổ chức tài chính/ngân hàng đánh giá hồ sơ vay vốn tự động, phân tầng mức độ rủi ro (*Low / Medium / High*) và minh bạch hóa đóng góp của từng mô hình thành phần khi dự đoán.
- **Bộ dữ liệu:** *Give Me Some Credit* (`cs-training.csv`) — ~150.000 bản ghi, 10 đặc trưng đầu vào dạng số:
  1. `RevolvingUtilizationOfUnsecuredLines`: Tỷ lệ sử dụng hạn mức tín dụng không đảm bảo.
  2. `age`: Tuổi người vay.
  3. `NumberOfTime30-59DaysPastDueNotWorse`: Số lần trễ hạn 30–59 ngày.
  4. `DebtRatio`: Tỷ lệ tổng nợ hàng tháng trên thu nhập.
  5. `MonthlyIncome`: Thu nhập hàng tháng.
  6. `NumberOfOpenCreditLinesAndLoans`: Số khoản vay và thẻ tín dụng đang mở.
  7. `NumberOfTimes90DaysLate`: Số lần trễ hạn từ 90 ngày trở lên.
  8. `NumberRealEstateLoansOrLines`: Số khoản vay bất động sản.
  9. `NumberOfTime60-89DaysPastDueNotWorse`: Số lần trễ hạn 60–89 ngày.
  10. `NumberOfDependents`: Số người phụ thuộc.

---

## 3. Các vấn đề dữ liệu & Phương án xử lý

### 3.1. Phân tích & Làm sạch dữ liệu (EDA & Data Preprocessing)
1. **Mất cân bằng lớp nặng (~6.7% nhãn `1`):**
   - Chia tập `Train / Validation / Test` bằng **Stratified Split** để giữ nguyên tỷ lệ nhãn.
   - Áp dụng `class_weight='balanced'` (cho Decision Tree, SVM) và `scale_pos_weight` (cho XGBoost).
   - Không dùng Accuracy làm thước đo chính; ưu tiên `F1-score`, `Precision`, `Recall`, `ROC-AUC`, `PR-AUC`.
2. **Giá trị thiếu có ý nghĩa (Informative Missingness):**
   - `MonthlyIncome` thiếu ~20%, `NumberOfDependents` thiếu ~2.6%.
   - Tạo biến cờ đánh dấu (`is_income_missing`, `is_dependents_missing`) trước khi điền khuyết bằng `Median` (chỉ tính trên tập Train để tránh Data Leakage).
3. **Giá trị lỗi & Outliers cực trị:**
   - 3 cột số lần trễ hạn chứa giá trị `96` và `98` (mã lỗi hệ thống) → chuyển về giá trị thiếu/giá trị hợp lệ hoặc tách cờ xử lý riêng.
   - `age == 0` → thay bằng `Median` độ tuổi hợp lệ.
   - `DebtRatio` và `RevolvingUtilizationOfUnsecuredLines` có giá trị ngoại lai cực lớn → cắt ngưỡng (Winsorizing/Clipping theo phân vị) và biến đổi phân phối.
4. **Tiền xử lý tách nhánh theo bản chất thuật toán:**
   - **Nhánh Cây quyết định (`Decision Tree`, `XGBoost`):** Điền khuyết + giữ nguyên thang đo.
   - **Nhánh Khoảng cách / Xác suất / Mạng nơ-ron (`Naïve Bayes`, `SVM`, `MLP`):** Điền khuyết + `PowerTransformer` (hoặc `log1p`) + `RobustScaler` / `StandardScaler`.

### 3.2. Kỹ thuật Đặc trưng (Feature Engineering)
Đóng gói toàn bộ vào class `CreditFeatureEngineer(BaseEstimator, TransformerMixin)` đặt ở đầu `Pipeline` để đảm bảo Train và Backend `/predict` dùng chung một logic:
- `is_income_missing`, `is_dependents_missing`: Cờ đánh dấu thiếu thông tin tài chính.
- `monthly_debt`: Ước lượng tổng nợ hàng tháng (`DebtRatio * MonthlyIncome`).
- `income_per_dependent`: Thu nhập bình quân theo đầu người phụ thuộc (`MonthlyIncome / (NumberOfDependents + 1)`).
- `total_delinquencies`: Tổng số lần trễ hạn ở cả 3 mức.
- `weighted_delinquency`: Điểm phạt trễ hạn có trọng số (trọng số cao hơn cho trễ 90+ ngày so với 60–89 và 30–59 ngày).
- `has_90_days_late`: Cờ nhị phân đánh dấu từng trễ hạn nghiêm trọng >= 90 ngày.
- `utilization_clipped`: Tỷ lệ sử dụng hạn mức sau khi xử lý ngưỡng bất thường.

---

## 4. Kiến trúc Mô hình Gộp (Stacking Ensemble 2 tầng)

Sử dụng `StackingClassifier` của `scikit-learn` với cơ chế **Out-of-Fold Cross-Validation (`cv=5`, `stack_method='predict_proba'`)** để ngăn rò rỉ dữ liệu giữa Tầng 1 và Tầng 2:

- **Tầng 1 (Base Models — Kết hợp các thuật toán khác biệt về bản chất):**
  1. `decision_tree`: `TreePreprocessor` → `DecisionTreeClassifier` (có giới hạn `max_depth`, `min_samples_leaf` chống overfit).
  2. `naive_bayes`: `ScaledPreprocessor` → `GaussianNB`.
  3. `svm`: `ScaledPreprocessor` → `CalibratedClassifierCV(LinearSVC)` (tối ưu tốc độ trên 150k dòng và xuất được xác suất chuẩn).
  4. `xgboost` *(mở rộng)*: `TreePreprocessor` → `XGBClassifier` (Boosting).
- **Tầng 2 (Meta-Model — Bộ tổng hợp quyết định cuối):**
  - `MLPClassifier` (Neural Network): Nhận vector 4 xác suất dự đoán từ 4 mô hình Tầng 1 để học trọng số kết hợp phi tuyến tối ưu và đưa ra xác suất vỡ nợ cuối cùng.

---

## 5. Đánh giá & Tối ưu Ngưỡng (Evaluation & Threshold Tuning)
1. **Tối ưu ngưỡng quyết định (`Threshold Tuning`):**
   - Thực hiện trên tập **Validation** (thay vì mặc định `0.5`) nhằm tối đa hóa `F1-score` hoặc cân bằng theo chi phí sai lầm (*False Negative* bỏ sót nợ xấu gây tổn thất lớn hơn *False Positive*).
2. **Thực nghiệm đối chứng phục vụ Q&A:**
   - **Bảng 1 (Ablation Study):** So sánh hiệu năng mô hình Stacking trên *Dữ liệu thô* vs *Dữ liệu sau Preprocessing + Feature Engineering*.
   - **Bảng 2 (Component vs Stacking):** So sánh từng mô hình con đứng riêng (`Decision Tree`, `Naïve Bayes`, `SVM`, `XGBoost`) với **Mô hình Stacking tổng hợp** trên tập Test độc lập qua các độ đo: `Accuracy`, `Precision`, `Recall`, `F1-score`, `ROC-AUC`, `PR-AUC`, `Confusion Matrix`.

---

## 6. Cấu trúc Thư mục & Backend API

```text
credit-risk-stacking/
├── data/
│   └── cs-training.csv
├── artifacts/
│   ├── stacking_model.joblib
│   ├── evaluation_report.json
│   └── threshold_config.json
├── src/
│   ├── __init__.py
│   ├── config.py
│   ├── feature_engineering.py
│   ├── preprocessing.py
│   ├── model_builder.py
│   ├── train.py
│   └── evaluate.py
├── app.py
├── description.md
└── requirements.txt
```

- **Backend FastAPI (`app.py`):**
  - `GET /health`: Kiểm tra trạng thái hoạt động của service và model.
  - `GET /metrics`: Trả về báo cáo so sánh các mô hình và đóng góp của Feature Engineering.
  - `POST /predict`: Nhận JSON hồ sơ khách hàng (kiểm tra hợp lệ bằng Pydantic), chạy qua `stacking_model.joblib`, áp dụng `threshold_config.json`, trả về:
    - `prediction` (`0` hoặc `1`), `risk_level` (`Low` / `Medium` / `High`), `default_probability`, `threshold_used`.
    - `component_probabilities`: Trích xuất xác suất dự đoán của từng thuật toán Tầng 1 (`decision_tree`, `naive_bayes`, `svm`, `xgboost`) thông qua `named_estimators_` để minh họa trực tiếp cơ chế phối hợp khi demo.

---

## 7. Phân công công việc (Nhóm 3 thành viên)
1. **Thành viên 1 — EDA & Tiền xử lý (`preprocessing.py`):** Phân tích dữ liệu, xử lý mã lỗi `96/98`, outliers, missing values, xây dựng 2 nhánh tiền xử lý cho nhóm cây và nhóm cần chuẩn hóa.
2. **Thành viên 2 — Feature Engineering & Mô hình Stacking (`feature_engineering.py`, `model_builder.py`, `train.py`):** Thiết kế các chỉ số tài chính mới, lắp ghép Stacking 2 tầng, tinh chỉnh siêu tham số và xử lý chống Data Leakage.
3. **Thành viên 3 — Đánh giá, Threshold Tuning & Backend (`evaluate.py`, `app.py`):** Chạy Ablation Study, lập bảng so sánh các độ đo, tối ưu ngưỡng trên Validation, xây dựng FastAPI backend và kiểm tra toàn bộ code sạch 100% không comment.
