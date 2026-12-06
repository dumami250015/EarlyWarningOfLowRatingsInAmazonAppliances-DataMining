# Đánh giá Report lần 6 — "Early Warning of Low Ratings in Amazon Appliances" (report_c22bc5.pdf)

> **Phạm vi**
> - Lần này chỉ đánh giá **Report**, với trọng tâm là **mức tuân thủ cấu trúc theo `Data_Mining_Project_Report_template`** (bản template mới cũng được đối chiếu; nội dung tương đương bản trước).
> - Đã đối chiếu với đề bài (`Project_Assignment_2026`), các bản report trước và các đánh giá lần 1–5.
> - Nhãn: **[Bằng chứng]** = có trong PDF; **[Suy luận]** = hệ quả logic; "mình tính" = số do mình tự tính từ số liệu làm tròn trong report.

---

## 0. Tóm tắt điều hành

**Nhận định chung.** Bản này ngắn hơn (12 trang so với 15) và đã sửa được nhiều lỗi lần 5: câu bị vỡ ở mục cũ 5.3 (nay đã đúng nhãn), nhãn "v3" trong văn bản, kết quả RandomForest, ARFF khớp Table 3, caption sai, bằng chứng đường dẫn tương đối/tuyệt đối và kiểm thử Linux (WSL), bảng đặt tên (Table 2) tách rõ "mixture" và "rank ensemble", danh sách file nhị phân (Table 18), schema đầu vào, ví dụ `queue`, learning curve, đối chứng 5-fold ngẫu nhiên, hệ số Logistic có giải thích dấu, và làm lại MiniLM theo khuôn stacking.

**Nhưng quá trình rút gọn đã làm hỏng cấu trúc theo template.** Mình đếm 30 yêu cầu con của template: **5 đạt, 17 đạt một phần, 8 thiếu** (bảng ở mục 1). Các lỗi lớn nhất:

1. **Mục 3.3 (Results) không có con số nào** về accuracy, precision, recall, runtime; **mục 5.1 không có F1** cho bất kỳ mô hình nào. Đây là hai yêu cầu nội dung cứng của template.
2. **Section 4 không có "4.2 Comparison of Results"**; mục 4.2 hiện là phần tiếp của phương pháp (text stack). Bảng so sánh sơ bộ/cải thiện nằm ở 5.1.
3. **Section 5 không có "5.2 Analysis of Results"** đúng nghĩa (diễn giải, đánh đổi, insight). Phân tích theo `low_count` và đa số lời đọc bảng/hình đã bị xóa.
4. **Section 1 thiếu** giải thích khái niệm data mining/ML và câu "Objective" về khung có phân loại + khai phá chuỗi; **PrefixSpan chỉ còn 3 câu** và không có bảng mẫu nào dù đề bài yêu cầu một phương pháp sequence mining.
5. **Section 2 thiếu** số thuộc tính/danh sách trường, khoảng thời gian dữ liệu, xử lý missing values, chuẩn hóa/mã hóa, và mục "Output" (Table 3 bị chuyển sang 3.2). Phần EDA không còn lời diễn giải.
6. **Section 7**: mọi mục tham khảo kết thúc bằng chữ "[source]" (không có URL/DOI hiển thị); thiếu Weka documentation/tutorial (template và đề bài bắt buộc), Quinlan (C4.5), JPype/python-weka-wrapper3, feature hashing.
7. **Vẫn thiếu phần đóng góp từng thành viên** (lần thứ 5), ảnh hưởng 20 điểm hợp tác nhóm.
8. Nội dung quan trọng bị đẩy sang "archived evidence" ngoài PDF (cây J48, tie diagnostics), nên người chấm chỉ đọc PDF sẽ không thấy.

### Việc cần làm nhanh (ưu tiên theo hiệu quả/công sức)

1. Khôi phục **số liệu J48** (accuracy, precision, recall, F1, runtime, số giá trị điểm, cây 3 lá) vào **3.3**; thêm cột **Precision/Recall/F1(RISK)** vào bảng 5.1.
2. Đổi tiêu đề mục theo **đúng tên template** (bảng ở mục 6), thêm **4.2 Comparison of Results** và **5.2 Analysis of Results**.
3. Viết lại **Introduction** (khái niệm, Objective, Dataset used) và thêm một mục **PrefixSpan** đầy đủ (tham số, bảng mẫu, ΔAP).
4. Thêm **Output** (mẫu dữ liệu sạch) vào cuối Section 2; thêm bảng tóm tắt dữ liệu thô ở 2.1; thêm missing values/outliers/chuẩn hóa/mã hóa.
5. Thêm **Appendix B: Team contributions** (giữ nguyên 7 section của template).
6. Sửa **References** (URL/DOI, Weka docs/tutorial theo link của đề bài, Quinlan, JPype, wrapper, hashing).
7. Viết lại **Conclusions** theo đúng bốn ý template (key findings, lessons, future improvements, reflect on objectives).

---

## 1. Đối chiếu chi tiết với template

Ký hiệu: **Đạt** / **Một phần** / **Thiếu**.

| # | Mục template | Yêu cầu | Hiện trạng trong report | Mức |
|---|---|---|---|---|
| 1 | 1. Introduction | Overview, objectives, methodologies | Có mô tả nhiệm vụ và 3 RQ; sơ đồ Fig 1. Không nêu phương pháp tổng thể (Weka, Logistic, CatBoost, PrefixSpan) trong phần mở đầu | Một phần |
| 2 | 1. Introduction | Giải thích ngắn khái niệm data mining, ML và ý nghĩa | **Không có** (các câu này có ở bản trước nhưng đã bị xóa) | Thiếu |
| 3 | 1. Introduction | **Objective:** xây dựng khung gồm mô hình phân loại + thuật toán khai phá chuỗi | **Không có**; "sequence mining" chỉ xuất hiện ở RQ2 và 4.1 | Thiếu |
| 4 | 1. Introduction | **Dataset used:** nêu bộ dữ liệu | Có nhắc inline "Appliances category of Amazon Reviews'23"; chưa có phiên bản, URL, kích thước | Một phần |
| 5 | 2.1 Raw Data Overview | Số thuộc tính, số mẫu, đặc điểm chính, bảng tóm tắt | Chỉ có "2,128,605 reviews"; **không có số/danh sách trường (10)**, khoảng thời gian, phân phối sao, verified share, độ dài text; không có bảng ở 2.1 | Một phần |
| 6 | 2.2 Data Cleaning | Missing values | **Không nêu rõ** (không có số dòng JSON lỗi/thiếu ID; không nói text/title thiếu được xử lý thế nào) | Thiếu |
| 7 | 2.2 Data Cleaning | Duplicates | 22,657 sự kiện trùng, khóa sự kiện nêu rõ (Table 1) | Đạt |
| 8 | 2.2 Data Cleaning | Outliers | Chỉ một câu "Long gaps and low ratings remain valid observations"; Fig 2 không được diễn giải | Một phần |
| 9 | 2.3 Data Transformation | Chuẩn hóa, mã hóa, chọn đặc trưng | Table 2 (họ đặc trưng, số cột) có; **chuẩn hóa chỉ xuất hiện ở 4.1**; mã hóa nhãn/boolean không nêu; chọn đặc trưng (Pruned/Lean) không có lý do trong 2.3 | Một phần |
| 10 | 2. Output | Trình bày bộ dữ liệu sạch cuối cùng | Table 3 (2 sản phẩm) nằm ở **3.2**, không ở Section 2; chưa mô tả file đầu ra | Một phần |
| 11 | 3.1 Model Selection | Giải thích thuật toán đã chọn và **lý do** | Mô tả J48, SimpleLogistic, bagging, RF; **không biện minh** vì sao J48 là deliverable Step 2 và vì sao SimpleLogistic được đưa vào | Một phần |
| 12 | 3.2 Implementation | Các bước chuyển sang ARFF và tích hợp Weka | Chỉ có Table 3 và đoạn ARFF; một câu "Weka 3.9.7 runs inside Java 17.0.4.1 via Python" ở 3.1; không mô tả các bước (làm sạch → ARFF → JPype/wrapper → huấn luyện → lưu `.model`) | Một phần |
| 13 | 3.2 Implementation | **Thách thức** khi triển khai | **Không có** | Thiếu |
| 14 | 3.3 Results | Accuracy, precision, recall, runtime | Mục 3.3 ("Tree sensitivity") **không có số nào**; cây và tie diagnostics "remain in the archived Weka evidence" | Thiếu |
| 15 | 4.1 Methodology | Giải thích thuật toán/cách cải thiện | Logistic, CatBoost, text stack, PrefixSpan có; sequence mining 3 câu, không tham số; mixture/lean/policy được mô tả ở Section 5 | Một phần |
| 16 | 4.2 Comparison of Results | Bảng/biểu đồ so sánh mô hình ban đầu và cải thiện | **Không có mục này**; 4.2 là "Cross-fitted text and parsimonious inputs"; bảng so sánh ở 5.1 | Một phần |
| 17 | 5.1 Performance Metrics | Accuracy, **F1**, runtime cho **mọi mô hình** | Table 4: AP, Accuracy, Fit/Stack/Score; **không có F1, precision, recall, ROC-AUC, SD**; chỉ 11 dòng | Một phần |
| 18 | 5.2 Analysis of Results | Diễn giải, đánh đổi, insight | Không có mục tên này; nhiều bảng/hình không có lời đọc; phân tích theo `low_count` và coefficient/oracle đã bị xóa khỏi thân bài | Một phần |
| 19 | 6. Conclusions | Key findings | Có RQ1–RQ3 và Table 12 | Đạt |
| 20 | 6. Conclusions | Lessons learned | Một đoạn "Lessons and limitations" gộp chung | Một phần |
| 21 | 6. Conclusions | Potential future improvements | **Một câu** ("A prospective cohort…") | Một phần |
| 22 | 6. Conclusions | Reflect on objectives, achieved or not | **Không có** | Thiếu |
| 23 | 7. References | Dataset sources | Có McAuley Lab (2023), Hou et al. (2024); không có URL, phiên bản/revision, vì "[source]" | Một phần |
| 24 | 7. References | **Weka documentation and tutorials** | **Không có** (không có J48/SimpleLogistic API; không có các link của đề bài: Weka wiki "Use Weka in your Java code", playlist video) | Thiếu |
| 25 | 7. References | Additional literature or tools | Có nhiều bài báo; **thiếu**: Quinlan (C4.5), JPype, python-weka-wrapper3, CatBoost docs, feature hashing | Một phần |
| 26 | Appendix | Code snippets | **Không có** | Thiếu |
| 27 | Appendix | Detailed charts/graphs | Fig 6, nhiều bảng | Đạt |
| 28 | Appendix | Instructions for running | Chỉ 4 lệnh; không có lệnh `prepare`, `evaluate`, `evaluate-split`, `train`; không có thiết lập môi trường | Một phần |
| 29 | Checklist | Relative/absolute paths | A.2: kết quả trùng khớp cho `predict`, `queue`, Weka (1,787 dòng) | Đạt |
| 30 | Checklist / đề bài | File nhị phân theo tên phương pháp | Table 18: `DECISIONTREE.model`, `WEKA_LOGISTIC.model`, `LOGISTIC_TEXT.joblib`, `REVIEW_TEXT_STACK.joblib` | Đạt |

**Tổng: 5 Đạt, 17 Một phần, 8 Thiếu.**

### Tên mục: đổi về đúng template

| Hiện tại | Nên đổi |
|---|---|
| 2.1 Raw data and sampling rule | 2.1 Raw Data Overview |
| 2.2 Cleaning and eligible population | 2.2 Data Cleaning Process |
| 2.3 Transformed data | 2.3 Data Transformation (+ **Output**) |
| 3.1 Weka implementation | 3.1 Model Selection |
| 3.2 ARFF input | 3.2 Implementation Process |
| 3.3 Tree sensitivity | 3.3 Results |
| 4.1 Logistic, CatBoost and sequence mining | 4.1 Methodology |
| 4.2 Cross-fitted text and parsimonious inputs | (gộp vào 4.1) và dành 4.2 cho **Comparison of Results** |
| 5.1 Common ten-fold cross-validation | 5.1 Performance Metrics |
| (không có) | **5.2 Analysis of Results**; các mục 5.3–5.5 hiện tại giữ làm 5.3 trở đi |
| "Key findings", "Lessons and limitations" | 6. Conclusions với các tiểu mục: Key findings; Achievement of objectives; Lessons learned; Limitations; Future improvements |

Template cho phép mở rộng; nhưng **các tiêu đề và nội dung bắt buộc phải có mặt**. Việc đổi tên có chủ đích (ví dụ "2.1 Raw data and sampling rule") nên giữ **tên template ở đầu** rồi thêm phụ đề nếu muốn.

---

## 2. Chi tiết các thiếu sót theo từng mục

### 2.1. Introduction *(Ưu tiên: Cao)*

**Hiện trạng.** Hai đoạn: động cơ + nhiệm vụ + dữ liệu; ba RQ; Fig 1. Các câu giải thích data mining/ML (có ở các bản trước) đã bị xóa.

**Thiếu.**
- Giải thích khái niệm (data mining, supervised learning, sequence mining, cross-validation, AP) và vì sao quan trọng với bài toán.
- Dòng **Objective** theo template: xây dựng khung khai phá dữ liệu gồm (a) tiền xử lý, (b) phân loại bằng Weka (J48, SimpleLogistic), (c) cải thiện (Logistic, CatBoost, văn bản), (d) **khai phá chuỗi bằng PrefixSpan**, (e) đánh giá 10-fold, (f) chuyển điểm số thành cảnh báo.
- Dòng **Dataset used**: Amazon Reviews'23, danh mục Appliances, revision đã ghim, 2,128,605 review, 94,319 sản phẩm, URL.
- Tóm tắt đóng góp và lộ trình đọc (một câu mỗi section).

**Gợi ý đoạn mở đầu (tiếng Anh, giữ phong cách report):**

> **Concepts.** Data mining extracts useful patterns from large collections of observations; supervised machine learning uses past examples with known outcomes to score new ones; sequence mining finds ordered patterns, such as runs of low ratings, in event streams. Together they let a marketplace rank products by risk before problems accumulate.
> **Objective.** We build a data mining framework that (i) cleans and orders the Amazon Reviews'23 Appliances reviews, (ii) classifies products with Weka (J48 and SimpleLogistic via ARFF), (iii) improves the classifier with regularized Logistic regression, CatBoost and cross-fitted text features, (iv) mines rating sequences with PrefixSpan, and (v) evaluates all models with 10-fold cross-validation and annual out-of-time replays.
> **Dataset used.** The Appliances category of Amazon Reviews'23 (McAuley Lab, 2023) contains 2,128,605 reviews of 94,319 parent products; 17,868 have complete five-review follow-up.

### 2.2. Section 2 — Data Pre-Processing *(Ưu tiên: Cao)*

**2.1 Raw Data Overview.** Hiện chỉ có tổng số review và định nghĩa t10/t15. Thêm:
- Bảng **10 trường** (tên, kiểu, ý nghĩa, dùng/loại và lý do) cùng số thuộc tính;
- khoảng thời gian (2000-10-23 đến 2023-09-12), phân phối sao (Fig phụ hoặc một dòng), verified share 92.5%, độ dài title/body trung vị (17/101 ký tự) mà các bản trước đã có.

**2.2 Data Cleaning Process.** Template yêu cầu ba mục:
- **Missing values:** nêu số dòng JSON lỗi, thiếu ID, thiếu timestamp, thiếu text/title/verified; cách xử lý ("text/title tùy chọn, thiếu → rỗng; verified thiếu → 'unknown'").
- **Duplicates:** đã có (22,657); thêm tỷ lệ 1.06%.
- **Outliers:** nêu rõ **vì sao giữ** các giá trị cực đoan (sao 1–2 là tín hiệu; khoảng cách dài phản ánh tốc độ review thấp), kèm thống kê (ví dụ phân vị 90 của `history span`) và **một câu đọc Fig 2**: "history spans overlap across classes; RISK products have lower historical mean stars; outcome delay spans several orders of magnitude".

**2.3 Data Transformation.** Gom vào đây (hiện rải rác ở 4.1/4.2):
- **Chuẩn hóa:** đặc trưng được chuẩn hóa (z-score) cho Logistic; mô hình cây dùng thang gốc.
- **Mã hóa:** nhãn nominal {NORMAL, RISK}; `verified_purchase` → {đúng, sai, không rõ}; hashing cho text.
- **Chọn/xây dựng đặc trưng:** Table 2 (đã có) + lý do cho Pruned và Lean (ablation Table 8 cũ bị xóa; nêu một câu bằng chứng).

**Output.** Đưa **Table 3 về cuối Section 2** và thêm 2–3 dòng nói về các file đầu ra (`products.csv.gz`, workspace text). Nên có ít nhất một dòng RISK (đã có).

**EDA.** Template không dùng chữ "EDA" nhưng đề bài chấm "data analysis should be involved". Hiện Fig 2 không có lời đọc. Cần 3–4 câu và nên khôi phục hình **RISK theo số review thấp** (7% → 63%) đã bị bỏ, vì nó là hình giải thích tốt nhất của cả dự án.

### 2.3. Section 3 — Classification/Prediction Algorithm *(Ưu tiên: **Cao nhất**)*

Đây là mục mất nhiều nhất trong quá trình rút gọn.

**3.1 Model Selection.** Cần nêu:
- Vì sao chọn **J48** (cây C4.5, dễ diễn giải; là ví dụ `DECISIONTREE` của đề), vì sao thêm **SimpleLogistic** (mạnh nhất trong Weka, xếp hạng tốt), Bagging(J48)/RandomForest như đối chứng;
- quy trình chọn: selector 3-fold trong mỗi train, hai cấu hình J48, ba biến thể Logistic.
- Câu hỏi "tại sao không chọn mô hình tốt nhất làm deliverable Step 2?" nên được trả lời trực tiếp.

**3.2 Implementation Process.** Cần **các bước** và **thách thức**:
1. đọc `products.csv.gz` → tính 6 đặc trưng base → ghi ARFF (header, thứ tự thuộc tính, lớp ở cuối);
2. khởi chạy JVM (JPype), nạp ARFF bằng `python-weka-wrapper3`, huấn luyện, lưu `.model` (kèm header);
3. dự đoán: che nhãn, lấy `distribution_for_instance`, kiểm tra xác suất sau tuần tự hóa.

Thách thức thật (các bản trước đã từng nêu): khớp thứ tự thuộc tính/lớp NORMAL–RISK để lấy xác suất đúng chỉ số, tách log JVM khỏi đầu ra dự đoán, tương thích JDK (17), và cross-fitting để nhãn validation không lọt vào đặc trưng.

**3.3 Results.** Template yêu cầu **accuracy, precision, recall, runtime**. Bản hiện tại không có số. Có thể lấy lại các giá trị đã báo ở các bản trước:

| Mô hình Weka (10 fold) | Accuracy | Precision (RISK) | Recall (RISK) | F1 (RISK) | AP | Fit ms | Score ms |
|---|---:|---:|---:|---:|---:|---:|---:|
| J48 default | 83.4% | 68.3% | 22.5% | 0.338 | 0.3818 | 187.3 | 224.6 |
| J48 export | 83.5% | … | … | 0.338 | 0.3764 | 204.4 | 361.0 |
| J48 intermediate | 83.5% | … | … | … | 0.3726 | 239.7 | 288.9 |
| Bagged J48 | 83.5% | … | … | 0.351 | 0.4456 | 4,537.7 | 389.7 |
| RandomForest depth 6 | 83.5% | … | … | … | 0.5086 | 2,641.4 | 448.8 |
| SimpleLogistic | 83.6% | … | … | 0.369 | 0.5115 | 177.3 | 353.6 |

(Các ô "…" do nhóm điền từ artefact; các số còn lại lấy từ Table 4 và các bản trước.) Kèm:
- **cây 3 lá** (3–4 dòng đã có ở bản trước) và đọc nó: một luật gần như là `low_ratio > 0.2` và `mean_rating ≤ 3.2`; mình tính từ số trong cây: accuracy ≈ 83.7%, tức ngang các mô hình khác, vì vậy accuracy không phân biệt được các mô hình ở bài toán này;
- **tie diagnostics** (15.5 giá trị điểm/fold; AP bi quan/lạc quan 0.316/0.694) đã bị xóa khỏi PDF.

### 2.4. Section 4 — Improvement of Results *(Ưu tiên: Cao)*

**4.1 Methodology.** Gom thành 4 tiểu mục ngắn:
- 4.1.1 Logistic và CatBoost (cấu hình, lưới C, quy tắc ≥ 0.003);
- 4.1.2 Text stack (view, hashing, cross-fitting; con số cấu hình đã có ở bản trước: số bucket, lưới C/min-df);
- 4.1.3 **Sequence mining (PrefixSpan)** — xem bên dưới;
- 4.1.4 Mixture, Lean và chính sách cảnh báo (hiện ở 4.2 và Section 5).

**PrefixSpan (yêu cầu cốt lõi của đề).** Hiện chỉ 3 câu ở 4.1 và một dòng "Sequence (rich) −0.0001" ở Table 16 (phụ lục). Cần:
- mô tả thuật toán, bảng chữ cái L/M/H, độ dài mẫu, ngưỡng support, cách mã hóa (có/không có mẫu), tránh rò rỉ;
- **bảng mẫu** (ví dụ 8–10 mẫu: support, P(RISK | khớp), lift) và một câu giải thích vì sao mẫu như `LL` trùng với số review thấp;
- kết quả ΔAP của biến thể gốc và biến thể giàu (có CI), kết luận trong Conclusions.

**4.2 Comparison of Results.** Tạo mục này và chuyển vào:
- bảng **"initial vs improved"**: J48 default → SimpleLogistic → Logistic base → context → text → mixture/lean (AP, ΔAP vs initial, F1, runtime);
- một **biểu đồ cột/điểm** (AP với CI) thay cho bảng dài; Table 5 (ΔAP có CI) giữ lại và bổ sung các cặp "Logistic text vs J48" và "Logistic text vs Weka SimpleLogistic" (có ở bản trước).

### 2.5. Section 5 — Model Evaluation *(Ưu tiên: Cao)*

**5.1 Performance Metrics.** Bảng chính cần: **Accuracy, Precision, Recall, F1 (RISK), AP ± SD (mẫu), ROC-AUC, Fit/Stack/Score** cho **mọi** mô hình trong so sánh (kể cả CatBoost base/context, Logistic base/context). Hiện chỉ có AP, Accuracy, thời gian và 11 dòng; Table 5 chỉ có 4 hiệu số.

**5.2 Analysis of Results.** Tạo mục này (tên template) và chuyển vào:
- **đọc kết quả:** Logistic text ≈ 0.533, J48 0.382, CatBoost không hơn (−0.0028 [−0.0080, +0.0024], cận trên 0.0024 < 0.003);
- **đánh đổi:** text +0.0206 AP nhưng stack 52.2 s/fold so với 0.74 s fit; CatBoost 6.8 s fit không cho lợi ích; lean/mixture;
- **insight:** phân tích theo `low_count` (bảng từng có: lát cắt 0–2 chiếm 83.6% sản phẩm nhưng recall ở 0.5 chỉ 1%), AP so với prevalence, ngân sách: top 5% precision 75.0%, recall 20.1%;
- **hạn chế của accuracy** (một cây 3 lá đạt xấp xỉ 83.7%).

Các phần hiện tại (annual protocol, paired temporal effects, operating policy and coverage) giữ làm **5.3–5.5** nhưng cần lời đọc (xem 3.3 dưới).

### 2.6. Section 6 — Conclusions *(Ưu tiên: Trung bình–Cao)*

Template có bốn ý; report có hai:

| Ý của template | Hiện trạng | Cần |
|---|---|---|
| Key findings | Có (RQ1–RQ3, Table 12) | Giữ; thêm kết quả sequence mining (hiện không có) và oracle |
| Lessons learned | Gộp với limitations | Tách: 3–4 bài học (đếm review thấp chi phối tín hiệu; text chồng lấp rating; kiểm tra theo thời gian khác CV; đơn giản hóa) |
| Future improvements | Một câu | 4–5 gạch đầu dòng cụ thể (xem gợi ý) |
| Reflect on objectives | **Không có** | Một đoạn ánh xạ với 4 mục tiêu của đề (quy trình DM; cài đặt ML; xử lý dữ liệu; đánh giá phương pháp) |

**Gợi ý đoạn "Achievement of objectives":**

> We met the four objectives of the assignment: (1) the full data mining process, from raw JSONL to a deployed scorer and queue; (2) implementation of machine learning algorithms through Weka J48 and SimpleLogistic over ARFF, ridge Logistic, CatBoost and a PrefixSpan sequence-mining module; (3) dataset processing with deduplication, ordering, eligibility rules and fold-local text stacking; and (4) evaluation by 10-fold cross-validation, 30 paired splits and annual out-of-time replays. Two goals were only partly met: sequence patterns added no measurable ranking signal, and the text gain observed in cross-validation did not transfer reliably to later decisions.

### 2.7. Section 7 — References *(Ưu tiên: Trung bình–Cao)*

| Vấn đề | Chi chi tiết | Sửa |
|---|---|---|
| **"[source]" ở mọi mục** | Siêu liên kết bị mất khi xuất PDF; bản trước có DOI/URL rõ | In URL/DOI nguyên văn |
| **Thiếu Weka docs/tutorial** | Template và đề bài yêu cầu | Thêm J48/SimpleLogistic/Bagging API; Weka wiki "Use WEKA in your Java code" và playlist đã nêu trong đề |
| **Thiếu C4.5** | J48 là cài đặt C4.5 | Quinlan (1993) |
| **Thiếu công cụ** | JPype, python-weka-wrapper3, CatBoost docs, scikit-learn đã có | Thêm các mục còn lại |
| **Thiếu hashing** | Text dùng hashing TF-IDF | Weinberger et al. (2009) (có ở bản trước, nay bị mất) |
| **"et al."** | Hall, Pedregosa, Pei, Prokhorenkova | Liệt kê đủ tác giả theo chuẩn bạn chọn |
| **Dataset** | Mất revision/hash và URL | Thêm revision, URL, ngày truy cập |
| **Hou et al. (2024)** | Không có arXiv ID/venue | Thêm `arXiv:2403.03952` và đối chiếu danh sách tác giả với trang arXiv |

### 2.8. Appendix *(Ưu tiên: Trung bình)*

- **Code snippets:** thêm 2–3 đoạn ngắn (xuất ARFF; gọi J48/SimpleLogistic qua wrapper; một hàm PrefixSpan hoặc `queue`).
- **Instructions for running:** hiện có `study_v5.py --verify`, `predict`, `queue`, `study_v5_report.py`. Thiếu các lệnh nền tảng (`fetch_data.py`, `prepare`, `evaluate`, `evaluate-split`, `train`) và thiết lập môi trường. Hãy dựng một bảng "Lệnh → Mục đích → Đầu ra" và đưa ví dụ đường dẫn tương đối/tuyệt đối vào phần này (hiện chỉ có kết quả trùng khớp, không có lệnh).
- **Tên file mang phiên bản:** `study_v3_weka`, `study_v5`, `study_v5_report.py`. Thêm một dòng "tên lịch sử" trong README hoặc đổi tên.
- **Appendix B: Team contributions** (xem mục 3.1).

---

## 3. Nội dung, lập luận và nhất quán

### 3.1. Đóng góp thành viên *(Ưu tiên: Cao nhất; ảnh hưởng 20 điểm)*

Chưa có ở bất kỳ bản nào. Để không phá cấu trúc 7 section của template, đặt trong **Appendix B**: bảng *thành viên → phần việc → mô-đun/commit → người rà soát chéo → tỷ lệ đóng góp (nếu lớp yêu cầu)*. Gợi ý phân công theo mô-đun thật của dự án: dữ liệu/làm sạch; Weka/ARFF; text stacking; đánh giá thống kê và hình; viết report/triển khai. Ghi rõ ai chạy lại toàn bộ từ ZIP sạch.

### 3.2. Nội dung quan trọng bị chuyển ra "archived evidence" *(Ưu tiên: Cao)*

**[Bằng chứng]** "The complete tree and tie diagnostics remain in the archived Weka evidence"; "the archived CV cutoff"; "archived Weka evidence". Người chấm chỉ đọc PDF + chạy code không thể kiểm tra các con số này. Quy tắc: **mọi con số được dùng để lập luận phải có trong PDF** (thân bài hoặc phụ lục).

### 3.3. Hình/bảng không có lời đọc *(Ưu tiên: Cao)*

| Hình/bảng | Vấn đề | Cần |
|---|---|---|
| Fig 2 | Không có câu diễn giải | 2–3 câu (xem 2.2) |
| Fig 3 (precision − base theo ngân sách) | Không nêu số (+0.02, +0.019, +0.028, +0.016, +0.011 theo mình đọc từ hình) và không nêu CI chạm 0 ở 1–5% | 2 câu |
| Table 7–8 (AP và AP chuẩn hóa theo năm) | Không có câu nào nói năm nào thắng, mô hình nào ổn định | 3–4 câu |
| Fig 5 | Hai panel nhỏ, không diễn giải | 2–3 câu |
| Table 10 | Cột "Pre-18, CV cut, Learn, Raw cut, Alerts (Δ)" khó hiểu | Chú thích từng cột; tách "Alerts (Δ)" thành 3 cột |
| Table 14 (learning curve) | **Là bằng chứng quan trọng nhất về nguồn gốc của gap CV so với forward** nhưng nằm ở phụ lục, không có lời đọc | Chuyển vào thân bài và đọc (xem 3.4) |
| Table 15 (hệ số) | Không được tham chiếu từ thân bài | Dẫn từ 5.2 |
| Table 16–17 | MiniLM xuất hiện hai lần với hai kết quả (−0.0178 và +0.0042) | Gộp thành một dòng có chú thích "input ngắn" và "input mới" |
| Table 21–22 | Không có kết luận | 1–2 câu |

### 3.4. Bằng chứng mới quan trọng chưa được khai thác trong thân bài

**Table 14 [Bằng chứng].** Text − base theo kích thước fit:

| Giao thức | n | ΔAP |
|---|---:|---:|
| Test 2022+ cố định | 3,836 | −0.0093 |
| Test 2022+ cố định | 6,544 | −0.0070 |
| Test 2022+ cố định | 11,430 | −0.0038 |
| CV ngẫu nhiên 5-fold | 2,500 | +0.0073 |
| CV ngẫu nhiên 5-fold | 8,000 | +0.0166 |
| CV ngẫu nhiên 5-fold | 14,000 | +0.0212 |

**[Suy luận]** Trong CV ngẫu nhiên, lợi ích text tăng theo n (+0.0073 → +0.0212). Trên cùng test 2022+, lợi ích cải thiện theo n nhưng vẫn âm ở n = 11,430 (−0.0038), trong khi CV ngẫu nhiên ở n = 11,000 là +0.0192. Vậy phần "mất" khi chuyển sang giai đoạn sau không chỉ do thiếu dữ liệu mà còn do thay đổi theo thời gian. Đây là lời giải thích trực tiếp cho câu "Incremental text gains were smaller in annual holdouts" trong Abstract và cần được viết ra trong 5.2/5.3. Cùng với đối chứng 5-fold (text − base 0.5312 − 0.5106 = +0.0206 so với +0.0128 khi giữ nguyên cụm tiêu đề: giảm ≈ 38%), report có đủ bằng chứng cho một đoạn phân tích mạnh về "vì sao CV lạc quan".

### 3.5. Logic quyết định triển khai *(Ưu tiên: Cao)*

**[Bằng chứng]** Table 9 gọi "Mixture versus base" là *primary temporal contrast* và nó đạt (+0.0082 [+0.0032, +0.0129]); lean − base +0.0092 [+0.0028, +0.0157] còn cao hơn; lean − text +0.0047 [+0.0016, +0.0078] (phụ lục). Trong khi đó mô hình được phát hành, **full Logistic text**, là mô hình **không** đạt tiêu chí thời gian (text − base +0.0045 [−0.0024, +0.0112]). Lý do trong report: "on its cross-validation and category transfer record. Candidate promotion requires a prospective cohort."

**Vấn đề trình bày.**
- Người đọc thấy mâu thuẫn: tiêu chí khai báo "primary" đạt cho mô hình khác; mô hình phát hành không đạt.
- "Category transfer record" là Gift Cards, một mẫu 459 sản phẩm / 41 RISK nằm ở phụ lục; CI [+0.0318, +0.1360] của nó đã bị xóa khỏi bản này.
- Sự "primary" được chỉ định **sau** khi thấy dữ liệu (report tự nói "retrospective").

**Gợi ý.** Viết bảng **"Release decision"** (mở rộng Table 12) với cột *ứng viên → bằng chứng CV → bằng chứng title-cluster → bằng chứng thời gian → quyết định → lý do*; hoặc đổi quyết định phát hành sang mixture/lean; hoặc nói rõ: "phát hành text vì ... (lý do), mixture là ứng viên cần kiểm chứng tiền cứu".

### 3.6. Các phát biểu mơ hồ hoặc thiếu số

| Vị trí | Phát biểu | Cần |
|---|---|---|
| Abstract | "Incremental text gains were smaller in annual holdouts." | Số: +0.0206 (CV) so với +0.0045 [−0.0024, +0.0112] (annual, pooled) |
| Abstract | "A calibrated 3:1 cost policy and a capacity-limited queue convert scores into alerts." | Kết quả: cost 0.376 hoặc giảm bao nhiêu so với không cảnh báo (−0.1794 pooled, Table 11) |
| Abstract | Không nêu kết quả sequence mining | Một câu: "PrefixSpan patterns added no measurable signal (−0.0001)" |
| 5.2 | "Calibration furnished no clear gain in this evaluation." | Nêu số (Brier 0.1210 → 0.1211) — đã có; thêm: nhưng có lợi theo thời gian (Table 8: log-loss skill 0.131 → 0.152) |
| 6 | "Review workload. The fixed-budget comparison finds many risky products among the first few alerts." | Số: top 1% ≈ 93% precision; top 5% 75.0% |
| 6 | RQ3 chỉ nêu −0.0072 so với CV cutoff | Nêu thêm −0.0296 (so với pre-2018), −0.1794 (so với không cảnh báo), −0.0858 (so với top 5%) |
| Table 12 | "the fixed review horizon conditions coverage" | Viết lại bằng câu đơn giản |
| Table 12 | "Chronological fit/calibration sizes 14,317/2,247" | Giải thích hai con số này (14,317 + 2,247 = 16,564 ≠ 17,868) |
| 5.5 | "Labelling incurs 1 for a false alert and 3 for missing RISK." | Viết lại: "A false alert costs 1 unit and a missed RISK costs 3." |
| A.1 | "…established in random-fold evaluation conditional on the fits." | Câu thông thường |

### 3.7. Các thuật ngữ và đặt tên

- Đã có Table 2 phân biệt "mixture" và "rank ensemble": tốt. Tiếp tục áp dụng trong Abstract, Table 4 (hiện ghi "Rank ensemble" nhưng thân bài còn nói "mixture").
- "Historical" bị dùng cho nhiều nghĩa: "historical study", "historical refit", "historical thresholds", "historical CatBoost rule". Chọn một: "cross-validation study", "refit protocol", "pre-2018 threshold".
- "Earlier"/"revised": "Earlier refit experiments", "Earlier studies inspected the dates", "The revised MiniLM input", "the archived CV cutoff". Nên dùng tên mô tả ("refit protocol", "short-input MiniLM", "stacked MiniLM").
- Thống nhất thì: Abstract dùng quá khứ, methods dùng thì hiện tại ("We fit", "We choose"). Chọn một.

### 3.8. Cảnh báo về cách trình bày xác suất

**Table 22.** Mười sản phẩm hàng đầu có "calibrated score" 0.9737–0.9825 và cột "Above 0.25". Trong CV, precision của top 1% chỉ ≈ 93% và top 5% = 75% (Fig 3, Section 5.2). Điểm 0.98 cao hơn mọi mức precision quan sát được. Đây là kết quả ngoại suy của sigmoid ở đuôi. Hãy thêm một chú thích: "scores near 1 are extrapolations of the sigmoid and exceed the precision observed in the top 1% (≈ 93%); they should be read as rankings, not as probabilities", và không trình bày ASIN cụ thể như dự báo.

---

## 4. Hình, bảng, bố cục, ngôn ngữ

| Vấn đề | Chi tiết | Gợi ý |
|---|---|---|
| **Dày đặc, khó đọc** | 12 bảng và 5 hình trong 8 trang thân bài; Table 7, 8, 10 có 8–10 cột với số nhỏ | Giữ Table 7 (AP theo năm); chuyển Table 8 sang phụ lục hoặc rút còn 4 cột; thay Table 10 bằng hình cột "tiết kiệm so với No alerts" |
| **Table 10** | "Alerts (Δ)" gộp "161 / 11.0% / +47" | Tách 3 cột; chú thích rõ "Δ so với pre-2018 cutoff" |
| **Table 7** | Cột "RISK / test" (189/1,468) không rõ | Đổi thành "RISK n" và "Test n" |
| **Table 8** | Hai giá trị raw/sigmoid trong một ô | Tách cột hoặc dùng một bảng nhỏ riêng |
| **Fig 1** | Đã cải thiện; có thể thêm nhánh PrefixSpan và đầu ra `queue` | Thêm hai khối |
| **Fig 5** | Hai panel nhỏ, chú giải chồng đường | Tách làm hai hình; vẽ "cost saving vs No alerts" |
| **Khoảng trắng** | Cuối trang 2, 3, 6, 7 có khoảng trống | Điều chỉnh float; đặt ARFF cùng 3.2 |
| **Chú thích hình/bảng** | Nhiều caption dài như đoạn văn | Caption 1–2 câu; ý giải thích đưa vào thân bài |
| **Chủ đề "Course/Semester"** | Template có hai dòng đầu | Thêm dưới tiêu đề: "Course: IT160IU – Data Mining; Semester: Fall 2026" |
| **Phong cách** | Nhiều câu dài nhiều mệnh đề phụ, ví dụ ở 5.3 | Chia câu; dùng một thuật ngữ cho một khái niệm |

---

## 5. Cấu trúc đề xuất (khớp template, giữ nội dung hiện có)

```
Title, authors, Course/Semester, Abstract
1. Introduction
   (đoạn khái niệm) · Objective · Dataset used · Research questions · Roadmap
2. Data Pre-Processing
   2.1 Raw Data Overview        [Table: 10 trường + thống kê; khoảng thời gian; phân phối sao]
   2.2 Data Cleaning Process    [Missing values · Duplicates · Outliers; Table 1; Fig 2 + lời đọc]
   2.3 Data Transformation      [Chuẩn hóa · Mã hóa · Chọn/xây dựng đặc trưng; Table 2]
   Output                       [Table 3 (mẫu dữ liệu sạch), file đầu ra]
3. Classification/Prediction Algorithm
   3.1 Model Selection          [J48, SimpleLogistic, Bagging, RF; lý do chọn]
   3.2 Implementation Process   [Các bước ARFF → Weka; ARFF mẫu; Challenges]
   3.3 Results                  [Bảng accuracy/precision/recall/F1/runtime; cây 3 lá; tie diagnostics]
4. Improvement of Results
   4.1 Methodology              [4.1.1 Logistic/CatBoost · 4.1.2 Text stack · 4.1.3 PrefixSpan (bảng mẫu) · 4.1.4 Mixture/Lean/Policy]
   4.2 Comparison of Results    [Initial vs improved: bảng + biểu đồ; Table 5 mở rộng]
5. Model Evaluation
   5.1 Performance Metrics      [10-fold: accuracy, precision, recall, F1, AP, ROC-AUC, runtime cho mọi mô hình]
   5.2 Analysis of Results      [Diễn giải · đánh đổi · low_count · ngân sách · coefficient · learning curve (Table 14)]
   5.3 Annual out-of-time evaluation
   5.4 Paired temporal effects
   5.5 Operating policy and coverage
6. Conclusions
   Key findings · Achievement of objectives · Lessons learned · Limitations · Future improvements
7. References   [URL/DOI đầy đủ; Weka docs/tutorials; Quinlan; JPype; wrapper; hashing]
Appendix A. Instructions for running and reproducibility  [Bảng lệnh; code snippets; path verification; artifacts]
Appendix B. Team contributions
Appendix C. Additional experiments  [Table 13–17, 21–22; Fig 6]
```

Ngân sách trang gợi ý: thân bài (Section 1–6) ≈ 9–10 trang; References ≈ 1.5; Appendix ≈ 3–4. Thêm mới ≈ 2 trang (3.3, 4.1.3, 4.2, 5.2) có thể bù bằng cách chuyển Table 8, 14 (thân bài vài dòng), 16, 21 sang phụ lục.

---

## 6. Gợi ý viết lại

**Abstract (gợi ý):**

> We used the first ten reviews of an Amazon appliance to predict whether at least two of the next five would receive one or two stars. Of 17,868 products with complete follow-up, 3,366 (18.84%) were positive. On the same ten folds, a Weka J48 tree reached average precision (AP) 0.382, Weka SimpleLogistic 0.512, and ridge Logistic regression with cross-fitted review text 0.533. CatBoost did not help (−0.0028 over 30 paired splits, corrected 95% CI [−0.0080, +0.0024]), and PrefixSpan sequence patterns added no measurable signal (−0.0001). Text raised AP by +0.0206 in cross-validation but only by +0.0045 [−0.0024, +0.0112] in annual out-of-time replays; mixing the text score with the rating-only score gave +0.0082 [+0.0032, +0.0129]. Reviewing the top 5% of products yielded 75.0% precision and 20.1% recall; calibrated scores with a 0.25 cutoff cut expected 3:1 cost by 0.179 per product against issuing no alerts. Code: <URL>.

**3.3 Results (mở đầu gợi ý):**

> On the ten folds, the default J48 reached accuracy 83.4%, RISK precision 68.3%, recall 22.5% and F1 0.338 in 187 ms of fitting. It produced only 15.5 distinct scores per fold, so ties limit ranking (AP 0.382; 0.316 to 0.694 under pessimistic and optimistic tie orderings). The exported tree has three leaves and depth 2: products with `low_ratio ≤ 0.2` are NORMAL, and among the rest those with `mean_rating ≤ 3.2` are RISK. Accuracy hardly separates the Weka models (83.4–83.6%); ranking does: bagged J48 reaches AP 0.446, depth-six RandomForest 0.509 and SimpleLogistic 0.512.

**6. Future improvements (gợi ý gạch đầu dòng):**
- Prospective cohort to promote the mixture/lean scorer and fix a retraining schedule.
- Versioned catalog attributes (store, category) to test the small catalog gain.
- A second category with enough RISK cases for transfer.
- Joint use of TF-IDF and short-excerpt MiniLM scores (MiniLM alone added +0.0042 over context).
- Sequence mining over richer events (rating, text sentiment, variant change, gap) with discriminative pattern selection.

---

## 7. Checklist trước khi nộp

**Cấu trúc theo template**
- [ ] Đúng 7 section + Appendix với đúng tên tiểu mục template.
- [ ] 1: khái niệm + Objective + Dataset used.
- [ ] 2: bảng trường dữ liệu; missing values/duplicates/outliers; chuẩn hóa/mã hóa/chọn đặc trưng; **Output**.
- [ ] 3.1 có lý do chọn; 3.2 có các bước + thách thức; **3.3 có accuracy, precision, recall, runtime**.
- [ ] 4.1 có mô tả PrefixSpan đầy đủ + bảng mẫu; **4.2 Comparison of Results**.
- [ ] 5.1 có **F1** và runtime cho mọi mô hình; **5.2 Analysis of Results**.
- [ ] 6: key findings, lessons, future improvements, reflect on objectives.
- [ ] 7: URL/DOI hiển thị, Weka docs/tutorial, Quinlan, công cụ.
- [ ] Appendix: code snippets, hướng dẫn chạy đầy đủ, **Team contributions**.

**Nội dung và nhất quán**
- [ ] Mọi con số lập luận có trong PDF (không dựa "archived evidence").
- [ ] Bảng "Release decision" giải thích vì sao mô hình phát hành khác mô hình đạt tiêu chí thời gian.
- [ ] Table 14 được đọc trong thân bài.
- [ ] Chú thích Table 22 về đuôi sigmoid.
- [ ] Xóa "earlier/revised/historical" mơ hồ; thống nhất thì.

**Trình bày**
- [ ] Table 10 tách cột; Table 7 đổi tên cột; Fig 5 tách hoặc phóng to.
- [ ] Sửa khoảng trắng; caption ngắn.

**Nộp bài**
- [ ] `yourMemberIDs_Names/report.pdf` + `code/`.
- [ ] Chạy lại từ ZIP sạch (Windows + WSL đã có bằng chứng).

---

## Phụ lục — Kiểm tra số liệu và so sánh với lần 5

### Các sửa chữa đã thực hiện từ lần 5 (ghi nhận)

| Lỗi lần 5 | Tình trạng lần này |
|---|---|
| Câu bị vỡ ở 5.3 | **Đã sửa**: "decision date −0.0045, time decay +0.0046, catalog context +0.0026" |
| Nhãn "v3" trong thân bài; "previously" | Phần lớn đã bỏ (còn trong tên file/đường dẫn) |
| Caption Table 11/16 trỏ tới cột không có | Đã sửa |
| RandomForest không có số | Đã có (0.5086) |
| ARFF khác Table 3 | Đã khớp (hai sản phẩm) |
| Hàng 2022/2022+ trùng | Đã bỏ |
| Abstract hai con số / "34%" | Đã thay bằng Abstract mới (không còn "34%") |
| Bằng chứng đường dẫn/Linux | Đã có (A.2) |
| Tên "blend" mơ hồ | Table 2 phân biệt "mixture" và "rank ensemble" |
| Tham khảo thiếu (Landwehr, Breiman, Platt, MiniLM, …) | Đã thêm |
| Giải thích dấu hệ số | Table 15 |
| MiniLM thiết kế yếu | Làm lại (Table 17) |
| Learning curve, đối chứng 5-fold, shadow run, AUC cửa sổ chưa hoàn tất | Có (Table 14, 21–22) |
| **Đóng góp thành viên** | **Vẫn chưa có** |

### Kiểm tra số liệu

| Kiểm tra | Kết quả |
|---|---|
| 2,128,605 − 22,657 = 2,105,948; 94,319 − 76,439 − 12 = 17,868; 3,366 + 14,502 = 17,868 | Khớp Table 1 |
| Table 7: Σ test n = 1,468 + 1,338 + 1,689 + 2,595 + 2,704 + 2,614 + 2,247 = 14,655; Σ RISK = 2,893; 2,893/14,655 = 19.7% | Khớp pooled |
| Prevalence từng năm = RISK/test n (12.9%, 15.4%, 16.8%, 16.7%, 23.3%, 23.1%, 24.4%) | Khớp Table 8 |
| Table 10: "None" = 3 × prevalence; "All" = 1 − prevalence (cả 7 năm) | Khớp |
| Table 10: alert share = alerts / test n (161/1,468 = 11.0%; 895/2,614 = 34.2%; 698/2,247 = 31.1%) | Khớp |
| Table 11: trung bình theo n của (Sigm. − Pre-18) ≈ −0.0293; (Sigm. − CV cut) ≈ −0.0068; (Sigm. − Learn) ≈ −0.0012 | Khớp −0.0296, −0.0072, −0.0012 (làm tròn) |
| Table 9: pooled ΔAP = AP pooled (Table 7) khác nhau: Text − Base 0.505 − 0.501; Lean − Base 0.510 − 0.501; Mixture − Base 0.509 − 0.501 | Khớp +0.0045, +0.0092, +0.0082 (làm tròn) |
| 91 tháng: 12×6 + 19 = 91 | Khớp |
| Table 13: refit text − base: 0.4544 − 0.4570 = −0.0026; 0.5320 − 0.5198 = +0.0122; 0.5979 − 0.5992 = −0.0013 | Khớp |
| Table 4 vs Table 5: Text vs base 0.5326 − 0.5112 = 0.0214 (10 fold) vs 0.0206 (30 split) | Phù hợp |
| 5.5: 524 / 1,365 = 38.4%; 479 sản phẩm = 103 + 168 + 208 | Khớp |
| 5.5: 17,868 / 23,342 = 76.55% | Khớp |
| Table 14: random 5-fold text − base: 0.5312 − 0.5106 = +0.0206; title-group +0.0128 → giảm ≈ 38% | Do mình tính |
| Table 2: Pruned 6 + 9 = 15; Lean 15 + 3 = 18; Text 28 + 10 = 38 | Khớp |
| Table 12: 14,317 + 2,247 = 16,564 ≠ 17,868 | Chưa giải thích trong report |
| Log-loss skill 18.8% (CV) / 18.7% (2022+): bảng Table 8 cho 2022+ raw 0.187 | Khớp |

Bộ số liệu nhất quán nội bộ. Điều còn thiếu không phải là thí nghiệm mà là **hình hài của report theo template**: các mục bắt buộc (kết quả Weka, F1, Comparison of Results, Analysis of Results, khái niệm/Objective, sequence mining, Output, Weka docs, đóng góp thành viên) cần có mặt ngay trong PDF.
