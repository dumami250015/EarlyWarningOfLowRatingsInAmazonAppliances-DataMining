# Đối chiếu bản phản biện v2

## Pipeline và mã nguồn

| Mục | Thay đổi và bằng chứng |
| --- | --- |
| Q1 | Logistic chuẩn hóa chọn C trong train, CatBoost cùng bộ đầu vào và blend hạng. Các cặp base/context/text có 30 fold ghép cặp và hiệu chỉnh Holm. [So sánh](../code/runs/study_cv/contrasts.csv) |
| Q2 | Tách kênh toàn bộ, review thấp, gần nhất, title và char n-gram. Mô hình cấp review chia theo sản phẩm, gộp năm thống kê. Có đối chiếu C/min_df, baseline latent semantic train-only, AP/AUC text-only và lexical probe. [Điểm](../code/runs/study_cv/summary.csv) · [Từ ngữ](../code/runs/study_cv/top_terms.csv) · [Latent semantic](../code/runs/study_embeddings/metrics.csv) |
| Q3 | Store/category là thử nghiệm phụ với target encoding OOF làm trơn. Chỉ dùng title catalog cho nhóm kiểm tra. Tệp nguồn chính thức và checksum nằm trong manifest. Giá và thống kê tích lũy được loại khỏi mọi predictor. [Nguồn](../code/runs/study_cv/manifest.json) · [Thời gian](../code/runs/study_transfer/calendar.csv) |
| Q4 | Duy trì PrefixSpan và thử chuỗi giàu thông tin với ratings, gap, verified và thay đổi variant. Bundle chính bỏ sequence columns. [Mẫu](../code/runs/study_cv/patterns.csv) · [So sánh](../code/runs/study_cv/contrasts.csv) |
| Q5 | Báo precision/recall cho 1/5/10/20/30% và so các ngưỡng theo FN:FP từ 1:1 đến 10:1. Có ba chính sách tham chiếu và báo tỷ lệ alert cùng recall F2. Gói chạy dùng score thô. [Ngân sách](../code/runs/study_cv/budget.csv) · [Chi phí](../code/runs/study_cv/cost.csv) |
| Q6 | Chuyên biệt cho sản phẩm có 0–2 review thấp. Báo AP lift, precision tại ngân sách 5%, recall 0,5 và CI Wilson của risk prevalence. [Lát cắt](../code/runs/study_cv/slices.csv) |
| Q7 | Năm mốc forward holdout, AP thô/chuẩn hóa/lift, CI bootstrap, decay 730 ngày, thời điểm review 10 và cụm title. Cụm title là phép kiểm tra độ nhạy, không xác định họ sản phẩm thật. [Theo lịch](../code/runs/study_transfer/calendar.csv) · [Cụm title](../code/runs/study_transfer/title_clusters.csv) |
| Q8 | So sánh score ordinal, binomial loss trên 0–5 lượt và binomial loss bổ sung nhãn một phần. Ước lượng beta-binomial đồng thời hai cửa sổ, báo khoảng mô phỏng có điều kiện. Giải thích Beta-Binomial và low share trùng thứ hạng. [Nhãn và oracle](../code/runs/study_cv/) |
| Q9 | Chọn cấu hình Weka bằng AP inner CV, ghi độ nhạy tie và cung cấp J48 riêng theo yêu cầu Step 2. [Thông số và lựa chọn](../code/runs/study_weka/) |
| Q10 | Tìm kiếm theo fold, đối chứng tuned/fixed, ablation thêm/bỏ theo nhóm, thử bỏ neutral/span, permutation AP và partial-dependence. [Thông số](../code/runs/study_cv/settings.csv) · [Nhóm đặc trưng](../code/runs/study_cv/feature_ablation.csv) · [Diễn giải](../code/runs/study_cv/explanations.csv) |
| Q11 | Tiền xử lý 4.109 sản phẩm có 1–4 lượt kết quả để kiểm tra binomial partial-label trên phân hoạch giữ nguyên nhãn test. Phạm vi suy luận chính là cohort đủ nhãn. |
| Q12 | Tách stack, fit, score và chi phí lựa chọn. Đo median/p95 suy luận sau warm-up, khác với thời gian nạp model. [Suy luận](../code/models_text/latency.json) |
| Q13 | Dùng tên model theo phương pháp và ghi schema JSON, gồm ví dụ chứa văn bản. Có giới hạn nền tảng Windows trong hướng dẫn. Raw, metadata tải về, workspace có text và môi trường thực thi được giữ ngoài gói nộp. |

## B.7. Rà soát nội dung, template và trình bày

| Hạng mục | Vị trí trong báo cáo |
| --- | --- |
| Cặp Logistic base/full và baseline Weka chính thức | Mục 3 và 4.2. J48 có tên tệp, tham số và độ nhạy của điểm hòa. |
| Abstract về F2, sequence và lịch | Abstract nêu tỷ lệ cảnh báo cùng recall F2, kết quả sequence và dải chênh lệch AP theo lịch. |
| Ngân sách và chi phí | Mục 5.1 có bảng nhiều mô hình, ba hàng chuẩn so sánh chi phí và biểu đồ độ nhạy theo FN:FP. |
| Bảng đặc trưng và giải thích mô hình văn bản | Mục 2.3 và 4.1. Các kênh từ ngữ, character và review-level có bảng AP/ROC AUC trong mục 4.2. |
| ARFF có dữ liệu, thách thức tích hợp và mẫu làm sạch | Mục 2.3 minh họa cả hai nhãn. Mục 3.2 giữ phần khai báo và dữ liệu ARFF trên cùng trang. |
| Schema và ví dụ predict đầy đủ | Phụ lục A có lược đồ, mảng JSON mười review, lệnh chạy và tên binary. |
| Một bảng chính, chia mục phân tích | Mục 4.2 tập trung kết quả chính. Mục 5.2–5.5 tách lỗi, thời gian, thiên lệch chọn mẫu và độ nhạy theo nhãn. |
| Hình và nguồn | Hình AP có khoảng hiệu chỉnh. Heatmap ghi hệ số và thanh màu. Chỉ một hình precision–recall cho các mô hình chính. Tài liệu tham khảo hiển thị DOI/URL. |

Phạm vi rà soát B.7 áp dụng theo yêu cầu hiện tại, bỏ phần đóng góp thành viên và mục Chạy lại. Kết quả chạy thực nghiệm mới, kiểm thử mô-đun và kiểm tra PDF dùng để xác nhận các thay đổi của nghiên cứu.

## Đối soát số liệu

- 30 fold ghép cặp hoàn tất trên 17.868 sản phẩm (3.366 RISK). Tái tính 210 kết quả AP/ROC AUC từ dự đoán ngoài mẫu của đợt 10 fold đầu. [Kiểm tra dự đoán](../code/runs/study_figures/prediction_audit.json)
- Logistic text đạt AP 0,5323 và CatBoost text đạt 0,5295. Chênh lệch CatBoost − Logistic là −0,0028, khoảng hiệu chỉnh 95% [−0,0080; +0,0024]. Logistic là lựa chọn triển khai theo quy tắc đã đặt. [So sánh ghép cặp](../code/runs/study_cv/contrasts.csv)
- Text tăng AP CatBoost 0,0161 so với context. Sequence giàu thông tin và nhãn một phần cho chênh lệch gần 0 ở các phép thử tương ứng. Metadata thêm 0,0034 AP trong 10 fold, với p Holm 0,200; kết quả giữ vai trò chẩn đoán. [So sánh ghép cặp](../code/runs/study_cv/contrasts.csv)
- Năm lần kiểm tra theo lịch cho mức tăng AP 0,0076–0,0170 khi so CatBoost text với base. Ba khoảng bootstrap không hiệu chỉnh nằm hoàn toàn trên 0. Các mốc dùng những tập test có thể chồng lấn. [Khoảng theo lịch](../code/runs/study_transfer/calendar_intervals.csv)
- Xem 5% sản phẩm xếp hạng đầu bằng Logistic text cho precision 75,0% và recall 20,1%. F2 của CatBoost text cảnh báo 53,8% và đạt recall 83,0%. [Ngân sách](../code/runs/study_cv/budget.csv) · [Ngưỡng](../code/runs/study_cv/thresholds.csv)
- 15 kiểm thử Python đạt. Hai bundle dự đoán bằng văn bản và tệp J48 đều đã nạp lại và cho kết quả với dữ liệu mẫu. Kiểm tra trực quan đủ 13 trang, xác nhận link GitHub trong Abstract và đoạn ARFF trên cùng trang. Đã kiểm tra CRC của ZIP và checksum của báo cáo trong gói nộp. [Báo cáo PDF](../report.pdf)
