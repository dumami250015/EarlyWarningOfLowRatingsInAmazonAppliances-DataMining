# Đối chiếu bản phản biện v3

## Pipeline và mã nguồn

| Mục | Cách xử lý và nơi kiểm chứng |
| --- | --- |
| P1 | Abstract, hình thang AP và kết luận so Logistic với mô phỏng beta-binomial. Tỷ lệ AP chuẩn hóa dùng cùng prevalence. Diễn giải có điều kiện theo mô hình mô phỏng. [Oracle](../code/runs/study_cv/oracle.json) |
| P2 | Mô hình phàn nàn cấp review dùng 2.105.948 lượt sạch trước khi áp bộ lọc parent của từng fold. Thêm độ lệch text–sao, lexicon đếm lượt riêng biệt và Logistic hợp nhất numeric/TF-IDF. Nhánh MiniLM đóng băng tách khỏi bundle triển khai. [Mô hình review](../code/study_complaints.py) · [Thử nghiệm đặc trưng](../code/study_v3.py) |
| P3 | Bỏ từng cột text và cả nhóm review-level. Đo riêng nhánh bốn view cố định có thể giảm chi phí trích xuất. Ngưỡng −0,001 AP được so với cận dưới của khoảng ghép cặp. [Thời gian và AP](../code/runs/study_v3/variant_metrics.csv) |
| P4 | Thử numeric gọn, tương tác nhóm ít lượt thấp, ridge/lasso/elastic net và hệ số chuẩn hóa. Báo giới hạn hội tụ của tìm kiếm khám phá. [So sánh](../code/runs/study_v3/contrasts.csv) · [Hệ số](../code/runs/study_v3/coefficients.csv) |
| P5 | Thêm Logistic text với Logistic base/context, blend với Logistic text, context với base của cả hai họ, Logistic text với Weka J48 và Weka selector. [So sánh ghép cặp](../code/runs/study_v3/contrasts.csv) |
| P6 | Dùng Logistic text cho budget, ba chính sách ngưỡng, cost và reliability. Thêm khoảng bootstrap theo sản phẩm, Brier/log loss raw và sigmoid. [Chi phí](../code/runs/study_v3/logistic_policies.csv) · [Khoảng](../code/runs/study_v3/operation.json) |
| P7 | Năm mốc lịch, ba cửa sổ test rời, ngưỡng học trước năm 2018, log loss/Brier và cluster bootstrap cho cụm tiêu đề. Có khoảng cho các đối chứng năm 2021. [Lịch](../code/runs/study_v3_transfer/calendar.csv) · [Mốc và khoảng](../code/runs/study_v3_transfer/intervals.csv) |
| P8 | So Logistic base/text và tín hiệu phàn nàn ở nhóm 0–2. Báo AP, precision trong lát cắt, recall ngưỡng 0,5. Mô tả phương pháp specialist của nghiên cứu đối chiếu. [Lát cắt](../code/runs/study_v3/logistic_slices.csv) |
| P9 | So tổn thất nhị thức và nhãn một phần trên cùng nhãn test. Kết luận riêng về phần tăng nhỏ của các cách mã hóa nhãn. [Sensitivity](../code/runs/study_v3/contrasts.csv) |
| P10 | Ba inner-fold Weka, Bagging(J48), `DECISIONTREE.model` và `WEKA_LOGISTIC.model`. Cây xuất có 3 lá, sâu 2. [Weka](../code/runs/study_v3_weka/) |
| P11 | SD mẫu theo fold, phân biệt 10 fold và 30 lần chia, khoảng t danh nghĩa với phụ thuộc đã hiệu chỉnh, và hai cột p thô/Holm. [Báo cáo](../report.pdf) |
| P12 | Thay đồ thị can thiệp từng biến bằng hệ số Logistic và hoán vị theo khối rating/text. [Hoán vị](../code/runs/study_v3/group_permutation.csv) |
| P13 | Thử chuyển giao cố định sang Gift Cards sau khi loại ID trùng. Nêu giới hạn về độ bao phủ, nhóm tiêu đề và lịch sử chỉnh sửa review. [Ngoại bộ](../code/runs/study_v3_external/) |
| P14 | Bổ sung launcher POSIX, các lệnh với đường dẫn tương đối/tuyệt đối, JSON đầu ra, phạm vi kiểm thử Windows và thời gian thực nghiệm. [Lệnh chạy](../code/README.md) |

## B.7. Rà nội dung và bố cục PDF

| Tiêu chí | Vị trí |
| --- | --- |
| Mô hình nhất quán và oracle | Abstract, mục 5.1–5.5 và kết luận bám Logistic text. Mốc mô phỏng có giả định rõ ràng. |
| Cặp đối chứng và thống kê | Mục 4.2 có cặp bổ sung và p thô/Holm. Bảng chính ghi SD mẫu và dùng 10 fold. Kiểm định chính dựa trên 30 split. |
| Chính sách, lát cắt và thời gian | Mục 5.1–5.3 ghi tên mô hình và ý nghĩa từng ngưỡng hoặc lát cắt. |
| Mô tả thực nghiệm phụ | Mục 4.3 định nghĩa text views, specialist, phụ trợ theo sao, cụm tiêu đề, trọng số lịch và các lần thử theo nhãn. |
| Tài liệu, giọng văn và chứng cứ dư | Bỏ các tham chiếu treo về XGBoost, Conv1D và các con số không còn nguồn trong báo cáo. Chuẩn hóa trích dẫn và sắp theo họ tác giả. |
| Đáp ứng template | Mục 2 có thống kê, EDA và ví dụ sạch hai nhãn. Mục 3 có hai file Weka, luật cây, ARFF và đánh giá. Phụ lục A chứa lệnh, lược đồ, hai dòng minh họa và JSON đầu ra. |
| Hình và bố cục | Sơ đồ pipeline, EDA mở rộng, hình oracle, hệ số/hoán vị theo nhóm, hiệu theo ngân sách và tiết kiệm cost. |

Phạm vi B.7 bỏ phần đóng góp thành viên và phần Chạy lại theo yêu cầu của nhóm.

## Đối soát kết quả

- Đã tái lập AP của Logistic text trên đủ 30 fold và khớp score ngoài mẫu cho 17.868 sản phẩm của lượt đầu. Logistic text đạt AP 0,5323, tăng 0,0178 so với Logistic context. Cận trên của chênh CatBoost − Logistic là +0,0024, dưới biên ưu tiên +0,003.
- Thêm complaint score thay đổi −0,0005 AP. Lexicon cho +0,0008 với khoảng danh nghĩa 95% từ −0,0013 đến +0,0029. Nhánh bốn view giảm thời gian từ 36,4 xuống 10,3 giây/fold, với cận dưới AP −0,0039 so với biên chấp nhận −0,001. Giữ nguyên bundle Logistic text.
- Logistic theo năm có chênh lệch AP từ −0,0070 đến +0,0076. Năm khoảng từ các cửa sổ lồng nhau đều chứa 0. Cửa sổ rời 2020–2021 cho +0,0122 AP với khoảng từ +0,0032 đến +0,0211.
- Ngưỡng cost 3:1 cảnh báo 22,3% và tìm được 54,7% sản phẩm RISK trong phép kiểm tra 10 fold. Chi phí 0,376 trên mỗi sản phẩm, so với 0,565 khi không cảnh báo.
- SimpleLogistic của Weka đạt AP 0,5115, Bagging(J48) đạt 0,4456 và quy trình xuất cây J48 đạt 0,3764. Cả hai file Weka đã được nạp lại và xác nhận điểm mẫu.
- MiniLM cho AP 0,4970 với ngữ cảnh, so với 0,5148 của ngữ cảnh độc lập trên cùng fold. Gift Cards có 459 sản phẩm và 41 RISK, với AP base 0,4016 và text 0,4856. Đây là một kiểm tra chuyển giao quy mô nhỏ. [MiniLM](../code/runs/study_v3_minilm/metrics.csv) · [Gift Cards](../code/runs/study_v3_external/metrics.csv)
- 18 kiểm thử Python đạt. Đã kiểm tra trực quan đủ 14 trang, xác nhận liên kết GitHub cuối Abstract và xác nhận đoạn ARFF chứa cả hai nhãn trên một trang. Đã kiểm tra CRC của ZIP và đối chiếu SHA-256 giữa PDF chính, bản trong thư mục nộp và bản trong ZIP.
