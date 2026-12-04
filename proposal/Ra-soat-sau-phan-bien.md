# Đối chiếu sau phản biện

Đối chiếu với [nhận xét của nhóm](Danh_gia_Pipeline_va_Report.md), [pipeline cập nhật](Pipeline-Final-Project-Data-Mining.md) và [báo cáo](../report.pdf). Các kết quả mở rộng dùng cùng bài toán chính và giữ các kết quả cũ để so sánh theo cặp.

## Rà soát pipeline và mã nguồn

| Nhận xét | Thay đổi và bằng chứng |
| --- | --- |
| P1. Giả thuyết bão hòa thông tin | Ablation cố định mở rộng từ điểm và thời gian sang ngữ cảnh có thể quan sát và văn bản. Đọc kết quả theo CI, tránh suy ra giới hạn tuyệt đối từ một nhóm mô hình. [Tóm tắt](../code/runs/revision_cv/summary.csv) |
| P2. Nhiễu và cửa sổ nhãn | Ba phân tích nhãn thay thế, phân bố thời gian đến kết quả, nhóm số lượt thấp lịch sử và mô phỏng Beta–Binomial với ba tiên nghiệm. Oracle chỉ có ý nghĩa dưới giả định mô phỏng. [Nhãn thay thế](../code/runs/revision_cv/alternate_outcomes.csv) · [Oracle](../code/runs/revision_diagnostics/oracle_simulation.csv) |
| P3. Đặc trưng nghèo và tương quan | Dùng độ phân tán, xu thế, recency, khoảng cách thời gian, biến thể và reviewer dạng tổng hợp. Logistic chuẩn hóa trong train và bỏ một cột tỷ lệ. Có test thay đổi tương lai và test khóa lựa chọn mẫu. [Đặc trưng](../code/revision_data.py) · [Kiểm thử](../code/tests/test_revision.py) |
| P4. Thiếu ngữ cảnh | Thêm verified purchase, độ dài văn bản và điểm TF-IDF/logistic cross-fit. Khảo sát nguồn xác nhận giá là snapshot lúc crawl, votes thiếu lịch thời điểm và metadata không có lịch sử phiên bản. Chúng được loại khỏi dự báo, cùng với thống kê toàn vòng đời. [Tài liệu nguồn chính thức](https://amazon-reviews-2023.github.io/) · [Mã cross-fit](../code/revision_features.py) |
| P5. PrefixSpan | Đối chiếu 32 mẫu gốc, loại trùng ý nghĩa khi diễn giải. Bản mở rộng dùng tiền tố liên tiếp, năm lượt cuối, năm sao và hai nhóm gap. Chọn 12 mẫu theo thông tin tương hỗ trong train, support 1%, xuất tần suất và vị trí khớp. [Mẫu cũ](../code/runs/revision_diagnostics/legacy_patterns_fold_01.csv) · [Mẫu mới](../code/runs/revision_cv/patterns.csv) |
| P6. Vận hành ở ngưỡng 0,5 | Đối chiếu raw/0,5, sigmoid/0,5, F2 và chi phí 3:1. Các ngưỡng và sigmoid dùng điểm OOF trong train. Báo đổi precision, recall, Brier, log loss, F1-RISK. [Chỉ số](../code/runs/revision_cv/summary.csv) |
| P7. Baseline Weka và đơn giản | Tám cấu hình Weka cùng ARFF, J48 mặc định và Laplace, cây khác, ensemble và Logistic. Thêm hai score một biến, Beta–Binomial và logistic chuẩn hóa. Weka Logistic đứng đầu trong tập cấu hình khảo sát, không tuyên bố thắng một phép chọn mô hình độc lập. [Weka](../code/runs/revision_weka/summary.csv) |
| P8. Độ bất định | Ba phân hoạch × 10 fold cho ablation CatBoost và hai tương phản PrefixSpan gốc. Dùng hiệu chỉnh Nadeau–Bengio, Holm, báo số cặp, Δ, CI, p. Seed 42, 43, 44 thay cho một lần chia cố định trong phân tích độ nhạy. [Hiệu chỉnh mới](../code/runs/revision_cv/paired_intervals.csv) · [Gốc](../code/runs/revision_legacy/paired_intervals.csv) |
| P9. Chỉ số | AP, ROC-AUC, F1-RISK, PR, top 1/5/10%, gain, Brier/log loss, AP chuẩn hóa, phân nhóm lịch sử và importance. [Chẩn đoán](../code/runs/revision_diagnostics/) |
| P10. Tham số | Tìm kiếm lồng nhau giới hạn cho full CatBoost, thử trọng số và chính quy hóa với early stopping. Thêm XGBoost có ràng buộc đơn điệu. Phân tích cặp cố định giữ chung tham số để tách hiệu ứng đặc trưng. [Inner search](../code/runs/revision_cv/inner_search.csv) |
| P11. Thiên lệch đủ nhãn | Định lượng tỷ lệ sản phẩm đủ điều kiện, đối chiếu phân phối và chấm thử nhóm 10–14 lượt bằng mô hình lịch sử. Nhóm chưa đủ năm lượt tương lai không tham gia tính AP. [Đối chiếu cohort](../code/runs/revision_diagnostics/unlabeled_shift.csv) |
| P12. Shift theo lịch | Ba mốc 2019–2021, tách mẫu giao mốc, kiểm tra prevalence, Brier, AP/lift và bootstrap sản phẩm. Sự phụ thuộc giữa ba tập test được nêu trong report. [Kết quả lịch](../code/runs/revision_calendar/calendar_metrics.csv) |
| P13. Đo thời gian | Báo fit, score, ARFF, thời gian học đặc trưng và median/p95 sau fold 1. Tách tiền xử lý thô và ghi loại đo từng instance/batch. Thời gian Weka kết hợp mốc ghi ARFF đã lưu với thời gian đọc/fit/score đo lại. [Thời gian Weka](../code/runs/revision_weka/metrics.csv) · [Thời gian mở rộng](../code/runs/revision_cv/metrics.csv) |
| P14. Phân tích lỗi | Nhóm 0, 1, 2, 3 và 4+ lượt thấp, tính FN không có lượt thấp, lấy sáu ca FP và sáu ca FN bằng seed 42. Diễn giải tín hiệu quan sát thay vì gán nguyên nhân thiếu chứng cứ. [Phân nhóm](../code/runs/revision_diagnostics/errors_by_history.csv) · [Mẫu lỗi](../code/runs/revision_diagnostics/sample_errors.csv) |
| P15. Chạy lại và bàn giao | Kiểm thử JDK 17.0.4.1, launcher Windows và hướng dẫn Python trực tiếp, thử đường dẫn và reload trong gói nhẹ. Việc xác nhận trên một máy vật lý khác hoặc giới hạn tải lên Blackboard cần thông tin ngoài workspace. [Bằng chứng đóng gói](../code/runs/revision_package_verification.json) |
| P16. Cleaning và EDA | Báo giá trị bất thường hợp lệ, lý do giữ, quy tắc tie và duplicate, chuẩn hóa, chọn cột; EDA sáu ô. [EDA](../code/runs/revision_diagnostics/eda.png) |

## Rà soát report

- **B.1 và B.4**: giữ bảy mục template; thêm mười trường gốc, năm mẫu sạch, ARFF, tham số/độ sâu J48, screening Weka, ví dụ sequence support/lift, F1-RISK và bằng chứng đường dẫn/binary.
- **B.2, B.3 và B.6**: viết lại abstract, analysis và conclusions từ số chạy thực tế. Phân biệt trung bình fold với chỉ số gộp, đọc cutoff theo prevalence và AP chuẩn hóa. Nêu rõ kết quả PrefixSpan gốc đổi dấu trong nested search, trả lời từng câu hỏi nghiên cứu và bổ sung giới hạn/lessons learned.
- **B.5**: thống nhất trích dẫn tác giả–năm. Thêm nguồn sơ cấp cho C4.5, Weka, PrefixSpan, PR, inference hiệu chỉnh và các thư viện liên quan.
- **B.7**: quy trình chạy lại, bố cục PDF và ZIP được kiểm tra theo bằng chứng. Bảng đóng góp ghi xác nhận còn thiếu nếu nhóm chưa cung cấp nhiệm vụ và người rà soát cụ thể; lịch sử Git không đủ để quy kết theo từng người.
