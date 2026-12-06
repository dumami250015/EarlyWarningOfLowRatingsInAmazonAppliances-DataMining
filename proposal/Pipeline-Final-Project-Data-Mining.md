# Pipeline triển khai cảnh báo đánh giá thấp trên Amazon Reviews’23

## 0D. Đặc tả v5 — hiệu năng theo năm, hiệu chuẩn vận hành và kiểm toán

### 0D.1. Phạm vi và thứ tự

- Giữ định nghĩa RISK, nguồn Appliances, t10/t15, làm sạch, ghép parent, Weka/ARFF, 10 fold chung, PrefixSpan fold-local và đối chứng CatBoost. Giữ các artifact cũ làm mốc hồi cứu. Mục này điều khiển đầu ra v5. [Đánh giá độc lập v5_1](Danh_gia_Pipeline_va_Report_v5_1.md) · [Đánh giá v5_2](Danh_gia_Pipeline_va_Report_v5_2.md)
- Tạo cohort tại 01-01 00:00 UTC mỗi năm 2016–2022. Fit nếu review 15 trước đầu năm liền trước, hiệu chuẩn nếu review 10 thuộc năm liền trước và review 15 trước origin. Test từ origin đến trước origin kế tiếp; origin cuối chứa mọi quyết định 2022+ đủ nhãn. Mọi hàng test chỉ xuất hiện một lần. Lưu số n/RISK, t10/t15 và fingerprint tập con. Forward refit theo ba khoảng cũ là phân tích độ nhạy mô tả. [Rolling origin](https://doi.org/10.1016/S0169-2070(00)00065-0)

### 0D.2. Đặc trưng và chọn điểm xếp hạng

1. So Logistic base sáu cột, context 28 cột, text 38 cột, pruned 15 cột và lean 18 cột. Pruned thêm dispersion và recency vào base. Lean thêm ba điểm từ tất cả review, review thấp và ba review cuối; nhân ba cột text với 0,5 **sau chuẩn hóa** để tăng phạt ridge trên text. Tất cả dùng C=0,5.
2. Chọn mixture base–text trong lưới 0/0,25/0,5/0,75/1 bằng AP OOF trên tập fit với năm fold phân tầng theo parent. Trong từng fold OOF, sinh stack từ đầu, bao gồm TF-IDF, chọn tham số bên trong train, cross-fitting nội bộ và tầng Logistic. Chọn w thấp nhất có AP trong 0,001 của AP tốt nhất. Dựng các mô hình cuối trên toàn tập fit, chỉ gửi score ngoài mẫu sang cohort hiệu chuẩn/test. Đường AP test theo w là chẩn đoán hậu nghiệm. [Stacking](https://doi.org/10.1016/S0893-6080(05)80023-1) · [Selection bias](https://jmlr.org/papers/v11/cawley10a.html)
3. So chính mixture − base trên tất cả dự đoán test gộp, AP tính lại trên điểm, không tính từ trung bình AP vintage. Báo cả chênh lệch AP trung bình origin, context − base, text − base, mixture − text, pruned − base và lean − base. Dùng 1.000 mẫu bootstrap ghép cặp theo cụm tháng trong từng origin. Khoảng điều kiện vào các scorers đã fit; các so sánh phụ và các lát thời gian là mô tả. Gate khảo sát AP ≥0,003 và cận dưới dương; promotion còn yêu cầu dữ liệu mới chưa từng xuất hiện trong quá trình thiết kế. [Cụm thời gian](https://doi.org/10.1214/aos/1176347265)
4. Báo learning curve trên cùng test 2022+ với tập fit con 3.836/6.544/11.430 và ba seed, và trên năm fold ngẫu nhiên chung với 2.500/5.000/8.000/11.000/14.000. Subset lồng theo lớp, cùng test và cùng fitter. Kiểm độ nhạy sampling đối với mixture − base ở test 2022+ với cả ba seed ở cỡ 6.544. Thêm pruned/lean trong CV, đối chứng 5-fold cho split theo cụm, cặp specialist với Logistic text, CI cho lợi ích tại cùng ngân sách, kiểm dấu hệ số đơn biến và có điều kiện. Diễn giải MiniLM theo giới hạn thiết kế và ghi các mô hình Weka thực sự có bằng chứng.

### 0D.3. Vận hành, độ phủ và tái lập

- Từng vintage chấm raw, học cutoff thực nghiệm và fit sigmoid trên logit của điểm validation độc lập. So sigmoid/0,25, cutoff học, hai cutoff raw lưu trữ áp vào đúng cùng scorer replay, top 5%, no alerts và alert all. Ghi prevalence, alerts/tỷ lệ và cost (3·FN+FP)/n. Thêm Brier/log-loss skill so với dự báo prevalence của cohort và khoảng ghép cặp cho cost. [Chi phí](https://ijcai.org/proceedings/2001/133) · [Hiệu chuẩn](https://scikit-learn.org/stable/modules/calibration.html)
- Cung cấp scorer Logistic text cùng kiểu, fit trước 2022-01-01 theo t15, hiệu chuẩn trên quyết định từ 2022-01-01 có t15 đã chín trước lúc kết thúc snapshot. Hai fit dùng cohort rời. Default predict/queue có lựa chọn cost dùng sigmoid 0,25; queue không chọn policy xếp bằng xác suất và tuân số chỗ. Lưu binary, hash, công thức, cohort và score hiệu chuẩn. Các biến thể thô và benchmark cũ vẫn gọi bằng bundle lưu trữ. Ghi cách cập nhật cả estimator và calibrator với cùng trình tự, đồng thời đánh giá trên cohort mới.
- Kiểm toán parent chưa đủ nhãn bằng đúng quy tắc dedup và timestamp. Báo hai mẫu số, trung vị lịch sử và điểm, và chạy shadow với 1.365 parent chưa có review sau, hàng đợi top 10. So mô tả AUC trong từng số review quan sát cho 479 RISK đã biết; nhóm so sánh còn chưa biết nhãn cuối. Không dùng shadow để báo chất lượng model.
- Lưu dự đoán OOF/hiệu chuẩn/test, lựa chọn w, tham số, cohort, metrics, khoảng và manifest hash. Replay từ evidence được đóng gói kể cả khi raw không đi kèm. Xác minh output tương đối/tuyệt đối từ ngoài code, Weka/ARFF, ví dụ queue, vị trí binary và PDF xuất từ artifact. Giữ cấu trúc bảy phần và ghi rõ mọi giới hạn nền tảng chưa được kiểm tra. Giữ quyết định không có mục Team Contributions trong report.


### 0D.4. Bổ sung kiểm chứng theo từng phát hiện v5_2

- Giữ đánh giá theo bảy origin và một tương phản chính mixture − base trên dự đoán gộp. Thêm bảng AP chuẩn hóa `(AP - prevalence)/(1 - prevalence)`, log-loss skill và Brier skill cho Base, Context, Text và Mixture trên cùng cohort, cả trước và sau hiệu chuẩn. Skill dùng tỷ lệ RISK quan sát trong từng cohort làm mốc mô tả. AP chuẩn hóa điều chỉnh mốc của điểm xếp hạng cố định, còn thành phần cohort và khả năng phân biệt vẫn khác nhau giữa các giai đoạn. Đặt hiệu số và CI bên cạnh số khối tháng trong phần phân tích, và giữ kết quả refit ba cửa sổ làm đối chứng. [Precision–recall](https://doi.org/10.1371/journal.pone.0118432) · [Rolling-origin evaluation](https://doi.org/10.1016/S0169-2070(00)00065-0)
- Vẽ AP theo cả năm trọng số **test** cho từng origin 2016–2022, đánh dấu lựa chọn đã khóa bằng OOF. Dùng biểu đồ chênh AP so với w=0 để đọc độ phẳng theo từng năm. Hiển thị chi phí sigmoid của bốn nhóm đặc trưng và các đối chứng chính. Công bố ngưỡng raw học theo origin, số và tỷ lệ cảnh báo, chênh chi phí và khoảng gộp. Ghi sự khác biệt giữa tỷ lệ 2022+ trong replay refit và fixed-vintage từ số chính xác của hai run. [Sai lệch khi chọn mô hình](https://jmlr.org/papers/v11/cawley10a.html)
- Kiểm tra độ nhạy hoán đổi cặp điểm mixture/base theo **cả cụm tháng** trên cohort 2022+ đã cố định, với 4.096 lần tái phân bổ, `seed=2026` và công thức `(1+b)/(1+B)`. Dùng AP tính trên toàn cohort trong mỗi lần hoán đổi. Đây là thăm dò có điều kiện theo giả thiết hai nhãn mô hình có thể hoán đổi trong từng cụm. Khoảng ghép cặp chính vẫn đến từ bootstrap, và độ nhạy refit vẫn đến từ ba seed trên cùng test. [Randomization tests under symmetry](https://doi.org/10.3982/ECTA13081)
- Đánh giá trực tiếp biên không kém hơn −0,001 của nhánh pruned + bốn góc nhìn so với full Logistic text tại mười fold chung. Dựng lại đúng nhánh nhanh đã chốt, dùng cùng seed, fold và C. Đối chiếu AP từng fold với run đã lưu. Ghép dự đoán từng parent, tái lấy mẫu parent trong từng fold và dùng cận dưới một phía 95% cho biên. Phân biệt khoảng có điều kiện trên model đã fit với phân tích lặp fold hiệu chỉnh từ nghiên cứu cũ.
- Làm lại MiniLM theo thiết kế xếp chồng với cùng mười fold. Dùng encoder/tokenizer đã ghim checksum. Mỗi parent dùng mười review quan sát và tối đa 64 token gồm token đặc biệt, phân phối hạn mức token cho từng review. So Context, Context + vector trực tiếp và Context + một điểm embedding OOF. Tầng sinh điểm embedding dùng Logistic trên hai fold trong train; tầng Logistic cuối dùng điểm OOF trong train và điểm từ full outer-train cho test. Ghi AP từng fold, dự đoán, CI ghép cặp, thời gian mã hóa và thời gian fit; lưu cả phép thử MiniLM 48 token để tham chiếu thiết kế. MiniLM là nhánh thăm dò trong CV. [MiniLM](https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html) · [Model card](https://huggingface.co/sentence-transformers/all-MiniLM-L6-v2) · [Stacked generalization](https://doi.org/10.1016/S0893-6080(05)80023-1)
- Chạy thật POSIX launcher bằng một cặp ARFF bên ngoài `code/` và đối chiếu cùng file đầu ra qua Python CLI. Verifier và báo cáo lấy nền tảng từ lần thực thi. Đối chiếu báo cáo với từng mục B.8 và template, giữ abstract gọn, bổ sung bảng đối chiếu giao thức, câu kết RQ2/RQ3 và bằng chứng mới vào đúng phần phương pháp, kết quả hoặc phụ lục.

### 0D.5. Đối soát các mục v5_2 sau bổ sung

| Mục | Cách kiểm tra và kết quả dẫn xuất |
|---|---|
| P1–P2 | Bảy đợt test rời nhau và lựa chọn bằng OOF có thể tính lại từ bảng điểm. Báo cáo có đường AP theo từng trọng số và mốc w đã chọn trước khi chấm test. [Cohort và điểm](../code/runs/study_v5/) |
| P3–P5 | Chính sách mặc định dùng sigmoid + 0,25. Báo cáo ghi số cảnh báo, prevalence, ngưỡng học riêng, no alerts, alert all, khoảng chi phí gộp và thước đo xác suất chuẩn hóa. Đối chứng refit và learning curve vẫn dùng cùng mô hình, cohort và ranh giới đã công bố. [Kỹ năng xác suất](../code/runs/study_v5_review/annual_skill.csv) · [Learning curve](../code/runs/study_v5_learning/learning.csv) |
| P6–P7 | So lean với text và mixture theo từng parent. Với cửa sổ 2022+, hoán đổi theo 19 khối tháng cho ΔAP mixture − base +0,0043 và p hai phía 0,526 dưới giả thiết hoán đổi. Thử nghiệm này mô tả một cửa sổ. Tương phản chính dùng toàn bộ bảy cửa sổ. [Các cặp lean](../code/runs/study_v5_pairs/lean.csv) · [Hoán đổi theo tháng](../code/runs/study_v5_review/month_swap.csv) |
| P8 | Phân biệt mẫu số toàn danh mục và lịch sử có thể chấm. Shadow lưu đủ bảng điểm, 10 sản phẩm đầu và AUC mô tả theo số review tương lai đã quan sát. [Bằng chứng shadow](../code/runs/study_v5_shadow/shadow.json) |
| P9 | Cặp bốn góc nhìn đã tái tạo cùng 10 fold. Cận dưới một phía −0,0031 chưa qua biên −0,001. MiniLM xếp chồng tăng +0,0042 AP so với context [0,0023; 0,0063] trong CV; ghép trực tiếp giảm −0,0113. Báo cả hai kết quả và giới hạn theo thời gian. Weka, nhóm ít rating thấp, kiểm tra hệ số và random 5-fold vẫn có đối chứng đã lưu. [Bốn góc nhìn](../code/runs/study_v5_review/four_view_interval.csv) · [MiniLM](../code/runs/study_v5_minilm_review/intervals.csv) |
| P10, B.1–B.8 | Bộ xác minh tái tính thước đo từ score theo parent, kiểm hai binary Weka, cả hai cách nhập đường dẫn và kết quả queue. Trên Ubuntu WSL, `run.sh` sinh khớp 1.787 dòng ARFF với lệnh Python; hai chế độ ARFF và prepared product cũng có cùng hash với Windows. Mã xuất PDF dùng kết quả đã đối soát, có bảng RQ, sơ đồ thời gian, quyết định triển khai và cấu trúc đề bài. Danh sách tên/MSSV tuân theo thông tin nhóm đã cung cấp. [Windows](../code/runs/study_v5_replay/verification.json) · [Ubuntu WSL](../code/runs/study_v5_posix/verification.json) · [Hướng dẫn](../README.md) · [Báo cáo](../report.pdf) |

## 0C. Đặc tả v4 — lựa chọn theo thời điểm và hàng đợi có giới hạn

### 0C.1. Phạm vi và mốc giữ nguyên

- Giữ định nghĩa `RISK`, bảng 17.868 sản phẩm, ba lần chia 10 fold và pipeline Weka trên sáu đặc trưng ARFF. Giữ các phân tích PrefixSpan, matched Logistic–CatBoost, độ trễ và đối chứng ngoài danh mục. V4 bổ sung câu hỏi về chính sách theo thời điểm. [Đánh giá v4](Danh_gia_Pipeline_va_Report_v4.md)
- Logistic text vẫn là bundle mặc định. Ba cửa sổ lịch v4 đã được dùng để phân tích ở v3 nên bằng chứng mới mang tính hồi cứu. Việc đổi mô hình triển khai cần kiểm tra độc lập trên dữ liệu phát sinh sau bộ hiện tại. [Sai lệch khi chọn mô hình](https://jmlr.org/papers/v11/cawley10a.html)

### 0C.2. Giao thức fit, chọn và chấm theo lịch

1. Tạo ba origin UTC 2018-01-01, 2020-01-01, 2022-01-01 và ba cửa sổ quyết định rời nhau tương ứng 2018–2019, 2020–2021 và 2022 trở đi. Origin là mốc chốt chính sách. Cùng một sản phẩm test chỉ vào một cửa sổ.
2. Với mỗi origin, ngày bắt đầu validation là 1/1 của năm ngay trước đó. **Fit** khi `t15 < validation_start`. **Validation** khi `t10 >= validation_start` và `t15 < origin`. **Test** khi `t10 >= origin` và trước origin tiếp theo nếu có. Các sản phẩm vắt qua ranh giới mà ở thời điểm đó chưa biết đủ năm review sau không vào tập fit/validation. Ghi phạm vi `t10`/`t15`, số `RISK` và fingerprint tập con. [Rolling-origin](https://doi.org/10.1016/S0169-2070(00)00065-0)
3. Fit Ridge Logistic base, context và text với `C=0.5`, seed 42, trên cùng lứa dữ liệu. Stack văn bản được cross-fit chỉ trong tập fit. Cả validation và test nhận score từ cùng model đã khoá. Hiệu ứng `text - context` cô lập khối text; `text - base` đo thay đổi từ toàn bộ bổ sung.
4. Thử `score = (1−w)*base + w*text` với `w ∈ {0, 0.25, 0.5, 0.75, 1}`. Chọn `w` có AP validation cao nhất, ưu tiên `w` thấp hơn khi bằng nhau. Giữ lưới cho cả ba mốc. Tuyến đánh giá chính so blend đã chọn với text và base cùng lứa. Mọi phép chọn hoàn tất trước khi đọc nhãn test. So với nhánh v3 chỉ để đối chiếu mô tả vì lứa fit của v3 khác.

### 0C.3. Ngưỡng, công suất và độ bất định

- Trên validation, học ngưỡng thực nghiệm tối thiểu hoá `3 FN + FP` riêng cho từng score. Fit thêm sigmoid trên logit của score validation rồi chấm ngưỡng xác suất 0,25 để đối chiếu. Với chi phí không đổi, ngưỡng kỳ vọng là `FP/(FP+FN)`. Báo AP/Brier/log loss trên score raw, Brier/log loss sau sigmoid, alert share, precision, recall và cost trên test. Giữ 0,3323 của nhánh text v3 và mốc không cảnh báo làm đối chứng mô tả. [Chi phí sai phân loại](https://ijcai.org/proceedings/2001/133) · [Calibration](https://scikit-learn.org/stable/modules/calibration.html)
- Đo top 5% theo `ceil(0.05*n)` với tie theo parent ID tăng dần. Ghi score, cờ theo ngưỡng và nhãn của từng parent trong test, kèm id và tháng quyết định. Lấy 1.000 bootstrap ghép cặp theo khối tháng để ước lượng ΔAP và chênh cost của blend so với text; giữ scorer và chính sách cố định. Khoảng phản ánh biến động khối tháng trong dữ liệu đã giữ lại, chưa gồm biến thiên do fit lại hoặc lựa chọn nhiều giả thuyết.
- Thêm lệnh `study_model.py queue --input <batch.json> --limit N [--policy cost|f2|half]`. Batch là mảng các lịch sử theo schema `predict`. Tải model một lần, phát hiện trùng `parent_asin`, xếp hạng theo `(-p_risk, parent_asin)`. `--limit` là số nguyên không âm, tùy chọn `--policy` thêm điều kiện `p_risk >= threshold`. Khi có bản ghi lỗi, CLI trả lỗi và chưa xuất JSON của batch. Giữ CLI single-product trước đó.

### 0C.4. Đối soát dữ liệu, báo cáo và bàn giao

- Kiểm tra `profile` của workspace revision khớp source/product hash, `t10` bằng timestamp thứ 10, `t15 > t10`, numeric hữu hạn, text đủ 10 review và khóa join không trùng. V4 ghi checksum các tệp nguồn ở tầng workspace để phát hiện thay đổi khi phân tích lại. Báo 17.868 đủ nhãn trên toàn bộ parent và trên tổng quan sát đủ lịch sử tại hai workspace, đếm 5.474 lịch sử thiếu nhãn và số dương đã biết trong 4.109 cửa sổ có phần kết quả. Các mẫu thiếu nhãn dùng cho chẩn đoán, không đưa vào test chính.
- Tái tính AP, Brier, log loss, chi phí và top budget từ artefact test; kiểm tra test không chồng lấp và vết fit/validation phù hợp mốc. Đối chiếu số liệu với abstract, mục 5.6 và kết luận. Giữ template bảy phần, ví dụ ARFF, hai Weka model, metadata, lệnh dự đoán và link GitHub. Ghi rõ các giới hạn dữ liệu bằng evidence.
- Bàn giao v4 chỉ khi PDF, evidence v4, model text/Weka và checksum khớp. Giữ khả năng đóng gói phiên bản cũ bằng lệnh mặc định, bật cổng v4 cho phiên bản mới. Kiểm CRC, các đường dẫn tương đối, nạp lại bundle và tái tạo report từ thư mục giải nén đã kiểm chứng. Raw, workspace, installer và môi trường ảo không nằm trong ZIP.

## 0B. Đặc tả sau phản biện lần ba

### Câu hỏi, tham chiếu và quy tắc lựa chọn

- Giữ cohort 17.868 sản phẩm, nhãn ít nhất 2 lượt 1–2 sao trong 5 lượt sau và đầu vào sau review 10. Bảo toàn `folds.csv`, seed 42–44 và dự đoán ngoài mẫu của nghiên cứu trước. AP là chỉ số chính. Dùng SD mẫu (`ddof=1`) cho các bảng theo fold. Khoảng t ghép cặp hiệu chỉnh sự phụ thuộc do tái dùng train theo Nadeau–Bengio. Khoảng này ở mức danh nghĩa cho từng cặp. Báo riêng p thô và p Holm theo họ giả thuyết. [Nadeau–Bengio](https://doi.org/10.1023/A:1024068626366) · [Holm](https://www.jstor.org/stable/4615733)
- Giữ Logistic text làm tham chiếu vận hành. Quy tắc chính ưu tiên CatBoost khi tăng ít nhất 0,003 AP và cận dưới khoảng ghép cặp dương. Các thử nghiệm mới sau phản biện là khám phá trên phân hoạch đã xem. Giữ bundle đã thẩm định cho đến khi phương án mới có mức tăng đáng kể, ổn định và được xác nhận trên dữ liệu độc lập. Báo đủ so sánh Logistic text với context/base, context với base theo từng thuật toán, blend với Logistic và Logistic với Weka trên các fold chung.
- So AP của Logistic với mốc mô phỏng beta-binomial. Ghi chênh lệch AP tuyệt đối và tỷ lệ AP chuẩn hóa sau khi trừ prevalence. Mốc này giả định xác suất sản phẩm bất biến và các lượt độc lập có điều kiện. Dùng nó để đặt kết quả vào bối cảnh mô phỏng. Báo riêng đóng góp nhỏ hoặc chưa rõ của nhãn một phần và chuỗi.

### Thực nghiệm đặc trưng

1. Quét review nguồn đã ghim, dùng khóa sự kiện hiện hành để khử trùng. Xây bộ đếm từ 1–2 gram băm theo sản phẩm và lớp sao cho mô hình Multinomial Naive Bayes cấp review. Bộ đếm có thể cộng theo đúng tập sản phẩm train, giúp tái sử dụng lần đọc dữ liệu. Với từng phép tách trong CV, giữ mọi review của sản phẩm xác thực/test ngoài phép cộng. Review ngoài cohort có thể dùng vì không trùng sản phẩm đánh giá. Với dữ liệu đánh giá theo lịch, bất cứ thử nghiệm auxiliary nào cũng phải xây bộ đếm trước cutoff. Phân tích theo lịch của nghiên cứu này đánh giá Logistic text đang triển khai. [McCallum và Nigam](https://www.cs.cmu.edu/~knigam/papers/multinomial-aaaiws98.pdf)
2. Cho điểm phàn nàn trên 10 review quan sát, lấy mean, max, top-2, last-three, mean độ lệch điểm và số/giá trị phàn nàn ở review 4–5 sao. Thử riêng nhóm từ vựng độ bền, rò rỉ, không vừa, linh kiện và hỏng hóc. Mỗi review đóng góp tối đa một lần cho mỗi nhóm. Kiểm tra riêng lát cắt 0–2 lượt thấp.
3. Tái tạo stack phủ đủ 10 cột theo fold. Bỏ từng cột, bỏ cả nhóm điểm cấp review và thử stack cố định bốn view từ ngữ để đo cả AP lẫn thời gian trích xuất. Ưu tiên giảm chi phí nếu cận dưới chênh lệch ≥ −0,001 AP. Khi chỉ loại cột nhưng vẫn phải fit cùng learner, ghi rõ đây là ablation cột. Thử mô hình gọn gồm histogram sao, độ phân tán và recency. Thử nhóm low-count one-hot, tương tác điểm text × điều kiện low-count ≤ 2, C=0,01–1 với L2/L1/elastic net trên dữ liệu train. Thử Logistic hợp nhất numeric và TF-IDF để từ ngữ học cùng điều kiện quan sát điểm sao. Chỉ dùng biểu diễn câu đóng băng trong phân tích phụ khi tải và kiểm chứng được trọng số.
4. Đo hoán vị cả khối rating và cả khối text trên outer-test. Giữ tương quan nội khối, diễn giải mức giảm AP như độ phụ thuộc dự đoán. Lấy odds ratio từ hệ số Logistic chuẩn hóa của bundle triển khai. Dùng biểu đồ này thay cho can thiệp từng biến rating có tương quan cao.

### Chính sách, lịch và deliverable

- Học ngưỡng cost 3:1 và F2 từ dự đoán trong outer-train. Dùng Chính sách 0,5, F2, cost, và đối chứng không cảnh báo, cảnh báo hết, ngẫu nhiên cùng ngân sách. Bootstrap theo sản phẩm trong từng fold để báo độ bất định của precision, recall tại ngân sách và cost với mô hình/threshold cố định. Trình bày Brier, log loss và reliability của Logistic text. Tách phép kiểm tra sigmoid khỏi score triển khai. [Hướng dẫn calibration](https://scikit-learn.org/stable/modules/calibration.html)
- Dùng Logistic base và Logistic text cho cả năm cutoff 2018–2022, ba cửa sổ test rời 2018–2019, 2020–2021, 2022 trở đi, và năm fold tách 36 cụm tiêu đề. Chỉ dùng train nếu review 15 có trước cutoff. Trong đánh giá lịch, đóng băng ngưỡng từ quá khứ trước cutoff đầu tiên rồi đánh giá Brier, log loss, tỷ lệ cảnh báo và cost trên mỗi cửa sổ. Ngưỡng bundle huấn luyện trên toàn cohort được dùng khi triển khai sau kỳ dữ liệu. Với cụm tiêu đề, công bố cách tạo cụm, kích thước, và khoảng bootstrap chênh lệch. Các cửa sổ chồng lấp mô tả độ nhạy, trong khi cụm tiêu đề chỉ là đại diện của họ sản phẩm.
- Kiểm tra chuyển giao bổ sung trên Gift Cards cùng bản phát hành nếu lấy được tệp nguồn. Áp dụng cùng quy tắc tạo mẫu, loại trùng parent với Appliances và giữ nguyên hai mô hình huấn luyện trên Appliances. Dùng bootstrap theo sản phẩm để mô tả mức thay đổi AP trên nhóm nhỏ này.
- Trên cùng ARFF, giữ J48 và xuất thêm SimpleLogistic làm mô hình Weka hiệu năng. Chọn trong ba biến thể Logistic và hai J48 theo AP trong ba inner-fold. Giữ Bagging(J48) và RandomForest depth 6 cấu hình cố định làm đối chứng outer-test. Báo số lá, độ sâu và trích luật trên cây đã xuất. [SimpleLogistic](https://weka.sourceforge.io/doc.dev/weka/classifiers/functions/SimpleLogistic.html) · [Bagging](https://weka.sourceforge.io/doc.dev/weka/classifiers/meta/Bagging.html)
- Tách kết quả 30 split, phân tích phụ 10 fold và benchmark latency. Lưu tham số, điều kiện máy, checksum và đường dẫn tái lập. Giữ cả lệnh Windows và Unix, ghi phạm vi đã kiểm tra. Tài liệu dự đoán có đủ ví dụ JSON đầu vào và đầu ra. Dữ liệu cấp review và bộ đếm từ không đưa vào ZIP. Báo cáo có mục phương pháp thực nghiệm phụ, EDA, sơ đồ, bảng và hình quanh Logistic text. Rà B.7 theo phạm vi yêu cầu, bỏ đóng góp thành viên và mục Chạy lại.

## 0A. Đặc tả nghiên cứu sau phản biện lần hai

Đặc tả này giữ nhãn chính 10/5/2, cohort 17.868 sản phẩm và phân hoạch gốc ở lần lặp đầu. Các kết quả trước được giữ làm đối chứng. Nghiên cứu ưu tiên AP ở cùng fold, hiệu quả tại ngân sách xử lý cố định và khả năng chuyển giao qua thời gian.

| Nhóm nhận xét | Thiết kế và cách nghiệm thu |
|---|---|
| Q1. Baseline cùng đầu vào | So Logistic chuẩn hóa có chọn C nội bộ với CatBoost trên base, context và context + cùng bộ điểm text. Thêm điểm trung bình hạng hai mô hình trong từng tập chấm điểm. Lặp 3×10, CI hiệu chỉnh và Holm trên nhóm tương phản đã định. Báo khác biệt giữa bằng chứng cải thiện và khoảng CI còn bao gồm 0. |
| Q2. Tín hiệu văn bản | Tách toàn bộ, review thấp, ba review gần, và tiêu đề. Hiệu chỉnh C/ngưỡng document frequency nội bộ trên điểm toàn bộ và thử char n-gram. Huấn luyện bộ phân loại logistic ở cấp review và luôn chia theo sản phẩm, gộp max, mean, top-2, recent và max trong review thấp. Dùng unigram/bigram với token lowercase, TF-IDF train-only và băm cố định để có thể tái sử dụng ma trận đếm. Mô hình từ vựng riêng phục vụ báo top n-gram mức nhóm, với tần suất tối thiểu và loại mã định danh. Báo AP/AUC text-only và ablation theo kênh. |
| Q3. Metadata | Kiểm tra nguồn và checksum, thử riêng store/danh mục bằng target encoding làm trơn, dùng OOF theo sản phẩm và kiểm tra theo lịch. Coi các trường snapshot là giả định tĩnh, ghi rõ sai lệch có thể có, giữ giá, review count, helpful votes và thống kê vòng đời ngoài predictors. |
| Q4. Chuỗi | Giữ miner và bảng support/lift cho diễn giải. Bản triển khai chính bỏ các cột sequence. Đối chiếu các ablation gốc và thử biến thể có cờ verified/đổi variant với sàng lọc support và lift trong train, đối chiếu sau text. |
| Q5. Ngân sách và chi phí | Báo precision/recall top 1/5/10/20/30% trên cùng test folds cho J48, Logistic, CatBoost base, Context và mô hình text. Tách đánh giá xếp hạng và ra quyết định. Học ngưỡng F2 hoặc chi phí 1/2/3/5/10:1 từ inner OOF, đối chiếu không cảnh báo, cảnh báo tất cả và chính sách ngẫu nhiên cùng ngân sách. Trình bày F2 cùng tỷ lệ cảnh báo. Đối chiếu calibration cũ, dùng điểm thô cho gói chính. |
| Q6. Lát cắt | Huấn luyện nhánh chuyên biệt cho low_count ≤ 2 từ train. Báo AP, lift, recall ở 0.5 và precision/recall top 5% trong mỗi lát cắt. Vẽ tỷ lệ RISK với CI Wilson. |
| Q7. Chuyển giao | Thử 5 mốc 2018–2022, AP chuẩn hóa/lift cho cả hai vế và bootstrap ghép cặp. Thử giảm trọng số dữ liệu cũ và thời điểm quyết định như phân tích riêng. Đánh giá GroupKFold theo cụm text không nhãn hoặc nhóm catalog, nêu rõ đây là proxy họ sản phẩm. |
| Q8 và Q11. Nhãn | Báo Beta–Binomial như biến đổi đơn điệu của đếm review thấp, thêm prior ordinal. Thử log-loss nhị thức gộp số lần thành công/thất bại của năm lượt sau và huấn luyện với 1–4 quan sát bổ sung từ lịch sử 11–14 review. Giữ test trên cohort nhãn đầy đủ, kiểm tra nhãn một phần kết thúc trước cutoff khi dùng theo lịch. Fit Beta–Binomial chung cho hai cửa sổ và báo phân bố oracle mô phỏng kèm giả định. Nhãn thay thế báo cỡ mẫu, prevalence, AP chuẩn hóa và cấu hình. |
| Q9. Weka | Bổ sung screen lồng nhau với J48, RandomForest, AdaBoost/LogitBoost, SimpleLogistic, Bagging/REPTree và Logistic. Chọn ứng viên bằng AP inner CV. Báo mô hình được chọn theo fold, AUC, số điểm khác nhau, và độ nhạy khi phá hòa của J48. Giữ DECISIONTREE.model là bản Step 2 dùng cấu hình J48 có điều chỉnh trong khảo sát. |
| Q10. Độ phức tạp | Đối chiếu cấu hình CatBoost đã chọn với fixed trên các test fold ghép cặp. Thực hiện add-one/leave-one theo nhóm, thử bỏ neutral_ratio/span, đo permutation importance trên fold kiểm thử và biểu đồ phụ thuộc. |
| Q12–Q13. Bàn giao | Tách thời gian train/stack/score và đo latency một sản phẩm sau warm-up. Lược đồ inference ghi đủ trường, đổi tên model theo phương pháp. Dùng JDK 17 trong thử nghiệm Weka bổ sung, ghi phạm vi Windows. Không xuất raw, review text trung gian, hoặc môi trường vào bộ nộp. |

Ràng buộc xác thực áp dụng cho từng bước fit, kể cả vectorizer, C, target encoder, stack, tỷ lệ chi phí và model selection. So sánh nhãn thay thế chỉ mô tả vì khác mục tiêu hoặc quần thể. Các mô hình dữ liệu snapshot/mô phỏng và cụm text có kết quả riêng. Báo cáo giữ bảy mục chính và dùng bảng đối chiếu B.7 để kiểm tra nội dung, template và trình bày.

> **Bản cập nhật sau phản biện.** Mục 0 chỉ định quy trình mở rộng và tiêu chí đánh giá trước khi chạy. Các mục 1–15 ghi lại hợp đồng của thí nghiệm gốc, tiếp tục hỗ trợ giao diện Weka/ARFF và năm mô hình đã lưu.

## 0. Quy trình mở rộng sau phản biện

### 0.1. Dữ liệu, nhãn và ranh giới thời điểm

1. Giữ bài toán chính **10 lượt đầu → ít nhất 2 lượt 1–2 sao trong 5 lượt kế tiếp** và giữ nguyên 17.868 ID, lịch sử, nhãn, tệp phân fold của thí nghiệm gốc. Quét lại JSONL đã xác thực, dùng cùng kiểm tra và khóa khử trùng. Đối chiếu tất cả dòng đủ điều kiện với bảng đã khóa trước khi xuất dữ liệu bổ sung.
2. Tách dữ liệu đầu vào sau lượt 10, dữ liệu đánh giá và thống kê EDA. Đặc trưng bổ sung gồm phân tán điểm, điểm 1 sao, cửa sổ 3/5 lượt cuối, độ dốc, lần thấp cuối, độ dài chuỗi thấp liên tiếp và nhịp thời gian. Dùng số biến thể, tỷ trọng biến thể phổ biến nhất, số reviewer khác nhau, tỷ lệ xác minh và độ dài văn bản của 10 lượt. Không xuất ID reviewer, ID biến thể hay nguyên văn đánh giá trong bảng bổ sung. Khối văn bản trung gian dùng trên máy chạy và giữ ngoài gói nộp.
3. Chỉ dùng thuộc tính có thể quan sát tại thời điểm dự kiến. Loại helpful vote do không có thời điểm bỏ phiếu, loại metadata snapshot về giá/thương hiệu/danh mục do thiếu lịch sử phiên bản, và loại rating trung bình/số lượt toàn vòng đời. Ghi rõ văn bản và verified purchase giả định phản ánh nội dung tại thời điểm đánh giá do nguồn thiếu lịch sử chỉnh sửa. Không học từ ảnh hoặc ID trực tiếp.
4. Phân tích riêng nhãn đếm 0–5, nhãn ít nhất ba lượt thấp trong mười lượt sau và nhãn ít nhất hai lượt thấp trong 180 ngày. Đối với nhãn 180 ngày, chỉ đánh giá sản phẩm có đủ 180 ngày quan sát đến cuối corpus. Báo cỡ mẫu, tỷ lệ dương và điểm tham chiếu riêng. Đo phân bố t15−t10 và tỷ lệ RISK theo nhóm thời gian. Mô phỏng Beta–Binomial với hiệu chỉnh phương sai lấy mẫu từ 10 lượt, nhiều mức phân tán và oracle biết p trong mô hình giả định. Mô phỏng dùng để minh họa độ nhiễu, không xác lập cận AP thật hoặc nguyên nhân của một lỗi.
5. Trích nhóm 10–14 lượt có thứ tự mười lượt xác định. So khớp phân phối sáu đặc trưng và dùng một mô hình fit trên nhóm có nhãn để tạo phân phối điểm. Báo phạm vi áp dụng và loại rõ nhóm thiếu kết quả khỏi tính AP.

### 0.2. Mô hình, đặc trưng và phân hoạch

| Phép so sánh | Thiết kế khóa trước |
|---|---|
| Baseline | Tỷ lệ điểm thấp, nghịch đảo điểm trung bình, Beta–Binomial hậu nghiệm dự báo tích phân, logistic chuẩn hóa với một tỷ lệ dư thừa được loại. |
| Weka | J48 mặc định, J48 Laplace, REPTree, RandomForest, Logistic, NaiveBayes và AdaBoostM1 trên cùng ARFF/cùng fold. Báo AP, tỷ lệ điểm khác nhau, thời gian và thống kê cây J48. Báo ứng viên Weka tốt nhất theo quan sát trên tập mô hình khảo sát, không coi đây là đánh giá lựa chọn thuật toán độc lập. |
| Ablation CatBoost | Cơ sở → thêm đặc trưng điểm/thời gian → thêm biến thể/reviewer/verified/độ dài → thử thêm điểm văn bản hoặc mẫu chuỗi → kết hợp. Giữ cấu hình cây chung cho phân tích ablation. So sánh XGBoost và các thí nghiệm gốc ở cùng fold. |
| PrefixSpan | Giữ mẫu gốc L/M/H, support 5%, 2–3 ký hiệu, có khoảng cách tùy ý. Thêm biến thể chiếu tiền tố liên tiếp trên năm lượt cuối với năm mức sao và cờ khoảng thời gian ngắn (≤ 7 ngày) hoặc dài. Lọc support ≥ 1%, xếp theo mutual information train, giữ 12 mẫu. Dùng số lần xuất hiện và vị trí kết thúc gần nhất. Xuất support, P(RISK \| mẫu), lift và support theo lớp. |
| Văn bản | TF-IDF + logistic cho unigram/bigram từ tiêu đề và nội dung mười lượt đầu. Băm đặc trưng theo hàm cố định vào 65.536 cột để có thể tạo ma trận đếm một lần mà không học từ dữ liệu. IDF và logistic fit riêng từng phân hoạch train. Tạo điểm ngoài mẫu trong từng tập fit của mô hình tầng hai. Dùng mô hình văn bản fit trên toàn bộ tập fit để chấm validation/test tương ứng. Chạy phép so sánh thêm điểm văn bản riêng. |
| Tinh chỉnh | Khảo sát trọng số lớp, chính quy hóa, tốc độ học và số cây cho cấu hình mở rộng bằng điểm AP trong inner folds. Vòng thử cấu hình có giới hạn được công bố để giữ chi phí tái lập. Không dùng nhãn ngoài fold cho chọn cấu hình. |

Thí nghiệm chính dùng phân hoạch gốc. So sánh CatBoost khóa trước lặp thêm hai phân hoạch phân tầng với seed 43 và 44, dùng seed mô hình khác theo lần lặp, báo riêng từng lần. Khoảng tin cậy 95% và p-value ghép cặp dùng sai số hiệu chỉnh Nadeau–Bengio với tỷ lệ test/train. Hiệu chỉnh Holm cho nhóm phép so sánh đã khai báo. CI chứa 0 chỉ cho thấy độ bất định, không chứng minh hai mô hình tương đương.

### 0.3. Ngưỡng, thời gian và chẩn đoán

- Sinh điểm OOF trong ba fold nội bộ cho CatBoost khóa trước. Fit hiệu chuẩn sigmoid từ các điểm này. Chọn ngưỡng tối đa F2 và ngưỡng chi phí 3 FN : 1 FP trên điểm train đã hiệu chuẩn. Áp dụng một lần lên outer-test. Báo score gốc ở 0.5, hiệu chuẩn, F1-RISK, ROC-AUC, Brier, log loss, PR, reliability, lift/gain và precision/recall theo ngân sách 1%, 5%, 10%. Quyết định hòa điểm bằng ID cố định.
- Chạy ba holdout lịch 2019, 2020, 2021. Chỉ huấn luyện khi nhãn đã xác định trước mốc và chỉ kiểm thử khi lượt 10 từ mốc trở đi. Hiệu chuẩn dùng dự báo validation theo thời gian bên trong tập train. Báo AP, AP chuẩn hóa, AP/prevalence, Brier, prevalence, và bootstrap theo sản phẩm cho chênh lệch ghép cặp. Các mốc có thể trùng sản phẩm. So sánh các mốc là mô tả, không tính như ba lần độc lập.
- Đo tổng ARFF ghi/đọc, fit, score và chi phí khai phá/tạo đặc trưng khi có. Tách thời gian warm-up fold 1, báo median/p95 các fold còn lại, ghi môi trường và chế độ từng instance so với batch. Tách thời gian tiền xử lý thô và chi phí xây dựng đặc trưng văn bản.
- Phân rã theo low_count 0, 1, 2, 3, 4+, báo điểm, số ca và recall, dùng seed cố định để lấy ca FP/FN. Đối chiếu phân bố lịch sử, thời gian đến kết quả và prevalence theo năm. Báo tầm quan trọng mô hình cây như mô tả, không diễn giải nhân quả.

### 0.4. Nghiệm thu

Chạy unit test biên 10/15, kiểm tra thay đổi tương lai không làm đổi đặc trưng mới, kiểm thử JVM 17, đối chiếu mô hình và tập đầu vào bằng checksum, tái xác thực các dự báo và chạy gói nhẹ được giải nén trong tiến trình mới. Báo cáo tiếng Anh giữ 7 mục của template, bổ sung mẫu dữ liệu, ARFF, mẫu chuỗi, kết quả đo, hướng dẫn và giới hạn. Công việc nhóm cần bằng chứng hoặc xác nhận thành viên. Chỉ công bố thí nghiệm có artifact đã chạy. Đối chiếu P1–P16 và B.1–B.7 sau khi chạy.

**Căn cứ phương pháp.** [PrefixSpan, Pei và cộng sự (IEEE)](https://doi.org/10.1109/TKDE.2004.77) · [PR trên dữ liệu mất cân bằng, Saito và Rehmsmeier (PLOS)](https://doi.org/10.1371/journal.pone.0118432) · [Hiệu chỉnh sai số CV, Nadeau và Bengio (Machine Learning)](https://doi.org/10.1023/A:1024068626366) · [Hiệu chuẩn xác suất, tài liệu scikit-learn](https://scikit-learn.org/stable/modules/calibration.html).

Pipeline này là đặc tả để viết source code, chạy thí nghiệm và bàn giao final project IT160IU. Một mẫu là một nhóm sản phẩm `parent_asin` trong danh mục `Appliances`. Chương trình quan sát 10 đánh giá hợp lệ đầu tiên và ước lượng khả năng có ít nhất 2 đánh giá 1–2 sao trong 5 lượt tiếp theo. Kết quả chính đến từ cùng 10 fold cho J48, CatBoost, XGBoost và các cấu hình dùng PrefixSpan. [Đề bài](<Project Assignment.2026.pdf>) · [Mẫu báo cáo](<Data Mining Project Report template.pdf>) · [Proposal đã rà soát](Proposal.md)

## 1. Thứ tự thực hiện và chuẩn nghiệm thu

| Chặng | Công việc | Đạt khi |
|---|---|---|
| 1 | Cài Python, JDK và thư viện. Chạy smoke test của Weka. | Python gọi được J48, đọc ARFF, huấn luyện, dự đoán, lưu và nạp lại. |
| 2 | Viết chuẩn hóa, SQLite, bộ đếm và gán nhãn. | Fixture đạt 347 dòng thô, 345 review sạch và 20 sản phẩm dùng được. Ca biên đạt kết quả mong đợi. |
| 3 | Viết sáu đặc trưng, ARFF, ba bộ phân loại cơ sở và một lượt đánh giá fixture. | Ba mô hình dùng cùng sản phẩm train/test, trả điểm theo đúng thứ tự và đúng lớp. |
| 4 | Viết PrefixSpan, ghép đặc trưng, bổ sung hai cấu hình mở rộng và `evaluate-split`. | Fixture chạy đủ năm cấu hình, nạp lại được cả ba định dạng mô hình và có dự đoán khớp khi chạy lại cùng cặp train/test. |
| 5 | Chạy `prepare` trên `Appliances`, làm EDA và thử một fold. | Tệp đúng revision, cấu hình nguồn khớp dữ liệu, ba tổng kiểm tra đúng và đủ hai lớp cho 10 fold. |
| 6 | Chốt cấu hình chính và chạy đủ 10 fold. | Có `5 × N` dự đoán, 50 dòng chỉ số và 5 dòng tổng hợp. Có thể tái tính từ tệp kết quả. |
| 7 | Huấn luyện bản cuối, lưu và thử nạp mô hình. | Năm tệp mô hình được nạp lại từ tiến trình mới, sau khi chuyển cả thư mục. |
| 8 | Viết báo cáo, demo, nén bài và chạy chéo. | Thành viên khác cài và chạy theo README với dữ liệu và tệp mô hình trong gói. |

Bước dữ liệu chiếm 20 điểm, gồm **15 điểm làm sạch và chuẩn bị** và **5 điểm phân tích**. Weka, thuật toán thứ hai, đánh giá/báo cáo và phối hợp/trình bày mỗi phần 20 điểm. Đồ án chiếm 20% điểm cuối môn. Giảng viên lab xác nhận hạn nộp. Gói ZIP nộp qua IU Blackboard. XGBoost là cấu hình nhóm bổ sung vào kế hoạch. CatBoost đáp ứng phần thuật toán thứ hai. PrefixSpan đáp ứng phần khai phá chuỗi và có đầu ra kiểm chứng được.

## 2. Cấu trúc source và hợp đồng module

```text
code/
├── main.py
├── config.py
├── data_io.py
├── preparation.py
├── features.py
├── prefixspan.py
├── models.py
├── evaluation.py
├── make_fixture.py
├── smoke_weka.py
├── run.cmd
├── config.json
├── requirements.txt
├── README.md
├── tests/
├── data/
│   ├── raw/
│   ├── fixtures/
│   ├── prepared/
│   └── demo_history.json
├── models/
└── runs/
```

Tạo `code/` và các thư mục đầu vào khi bắt đầu. Các thư mục đầu ra như `data/prepared/`, `models/` và một thư mục lần chạy trong `runs/` được tạo khi lệnh hoàn tất. Cây trên mô tả cấu trúc sau khi đã chạy.

| Module | Giao diện cần có | Trách nhiệm và kiểm tra |
|---|---|---|
| `main.py` | `main(argv=None) -> int` | Nhận đối số, nạp cấu hình, điều phối lệnh và chuyển lỗi dự kiến sang mã thoát. |
| `config.py` | `load_config(path)`, `validate_config(config)`, `config_fingerprint(config)` | Đọc JSON, kiểm tra kiểu, khóa, giá trị, cấu hình phương pháp, ngưỡng và cửa sổ. Tạo dấu vân tay từ cấu hình hiệu lực. |
| `data_io.py` | `read_products(path)`, `write_products(path, samples)`, `read_history(path)`, `sha256_file(path)` | Đọc/ghi CSV và CSV nén, kiểm tra schema, mã duy nhất và tính hợp lệ của lịch sử. Bố trí hàm ghi JSON, manifest và thư mục tạm tại đây nếu dùng chung. |
| `preparation.py` | `prepare(raw_path, out_dir, config, source_url=None)`, `normalize_review(raw, config)`, `group_to_sample(...)` | Chuẩn hóa, khử trùng trên SQLite, tạo mẫu, thống kê và EDA. Tổ chức vòng lặp để chỉ giữ lô review và phần đầu của một nhóm trong bộ nhớ. |
| `features.py` | `base_features(history)`, `make_matrix(histories, patterns=None)`, `write_arff(path, feature_names, X, labels)` | Một định nghĩa về tên, thứ tự và cách tạo các cột. Chỉ nhận lịch sử khi dựng `X`. Ghi ARFF từ cùng ma trận cơ sở cho Weka. |
| `prefixspan.py` | `encode_ratings(ratings)`, `mine_patterns(sequences, min_support, min_length, max_length)`, `contains_pattern(sequence, pattern)` | Khai phá và biến đổi là hai việc riêng. Danh sách mẫu đầu ra ổn định theo độ dài, rồi thứ tự từ điển. |
| `models.py` | `fit_model(spec, train_input, labels, config)`, `score_risk(model, input, config)`, `save_model(...)`, `load_model(...)` | Chọn bộ phân loại, quản lý vòng đời JVM cho nhánh J48, chuẩn hóa cách lấy cột lớp dương, lưu/nạp tệp nhị phân. Chỉ nhập thư viện của phương pháp được gọi. |
| `evaluation.py` | `make_folds(samples, config)`, `load_folds(path, samples)`, `evaluate_partition(...)`, `compute_metrics(...)`, `summarize(...)` | Dùng chung một lượt đánh giá cho CV và cặp bảng train/test. Xác thực bảng fold lưu sẵn, giữ thứ tự ID, lưu dự đoán và so sánh ghép cặp. |
| `make_fixture.py`, `smoke_weka.py`, `tests/` | `python make_fixture.py`, `python smoke_weka.py`, `python -m unittest discover -s tests -v` | Sinh fixture, chạy kiểm tra tích hợp Weka, kiểm tra lỗi hồi quy ở dữ liệu, chia fold, đặc trưng và mô hình. |

Dùng hai cấu trúc dữ liệu nhỏ. `ProductHistory` chứa tuple điểm và tuple timestamp. `ProductSample` chứa `parent_asin`, `history`, `future_low_count` và `label`. Hàm dựng `X` nhận các `ProductHistory`. Hàm chia fold và ghi output mới dùng mã và nhãn. Cách này tạo ranh giới ngay ở giao diện hàm.

Luồng phụ thuộc khi triển khai là `main → preparation/evaluation/models`. Các module nghiệp vụ dùng `config`, `data_io`, `features` hoặc `prefixspan` theo trách nhiệm. Đặt kiểu dữ liệu và ánh xạ lớp dùng chung ở module nhẹ, chẳng hạn `data_io.py`. Hàm tính chỉ số nhận mảng điểm và nhãn, nên chạy test ngay cả khi JVM hoặc thư viện mô hình chưa được cài. Lưu trữ mô hình dùng lại bộ dựng đặc trưng của đường đánh giá, kể cả bước áp từ điển mẫu.

## 3. Môi trường, dữ liệu nguồn và cấu hình

### 3.1 Cài môi trường và chạy thử

Từ PowerShell ở thư mục `code/`, xác nhận trình Python và Java đã được cài. Python 3.11 x64 và JDK x64 là điểm khởi đầu của proposal. Kiểm tra phiên bản JDK bằng smoke test. JVM và Python cần cùng kiến trúc.

```powershell
py -0p
py -3.11 -c "import struct; print(struct.calcsize('P') * 8)"
java -version
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
& $python -m pip install --upgrade pip
& $python -m pip install 'python-weka-wrapper3==0.3.3' numpy catboost xgboost scikit-learn matplotlib
& $python -m pip check
if ($LASTEXITCODE -ne 0) { throw 'Môi trường Python có xung đột phụ thuộc' }
& $python smoke_weka.py
if ($LASTEXITCODE -ne 0) { throw 'Smoke test Weka thất bại' }
```

`smoke_weka.py` dùng ví dụ trong proposal. Với CatBoost và XGBoost, chạy bước train/predict lưu và nạp lại trên fixture ở Mục 13, kiểm tra lớp dương và độ dài kết quả. Chốt `requirements.txt` bằng `python -m pip freeze` trong môi trường sạch **sau khi cả ba họ đã qua các bước này**, rồi cài tệp đó trong một `.venv` mới để kiểm tra bản nộp. Ghi phiên bản Python, Java, Weka, SQLite và kiến trúc đã chạy trong README. Nếu trình launcher `py` chưa có, dùng đường dẫn đến `python.exe` đã cài khi tạo môi trường. Nếu JVM chưa tìm thấy Java, kiểm tra `JAVA_HOME` và `java -version` bằng cùng PowerShell. [Cài wrapper Weka](https://fracpete.github.io/python-weka-wrapper3/install.html#windows) · [Ví dụ wrapper](https://fracpete.github.io/python-weka-wrapper3/examples.html)

### 3.2 Tải, nhận diện và đối chiếu dữ liệu

1. Tạo `data/raw/`. Lấy liên kết **review** ở dòng `Appliances` từ trang danh mục. Có thể dùng bản `Appliances.jsonl` do cùng nhóm phát hành trên Hugging Face. Giữ liên kết thực tế hoặc revision được dùng cùng bản dữ liệu. [Danh mục Amazon Reviews’23](https://amazon-reviews-2023.github.io/#grouped-by-category) · [Bản Appliances trên Hugging Face](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/main/raw/review_categories/Appliances.jsonl)
2. Tải vào tên có đuôi `.part`, kiểm tra mã thoát, kích thước và SHA-256. Khi nhà phát hành có hash cho **đúng tệp**, đối chiếu giá trị đó. Hash bản nén và bản giải nén được ghi riêng. Đổi sang tên chính sau khi xác minh; khi thay tệp có sẵn, giữ bản cũ hoặc dùng tên mới.
3. Đọc một số object đầu để kiểm tra tên trường, kiểu và ví dụ timestamp. Xác nhận `parent_asin`, `asin`, `user_id`, `rating` và `timestamp` hoặc `sort_timestamp`. Chuyển một vài timestamp sang UTC. Nếu cả hai trường thời gian có mặt, đối chiếu nguồn và giá trị, sau đó chọn một trường và đơn vị cho toàn tệp. Báo tỷ lệ song song trong lần đọc đầy đủ. Không tự đổi trường hoặc đơn vị theo từng dòng vì có thể làm thay đổi thứ tự review.
4. Lưu URL, revision nếu biết, tên, kích thước byte, SHA-256, trường và đơn vị timestamp. `prepare` ghi `source_manifest.json` và `data_profile.json`. Kiểm tra kích thước và mốc sửa tệp trước khi lấy hash, sau khi lấy hash và sau khi đọc xong nguồn. Báo lỗi nếu tệp thay đổi khi đang xử lý. Fixture có thể để URL trống.

```powershell
New-Item -ItemType Directory -Force -Path '.\data\raw' | Out-Null
$rawUrl = 'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/8625e87e5ec693ccba0a00931016df5e8884cab7/raw/review_categories/Appliances.jsonl'
$partPath = '.\data\raw\Appliances.jsonl.part'
$rawPath = '.\data\raw\Appliances.jsonl'
curl.exe --fail --location --output $partPath $rawUrl
if ($LASTEXITCODE -ne 0) { throw 'Tải Appliances thất bại' }
if ((Get-Item -LiteralPath $partPath).Length -ne 929451412) { throw 'Kích thước Appliances không khớp bản đã chốt' }
$expectedSha = 'd9dd03aa9be0c8e6fea66d8ce99a7e5b359e272d6323186c1aa80f6d36af1dab'
$actualSha = (Get-FileHash -LiteralPath $partPath -Algorithm SHA256).Hash
if ($actualSha -ne $expectedSha) { throw 'SHA-256 của Appliances không khớp bản đã chốt' }
$firstLine = Get-Content -LiteralPath $partPath -TotalCount 1 -Encoding UTF8
$firstReview = ConvertFrom-Json -InputObject $firstLine -ErrorAction Stop
$firstReview.PSObject.Properties.Name
if (Test-Path -LiteralPath $rawPath) { throw 'Tệp đích đã tồn tại' }
Move-Item -LiteralPath $partPath -Destination $rawPath
```

Kích thước và SHA-256 trong lệnh lấy từ revision đã ghim của Hugging Face. Với bản `.gz`, ghi hash của chính bản nén, đặt đúng đuôi sau khi tải rồi mở thử bằng `gzip.open`. Để `prepare` đọc xuyên suốt tệp. Nếu gzip lỗi giữa chừng, lệnh phải thất bại để tránh dùng kết quả bị cắt. [Revision công bố kích thước và SHA-256](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/commit/8625e87e5ec693ccba0a00931016df5e8884cab7)

### 3.3 Cấu hình ban đầu

```json
{
  "timestamp_field": "timestamp",
  "timestamp_unit": "ms",
  "timestamp_min_utc": "1996-01-01T00:00:00Z",
  "timestamp_max_exclusive_utc": "2024-01-01T00:00:00Z",
  "history_count": 10,
  "future_count": 5,
  "risk_min_low_count": 2,
  "folds": 10,
  "split_seed": 42,
  "risk_threshold": 0.5,
  "sqlite_batch_size": 10000,
  "weka": {"max_heap_size": "512m"},
  "prefixspan": {"min_support": 0.05, "min_length": 2, "max_length": 3},
  "catboost": {
    "iterations": 300, "depth": 4, "learning_rate": 0.05,
    "loss_function": "Logloss", "task_type": "CPU", "thread_count": 2,
    "random_seed": 42, "allow_writing_files": false, "verbose": false
  },
  "xgboost": {
    "n_estimators": 300, "max_depth": 4, "learning_rate": 0.05,
    "objective": "binary:logistic", "eval_metric": "logloss",
    "tree_method": "hist", "device": "cpu", "n_jobs": 2, "random_state": 42
  }
}
```

Mặc định trên phù hợp với fixture và là điểm bắt đầu khi kiểm tra raw. Cửa sổ UTC là ràng buộc xác thực kiểu/đơn vị có chủ đích cho nguồn, bao gồm fixture tháng 11/2023. Kiểm tra nếu cửa sổ loại nhiều bản ghi. Phiên bản project cố định 10/5/2, 10 fold và độ dài mẫu 2–3. `validate_config` báo lỗi nếu người dùng thay các giá trị cố định mà chưa cập nhật toàn bộ hợp đồng. Đồng thời kiểm tra `0 < min_support <= 1`, ngưỡng thuộc `[0,1]`, đơn vị thuộc `{s,ms}`, số luồng và kích thước lô dương. Dùng cùng ngưỡng cố định 0,5 trong thí nghiệm chính. Mỗi run lưu cấu hình thực tế độc lập với file hiện hành.

Khi đọc cấu hình, từ chối khóa trùng, khóa cấp ngoài không nhận diện và giá trị số không hữu hạn. Các trường số nguyên như `folds` và `sqlite_batch_size` cần loại Boolean. Giải UTC về mili giây bằng số nguyên và kiểm tra giới hạn dưới nhỏ hơn giới hạn trên. Tính `config_sha256` từ JSON UTF-8 của cấu hình hiệu lực đã sắp khóa, dùng `sort_keys=True, separators=(",", ":"), allow_nan=False`. Tệp cấu hình sửa khoảng trắng hoặc đổi vị trí khóa vẫn đại diện cho cùng thiết lập.

## 4. Hợp đồng dòng lệnh và đường dẫn

| Lệnh | Đối số bắt buộc | Tùy chọn | Đầu ra |
|---|---|---|---|
| `prepare` | `--raw PATH --out DIR` | `--config PATH`, `--source-url URL` | Bảng sản phẩm, manifest, hồ sơ dữ liệu và biểu đồ. |
| `evaluate` | `--products PATH --out DIR` | `--config PATH`, `--fold 1..10`, `--folds-file PATH`, `--models ID [ID ...]`, `--tune` | Đánh giá 10 fold hoặc một lượt kiểm thử, có thể dùng lại bảng fold đã xác thực. `--tune` bật chính sách tối ưu nội bộ ở Mục 11. |
| `evaluate-split` | `--train PATH --test PATH --out DIR` | `--input-format products\|arff`, `--config PATH`, `--models ID [ID ...]` | Chấm một cặp độc lập. `products` mặc định chạy năm cấu hình. `arff` mặc định chỉ chạy J48. |
| `train` | `--products PATH --out DIR` | `--config PATH`, `--models ID [ID ...]`, `--evaluation-run DIR` | Mô hình đã huấn luyện trên toàn bộ dữ liệu, metadata và dữ liệu kiểm tra lưu/nạp. Có thể kế thừa quy trình của một run CV hoàn tất. |
| `predict` | `--model ID --model-dir DIR --input PATH` |  | Một dòng JSON kết quả từ mô hình đã lưu. Tham số dự đoán lấy từ metadata của chính tệp mô hình. |

`--models` mặc định là năm ID ở Mục 8, theo đúng thứ tự trong bảng. Từ chối ID trùng hoặc chưa đăng ký. Chế độ ARFF nhận hai tệp `.arff` có cùng sáu cột số dự kiến, lớp cuối là `class {NORMAL,RISK}` và có nhãn thật. Cặp train/test cần có dòng ở cả hai tệp. Train cần đủ hai lớp. Test chỉ có một lớp được xử lý theo Mục 10. Chế độ bảng nhận `.csv` và `.csv.gz` theo Mục 5. Từ chối đường dẫn trỏ cùng một tệp bằng `Path.samefile` sau khi xác nhận tệp tồn tại, kể cả khi cách viết đường dẫn khác nhau.

Đối số đường dẫn được giải từ **thư mục làm việc hiện tại** bằng `Path.expanduser()` và `resolve()`. Duy nhất `config.json` mặc định được tìm theo thư mục chứa `main.py`. Giữ đường dẫn tệp nội bộ của mô hình tương đối với `--model-dir`. Thư mục `--out` phải có tên mới. Có thể tạo thư mục cha khi cần. Hoàn tất ghi và kiểm tra trong thư mục tạm cùng thư mục cha, đóng tệp và kết nối rồi mới công bố kết quả. Giữ dữ liệu nguồn và các lần chạy đã thành công để đối chiếu.

Khi dùng `train --evaluation-run`, lấy cấu hình và danh sách mô hình đã chạy từ metadata của run ấy làm mặc định. `--models` lúc này có thể chọn một tập con đã được đánh giá. Nếu truyền thêm `--config` thì kiểm tra dấu vân tay trùng với cấu hình của run. `--folds-file` chỉ áp dụng với CV, dùng lại phân hoạch chứ không sao chép các kết quả cũ. `--tune` chỉ hỗ trợ một lượt CV với ít nhất một họ boosting được chọn và được thiết kế cho chạy đủ 10 fold để báo cáo. Lượt `--fold` có thể dùng để thử đường chạy tinh chỉnh, nhưng không được dùng làm run bàn giao cho `train --evaluation-run`.

Tạo thư mục tạm có tên riêng cho mỗi lần thực thi. Khi hoàn tất, đổi tên sang `--out` với thao tác từ chối nếu đích đã tồn tại. Nếu lỗi hoặc bị ngắt, giữ lại kết quả trước đó, không tạo run hoàn tất, và báo chặng cùng lỗi cụ thể ra stderr. Khi thử lại, dùng cùng input và cấu hình đã ghi. Tên tệp thành phần trong metadata là đường dẫn tương đối nằm trong thư mục mô hình sau khi chuẩn hóa.

Đặt launcher sau trong `code/run.cmd`. Cài `.venv` theo README trước khi gọi.

```batch
@echo off
setlocal
set "project_python=%~dp0.venv\Scripts\python.exe"
if not exist "%project_python%" (
    echo Chua co moi truong .venv. Xem README.md. 1>&2
    exit /b 2
)
"%project_python%" "%~dp0main.py" %*
exit /b %ERRORLEVEL%
```

Mã thoát dự kiến là `0` khi thành công, `2` cho lỗi đối số, dữ liệu hoặc schema, `1` cho lỗi xử lý, I/O hoặc thư viện. Chẩn đoán ra stderr và đính kèm tên tệp, dòng hoặc mã sản phẩm khi phù hợp. `predict` dành stdout cho đúng một object JSON. Kiểm tra stdout thực tế của JVM và thư viện theo môi trường đã cài.

## 5. Tiền xử lý từ review thô đến mẫu học

### 5.1 Đọc dòng, chuẩn hóa và khử trùng

1. Mở đầu vào ở chế độ nhị phân theo suffix `.jsonl` hoặc `.jsonl.gz`. Đọc từng dòng, giải mã UTF-8 nghiêm ngặt và bỏ BOM nếu có ở dòng đầu. Đếm `raw_rows` cho từng dòng, kể cả dòng trống. Lỗi UTF-8, JSON sai, khóa JSON lặp hoặc giá trị JSON cấp cao nhất không phải object đều thuộc `invalid_json`. Dùng `parse_constant` để từ chối literal ngoài chuẩn như `NaN` và `Infinity`. Gzip hỏng hay I/O lỗi là lỗi của cả tệp.
2. Kiểm tra ba ID theo thứ tự chung. Chấp nhận chuỗi, cắt khoảng trắng và yêu cầu còn ít nhất một ký tự. Thiếu, rỗng hoặc sai kiểu tăng `missing_id`.
3. Kiểm tra rating là số JSON hữu hạn thuộc `{1,2,3,4,5}`. Chấp nhận `5.0` và chuyển về số nguyên. Boolean, chuỗi `"5"`, số có biểu diễn hợp lệ nhưng lớn đến mức Python đọc thành vô cực và giá trị 2,5 sao bị loại với `invalid_rating`.
4. Kiểm tra timestamp là số nguyên JSON và khác Boolean. Nếu nguồn khai báo giây thì nhân 1.000, sau đó áp cửa sổ UTC dạng `[tối thiểu, tối đa)`. Tăng `invalid_timestamp` khi lỗi, và giữ ba bộ đếm con `missing_timestamp_field`, `invalid_timestamp_type`, `timestamp_out_of_range` cộng đúng bằng tổng này. Mỗi dòng chỉ nhận lý do lỗi đầu tiên. Ghi vài số dòng và mã lỗi để chẩn đoán, không cần lưu lại review thô.
5. Ghi năm giá trị chuẩn hóa vào SQLite tạm. Nếu không có review sạch, trả lỗi kèm bộ đếm đã thu được. Nếu có review sạch nhưng không có sản phẩm đủ điều kiện, xuất hồ sơ dữ liệu, bảng chỉ có header và trạng thái `no_eligible_products` để tìm nguyên nhân. `evaluate` và `train` báo lỗi khi nhận bảng không có sản phẩm. Kiểm tra các nhóm lỗi trước khi tiếp tục, nhất là khi sai timestamp tập trung ở một trường hoặc đơn vị.

```sql
CREATE TABLE reviews (
    parent_asin TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    asin TEXT NOT NULL,
    user_id TEXT NOT NULL,
    rating INTEGER NOT NULL CHECK (rating BETWEEN 1 AND 5),
    PRIMARY KEY (parent_asin, timestamp_ms, asin, user_id, rating)
) WITHOUT ROWID;

INSERT INTO reviews (parent_asin, timestamp_ms, asin, user_id, rating)
VALUES (?, ?, ?, ?, ?)
ON CONFLICT(parent_asin, timestamp_ms, asin, user_id, rating)
DO NOTHING;
```

Dùng `executemany` với tham số và lô khoảng 10.000 dòng hợp lệ, commit từng lô với duy nhất một connection ghi. `duplicates_removed` tăng bằng số dòng định thêm trừ chênh lệch `total_changes` của riêng lần chèn. Hai review cùng điểm và timestamp nhưng khác ID vẫn là hai bản ghi sạch. Có thể dùng thứ tự của khóa chính cho truy vấn sắp xếp bên dưới. Dùng `EXPLAIN QUERY PLAN` trên bản đang chạy trước khi bổ sung index hoặc đổi batch. Tính SHA-256 nguồn theo khối và đóng connection trước khi dọn tệp tạm trên Windows. [Python sqlite3](https://docs.python.org/3.11/library/sqlite3.html) · [SQLite UPSERT](https://www.sqlite.org/lang_upsert.html)

### 5.2 Gom nhóm, xác định thứ tự và nhãn

```sql
SELECT parent_asin, timestamp_ms, rating
FROM reviews
ORDER BY parent_asin, timestamp_ms, asin, user_id, rating;
```

Duyệt cursor với `itertools.groupby` theo mã cha. Tính tổng số review sạch của từng nhóm cho biểu đồ và giữ 16 lượt đầu trong bộ nhớ. Trong nhóm:

1. Dưới 15 lượt sạch thì đếm `products_under_15`. Ưu tiên lý do này để ba nhóm loại và dùng cộng khớp.
2. Với nhóm đủ 15, nếu có hai thời điểm bằng nhau trong 15 lượt đầu hoặc `t15 == t16` thì đếm `products_tied_timestamp`. Trường phụ dùng để làm thứ tự truy vấn ổn định. Điều kiện loại bảo đảm thứ tự các review dùng cho dự đoán và gán nhãn xác định được.
3. Lấy lát `[:10]` làm lịch sử và `[10:15]` làm cửa sổ nhãn. Đếm `future_low_count = sum(1 for rating in future if rating <= 2)`. Gán `RISK` nếu đếm được ít nhất 2, còn lại `NORMAL`.
4. Ghi một hàng hợp lệ theo thứ tự `parent_asin`. Không cần giữ các review ở vị trí 11–15 trong đầu vào của mô hình. Có thể lần ngược về raw khi phân tích ca lỗi bằng phương pháp đã mô tả.

Nhóm chỉ quan sát nhãn hoàn chỉnh khi có lượt hợp lệ thứ 15. Sản phẩm mới có 10–14 lượt có thể nhận dự đoán, nhưng chưa vào tập đánh giá có nhãn. Thống kê này giúp phân biệt hai quần thể. Mô tả `p_risk` là điểm cho sự kiện 10/5/2 trên quần thể đã quan sát, đặc biệt với nhóm có đủ 15 lượt và thứ tự xác định.

### 5.3 Schema bảng sản phẩm

| Cột theo thứ tự | Kiểu và kiểm tra |
|---|---|
| `parent_asin` | Chuỗi không rỗng, duy nhất trong một bảng, đã cắt khoảng trắng. |
| `history_ratings` | Danh sách JSON có 10 phần tử, mỗi phần tử là số sao hợp lệ. `prepare` ghi số nguyên. |
| `history_timestamps_ms` | Danh sách JSON có 10 số nguyên mili giây, loại Boolean, theo thứ tự tăng nghiêm ngặt. |
| `future_low_count` | Số nguyên từ 0 đến 5, dùng để đối soát nhãn. |
| `label` | `NORMAL` nếu số lượt thấp ≤ 1, `RISK` nếu ≥ 2. |

Ghi UTF-8, CSV qua `csv.DictWriter` với `newline=""`, `lineterminator="\n"` và `json.dumps(..., separators=(",", ":"), allow_nan=False)` cho hai danh sách. Bên đọc chấp nhận BOM UTF-8 ở đầu tệp. Kiểm tra header đúng năm cột, số trường của từng hàng và kiểu JSON trước khi tạo `ProductSample`. Báo lỗi nếu thiếu/thừa cột, có header trùng hoặc nhãn và số lượt thấp bất nhất. Áp cùng kiểm tra lịch sử cho CSV và JSON dự đoán. Có thể ghi gzip với `mtime=0` và tên thành phần rỗng để hash ổn định khi ghi lại cùng dữ liệu trong cùng môi trường. Đọc lại bảng đầu ra trước khi bàn giao.

`source_manifest.json` ghi `schema_version`, `product_schema_version`, `raw_sha256`, `products_sha256`, URL, kích thước/tên raw, kiểu và phạm vi timestamp nguồn, và quy tắc 10/5/2. `data_profile.json` ghi cùng `products_sha256`. Khi các tệp này đi cùng chính `products.csv.gz`, so hash và schema trước khi đánh giá hoặc huấn luyện. Với cặp `--train/--test` do người dùng cung cấp, kiểm tra schema từng tệp, ghi SHA-256 của hai tệp vào run và cho phép chạy từ vị trí độc lập.

`ProductHistory` dùng chung kiểm tra kiểu số, số phần tử, đơn vị ms hợp lý và thứ tự. Cửa sổ xác thực theo năm của nguồn raw được áp ở `prepare`. Dự đoán lịch sử mới có thể nhận thời điểm sau năm 2023. Kiểm tra timestamp từ năm 1996 trở đi và có thể biểu diễn trong UTC để phát hiện người gọi truyền số giây thay cho mili giây.

### 5.4 Fixture, EDA và đối soát

Sinh fixture bằng `make_fixture.py` trong proposal. Kết quả dự kiến gồm **347 dòng thô, 1 JSON lỗi, 1 trùng, 345 sạch, 23 nhóm, 1 thiếu lượt, 2 bị loại do trùng thời điểm và 20 sản phẩm**, chia 10 `NORMAL` và 10 `RISK`. Thử thêm các dòng sai ngoài fixture gốc trong test đơn vị.

```text
raw_rows = invalid_json + missing_id + invalid_rating + invalid_timestamp
           + duplicates_removed + clean_reviews
products_total = products_under_15 + products_tied_timestamp + products_used
products_used = risk_count + normal_count
```

Trong `data_profile.json` lưu toàn bộ bộ đếm, tỷ lệ theo mẫu số ghi rõ, số dòng/cột được dùng, tên trường/đơn vị timestamp, hash nguồn và bảng, histogram số lượt theo nhóm `1–4`, `5–9`, `10–14`, `15–29`, `30+`. Chỉ số bổ sung nên gồm số nhóm có đủ lượt trước kiểm tra timestamp, khoảng ngày quan sát được và trung vị/các phân vị của `span_days` trên mẫu dùng. Kiểm tra tổng số nhóm trong các bin bằng `products_total` và tổng hai lớp bằng `products_used`.

Đếm thêm histogram `future_low_count` từ 0 đến 5 trên các nhóm được dùng. Kiểm tra `risk_count = bin_2 + bin_3 + bin_4 + bin_5`. Thống kê tỷ lệ loại do tie trong các nhóm đạt 15 review, và số nhóm có 10–14 review để giải thích phạm vi đánh giá. Nếu lớp dương rất ít, báo số ca `RISK` trên từng fold và mức dao động. Giữ quy tắc nhãn đã chốt khi đọc kết quả.

Xuất `reviews_per_product.png` và `label_distribution.png` có số lượng và tỷ lệ phù hợp. Đọc biểu đồ để nêu có bao nhiêu nhóm mất ở bước lọc, lớp nào ít hơn và giới hạn tổng quát hóa. Dữ liệu điểm thấp là tín hiệu mục tiêu nên vẫn giữ khi hợp lệ. Chỉ bỏ theo quy tắc schema, bản ghi trùng, thiếu lịch sử hoặc thứ tự mơ hồ. `evaluate` kiểm tra ít nhất 10 mẫu mỗi lớp để phân bổ hai lớp trong mọi fold.

## 6. Đặc trưng cơ sở và định dạng ARFF

Khai báo danh sách `BASE_FEATURE_NAMES` tại `features.py` theo thứ tự dưới đây. `base_features` nhận một lịch sử có đúng 10 điểm đã xác thực.

| Cột | Công thức | `DEMO-A` |
|---|---|---:|
| `mean_rating` | Tổng điểm / 10 | 3,9 |
| `low_ratio` | Số điểm 1–2 / 10 | 0,2 |
| `neutral_ratio` | Số điểm 3 / 10 | 0,1 |
| `high_ratio` | Số điểm 4–5 / 10 | 0,7 |
| `last_rating` | Điểm cuối trong danh sách lịch sử | 1 |
| `span_days` | `(t10 - t1) / 86_400_000` | 9,0 với fixture demo cách một ngày |

Mỗi hàng là một sản phẩm. Dùng ma trận NumPy `float64` ở ranh giới giữa các module, kiểm tra kích thước `(n, 6)`, số hữu hạn và tổng ba tỷ lệ bằng 1 trong sai số số thực. Các thư viện có thể chuyển kiểu nội bộ. Tính các hiệu timestamp khi chúng còn là số nguyên. `parent_asin`, nhãn, số lượt thấp tương lai, timestamp tuyệt đối và Amazon metadata tổng hợp nằm ngoài danh sách đặc trưng.

```arff
@RELATION appliance_review_risk
@ATTRIBUTE mean_rating NUMERIC
@ATTRIBUTE low_ratio NUMERIC
@ATTRIBUTE neutral_ratio NUMERIC
@ATTRIBUTE high_ratio NUMERIC
@ATTRIBUTE last_rating NUMERIC
@ATTRIBUTE span_days NUMERIC
@ATTRIBUTE class {NORMAL,RISK}
@DATA
3.9,0.2,0.1,0.7,1,9.0,RISK
```

`write_arff` dùng dấu chấm thập phân và `repr(float(value))` hoặc 17 chữ số có nghĩa để đọc lại đúng giá trị `float64`. Kiểm tra số cột và số nhãn bằng số dòng. Ghi `?` ở lớp khi dự đoán mới. Cặp train/test đánh giá có nhãn để đối chiếu. Khi chấm Weka, giữ `y_true` trong Python rồi bỏ giá trị lớp khỏi instance đưa vào bộ phân loại. Mã sản phẩm được giữ trong danh sách cùng thứ tự ngoài ARFF. Thứ tự lớp `{NORMAL,RISK}` và chỉ số cột cuối phải nhất quán. [Định dạng ARFF](https://waikato.github.io/weka-wiki/formats_and_processing/arff_stable/) · [API wrapper Weka](https://fracpete.github.io/python-weka-wrapper3/weka.core.html)

Phép thử thủ công bắt đầu với lịch sử `5,5,4,5,3,5,4,2,5,1` và tương lai `4,2,5,1,4`. Nhãn là `RISK`. Đổi điểm 2 ở tương lai sang 4 thì nhãn là `NORMAL` và ma trận đặc trưng của sản phẩm cho cùng giá trị. Kiểm tra thêm tình huống 10 review giống nhau, khoảng cách dài, timestamp giây nhập nhầm và danh sách dài 9 hoặc 11.

## 7. PrefixSpan và hai ranh giới chống rò rỉ

Mã hóa `1–2 → L`, `3 → M`, `4–5 → H`. `DEMO-A` cho `HHHHMHHLHL`, chứa `HLL` ở vị trí 7, 8 và 10. Đây là dãy con có thứ tự cho phép khoảng trống. Support đếm **số sản phẩm** chứa mẫu. Một sản phẩm chỉ tăng support một lần. Hai sản phẩm khác mã nhưng có lịch sử y hệt vẫn được đếm riêng. [Bài báo PrefixSpan](https://www.cs.sfu.ca/~jpei/publications/spg.pdf)

Thuật toán cho trường hợp một ký hiệu mỗi sự kiện:

```text
projected = [(sequence, 0) for sequence in train_sequences]
min_count = ceil(min_support * number_of_train_sequences)
grow(prefix, projected):
    Với từng symbol trong L, M, H:
        Với mỗi (sequence, start), tìm symbol sớm nhất từ start
        Giữ (sequence, found_index + 1) cho các chuỗi tìm thấy
        support_count = số chuỗi được giữ
        Nếu support_count < min_count: bỏ nhánh này
        candidate = prefix + symbol
        Nếu min_length <= len(candidate) <= max_length: lưu mẫu và support
        Nếu len(candidate) < max_length: grow(candidate, phần chiếu mới)
```

Dùng ngưỡng `ceil` theo giá trị thập phân cấu hình. Có thể tính bằng `Decimal(str(min_support))` nhân số train và làm tròn lên để ranh giới đếm khớp mô tả. Nếu không có chuỗi train, báo lỗi. Nếu có train nhưng không có mẫu được giữ, tạo ma trận mở rộng bằng ma trận cơ sở và ghi rõ `n_patterns=0`. Với chuỗi đơn ký hiệu và không giới hạn khoảng cách, khớp prefix sớm nhất để lại nhiều vị trí nhất cho ký hiệu tiếp theo. Kết quả tối đa 36 mẫu cho độ dài 2–3. Mã mẫu trong proposal là điểm bắt đầu cho phần đệ quy.

Có thể mã hóa `L/M/H` một lần theo từng sản phẩm trước khi chia vì ánh xạ cố định. Mỗi lần khai phá chỉ lấy các chuỗi theo chỉ số train. Nếu đo thấy bước khai phá chậm, nhóm các chuỗi train giống hệt thành `(sequence, multiplicity)` trong tập chiếu. Support vẫn là tổng multiplicity của các chuỗi khớp, còn mẫu số là số **sản phẩm train**. Test tương đương với bản chưa gộp trên fixture lệch tần suất và dữ liệu sinh ngẫu nhiên trước khi dùng tối ưu này.

Đầu ra `patterns.json` là một object có `schema_version`, `n_train`, `min_support`, `min_length`, `max_length` và `patterns`. Mỗi mẫu chứa `pattern`, `feature_name`, `support_count`, `support_ratio`. Chốt thứ tự `(len(pattern), pattern)`, ví dụ `HLL` sinh `pattern_H_L_L`. Khi nạp, kiểm tra mẫu duy nhất, ký hiệu thuộc `L/M/H`, tên cột đúng mẫu, `min_count <= support_count <= n_train` và `support_ratio` khớp support chia `n_train` trong sai số. Khi dựng thêm cột, mỗi tập dùng đúng danh sách và thứ tự đã lưu. Mẫu có support 100% có thể xuất bình thường để chứng minh khai phá. Trong thí nghiệm chính giữ cùng từ điển cho hai họ cây và báo số cột hằng khi giải thích kết quả.

| Ranh giới | Cách thực thi | Phép kiểm |
|---|---|---|
| Lịch sử và tương lai của cùng sản phẩm | Dựng ma trận từ `ProductHistory`. Nhãn và bộ đếm tương lai chỉ dùng để đối chiếu hoặc tạo `y`. | Đổi lượt 11–15 có thể đổi nhãn. Sáu cột và cờ chuỗi của riêng sản phẩm cho cùng giá trị khi áp cùng từ điển cố định. |
| Train và test | Khai phá từ train của từng fold, rồi biến đổi test bằng từ điển cố định. PrefixSpan được chạy một lần mỗi fold, hai mô hình boosting dùng chung từ điển và ma trận. | Tạo `LLL` chỉ có ở test, xác nhận mẫu vắng khỏi từ điển. Sửa lịch sử test và kiểm tra hash từ điển. |
| Inner train và validation | Nếu tinh chỉnh, học transform phụ thuộc dữ liệu từ inner train trước. Khi refit, học lại từ outer train. | Dùng ca `LLL` tương tự cho inner validation. Ghi id fold, tham số và chỉ số validation vào log. |

Kiểm tra với ba chuỗi `HMLL`, `LHL`, `HHM`. Support count của `HL` là 2 và của `HLL` là 1. Ở ngưỡng 50%, giữ `HL`. Thêm ca `contains_pattern("HLHL", "HLL") == True` và `contains_pattern("HLM", "LL") == False`. Có thể đối chiếu với bộ đếm vét cạn 36 ứng viên trên dữ liệu sinh ngẫu nhiên trong test. Giữ PrefixSpan là thuật toán của chương trình.

## 8. Mô hình, thứ tự lớp và cách ghép thí nghiệm

| ID CLI | Họ mô hình | Đặc trưng | Tệp bản cuối |
|---|---|---|---|
| `j48` | Weka J48 | 6 cột cơ sở | `DECISIONTREE.model` |
| `catboost` | CatBoost | 6 cột cơ sở | `CATBOOST.cbm` |
| `catboost_prefixspan` | CatBoost | 6 cột + mẫu chuỗi | `CATBOOST_PREFIXSPAN.cbm` |
| `xgboost` | XGBoost | 6 cột cơ sở | `XGBOOST.ubj` |
| `xgboost_prefixspan` | XGBoost | 6 cột + mẫu chuỗi | `XGBOOST_PREFIXSPAN.ubj` |

Đặt registry này ở một nơi trong `models.py` với ID, họ, kiểu đầu vào và tên tệp. Dùng lại ở CLI, vòng đánh giá và metadata. Đợt chính giữ cấu hình Mục 3 cố định, không truyền outer test vào `fit`, và dùng `p_risk >= 0.5`. Tạo estimator mới cho mỗi cấu hình mỗi lượt.

### 8.1 Weka J48

1. Khởi động JVM **một lần mỗi tiến trình** nếu lệnh có J48. Lấy heap từ cấu hình. Đặt phần đóng trong `finally` và kết thúc JVM sau khi xử lý xong.
2. Tạo `weka.core.converters.ArffLoader` và nạp cặp ARFF với `class_index="last"`. Kiểm tra từng header với danh sách sáu cột quy định và lớp danh nghĩa cuối có đúng thứ tự `{NORMAL,RISK}`. Sau đó kiểm tra `train.equal_headers(test)`. Cặp tệp có cùng một schema sai vẫn bị từ chối. Kiểm tra sáu giá trị hữu hạn và nhãn có mặt ở từng hàng train/test. Đối với chế độ ARFF trực tiếp, lấy nhãn từ ARFF đã kiểm tra và gán ID hàng `ARFF-000001`, `ARFF-000002` theo thứ tự tệp test.
3. Tạo `Classifier(classname="weka.classifiers.trees.J48")`, gọi `build_classifier(train_instances)`. Trong mỗi instance test dành cho chấm, đặt giá trị lớp thành thiếu bằng `row.set_missing(row.class_index)`. Dùng bản instance phía chấm sau khi trích nhãn để các tệp ARFF trên đĩa giữ nhãn. Gọi `distribution_for_instance(row)` và lấy phần tử cho `RISK` theo header.
4. Kiểm tra phân bố độ dài 2, điểm hữu hạn thuộc `[0,1]` và tổng xấp xỉ 1. Chỉ số `1` của Weka hợp lệ sau khi đã chốt `{NORMAL,RISK}`. [Tài liệu J48](https://weka.sourceforge.io/doc.dev/weka/classifiers/trees/J48.html) · [API loader, instance và header Weka](https://fracpete.github.io/python-weka-wrapper3/weka.core.html)

### 8.2 CatBoost và XGBoost

Mã hóa `y` thành `NORMAL=0, RISK=1`. Dùng `fit(X_train, y_train)`. Với CatBoost, dùng `predict_proba(X_test, thread_count=config["catboost"]["thread_count"])`. Với XGBoost, dùng `XGBClassifier` với `tree_method="hist"`, `device="cpu"` và `n_jobs` đã cấu hình, sau đó dùng `predict_proba(X_test)`. Tìm vị trí lớp `1` trong `model.classes_` ở cả hai nhánh. Với đầu vào một sản phẩm, luôn đưa ma trận 2 chiều `(1, d)`. Kiểm tra số điểm đúng `n_test` và giá trị hữu hạn trong `[0,1]`. [CatBoost predict_proba](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_predict_proba) · [XGBoost sklearn interface](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)

Kiểm tra cả tập lớp bằng `{0,1}` trước khi chọn cột. Giữ ma trận số theo đúng thứ tự tên cột của registry, kiểm tra số cột trước khi `fit` và trước khi suy luận. Dùng một hàm chung chuyển điểm `p_risk` sang nhãn tại ngưỡng đã chọn. Kiểm tra bằng điểm ngay dưới 0,5, bằng 0,5 và ngay trên 0,5. Với điểm thiếu hoặc ngoài phạm vi, báo lỗi kèm model, fold và ID hàng để truy vết.

### 8.3 Phép so sánh chính

| Phép trừ theo từng fold | Câu hỏi |
|---|---|
| `catboost - j48` | CatBoost cải thiện thế nào từ baseline Weka trên cùng sáu cột? |
| `xgboost - catboost` | Đổi họ boosting ảnh hưởng thế nào khi giữ sáu cột? |
| `catboost_prefixspan - catboost` | PrefixSpan đóng góp gì cho CatBoost? |
| `xgboost_prefixspan - xgboost` | PrefixSpan đóng góp gì cho XGBoost? |
| `xgboost_prefixspan - catboost_prefixspan` | Với cùng từ điển và ma trận mở rộng, họ boosting nào phù hợp hơn? |

Giả thuyết chính về mẫu chuỗi là AP tăng so với bản cơ sở của cùng họ. Ghi trước cách đánh giá. Khi kết quả bằng hoặc thấp hơn, giải thích bằng độ phổ biến của các mẫu, số cột thiếu biến thiên, chênh lệch theo fold, FP/FN và thời gian. Báo kết quả quan sát được cho cả năm cấu hình.

## 9. Đánh giá 10 fold và chạy với cặp train/test

### 9.1 Chia fold cố định theo sản phẩm

Đọc bảng có nhãn, kiểm tra mã duy nhất, sắp theo `parent_asin` và tạo `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)`. Kiểm tra ít nhất 10 mẫu mỗi lớp. Tạo toàn bộ bảng fold **một lần** và lưu `folds.csv` có `parent_asin,fold_id,label`. Chạy `--fold 1` vẫn tạo phép chia đủ 10 phần và thực thi phần 1. Mọi mô hình dùng cùng thứ tự mã và bộ chỉ số test. [Tài liệu StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)

Để so lượt chạy mở rộng với lượt chính, truyền `--folds-file <run-goc>/folds.csv`. Kiểm tra bảng chứa đủ và chỉ chứa đúng các mã trong dataset, mỗi mã một lần, nhãn `NORMAL/RISK` khớp bảng gốc, fold từ 1 đến 10 và từng fold có hai lớp. Chuyển bảng fold thành ánh xạ `parent_asin → fold_id` rồi dùng thứ tự sản phẩm chuẩn để lấy hàng. Ghi `folds_sha256` của bảng chuẩn trong run mới và `source_folds_sha256` nếu đã nạp từ tệp. Khi so hai run, kiểm tra hash bảng sản phẩm, hash phân hoạch chuẩn và mức hoàn tất của hai run trước khi ghép số liệu.

Xây `labels_by_id` từ bảng sản phẩm đã qua kiểm tra ID duy nhất. Đọc header CSV của `folds.csv` rồi truyền từng bộ ba `(product_id, fold_id, label)`. Giá trị fold ở đây đã được chuyển thành số nguyên, với lỗi phân tích được gắn tên tệp và số dòng.

```python
def validate_fold_rows(rows, labels_by_id, n_splits=10):
    assignments = {}
    labels_per_fold = {index: set() for index in range(1, n_splits + 1)}

    for product_id, fold_id, label in rows:
        if product_id not in labels_by_id or label != labels_by_id[product_id]:
            raise ValueError(f"Mã hoặc nhãn không khớp bảng sản phẩm: {product_id}")
        if product_id in assignments:
            raise ValueError(f"Sản phẩm trùng trong bảng fold: {product_id}")
        if type(fold_id) is not int or fold_id not in labels_per_fold:
            raise ValueError(f"Fold ngoài phạm vi của sản phẩm {product_id}: {fold_id}")
        assignments[product_id] = fold_id
        labels_per_fold[fold_id].add(label)

    if assignments.keys() != labels_by_id.keys():
        raise ValueError("Bảng fold không bao phủ đúng tập mã sản phẩm")
    for fold_id, observed in labels_per_fold.items():
        if observed != {"NORMAL", "RISK"}:
            raise ValueError(f"Fold {fold_id} cần có cả NORMAL và RISK")
    return assignments
```

```text
samples = sort_by_parent_asin(read_and_validate_products())
folds = load_and_validate_saved_folds(samples) if provided else make_folds(samples)
base = make_base_matrix(histories(samples))
for split in selected_folds:
    train, test = select_rows(samples, split)
    assert no_shared_product_ids(train, test)
    if j48_selected or export_demo_fold:
        write_base_arff_pair(base[train], base[test], labels)
    search_results = run_inner_search(train) if tuning_enabled else None
    if selected_models_need_patterns:
        patterns = mine_patterns(histories(train))
        X_train_seq = extend(base[train], histories(train), patterns)
        X_test_seq = extend(base[test], histories(test), patterns)
    for spec in selected_models:
        fit_config = selected_config(spec, search_results) if tuning_enabled else config
        model = fit_new_model(spec, input_for(spec, train), y_train, fit_config)
        p_risk = score_test_inputs(model, input_for(spec, test), fit_config)
        write_predictions_with_test_ids()
        compute_metrics_from_test_truth_and_scores()
    verify_same_test_ids_for_all_models()
verify_fold_coverage()
summarize_and_commit_run()
```

Sáu cột cơ sở được tính một lần vì công thức cố định theo từng sản phẩm. Mỗi fold khai phá lại mẫu riêng vì từ điển phụ thuộc vào các sản phẩm train. Mỗi tập con mang cùng bộ `(ids, X, y)` lấy từ cùng danh sách chỉ số. Kiểm tra thứ tự theo ID khi ghi dự đoán. Với mỗi fold, kiểm tra tập khóa `(model,parent_asin)` đúng bằng tích của các model được chọn với danh sách sản phẩm test và `y_true` khớp nhãn bảng chuẩn. Khi chạy đủ, từng sản phẩm xuất hiện đúng một lần trong test mỗi mô hình. Tái dùng kiểm tra này khi đọc lại `predictions.csv` để phát hiện hàng trùng, hàng thiếu hoặc hoán đổi thứ tự.

### 9.2 Chạy một cặp dữ liệu đã tách

1. Xác thực cả hai đường dẫn, schema và tính không giao nhau của ID trước khi huấn luyện. Với bảng sản phẩm, **sắp riêng train và test theo `parent_asin`** như trong CV. Đây là điều kiện để chạy lại đúng fold kể cả khi thứ tự dòng CSV đầu vào khác nhau. Dùng cùng `evaluate_partition`. Đặt `run_info.mode="explicit_split"`, `input_format="products"` và `fold_id=1`.
2. Với ARFF, chỉ chạy J48, kiểm tra cặp header và nhãn theo Mục 8.1. Giữ thứ tự dòng của tệp để ID hàng ổn định và lưu `input_format="arff"`. Từ chối hai đường dẫn trỏ cùng tệp. Nếu hai tệp riêng có cùng SHA-256, ghi cảnh báo để đối chiếu vì các sản phẩm khác nhau có thể tạo hàng đặc trưng giống nhau. Việc kiểm tra độc lập theo mã sản phẩm áp dụng đầy đủ với cặp bảng có `parent_asin`.
3. Từ chối tệp thiếu, schema khác, train một lớp, tệp trống, cặp trỏ cùng tệp hoặc trùng mã ở chế độ bảng. Test một lớp vẫn báo được dự đoán, ma trận và Accuracy, đồng thời đánh dấu AP theo Mục 10.
4. Lưu riêng `train_sha256`, `test_sha256` và số hàng mỗi tệp. Lần chạy một cặp dùng để tái kiểm một lượt hoặc chấm dữ liệu lab cung cấp. Bảng kết quả chính dùng `evaluate` đủ 10 fold.

## 10. Tệp kết quả, chỉ số và đo thời gian

### 10.1 Tệp bắt buộc khi chạy

| Tệp | Giao diện |
|---|---|
| `folds.csv` | `parent_asin,fold_id,label` ở chế độ CV. `fold_id` là 1–10, `label` dùng `NORMAL/RISK`. Ghi UTF-8/LF theo thứ tự mã để ổn định hash. |
| `fold_XX/train_base.arff` và `test_base.arff` | Cặp ARFF từ sáu cột cơ sở cho lượt chạy J48 hoặc lượt CV 1 được xuất mẫu. Ghi từ cùng hàm. |
| `fold_XX/patterns.json` | Từ điển nếu có lựa chọn mô hình chuỗi. |
| `fold_01/train_products.csv.gz` và `test_products.csv.gz` | Cặp bảng có nhãn để tái chạy đúng lượt 1 và kiểm tra đường dẫn. Chỉ xuất nếu lượt 1 được chạy ở chế độ CV. |
| `fold_01/train_sequence.arff` và `test_sequence.arff` | Bản dễ kiểm tra của ma trận mở rộng khi lượt 1 CV chạy cấu hình chuỗi. CatBoost và XGBoost dùng ma trận số. |
| `predictions.csv` | `fold_id,parent_asin,model,y_true,y_pred,p_risk`. Dùng 0/1 cho hai cột nhãn. Giữ đủ chữ số của điểm để tính lại AP. |
| `metrics_by_fold.csv` | `fold_id,model,n_train,n_test,n_positive_test,n_features,n_patterns,accuracy,ap_risk,risk_prevalence,macro_f1,precision_risk,recall_risk,tn,fp,fn,tp,fit_ms,predict_ms,predict_ms_per_product,sequence_plus_predict_ms_per_product`. Cột thời gian cộng chi phí chuỗi chỉ có giá trị ở cấu hình tương ứng. `n_patterns=0` cho bản cơ sở. |
| `stage_times_by_fold.csv` | `fold_id,arff_write_ms,arff_load_ms,mine_ms,transform_train_ms,transform_test_ms`. Mỗi công đoạn dùng chung ghi một lần mỗi fold. Trường không áp dụng để trống. |
| `summary.csv` | Một hàng mỗi mô hình. Số fold thực thi, trung bình, độ lệch chuẩn mẫu của từng chỉ số, tổng TN/FP/FN/TP và số fold có AP hợp lệ. |
| `paired_deltas.csv` | `comparison,fold_id,metric,reference_model,candidate_model,delta`. Dùng các cặp ở Mục 8.3 khi có đủ hai cấu hình và chỉ số có giá trị ở cả hai. |
| `inner_search.csv` và `selected_params_by_fold.json` | Chỉ có khi dùng `--tune`. Ghi outer/inner fold, họ mô hình, ứng viên, cấu hình, AP và thời gian. JSON ghi ứng viên và tham số được chọn theo outer fold. |
| `run_info.json` | `schema_version`, `mode`, `complete_cv`, model ID và fold đã chạy, cấu hình hiệu lực, `config_sha256`, `products_sha256` hoặc hash train/test, hash bảng fold, `training_policy` và phiên bản của chính sách, phiên bản môi trường, số luồng, tham số thực tế và phạm vi đo. Có SHA-256 của các bảng kết quả cốt lõi sau khi ghi xong. |

Ở chế độ một cặp, lưu các tệp đánh giá trong thư mục run tương ứng. Nếu nhận cặp ARFF trực tiếp, dùng hai tệp đó làm bằng chứng đầu vào và ghi hash vào metadata. Với `M` cấu hình, tập fold `F` có `M × |F|` dòng chỉ số và `M × Σ n_test(f)` dòng dự đoán. Chạy chuẩn đủ năm cấu hình và mười fold thì có 50 dòng chỉ số và `5 × N` dòng dự đoán ngoài header.

`complete_cv` chỉ là `true` khi mode CV thực thi cả 10 fold và khớp kiểm tra bao phủ cho mọi mô hình đã đăng ký chạy. Một tập con mô hình vẫn có thể hoàn tất 10 fold. Lần chạy chính của proposal phải có đủ năm ID. Để kiểm toán kết quả mà không train lại, đọc lại CSV, ép kiểu số, kiểm tra khóa hàng và range, tính lại chỉ số theo `(model,fold_id)` và đối chiếu bảng số đã xuất. Dùng ô trống cho giá trị không áp dụng trong CSV, `null` trong JSON. Tránh làm tròn điểm dự đoán trước khi ghi.

### 10.2 Cách tính và quy tắc đọc kết quả

- `ap_risk = average_precision_score(y_true, p_risk)`. `risk_prevalence` là số ca `RISK` chia `n_test` và dùng làm mốc AP của điểm dự đoán hằng trên tập có đủ hai lớp.
- Áp cùng quy tắc `p_risk >= 0.5` để tính `accuracy_score`, `f1_score(..., labels=[0,1], average="macro", zero_division=0)`, `precision_score` và `recall_score` với `pos_label=1, zero_division=0`. Báo precision bằng 0 khi không phát cảnh báo và ghi thêm số dự đoán dương suy được từ FP + TP.
- Ma trận `confusion_matrix(..., labels=[0,1])` theo `[[TN,FP],[FN,TP]]`. Kiểm tra tổng bốn ô bằng `n_test`. Cộng từng ô qua fold theo mô hình. Tính độ lệch chuẩn **mẫu** với `ddof=1` khi có ít nhất hai lượt. Một lượt không có độ lệch chuẩn, ghi ô trống.
- `summary.csv` trình bày **trung bình không trọng số của chỉ số từng fold**. Ví dụ, Precision tính từ ma trận gộp và Precision trung bình theo fold có mẫu số khác nhau. Nếu đưa cả hai, đặt nhãn rõ. AP chính là trung bình của AP từng fold. AP tính trên toàn bộ điểm gộp có thể chịu ảnh hưởng của thang điểm khác nhau giữa các model đã fit theo fold. Nếu thêm số này, ghi riêng là AP OOF gộp và giữ mốc chính khi kết luận.
- Với test độc lập chỉ có một lớp, ghi `ap_risk` trống và thông báo rõ rằng AP không dùng để so xếp hạng trong lượt này. Vẫn lưu điểm, ma trận và các chỉ số theo ngưỡng với quy ước đã công bố. Khi tổng hợp, ghi `n_valid_ap_folds`. CV chính bắt buộc cả hai lớp ở mỗi fold.
- Chênh lệch báo theo cùng fold, ứng viên trừ mốc, kèm trung bình, độ lệch chuẩn hoặc khoảng min/max. Phân tích ca sai qua `parent_asin`. Các fold có tập train chồng lấp nên ưu tiên diễn giải mức cải thiện và độ nhất quán quan sát được. [Tài liệu Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

### 10.3 Đo thời gian và tối ưu chi phí

Đo bằng `time.perf_counter()`, đổi sang ms. `fit_ms` chỉ bao phần build/fit. `predict_ms` bao lời gọi chấm toàn bộ test và lấy cột điểm. `predict_ms_per_product = predict_ms / n_test` phản ánh tốc độ theo lô. Với bản chuỗi, `sequence_plus_predict_ms_per_product = (transform_test_ms + predict_ms) / n_test`. Số đo này chưa tính sáu cột đã dựng chung trước CV, khởi động tiến trình, tải mô hình và đọc JSON. Ghi thời gian toàn quy trình bằng đồng hồ riêng với phạm vi rõ. Khi báo tổng chi phí cho cả lần chạy, chỉ cộng phần khai phá và biến đổi dùng chung một lần mỗi fold.

Chạy tuần tự trên cùng máy khi đo. Weka chấm từng dòng với một luồng gọi, hai mô hình boosting chấm theo lô với số luồng khai báo. Nếu báo độ trễ dùng thật, đo một sản phẩm sau khi đã nạp mô hình, dùng chung tập truy vấn và số lần lặp cho mọi mô hình, ghi trung vị và p95. Báo riêng thời gian mở tiến trình và nạp mô hình. So sánh chính dùng CPU. Nếu có GPU, ghi thành một điều kiện đo riêng.

Đo độ trễ dự đoán một sản phẩm theo đường chạy thống nhất gồm tạo đặc trưng của hàng và gọi model đã nạp. Có thể báo thêm thời gian chỉ gọi mô hình khi cần đối chiếu phần thư viện. Dùng cùng mẫu truy vấn, chạy làm nóng trước và ghi số lần đo. Báo thêm `cold_start_ms` nếu quan tâm tới thời gian khởi động và nạp, vì một lệnh `predict` mới sẽ trả cả chi phí này. Lần chạy tinh chỉnh cần báo thời gian tìm tham số riêng với thời gian fit của ứng viên được chọn. Giá trị `predict_ms / n_test` là thời gian bình quân theo cách gọi đã đo. Đo riêng từng lệnh chấm một hàng để có độ trễ của trường hợp đó.

Tối ưu trước ở các điểm dễ xác minh: đọc raw tuần tự, ghi SQLite theo lô, tính đặc trưng cơ sở một lần, khai phá một lần mỗi fold, chia sẻ ma trận mở rộng, giữ một JVM cho cả run và chỉ giữ đối tượng mô hình của lượt đang xử lý. Sau lượt smoke, đọc các số thời gian để xác định phần chậm nhất. Có thể tăng heap hoặc điều chỉnh batch SQLite nếu số đo cho thấy cần. Thử thay đổi từng yếu tố và ghi lại chi phí đĩa, RAM hoặc thời gian thực tế.

## 11. Tinh chỉnh có kiểm soát và thí nghiệm neural

Chốt lần chạy chính từ cấu hình cố định ở Mục 3. Dùng AP làm mục tiêu so sánh. Lần chạy fixture một fold kiểm tra hoạt động của phần mềm. Khi dùng dữ liệu thật cho smoke test, kiểm tra đường chạy, thời gian và số hàng. Chốt kế hoạch tinh chỉnh trước khi dùng điểm outer test để ra quyết định. Nếu quyết định tinh chỉnh sau khi đã xem kết quả, mô tả đó là phân tích thăm dò hoặc xác nhận trên một tập độc lập được giữ riêng.

Nếu nhóm chọn một mô hình bàn giao dựa trên AP cao nhất của năm cấu hình, báo bảng CV cho từng cấu hình và ghi rõ quy tắc chọn. Ước lượng hiệu năng của **toàn bộ thủ tục chọn mô hình** cần đưa cả bước chọn họ mô hình vào inner validation, hoặc chấm bản đã chọn trên tập độc lập. Tách câu hỏi này khỏi việc trình bày so sánh ghép cặp của năm cấu hình đã định trước.

### 11.1 Tinh chỉnh hai mô hình cây

1. `--tune` dùng chính sách `shared_base_grid_v1`. Giữ seed, thành viên và nhãn của 10 outer fold. Bên trong từng outer train, dùng `StratifiedKFold(n_splits=3, shuffle=True, random_state=split_seed)` trên thứ tự sản phẩm chuẩn. Lưu ánh xạ mã của inner fold hoặc hash và bảng có thể tái tạo. Cho các ứng viên của cả hai họ dùng đúng inner split. J48 vẫn dùng cấu hình cố định.
2. Chạy **9 cấu hình mỗi họ**, tích của độ sâu `{3,4,6}` với ba cặp `(learning_rate, số cây)` `(0.03,500)`, `(0.05,300)` và `(0.10,150)`. Hai họ trên 10 outer fold và 3 inner fold tốn **540 lần fit bổ sung**. Một outer fold tốn tối đa 54 lần fit tìm kiếm. Ghi dự toán này khi lên lịch. Giữ các tham số khác cố định. Chọn AP trung bình inner cao nhất. Khi bằng nhau trong `1e-12` so với ứng viên có AP cao nhất, ưu tiên cây nông hơn, sau đó ít cây hơn, rồi thứ tự ứng viên đã khai báo.
3. Tìm tham số mỗi họ trên **sáu cột cơ sở**, kể cả khi người dùng chỉ chọn bản PrefixSpan của họ đó. Dùng chung tham số đã chọn cho bản cơ sở và bản chuỗi ở outer fold để cô lập tác động thêm cột. Tiết kiệm được việc khai phá mẫu trong inner loop của chính sách này. Nếu sau này tinh chỉnh đặc trưng hoặc ngưỡng support, đăng ký chính sách khác và học từ điển riêng từ từng inner train.
4. Refit trên toàn bộ outer train. Với bản chuỗi, khai phá từ outer train. Chấm outer test đúng một lượt. Lưu bảng ứng viên, AP validation, tham số chọn và thời gian tìm kiếm. Early stopping là biến thể riêng. Nếu thêm, chọn số vòng từ inner validation rồi refit theo số vòng đã chọn, với outer test chỉ dùng để chấm.
5. Ghi chính sách `fixed_v1` khi chạy không có `--tune`. Với run đã tinh chỉnh, bản cuối lấy **chính sách** dùng trong CV và chạy lại tìm kiếm nội bộ trên toàn bộ bảng, rồi fit lại. Việc lấy bộ tham số của outer fold có AP test cao nhất sẽ làm thay đổi thủ tục đã đánh giá. [Nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)

Cân bằng lớp, đổi ngưỡng 0,5 và đổi support là các thí nghiệm riêng. Chỉ triển khai khi có câu hỏi cụ thể, ví dụ giảm FN với mức precision mục tiêu. Chọn tham số bằng dữ liệu bên trong phần train. Giữ `ap_risk` trước ngưỡng làm chỉ số chính và đọc FP/FN ở ngưỡng đã định.

### 11.2 Chọn thí nghiệm neural theo câu hỏi

| Câu hỏi | Cấu hình | Đối chứng hợp lệ |
|---|---|---|
| Mạng nhỏ có lợi thế trên cùng bảng? | `mlp` và `mlp_prefixspan`. Hai lớp ẩn 32 và 16, ReLU, một logit, `BCEWithLogitsLoss`. | CatBoost và XGBoost trên đúng cùng bộ cột. Fit scaler cho cột số chỉ từ train tương ứng, giữ cờ nhị phân và lưu scaler với mô hình. |
| Thứ tự và nhịp review có thêm tín hiệu? | `cnn1d_history`. Dùng 10 vị trí, mỗi vị trí one-hot 5 mức sao và một kênh `log1p` khoảng thời gian tính theo ngày. Vị trí đầu có gap 0. Hai Conv1D nhỏ 16 bộ lọc kernel 3, padding giữ độ dài, giữ vị trí khi ghép với 6 cột cơ sở. | CatBoost và XGBoost trên 6 cột + 10 điểm theo vị trí + 9 gap. So thêm MLP trên cùng thông tin nếu cần cô lập lợi ích của kiến trúc tích chập. |
| Mạng bảng mạnh có nâng AP? | Thử TabM hoặc TabM-mini với cùng ma trận có hoặc không có PrefixSpan. | CatBoost và XGBoost với cùng đầu vào và ngân sách tinh chỉnh đã công bố. |

Thêm mỗi cấu hình mở rộng vào registry và đo trên cùng fold. Dùng kết quả validation để chọn epoch và giới hạn kích thước mạng. Báo theo run riêng để mốc năm cấu hình dễ tái lập. TabPFN và TabICLv2 phù hợp với thí nghiệm đối chứng pretrained nếu nhóm chốt được môi trường chạy cục bộ, điều kiện dùng checkpoint và cách nạp lại. [TabM](https://arxiv.org/abs/2410.24210) · [CNN cho phân loại chuỗi](https://arxiv.org/abs/1909.04939)

## 12. Huấn luyện bản cuối và dự đoán trong tiến trình mới

1. Với `--evaluation-run`, đọc `run_info.json` và kiểm tra `complete_cv=true`, SHA-256 của dữ liệu đầu vào giống bảng đã đánh giá, `config_sha256` tương thích, và từng model chọn có đủ 10 lượt hợp lệ trong kết quả. Xác nhận bảng kết quả không bị đổi so với hash trong run. Mô hình dùng `fixed_v1` huấn luyện đúng cấu hình của run. Mô hình dùng `shared_base_grid_v1` lặp lại chính sách tìm tham số trên toàn bộ tập. Khi không truyền `--evaluation-run`, `train` dùng thiết lập cố định được truyền hoặc cấu hình mặc định, phù hợp cho fixture và chạy thử độc lập. Tạo sáu cột, xuất ARFF train tạm cho J48 và khai phá `patterns_final.json` khi có bản chuỗi.
2. Dùng `Classifier.serialize(path, header=train_data)` cho J48, `save_model(path, format="cbm")` cho CatBoost và `save_model(path)` với đuôi `.ubj` cho XGBoost. Chỉ công bố thư mục khi đã có đủ tệp của cấu hình được chọn, metadata và manifest. [Lưu và nạp Weka](https://fracpete.github.io/python-weka-wrapper3/examples.html#serialization) · [CatBoost save_model](https://catboost.ai/docs/en/concepts/python-reference_catboost_save_model) · [XGBoost Model IO](https://xgboost.readthedocs.io/en/latest/tutorials/saving_model.html)
3. Ghi `model_metadata.json` với `schema_version`, `product_schema_version`, `feature_schema_version`, hash bảng huấn luyện, `config_sha256`, `training_policy`, hash `run_info.json` đã dùng nếu có, phiên bản môi trường, `history_count`, `timestamp_unit="ms"`, ánh xạ `NORMAL:0,RISK:1` và cách mã hóa `L/M/H`. Mỗi model có `id`, `algorithm`, `model_file`, `model_sha256`, `feature_names`, `threshold`, tham số cuối cùng, thiết lập số luồng và `patterns_file/patterns_sha256` nếu dùng. Dùng tên tệp tương đối với thư mục mô hình.
4. Chọn vài lịch sử để ghi `model_verify.json` gồm `model`, lịch sử đầu vào và `p_risk_before_save`. Sau khi lưu, nạp lại và chạy đúng hàm dựng đặc trưng phục vụ `predict` ngay trong smoke test của `train`. Đến lúc nghiệm thu, sao chép cả thư mục model sang vị trí mới, gọi `predict` từ tiến trình mới và so điểm bằng `math.isclose(..., rel_tol=1e-6, abs_tol=1e-7)`. Đồng thời so nhãn bằng cùng ngưỡng đã lưu. Nếu có điểm sát ngưỡng dẫn đến đổi nhãn, giữ độ chính xác đầy đủ và chẩn đoán trước khi thông qua. Hiệu năng mô hình báo từ `evaluate`. `model_verify.json` phục vụ kiểm tra lưu/nạp.
5. Khi dự đoán, đọc input JSON theo ví dụ `demo_history.json` ở proposal. Chỉ cần mã sản phẩm và hai danh sách lịch sử. Xác thực model ID, schema, hash tệp và danh sách đặc trưng trước khi nạp. Với J48, nạp classifier và header, dựng ARFF một hàng có lớp `?` rồi kiểm tra tương thích header. Với boosting, nạp classifier tương ứng, kiểm tra số cột của estimator nếu API hỗ trợ, khôi phục cấu hình CPU/số luồng dự đoán và dựng ma trận một dòng theo metadata. Lấy điểm lớp `RISK`, áp cùng quy tắc ngưỡng. Lưu điểm đầy đủ dưới dạng số JSON hữu hạn.

Schema stdout của `predict`:

```json
{
  "parent_asin": "DEMO-A",
  "model": "catboost_prefixspan",
  "p_risk": 0.62,
  "threshold": 0.5,
  "predicted_label": "RISK"
}
```

Giá trị 0,62 chỉ minh họa định dạng. Chạy thật có thể trả điểm và nhãn khác. Để tái sử dụng model, giữ các tệp metadata, từ điển và mô hình trong cùng thư mục, và luôn kiểm tra schema trước khi suy luận.

## 13. Lệnh chạy theo từng chặng trên Windows

Sau khi đã viết module và cài môi trường, chạy từ `code/`. Chọn tên thư mục đầu ra mới mỗi lần chạy lại. Giữ `config.json` cho fixture và tạo `config.appliances.json` từ cấu hình mẫu bằng cách điền trường, đơn vị và cửa sổ UTC đã xác minh cho nguồn thật. Dùng cùng cấu hình hiệu lực ở các bước dữ liệu thật. Nếu trường của hai nguồn trùng nhau, tệp cấu hình đã xác minh có thể là cùng một tệp. Dùng run hoàn tất để chuyển cấu hình từ `evaluate` sang `train`.

```powershell
$python = '.\.venv\Scripts\python.exe'
function Invoke-ProjectPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Lệnh Python thất bại với mã $LASTEXITCODE" }
}
Invoke-ProjectPython -m unittest discover -s tests -v
Invoke-ProjectPython smoke_weka.py
Invoke-ProjectPython make_fixture.py
Invoke-ProjectPython main.py prepare --raw .\data\fixtures\reviews.jsonl --out .\data\fixtures\prepared
$fixtureProducts = '.\data\fixtures\prepared\products.csv.gz'
Invoke-ProjectPython main.py evaluate --products $fixtureProducts --out .\runs\fixture-smoke --fold 1
$fixtureFold = '.\runs\fixture-smoke\fold_01'
Invoke-ProjectPython main.py evaluate-split --train "$fixtureFold\train_products.csv.gz" --test "$fixtureFold\test_products.csv.gz" --out .\runs\fixture-split
Invoke-ProjectPython main.py train --products $fixtureProducts --out .\runs\fixture-models
foreach ($modelId in 'j48','catboost','catboost_prefixspan','xgboost','xgboost_prefixspan') {
    Invoke-ProjectPython main.py predict --model $modelId --model-dir .\runs\fixture-models --input .\data\demo_history.json
}
$lockedPackages = Invoke-ProjectPython -m pip freeze
$lockedPackages | Set-Content -Encoding ascii .\requirements.txt

$appliancesConfig = '.\config.appliances.json'
$rawUrl = 'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/8625e87e5ec693ccba0a00931016df5e8884cab7/raw/review_categories/Appliances.jsonl'
$products = '.\data\prepared\products.csv.gz'
$primaryRun = '.\runs\experiment_01'
Invoke-ProjectPython main.py prepare --raw .\data\raw\Appliances.jsonl --config $appliancesConfig --source-url $rawUrl --out .\data\prepared
Invoke-ProjectPython main.py evaluate --products $products --config $appliancesConfig --out .\runs\appliances-smoke --fold 1
Invoke-ProjectPython main.py evaluate --products $products --config $appliancesConfig --folds-file .\runs\appliances-smoke\folds.csv --out $primaryRun
Invoke-ProjectPython main.py train --products $products --evaluation-run $primaryRun --out .\models
foreach ($modelId in 'j48','catboost','catboost_prefixspan','xgboost','xgboost_prefixspan') {
    Invoke-ProjectPython main.py predict --model $modelId --model-dir .\models --input .\data\demo_history.json
}
```

Chạy đến hết phần fixture trước, kiểm tra kết quả Mục 14 và cài thử `requirements.txt` trong môi trường sạch. Hoàn tất phần `prepare` thật và đọc các bộ đếm trước khi chạy tiếp. Fixture dùng hai lịch sử đại diện lặp lại nhiều lần để kiểm tra cơ khí. AP trên fixture phục vụ kiểm tra đường chạy, chỉ dùng dữ liệu `Appliances` thật để kết luận chất lượng.

Nếu chạy tối ưu nội bộ, dùng cùng `folds.csv` nhưng xuất run riêng. Chỉ dùng `--evaluation-run` với run đã hoàn thành đủ lượt. Đoạn lệnh dưới dùng các biến đã đặt ở khối trên.

```powershell
$tunedRun = '.\runs\experiment_tuned'
Invoke-ProjectPython main.py evaluate --products $products --config $appliancesConfig --folds-file "$primaryRun\folds.csv" --tune --out $tunedRun
Invoke-ProjectPython main.py train --products $products --evaluation-run $tunedRun --out .\models_tuned
```

### Nghiệm thu hai kiểu đường dẫn

Chạy từ thư mục gốc project, bên ngoài `code/`. Đoạn sau chép cặp dữ liệu của fold 1 vào thư mục có khoảng trắng. Dùng **cùng cặp bảng** để kiểm tra kết quả tương đối và tuyệt đối. Chạy thêm cặp ARFF để xác nhận đường đi trực tiếp tới Weka.

```powershell
$sourceFold = '.\code\runs\experiment_01\fold_01'
$appliancesConfig = '.\code\config.appliances.json'
$outside = '.\Demo Train Test'
New-Item -ItemType Directory -Path $outside | Out-Null
$splitFiles = 'train_products.csv.gz','test_products.csv.gz','train_base.arff','test_base.arff'
foreach ($name in $splitFiles) {
    Copy-Item -LiteralPath (Join-Path $sourceFold $name) -Destination $outside
}

& '.\code\run.cmd' evaluate-split --input-format products --train "$outside\train_products.csv.gz" --test "$outside\test_products.csv.gz" --config $appliancesConfig --out '.\code\runs\paths-relative'
if ($LASTEXITCODE -ne 0) { throw 'Đường dẫn tương đối thất bại' }

$absoluteData = (Resolve-Path -LiteralPath $outside).Path
& '.\code\run.cmd' evaluate-split --input-format products --train (Join-Path $absoluteData 'train_products.csv.gz') --test (Join-Path $absoluteData 'test_products.csv.gz') --config $appliancesConfig --out '.\code\runs\paths-absolute'
if ($LASTEXITCODE -ne 0) { throw 'Đường dẫn tuyệt đối thất bại' }

& '.\code\run.cmd' evaluate-split --input-format arff --train (Join-Path $absoluteData 'train_base.arff') --test (Join-Path $absoluteData 'test_base.arff') --config $appliancesConfig --out '.\code\runs\paths-weka'
if ($LASTEXITCODE -ne 0) { throw 'Cặp ARFF thất bại' }
```

So hai bảng dự đoán chế độ `products` theo `(parent_asin, model)`. Nhãn/điểm khớp trong sai số và hai hash train/test trong metadata giống nhau. Đoạn lệnh truyền cùng cấu hình hiệu lực và dùng cặp của **run cố định** để tái tạo chính dự đoán từ CV. Nếu run CV đã tùy chỉnh tham số theo fold, cần áp đúng tham số đã chọn để tái tạo fold ấy. So hàng dự đoán J48 ARFF theo thứ tự dòng với J48 của fold 1. Thử thêm tệp train/test trùng đường dẫn, train/test có mã giao nhau, tệp thiếu và class sai thứ tự. Kiểm tra thông báo cụ thể cùng mã thoát.

## 14. Bộ kiểm thử và rà soát trước mỗi lần chạy lớn

| Phép kiểm | Tác động cần xác nhận |
|---|---|
| Review thô xáo trộn, bản sao chuẩn hóa, cùng điểm nhưng khác user | Tạo mẫu theo thời gian. Bản sao tăng đúng một trùng. Hai review khác ID vẫn được đếm là sạch trước quyết định về tie. |
| 14/15 lượt, 1/2 điểm thấp, cùng timestamp trong 15 lượt hoặc ở 15–16 | Nhãn và bộ đếm đúng tại ranh giới. Tie sau lượt 16 giữ nguyên cửa sổ nếu 15–16 phân biệt được. |
| JSON sai, Unicode sai, ID sai kiểu, TRUE, 2,5 sao, epoch giây và gzip hỏng | Lỗi dữ liệu dòng được đếm đúng một lý do. Nguồn gzip bị cắt khiến run thất bại và không công bố thư mục hoàn tất. |
| Sai schema CSV, nhãn không phù hợp `future_low_count`, timestamp không tăng, ID trùng | Trả lỗi trước khi gọi mô hình. |
| `DEMO-A`, thay rating tương lai, lịch sử 9/11 lượt | Sáu đặc trưng và nhãn khớp tính tay. Thay tương lai có thể đổi nhãn. Lịch sử sai độ dài bị từ chối. |
| PrefixSpan với support ở biên và test-only `LLL` | Số mẫu, thứ tự và cờ đúng bằng vét cạn nhỏ. Test-only pattern vắng. |
| Train/test cùng sản phẩm, xáo hàng trước khi split, fold file bị đổi | Phát hiện trùng, nhãn sai hoặc thiếu sản phẩm. Hai tệp cùng nội dung nhưng xáo hàng vẫn cho cùng dữ liệu đầu vào mô hình sau khi chuẩn hóa thứ tự. |
| ARFF đúng header, hai header giống nhau nhưng cùng sai schema, thiếu nhãn hoặc giá trị | Weka chạy khi schema hợp lệ. Phát hiện sai schema, tách nhãn thật trước khi bỏ lớp khỏi instance chấm. |
| Dự đoán ngay sát 0,5, lớp bị đảo, test một lớp, ô thiếu và hàng dự đoán trùng | Kiểm tra chọn đúng cột dương, xử lý ngưỡng, phát hiện lệch ma trận. AP không khả dụng được đánh dấu. Tái tính được chỉ số từ CSV. |
| `--evaluation-run` từ một fold, bảng đổi hash, mô hình chưa chạy hoặc cấu hình drift | Chặn train kế thừa sai run. Bản cấu hình cùng giá trị khác thứ tự khóa có cùng fingerprint. |
| Lưu/nạp, di chuyển model, từ điển bị đảo, metadata sai hoặc đầu vào thiếu | Năm model nạp lại cho cùng điểm trong sai số. Hash, tên và thứ tự cột phát hiện bộ tệp sai. `predict` thành công in đúng một object JSON trên stdout. |
| Đường dẫn từ ngoài code, đường dẫn có dấu cách, thư mục đầu ra trùng | Hai cách truyền đường dẫn cho cùng dự đoán. Run đã hoàn tất và dữ liệu gốc được bảo toàn khi lệnh thất bại. |

Trước lần đánh giá chính, kiểm tra dữ liệu thật đủ hai lớp, chốt đúng config, đọc log smoke, xác nhận dung lượng còn đủ và đóng tác vụ có thể làm sai số đo thời gian. Sau khi chạy, tái tính chỉ số từ `predictions.csv` và đối chiếu `metrics_by_fold.csv`. Nếu cần chạy lại, giữ kết quả cũ, tạo thư mục run mới và ghi lý do. Các lần thử một fold và fixture phục vụ QA.

Thứ tự kiểm thử tích hợp ở Mục 13 là fixture `prepare → evaluate --fold 1 → evaluate-split → train → predict`. Thêm một lần `evaluate` đủ 10 lượt trên fixture để kiểm đường tổng hợp, kỳ vọng 100 dòng dự đoán, 50 dòng chỉ số và 5 dòng tổng hợp. Tách các kiểm thử JVM thành các lệnh chạy riêng để kiểm tra vòng đời mở và đóng JVM.

## 15. Báo cáo, demo, phân công và nộp bài

| Mục trong mẫu báo cáo | Bằng chứng phải đưa vào |
|---|---|
| 1. Introduction | Mục tiêu 10/5/2, `parent_asin` là đơn vị, danh mục `Appliances` và câu hỏi về PrefixSpan. |
| 2. Data Pre-Processing | Bảng trường và số mẫu thô/sạch, lỗi và trùng, chính sách giá trị bất thường, biến đổi, ba đẳng thức và hai biểu đồ có nhận xét. |
| 3. Classification/Prediction Algorithm | Vì sao chọn J48, đoạn ARFF, cách gọi Weka từ Python. Báo Accuracy, Precision, Recall, runtime của J48. |
| 4. Improvement of Results | Giải thích hai họ boosting, khai phá/ghép mẫu, cấu hình và kết quả so sánh theo Mục 8.3. Phân tích cải thiện hoặc suy giảm từ số liệu. |
| 5. Model Evaluation | 10 fold phân tầng, kiểm tra không trùng sản phẩm, tránh rò rỉ, định nghĩa chỉ số, trung bình và độ lệch chuẩn, ma trận, thời gian và ca sai điển hình. |
| 6. Conclusions | Kết luận theo AP/FP/FN/thời gian. Chỉ rõ điều kiện quan sát đủ 15 lượt, phạm vi danh mục và cách chia theo sản phẩm. Nếu muốn tuyên bố khả năng qua giai đoạn lịch mới, cần một đánh giá theo thời gian riêng. |
| 7. References | Nguồn Amazon Reviews’23, Weka và ARFF, tài liệu hai mô hình cây, bài báo PrefixSpan, thư viện đánh giá và nguồn cho phương án mở rộng nếu dùng. |

Chia theo ba nhóm việc. Người phụ trách **dữ liệu** bàn giao raw manifest, bảng và EDA. Người phụ trách **mô hình** bàn giao J48, PrefixSpan, CatBoost, XGBoost cùng bằng chứng nạp lại. Người phụ trách **đánh giá** bàn giao fold, bảng chỉ số, chế độ hai tệp và gói nộp. Cả nhóm chạy chéo ít nhất một phần và ghi đóng góp cụ thể, người kiểm tra, đầu ra và kết quả tích hợp.

Demo theo trình tự: mở lịch sử `DEMO-A`, gán nhãn từ 5 lượt sau, chỉ mẫu `HLL`, mở cặp ARFF và từ điển của fold 1, đọc một hàng dự đoán và bảng kết quả, chạy lại `evaluate-split` từ thư mục bên ngoài rồi `predict` từ model đã lưu. Chuẩn bị log thật từ lượt chạy cuối để đối chiếu.

Nếu bổ sung đánh giá theo thời gian, lấy mốc `t10` và `t15` từ bước tạo mẫu để lưu vào bảng kiểm toán riêng theo `parent_asin`. Đặt mốc lịch trước khi xem điểm. Train chỉ dùng mẫu có `t15` trước mốc vì lúc đó đã biết nhãn. Test dùng sản phẩm có `t10` từ mốc trở về sau và nhãn đã được quan sát đến `t15` trong dữ liệu. Hai nhóm mã sản phẩm phải rời nhau. Các mẫu có `t10` trước mốc nhưng `t15` từ mốc trở đi nằm ngoài hai tập theo quy tắc này. Báo số mẫu còn lại và số mẫu ở vùng giao mốc. Đánh giá theo thời gian là thí nghiệm riêng bên cạnh 10 fold theo đề.

```text
yourMemberIDs_Names/
├── report.pdf
└── code/
    ├── main.py và các module
    ├── run.cmd, README.md, requirements.txt, config.json, config.appliances.json
    ├── data/demo_history.json
    ├── data/prepared/                  # datasets thực tế, manifest, EDA
    ├── models/                         # 5 binary, metadata, từ điển, dữ liệu kiểm tra
    └── runs/experiment_01/
        ├── folds.csv, predictions.csv, metrics_by_fold.csv
        ├── stage_times_by_fold.csv, summary.csv, paired_deltas.csv, run_info.json
        └── fold_01/                    # cặp train/test và từ điển mẫu để demo
```

Trong gói có bảng sản phẩm đã dùng, cặp train/test mẫu và dữ liệu đi kèm theo quy định lab. Giữ manifest, nguồn, cách tái tạo raw và các cấu hình hiệu lực dùng cho báo cáo. Nếu mô hình bàn giao dùng run tinh chỉnh, kèm `run_info.json` và bảng tinh chỉnh của run đó cùng bằng chứng đánh giá đang được trích. Xác nhận với lab nếu có quy định riêng về tệp raw lớn, dung lượng nộp hoặc định dạng executable. README cần chỉ rõ cách tạo `.venv`, lệnh chạy lại đủ fold, cách nhận đường dẫn ngoài `code/` và cách dự đoán bằng binary. Tránh đưa dữ liệu đệm SQLite, thư mục môi trường ảo và các run smoke vào ZIP nếu bản nộp đã có đủ tệp tái lập.

**Nghiệm thu cuối:** giải nén vào vị trí khác có khoảng trắng, cài theo README, chạy lại cặp train/test theo cả hai kiểu đường dẫn, nạp mô hình từ thư mục mới, kiểm tra số liệu trích trong `report.pdf` và mở ZIP để xác nhận đúng thư mục gốc. Nộp lên IU Blackboard theo hạn giảng viên lab thông báo.
