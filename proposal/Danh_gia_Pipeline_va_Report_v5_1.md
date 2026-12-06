# Đánh giá độc lập v5_1 — Early Warning of Low Ratings in Amazon Appliances

Ngày đánh giá 06/12/2026. Phần 1–6 mô tả phiên bản v4 trước khi sửa. Bản v5_2 là một đánh giá độc lập do người dùng cung cấp, dựa trên PDF. Bản này bổ sung bằng chứng trực tiếp từ mã nguồn, dữ liệu và các tệp kết quả. Các chênh lệch ghi theo đơn vị AP tuyệt đối.

## 1. Phạm vi và phương pháp

- Đối chiếu đề IT160IU, mẫu báo cáo, proposal, pipeline, README và report.pdf. Đề yêu cầu Weka/ARFF, thêm một thuật toán phân loại, thành phần khai thác chuỗi, dữ liệu thực, đánh giá 10 fold, thời gian xây mô hình và dự đoán, và tệp nhị phân có tên theo phương pháp.
- Đọc các đường chạy chuẩn bị dữ liệu, Weka, PrefixSpan, mô hình, dự đoán, đánh giá thời gian, làm báo cáo và đóng gói. Kiểm tra cohort và dự đoán trong `runs/study_v4`, kết quả Weka trong `runs/study_v3_weka`, kết quả ghép cặp và hệ số trong `runs/study_v3`, cấu hình trong `models_text/metadata.json`.
- **Quan sát** có bằng chứng trong các tệp trên. **Giả thuyết** cần thiết kế thêm hoặc kiểm tra tiền cứu. Các cohort thời gian đã xuất hiện trong phân tích trước đây, vì vậy toàn bộ v5 tiếp tục có tính hồi cứu.

## 2. Điểm mạnh cần giữ

| Thành phần | Bằng chứng và giá trị |
|---|---|
| Định nghĩa dự đoán | Một mẫu cho mỗi parent; chỉ dùng mười review đầu, dự đoán có ít nhất hai điểm 1–2 sao trong năm review tiếp theo. Các mốc t10 và t15 khác nhau, giúp kiểm toán lúc dữ liệu và lúc nhãn thực sự khả dụng. |
| Tiền xử lý | Phân biệt bản sao với hai reviewer khác nhau; kiểm tra ID, điểm, UTC và thứ tự; loại cửa sổ không thể sắp xếp một cách duy nhất. Không dùng helpful votes hoặc các thống kê cả vòng đời như biến đưa vào. |
| Yêu cầu môn học | Có Weka thật qua JVM, ARFF, J48/SimpleLogistic nhị phân, CatBoost đối chứng và PrefixSpan học trong từng train fold. Mười fold chung tách theo sản phẩm. |
| So sánh công bằng | Logistic và CatBoost so trên cùng biến, cùng product folds; có quy tắc tăng AP tối thiểu và cận dưới dương. Phần tiền xử lý văn bản trong `crossfit_text` đã loại sản phẩm đích khi sinh điểm cho tầng Logistic. |
| Năng lực vận hành | Có hai cách phân bổ nguồn lực (cutoff và top-k), mã xử lý điểm hòa, hiệu chuẩn sigmoid thử nghiệm, xuất cả kết quả âm. |
| Tái lập báo cáo | Số liệu, dữ liệu dẫn xuất, hình, Weka và bản Logistic hiện được đóng gói; chương trình viết PDF từ artifact. Tên nguồn và hash dữ liệu xuất hiện trong manifest. |

## 3. Điểm yếu và bằng chứng pipeline

### 3.1. Giá trị của text theo thời gian và rủi ro chọn trọng số

Từ `study_v4/cohorts.csv`, ba cửa sổ có 718/4.284, 1.232/5.318 và 548/2.247 RISK (16,76%, 23,17%, 24,39%); các cohort hiệu chuẩn tương ứng chỉ có 87, 231, 329 mẫu RISK. AP text trừ base lần lượt là −0,0082, +0,0088, −0,0014. Hiệu số mixture trừ base **đã có** trong `study_v4/intervals.csv` (+0,0038 [−0,0023; +0,0110], +0,0068 [+0,0035; +0,0099], +0,0043 [−0,0057; +0,0152]); PDF thiếu cột này. Tháng quan sát là 24/24/19. Không suy ra xác suất chọn nhầm trọng số từ SD của AP giữa các fold. Hai mô hình xếp hạng cùng sản phẩm thường có sai số tương quan. Cần đo chênh lệch ghép cặp, công bố toàn bộ đường AP và đo độ nhạy theo mẫu huấn luyện.

Phiên bản v4 chọn một trong năm mức bằng AP riêng của năm hiệu chuẩn. Nên chuyển lựa chọn sang 5-fold product OOF lồng nhau, chọn w nhỏ nhất trong 0,001 AP của mức tốt nhất; dùng năm hiệu chuẩn cho chính sách. Phải dựng lại toàn bộ stacking trong mỗi fold chọn w. Trong mã minh họa v5_2, tái sử dụng một ma trận text OOF dựng trên fit toàn cục có thể để điểm của sản phẩm thuộc meta-train được sinh bởi mô hình từng nhìn nhãn của meta-validation. Điểm OOF dựa trên kỳ fit khác cỡ cũng cần được tách khỏi các dự đoán chính.

### 3.2. Giao thức chính và phạm vi kết luận

Chốt mốc hằng năm 2016–2022, đánh giá mỗi parent một lần và bootstrap các cụm tháng trong từng origin. Tính AP gộp trực tiếp từ dự đoán, cộng thêm ΔAP trung bình từng origin để thấy ảnh hưởng độ so sánh điểm giữa các vintage. Ghi rõ cùng từng mức prevalence và thêm skill log-loss/Brier bằng mốc dự đoán prevalence của chính tập đánh giá, một đối chứng mô tả. Bootstrap theo tháng ước lượng sai số có điều kiện trên các mô hình đã huấn luyện. So ba lần lấy mẫu train có phân tầng để khảo sát phương sai huấn luyện, và không gọi đó là khoảng tin cậy tổng. Chênh lệch refit và fixed-vintage có thể phản ánh cả thành phần fit và cỡ mẫu. Learning curve ở cùng tập test 2022+ và learning curve trên CV dùng để cô lập cỡ mẫu trong từng thiết kế. Hiệu ứng do drift, nhiều chiều hoặc nhiễu nhãn vẫn là giả thuyết.

### 3.3. Chính sách 3:1 và năng lực vận hành

`study_model.py` mặc định dùng Logistic text với điểm thô và ngưỡng 0,2569 rút từ CV. Đối chứng cố định trong v4 dùng 0,3323 từ pre-2018, là một ngưỡng **khác**. Chi phí của sigmoid + 0,25 thấp hơn 0,3323 tại cả ba cửa sổ, nhưng kết luận về ngưỡng 0,2569 cần đối chứng trực tiếp. Quyết định 0,25 xuất phát từ tối thiểu hóa chi phí kỳ vọng khi xác suất được hiệu chuẩn và giá FP/FN cố định. Thay đổi prevalence không chứng minh giả định prior shift cũng không đảm bảo sigmoid luôn hữu ích. So trực tiếp cả hai cutoff thô, cutoff học theo vintage, sigmoid, no alerts, alert all và top 5%; công bố số alert, chênh lệch chi phí ghép cặp và tải hàng đợi. Mọi hiệu chuẩn dùng điểm của chính estimator sẽ dự đoán, trên cohort phát sinh sau fit, có t15 trước mốc cập nhật. Duy trì hàng đợi xếp hạng theo điểm, với số chỗ là đầu vào ngoài mô hình và ngưỡng mặc định cho ca chấm theo chi phí.

### 3.4. Độ phủ và tính thực tế

17.868/94.319 (18,9%) là độ phủ nhãn trên toàn bộ parent sạch; 17.868/23.342 (76,5%) là cùng tử số trên parent có lịch sử có thể chấm trong hai workspace. Còn 5.474 chưa đủ năm review, trong đó 1.365 chưa có follow-up và 479 đã có ít nhất hai review thấp. Không gán NORMAL cho phần chưa quan sát. Một shadow run có thể ghi số cảnh báo và top 10 mà không đo precision/recall. AUC cho nhóm đã đạt hai review thấp so với nhóm chưa đạt phải khớp số follow-up và được ghi là phép phân biệt trạng thái tạm thời. Nếu bundle được huấn luyện cuối snapshot, shadow score vẫn là mô phỏng lúc cuối snapshot, không phải lời dự đoán được phát ra tại t10 lịch sử.

### 3.5. Tồn đọng và cách kiểm tra

| Chủ đề | Bằng chứng | Kiểm tra hoặc chỉnh sửa |
|---|---|---|
| Context, mô hình tinh gọn | Context thay đổi +0,0020, +0,0064, −0,0137 so với sáu cột base | Giữ histogram, dispersion, recency đồng nhất; thử ba điểm text cùng hệ số co. So cùng fold và cùng origin, giữ nguyên nhóm full để đối chứng. |
| Biến thiên kích thước | Fit 3.836/6.544/11.430 và ba test khác nhau đang bị trộn trong lập luận | Lấy các subset phân tầng lồng nhau trên cùng pool trước 2022; báo nhiều seed. Cùng test 2022+ cho toàn bộ kích thước. |
| So sánh cluster | GroupKFold dùng 5 fold còn mốc tham chiếu thường là 10 fold | Thêm 5-fold phân tầng ngẫu nhiên, cùng model và AP gộp lẫn AP trung bình. Cluster tiêu đề vẫn là proxy và được tạo phi giám sát trên toàn cohort. |
| MiniLM | Nhánh cũ chỉ ba title cuối và body cuối, giới hạn 48 token, nối 384 chiều trực tiếp | Kết luận giới hạn trong thiết kế ngắn đã đo; phương án mạnh hơn cần encode nhiều review và tầng supervised được fit chéo. Không diễn giải phép thử là đánh giá mọi encoder. |
| Weka | `rf_depth6` đã có mười dòng trong artifact; cây xuất có ba lá | Tính trực tiếp AP/accuracy và thời gian. Nêu cây ba lá là artifact diễn giải, đối chiếu các thiết lập sâu hơn đã chạy và kiểm tra cây trung gian nếu cần. |
| Dung sai 0,001 | Report trộn biên giá trị thực hành với độ bất định giữa fold | Giữ biên đã định, bổ sung CI ghép cặp trên đúng dự đoán, báo kiểm định có đủ lực hay chưa. Không kết luận tương đương khi CI vắt qua biên. |
| Hệ số dương | `reviews_since_low` +0,1800, `recent3_mean` +0,1457 | So dấu đơn biến và có điều kiện, kiểm tra tương quan với lịch sử. Diễn giải là liên hệ có điều kiện, không suy ra tác động nhân quả. |
| Chuyên biệt low count | Comparator lưu trữ là CatBoost | Dùng Logistic text tổng quát cùng fold; ước lượng trên cùng nhóm 0–2. |
| Tính xác minh | v4 không lưu score chọn w hoặc score hiệu chuẩn; verifier cho qua nếu đổi CI và cập nhật hash | V5 lưu score OOF, validation, test, tham số và policy metric; chạy lại lựa chọn/calibration/thước đo/CI từ bảng điểm và đối chiếu hash của scorer. |
| Hợp đồng đường dẫn | Chưa có bằng chứng tương đối/tuyệt đối cho scorer active trong PDF; Linux chưa có bằng chứng thực thi | So JSON và hash khi chạy từ hai CWD; ghi rõ nền tảng thực sự đã chạy. |

## 4. Rà báo cáo v4 và yêu cầu v5_2

| Vị trí | Sai sót hoặc cơ hội | Thay đổi có thể xác minh |
|---|---|---|
| Abstract và Conclusions | Hai AP cùng model nhưng khác mẫu, nêu riêng kết quả thuận lợi 2022+, RQ2/RQ3 thiếu mối nối với quyết định | Abstract dùng một AP có tên giao thức và bỏ trường hợp đơn lẻ; kết luận có kết quả gộp, khoảng, policy và điều kiện promotion. Giữ câu link GitHub liền đoạn theo yêu cầu. |
| Sections 3–5 | ARFF và ví dụ bảng lệch phạm vi, câu time/decay/catalog gãy, RandomForest chỉ có tên, caption có cột không tồn tại, hàng 2022 trùng, nhãn phiên bản nhiều | Lấy ARFF từ đúng mẫu hoặc mô tả rõ hai ví dụ, in AP RandomForest, bỏ dòng trùng, viết caption đúng cột. Dùng rank ensemble và base–text mixture cho hai phép kết hợp. |
| Nhịp đọc | Kết quả chính chìm giữa nhiều thí nghiệm âm; bảng thời gian khó đọc | Tách mục tiêu, số liệu, quyết định; chuyển kết quả phụ vào phụ lục; thêm sơ đồ thời gian, hình AP và chi phí có mốc đối chiếu. Giữ bảy mục của template. |
| Tái lập | Thiếu vai trò tên tệp nhiều phiên bản, tên binary active, ví dụ queue, bằng chứng đường dẫn | README ánh xạ file, phụ lục ghi check và ví dụ thật, code run kiểm tra artifact. |
| Team Contributions | Người dùng đã yêu cầu bỏ mục này và chưa cung cấp phân công; v5_2 ghi đây là điểm thiếu so với rubric | Giữ danh sách tác giả và MSSV. Rubric hợp tác còn phụ thuộc minh chứng của nhóm. |

## 5. Nguồn kiểm chứng và giới hạn áp dụng

- Tashman (2000), *International Journal of Forecasting*, bài tổng quan về rolling origin và tách cập nhật với chấm test. Không biến các cửa sổ chọn sau khi xem thành xác nhận tiền cứu. [Bài gốc của nhà xuất bản](https://doi.org/10.1016/S0169-2070(00)00065-0)
- Cawley và Talbot (2010), *JMLR*, phân tích sai lệch khi tối ưu một ước lượng hữu hạn và yêu cầu tách chọn mô hình khỏi đánh giá. [Bài gốc JMLR](https://jmlr.org/papers/v11/cawley10a.html)
- Wolpert (1992), *Neural Networks*, stacking dựa trên dự đoán từ các mô hình không học đúng quan sát đang được chấm. Tài liệu scikit-learn phân biệt CV phục vụ tầng meta với CV đo hiệu năng. [Wolpert](https://doi.org/10.1016/S0893-6080(05)80023-1) · [Tài liệu StackingClassifier](https://scikit-learn.org/stable/modules/generated/sklearn.ensemble.StackingClassifier.html)
- Niculescu-Mizil và Caruana (2005), quy trình sigmoid và isotonic, cùng hướng dẫn calibration độc lập của scikit-learn. Lợi ích phụ thuộc điểm và thời kỳ hiệu chuẩn. [Kỷ yếu ICML](https://icml.cc/Conferences/2005/proceedings/papers/079_GoodProbabilities_NiculescuMizilCaruana.pdf) · [Tài liệu scikit-learn](https://scikit-learn.org/stable/modules/calibration.html)
- Elkan (2001), kỷ yếu IJCAI, quyết định theo chi phí từ xác suất và ma trận chi phí. Tỷ lệ 3:1 là giả định của đồ án. [Bài gốc IJCAI](https://ijcai.org/proceedings/2001/133)
- Saito và Rehmsmeier (2015), *PLOS ONE*, giải thích ý nghĩa PR khi lệch lớp. So AP giữa các thời kỳ phải ghi prevalence. [Bài gốc PLOS](https://doi.org/10.1371/journal.pone.0118432)
- Künsch (1989), *Annals of Statistics*, động cơ dùng khối với quan sát phụ thuộc. Thiết kế của đồ án lấy lại các cụm tháng cố định, không phải thuật toán moving-block nguyên gốc. [Ấn bản IMS](https://doi.org/10.1214/aos/1176347265)
- Landwehr, Hall và Frank (2005), *Machine Learning*, LogitBoost tạo hàm Logistic ở nút. Wang et al. (2020), NeurIPS, mô tả distillation trong MiniLM. Không dùng benchmark của bài gốc làm bằng chứng hiệu năng trên Appliances. [Bản tác giả tại Waikato](https://researchcommons.waikato.ac.nz/server/api/core/bitstreams/0de2a1ad-0c7d-44a5-b060-0e1ceec01c10/content) · [Kỷ yếu NeurIPS](https://proceedings.neurips.cc/paper/2020/hash/3f5ee243547dee91fbd053c1c4a845aa-Abstract.html)
- McAuley Lab và Hou et al., nguồn thực nghiệm gốc, xác minh phiên bản 2023 và phân biệt dữ liệu thu thập 2023 với paper năm 2024. [Trang xuất bản dữ liệu](https://amazon-reviews-2023.github.io/)

## 6. Thứ tự thực hiện và nghiệm thu

1. Sửa pipeline và cố định quy tắc trước lần chạy v5. Giữ đối chứng và run v4 để kiểm tra lịch sử.
2. Chạy v5 theo lịch thời gian đã chốt, thu toàn bộ điểm và phân tích độ nhạy, xây bundle có calibrated cost và kiểm tra lệnh thực. Giữ scorer nghiên cứu để tái tạo các kết quả benchmark.
3. Đưa kết quả có thể kiểm tra vào PDF theo template. Đối chiếu lại từng dòng phát hiện, chạy replay và kiểm tra tất cả trang của PDF. Các kết luận còn yếu được ghi rõ điều kiện để khẳng định.



## 7. Đối soát các thay đổi v5

| Nhận xét | Điều chỉnh và bằng chứng sau khi chạy |
|---|---|
| A.P1 · Forward gộp và triển khai text | Bảy origin rời nhau, 14.655 test và 2.893 RISK. Pooled AP base 0,5006; text 0,5051, Δ +0,0045 [−0,0024; +0,0112]; mixture 0,5088, Δ +0,0082 [+0,0032; +0,0129]. Mixture qua ngưỡng hồi cứu nhưng cần mẫu tiền cứu để thay kiến trúc. [Điểm và khoảng](../code/runs/study_v5/intervals.csv) |
| A.P2 · Trọng số | Năm fold OOF lồng nhau; w 0,50 năm 2016–2017 và 0,75 năm 2018–2022. Đường test theo cả lưới chỉ phục vụ chẩn đoán. Verifier tái tạo fold, đường AP, w, xác suất sigmoid và cost từ bảng điểm. [Lưới OOF](../code/runs/study_v5/weights.csv) · [Đường AP test](../code/runs/study_v5/test_weight_curve.csv) |
| A.P3 · Chính sách vận hành | Mặc định Logistic text calibrated + 0,25, fit 14.317 và hiệu chuẩn 2.247 parent rời nhau theo ngày. Δ cost sigmoid − raw CV = −0,0072 [−0,0126; −0,0012]; so pre-2018 = −0,0296 [−0,0388; −0,0199]; so ngưỡng học theo vintage = −0,0012 [−0,0055; +0,0030]. Đã có no alerts, alert all, prevalence, tỷ lệ/số alert, queue và lệnh cập nhật sigmoid. [Bundle](../code/runs/study_v5/deployment/metadata.json) · [Hướng dẫn cập nhật](../README.md#recalibrate-the-released-bundle) |
| A.P4 · Vintages, refit và kích thước | Bảng riêng cho ba cửa sổ refit/fixed-vintage. Cùng test 2022+, text − base trung bình còn âm ở cả ba cỡ fit (−0,0093; −0,0070; −0,0038). Trong random 5-fold, tăng từ +0,0091 ở cỡ 2.500 lên +0,0212 ở 14.000. Không dùng kết quả này để suy ra nguyên nhân drift. [Learning curve](../code/runs/study_v5_learning/learning.csv) |
| A.P5 · Kỹ năng xác suất | Log-loss skill 18,8% trong CV và 18,7% trong 2022+; Brier skill 20,9% và 22,2%. Tính lại theo prevalence của từng cohort, với AP đi kèm. [Metrics](../code/runs/study_v5/metrics.csv) |
| A.P6 · Lean và dung sai | Lean 0,5098 AP gộp. Lean − text +0,0047 [+0,0016; +0,0078]; lean − mixture +0,0010 [−0,0020; +0,0040]. CI sau chưa qua biên không kém hơn −0,001, nên giữ cả hai ứng viên và công bố kiểm tra trực tiếp. [Kiểm tra cặp](../code/runs/study_v5_pairs/lean.csv) |
| A.P7 · Độ bất định | 1.000 lần bootstrap theo 91 cụm tháng trong từng origin, báo số tháng từng origin và tách contrast chính. Cùng test 2022+, mixture − base ở fit 6.544 dao động −0,0019 đến +0,0025 qua ba seed. Khoảng bootstrap vẫn có điều kiện trên model đã fit. [Khảo sát fit](../code/runs/study_v5_learning/fit_sensitivity.csv) |
| A.P8 · Độ phủ và shadow | Khôi phục 694/280 ngày. Numeric reference fit lại cho trung vị 0,148/0,119; đây là số đo từ cùng estimator rõ ràng, không ghi lại hai giá trị xấp xỉ của phiên bản trước như thể đo bằng cùng model. Shadow chấm đúng 5.474 parent, 524/1.365 no-follow-up qua ngưỡng. Đã ghi top 10 và AUC tách theo 2, 3, 4 future review với tổng 479 dương đã xác nhận. [Shadow](../code/runs/study_v5_shadow/shadow.json) |
| A.P9 · Weka, MiniLM, dấu hệ số và nhóm hẹp | Bổ sung RandomForest và J48 trung gian qua mười fold, kiểm tra paired capacity và noninferiority lean. Thêm random five-fold cùng cấu hình, nhóm 0–2 dùng chính Logistic tổng quát làm đối chứng, đồng thời công bố dấu từ hồi quy một biến và từ bundle nhiều biến. Kết luận MiniLM giới hạn ở thiết kế rút gọn đã chạy. [Chẩn đoán CV](../code/runs/study_v5_cv/) · [Weka trung gian](../code/runs/study_v5_replay/intermediate_tree.csv) |
| A.P10 · Tái lập | Tái tính từ OOF/validation/test; load hai binary Weka và bundle Python; so JSON ở hai kiểu đường dẫn, so checksum 1.787 hàng trong mỗi chế độ ARFF và prepared products. Chạy help của POSIX launcher qua Git sh trên Windows. Chưa xác minh trên Linux gốc. [Log tái lập](../code/runs/study_v5_replay/verification.json) |
| B.1–B.8 · Nội dung và bố cục | Abstract ngắn hơn, link GitHub liền đoạn, Results và Conclusions phản ánh các contrast mới, ARFF từ đúng hai mẫu, các trường hợp phụ sang Phụ lục. Thêm timeline, workflow có chính sách, hình chi phí và intervals, đối chiếu binary/queue, nguồn bài gốc và giới hạn. Báo cáo giữ bảy mục chuẩn. Theo yêu cầu đã có của người dùng, chỉ hiển thị tên/MSSV tác giả; minh chứng hợp tác do nhóm quản lý. [Báo cáo](../report.pdf) |

Kết quả tổng quát về phương sai vẫn phụ thuộc cỡ mẫu và cách phân tầng. Không có đợt test tiền cứu trong snapshot hiện tại. Trong giao thức đã thực hiện, đầu ra phù hợp nhất là scorer Logistic text với policy sigmoid và một so sánh tiền cứu đã định trước giữa base, mixture và lean khi có dữ liệu mới.

