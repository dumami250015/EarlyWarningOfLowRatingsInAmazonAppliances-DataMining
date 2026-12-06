# Đánh giá kỹ thuật v4 — Early Warning of Low Ratings in Amazon Appliances

**Ngày đánh giá** 06/12/2026  
**Hiện trạng đối chiếu** Pipeline v3, mã nguồn chạy thực tế, báo cáo 14 trang, bảng kết quả và gói nộp v3.

## 1. Kết luận điều hành

Project đáp ứng được cấu trúc cốt lõi của đề: từ dữ liệu thật đến bảng mẫu, phân loại Weka trên ARFF, mô hình Python cải tiến, khai phá chuỗi và đánh giá 10 fold. Logistic text có bằng chứng cải thiện xếp hạng khi so trên các fold ghép cặp. Mô hình này đạt AP 0,5323, cao hơn Logistic context 0,0178. Các kết quả theo lịch yếu hơn và thay đổi giữa các giai đoạn. Vì vậy vòng v4 ưu tiên kiểm định lại cách chọn mô hình và ngưỡng cảnh báo theo thời điểm, xây hàng đợi có giới hạn công suất và nâng chuẩn đối soát dữ liệu/gói bàn giao. Tăng AP là giả thuyết được đo trên các cửa sổ giữ lại. [Đề bài](Project%20Assignment%202026.md) · [Đối chiếu v3](Ra-soat-sau-phan-bien-v3.md) · [Kết quả ghép cặp](../code/runs/study_v3/contrasts.csv)

## 2. Cách đánh giá và kiểm chứng nguồn

- Đối chiếu hợp đồng của đề với pipeline, đường chạy Python/Weka, cấu trúc report và nội dung gói nộp. Kiểm tra biến thời gian, thuật toán chia tập, lựa chọn ngưỡng, lệnh dự đoán và các điều kiện xác minh khi xuất bản.
- Tái đọc CSV/JSON để kiểm tra số lượng, ngưỡng, kích thước từng cửa sổ, phép tính chi phí và độ bao phủ. Dùng các kết quả lịch sử để xác định giả thuyết. Các kết quả thử nghiệm v4 được báo riêng ở mục đối soát sau triển khai.
- **Amazon Reviews’23** là tài liệu của nhóm phát hành McAuley Lab, dùng cho phạm vi và cơ cấu dữ liệu. Danh mục, checksum, nhãn và thống kê trong báo cáo được đối chiếu với tệp nguồn đã ghim và manifest cục bộ. Mô tả dataset không thay thế được dấu thời gian từng lần sửa review. [Tài liệu bộ dữ liệu](https://amazon-reviews-2023.github.io/) · [Manifest nguồn](../code/data/prepared/source_manifest.json)
- **Cawley và Talbot (JMLR, 2010)** là nghiên cứu về sai lệch khi dùng lại dữ liệu đánh giá để chọn mô hình. Áp dụng cho ranh giới chọn trọng số/đánh giá trong v4. [Bài báo gốc](https://jmlr.org/papers/v11/cawley10a.html)
- **Tashman (International Journal of Forecasting, 2000)** trình bày đánh giá theo mốc thời gian tiến dần. V4 vận dụng nguyên tắc đó cho dữ liệu cấp sản phẩm mà nhãn chỉ hoàn tất sau review 15. [Bài báo gốc](https://doi.org/10.1016/S0169-2070(00)00065-0)
- **Saito và Rehmsmeier (PLOS ONE, 2015)** là nguồn nghiên cứu về diễn giải precision–recall trên tập lệch lớp. **Bengio và Grandvalet (JMLR, 2004)** chứng minh giới hạn của việc ước lượng phương sai CV phổ quát. Vì vậy giữ AP, phân biệt từng loại khoảng và ghi giới hạn suy luận của các fold phụ thuộc. [Precision–recall](https://doi.org/10.1371/journal.pone.0118432) · [Phương sai CV](https://jmlr.org/papers/v5/grandvalet04a.html)
- **Elkan (IJCAI, 2001)** đặt nền tảng quyết định theo chi phí sai phân loại. Với FP = 1 và FN = 3, nếu xác suất phù hợp để diễn giải như xác suất hậu nghiệm thì ngưỡng có kỳ vọng chi phí tối thiểu là 0,25. Tài liệu chính thức scikit-learn giải thích cách đọc độ tin cậy, Brier và log loss. Các nguồn này hỗ trợ thiết kế thí nghiệm, còn hiệu quả thực nghiệm phải đo trên cohort của project. [Bài báo IJCAI](https://ijcai.org/proceedings/2001/133) · [Tài liệu calibration](https://scikit-learn.org/stable/modules/calibration.html)

## 3. Điểm mạnh cần giữ

| Phạm vi | Điểm mạnh và bằng chứng | Cách giữ trong v4 |
| --- | --- | --- |
| Thiết kế nhãn | Ví dụ dự báo có thời điểm quyết định cụ thể. 10 review đầu làm đầu vào, 5 review kế tiếp xác định `RISK` nếu có ít nhất hai review 1–2 sao. | Giữ endpoint chính và 17.868 sản phẩm đủ nhãn. Đếm tình trạng nhãn thiếu bên ngoài đánh giá. |
| Tiền xử lý | Từ 2.128.605 dòng xuống 2.105.948 review sạch sau khử trùng. Có kiểm tra ID, rating, UTC, ties và chuẩn bị ARFF. | Giữ cấu hình, tuple khử trùng và cutoff gốc. Gia cố kiểm tra nối dữ liệu giữa các workspace. |
| Đánh giá khoa học | Ba lần chia 10 fold theo parent, gồm fold đã khoá. Text fit/cross-fit chỉ trong train. Cặp Logistic–CatBoost kiểm soát bộ đầu vào. | Giữ cả ba lần chia, kết quả chính, Weka và đối chứng chuỗi. Thử nghiệm v4 có giao thức thời gian riêng. |
| Kết quả âm | Đã thử complaint score, lexicon, MiniLM và pruning. Bốn view nhanh hơn song cận dưới vượt biên suy giảm chấp nhận. | Giữ đủ kết quả; không chọn cấu hình mới chỉ từ một AP lớn nhất. |
| So sánh ngoài fold | Có mốc theo lịch, kiểm tra cụm tiêu đề và Gift Cards, trong đó Gift Cards chỉ có 459 sản phẩm và 41 dương tính. | Giữ vai trò kiểm tra độ nhạy. Bổ sung đối chứng theo thời điểm đủ nhãn và đủ công suất. |
| Triển khai | Bundle Logistic có checksum, ví dụ JSON, định dạng rõ. J48 và SimpleLogistic xuất file theo phương pháp. | Giữ UX `predict` và file mô hình. Xây hàng đợi nhiều sản phẩm trên cùng API tính điểm. |
| Báo cáo | Trình bày bảy mục theo template, có ARFF thực, phân biệt 10 và 30 fold, công bố điều kiện oracle. | Giữ cấu trúc, số liệu gốc và liên kết GitHub. Làm rõ điều kiện suy luận và kết quả mới. |

## 4. Điểm yếu của pipeline và phương án

### P4.1. Điểm số văn bản có độ bền không đều theo thời gian

**Quan sát.** So Logistic text với Logistic base, năm holdout chồng lấp cho chênh lệch từ −0,0070 đến +0,0076 AP. Mọi khoảng đều chứa 0. Trên các cửa sổ rời, 2020–2021 có +0,0122 AP, còn 2018–2019 và 2022+ có thay đổi âm nhỏ. Lợi ích trên 30 lần chia trộn thời gian không đại diện cho từng đợt chấm tương lai. Các kết quả theo cụm tiêu đề và Gift Cards cũng có điều kiện lấy mẫu riêng. [Kết quả lịch v3](../code/runs/study_v3_transfer/intervals.csv)

**Nguyên nhân khả dĩ.** Tần suất đánh giá thấp, tỷ trọng sản phẩm và tương quan giữa từ vựng với lỗi có thể đổi theo thời gian. Kết quả trên chưa phân biệt được các nguyên nhân. Việc chọn một cấu hình từ cửa sổ test sau khi nhìn AP sẽ làm đánh giá lạc quan.

**Điều chỉnh.** Trên cutoff 2018, 2020 và 2022, fit Logistic base, context và text trên cùng lứa đã đủ nhãn trước đầu năm hiệu chỉnh. Tại thời điểm cutoff chọn trọng số trộn base–text trên tập quá khứ đã hoàn tất kết quả. Khoá scorer khi áp sang giai đoạn test. So công bằng các nhánh trên cùng train/validation/test và báo riêng phần so với v3 vì v3 dùng tập fit mới hơn. Báo AP, Brier, log loss và khoảng bootstrap theo tháng, có điều kiện theo scorer đã fit. Không dùng kết quả v4 để quảng bá đây là xác nhận triển khai độc lập vì các cửa sổ đã xuất hiện ở v3.

### P4.2. Ngưỡng cảnh báo từng được chuyển qua các thế hệ model

**Quan sát.** Ngưỡng 0,3323 được chọn từ Logistic text trước 2018 rồi dùng trên các model tái huấn luyện tại từng cutoff. Hàm `test_rows()` còn áp ngưỡng đó cho các nhánh số khác. Đây là stress test hợp lệ cho một con số cố định. Nó chưa đo công bằng chính sách đã hiệu chỉnh riêng cho từng scorer. Cùng ngưỡng cũ, tỷ lệ cảnh báo của Logistic text ở ba cửa sổ rời là 8,9%, 12,7% và 19,0%. [Mã v3](../code/study_v3_transfer.py) · [Điểm theo thời gian](../code/runs/study_v3_transfer/calendar.csv)

**Điều chỉnh.** Hiệu chỉnh riêng theo scorer và cùng lứa model; đánh giá song song ngưỡng theo chi phí thực nghiệm, sigmoid với ngưỡng kỳ vọng 0,25 và top 5% theo điểm. Đưa thêm không cảnh báo và 0,3323 trên Logistic text làm mốc dễ diễn giải. Báo chi phí mỗi sản phẩm, precision, recall, số cảnh báo và mức bất định theo thời gian. Kết luận ưu tiên cần xét giới hạn công suất và mức ổn định, không chỉ giảm chi phí danh nghĩa.

### P4.3. Tỷ lệ đủ nhãn khác với tỷ lệ chấm được

**Quan sát.** 17.868 sản phẩm đủ nhãn chiếm 18,9% trong 94.319 parent có review. Đối với một hàng đợi chấm ngay sau review 10, nhóm so sánh gần hơn là những sản phẩm đã đạt 10 review và có chuỗi quyết định hợp lệ. Workspace v3 ghi 5.474 parent có 10–14 review và 4.109 parent có từ một đến bốn kết quả quan sát. Trong số này 479 đã có hai review thấp, nhưng chưa hoàn thành cửa sổ năm lượt. Các trường hợp này phản ánh tiến độ quan sát. Chúng không có tập `NORMAL` hoàn chỉnh để dùng như một phép đo AP bổ sung. [Quy tắc nhãn](../code/revision_data.py) · [Trích xuất phần nhãn](../code/study_data.py)

**Điều chỉnh.** Báo cả tỷ lệ trên toàn bộ parent và trên nhóm có lịch sử đủ chấm trong hai workspace. Chia trường hợp đang quan sát theo số lượt đã có và số trường hợp đạt hai lượt thấp. Giữ bộ test chính chỉ có đủ năm kết quả. Nêu khả năng lệch do sản phẩm ít review và giả định không có bản lưu nội dung tại thời điểm chấm.

### P4.4. Khai thác kết quả v3 còn phân tán và dễ mở rộng thử nghiệm sau khi đã thấy test

**Quan sát.** V3 đã thử nhiều nhánh khả thi. Khoảng ghép cặp và Holm giảm một phần nguy cơ đọc quá mức, dù các thay đổi được thiết kế qua nhiều vòng trên cùng cohort. Thêm số lượng kiến trúc ở v4 sẽ tăng chi phí và khó giải thích lợi ích nhỏ. Mô phỏng oracle là tham chiếu theo giả định, còn khoảng AP chuẩn hóa là so với mô phỏng.

**Điều chỉnh.** Dùng một lưới trọng số nhỏ đã khai báo và bố trí theo thời gian. Giữ 2022+ như giai đoạn kiểm tra cuối trong nghiên cứu hồi cứu. Chốt quy tắc chọn bằng dữ liệu cũ của từng cutoff, giữ cả kết quả âm và phân biệt độ bền theo thời gian với các cặp 30 fold. Tiếp tục bundle hiện tại cho đến khi có bằng chứng độc lập trên dữ liệu tương lai. [Giới hạn CV](https://jmlr.org/papers/v5/grandvalet04a.html)

## 5. Điểm yếu của source code và tiêu chí sửa

| ID | Phát hiện | Ảnh hưởng | Tiêu chí chấp nhận v4 |
| --- | --- | --- | --- |
| C4.1 | `load_study()` đối soát checksum của bảng sản phẩm và thứ tự ID. Profile của workspace revision, tính hữu hạn của cột số và `t10_ms` theo lịch sử đã khoá chưa được kiểm tra cùng một chỗ. | Một workspace bị thay cột thời gian hoặc sai nguồn có thể làm kết quả lịch thay đổi mà ID vẫn khớp. | Từ chối profile khác nguồn, `t10` khác timestamp thứ 10, `t15 <= t10`, hàng text sai kích thước và cột số không hữu hạn. V4 ghi checksum từng đầu vào thực dùng. |
| C4.2 | `study_model.py` có dự đoán từng sản phẩm và benchmark, README yêu cầu tự xếp hạng để áp ngân sách. | Dễ xử lý tie không thống nhất hoặc tải cùng bundle nhiều lần. | CLI nhận nhiều lịch sử, tải một bundle, trả thứ hạng theo score rồi parent ID, chọn tối đa N, có tùy chọn chỉ lấy sản phẩm vượt ngưỡng, phát hiện trùng ID và trả lỗi trước khi xuất JSON. |
| C4.3 | V3 có kích thước tập lịch nhưng thiếu đối soát forecast rõ từng parent theo lứa fit/validation/test. | Khó chứng minh nhãn đã có tại thời điểm hiệu chỉnh và tái tính P@5, cost. | Ghi phạm vi ngày, số lượng, hash, dự đoán ngoài thời kỳ theo parent và ngày quyết định, ngưỡng, weights, số bootstrap và checkpoint cohort. Kiểm tra test không chồng lấp. |
| C4.4 | `assemble_delivery.py` bắt buộc chứng cứ cài đặt cũ cho năm model gốc. Các nhánh v3 và file `models_text` được copy nếu có, chưa có cổng xác minh hiện trạng đối với báo cáo mới. | Gói ZIP có thể thiếu evidence mới hoặc bundle hiện hành mà vẫn qua bước tạo gói. | Khi xuất báo cáo v4 phải kiểm manifest v4, thành phần báo cáo, checksum model text/Weka và đủ thư mục mới. Thử tái tạo report và chạy CLI từ gói đã giải nén. |
| C4.5 | Lệnh tái lập đọc tên thư mục đã xuất bản; các thư mục đích phải mới. | Người đọc có thể ghi nhầm đích hoặc nghĩ report mới đọc được run mang hậu tố khác một cách tự động. | Ghi rõ lệnh tạo lại PDF từ evidence sẵn có, lệnh dựng thử theo đường dẫn mới, staging và đường dẫn tương đối. Ghi hệ điều hành đã kiểm tra. |

Các đường chạy cũ của `main.py`, Weka và `study_model.py predict` vẫn là hợp đồng đầu vào. Các kiểm thử mới tập trung vào ranh giới thời gian, lựa chọn trọng số, bất biến hàng đợi và dữ liệu lỗi mà bộ kiểm thử v3 chưa bao quát. [Loader hiện tại](../code/study_features.py) · [API mô hình](../code/study_model.py) · [Assembler](../code/assemble_delivery.py)

## 6. Điểm yếu của báo cáo và tiêu chí sửa

| ID | Hiện trạng báo cáo v3 | Điều chỉnh |
| --- | --- | --- |
| R4.1 | Abstract có AP, độ phủ, ngân sách và oracle; biến động lịch đang được tóm lược bằng range, chưa nêu giả thuyết về độ lệch ngưỡng qua lần refit. | Giữ AP 30 fold và phân biệt rõ kết quả lịch. Thêm một kết quả v4 có điều kiện cùng câu kết luận về bằng chứng sử dụng. |
| R4.2 | Bảng 12 đi theo hai kiểu cửa sổ, dù chú thích đã nói chồng lấp. Ngưỡng cố định về mặt số học dùng cho nhiều model khác nhau. | Giữ bảng v3 để đối chiếu. Thêm bảng v4 rời nhau, ghi rõ lứa fit, số validation, trọng số text, AP, chi phí và khoảng. Tách hai câu hỏi ranking và operating threshold. |
| R4.3 | Phần giới hạn 18,9% trình bày theo tổng parent. Chưa đưa người đọc đến nhóm đủ 10 review nhưng thiếu nhãn và trạng thái đã biết sớm label dương. | Thêm bảng độ bao phủ theo từng mẫu số, độ trễ và giới hạn đánh giá. Dùng mẫu số của cohort ghi ngay trong caption. |
| R4.4 | Phụ lục có ví dụ `predict` một sản phẩm. Lệnh tái lập chưa mô tả thao tác ưu tiên theo cả công suất và ngưỡng. | Bổ sung lệnh hàng đợi, cú pháp batch và đầu ra minh hoạ. Ghi bằng chứng Windows và điều kiện đầu vào của v4. |
| R4.5 | Kết luận nêu có thể kiểm tra một danh mục thứ hai, trong khi Gift Cards đã được đánh giá. | Viết lại thành đánh giá thêm nhiều danh mục và thử nghiệm tương lai. Giữ cách trình bày thận trọng về Gift Cards và oracle. |
| R4.6 | Phần Weka đã có sơ đồ luật cây và ARFF. Một số đoạn kết quả bị chia từ ngữ cảnh giải thích sang trang sau. | Giữ tên, số thứ tự bảy phần, ARFF và ví dụ. Rà hình, bảng, ngắt trang và liên kết trước khi thay bản nộp. |

## 7. Trình tự v4 và tiêu chuẩn hoàn thành

1. Chốt giao thức thời gian, quy tắc chọn trọng số và cổng dữ liệu. Đối chiếu từng thay đổi với P4.1–P4.4 và giữ kết quả v3 làm mốc.
2. Viết mã và kiểm thử, chạy đủ ba origin. Đọc trực tiếp score đã lưu để tái tính AP/chi phí và xác nhận ranh giới train, validation, test. Kiểm tra cùng input từng sản phẩm và qua hàng đợi. Tránh điều chỉnh lưới hoặc ngưỡng khi đã đọc điểm của test v4.
3. Dựng report từ artifact, so từng mục R4.1–R4.6. Giữ yêu cầu đề, link GitHub và thông tin sinh viên. Đối chiếu PDF chính, thư mục bài nộp, ZIP và bản tái tạo từ evidence trong ZIP.

Các kết quả ở đây phân biệt **quan sát đã xác minh**, **giả thuyết cần đánh giá** và **giới hạn dữ liệu**. Những vấn đề cần review tương lai hoặc lịch sử chỉnh sửa nội dung được ghi như giới hạn về mặt dữ liệu.

## 8. Đối soát sau triển khai

### Pipeline và thực nghiệm

| Cửa sổ test | Fit / validation / test | Trọng số text | Text AP | Blend AP | ΔAP và khoảng danh nghĩa 95% |
| --- | --- | ---: | ---: | ---: | --- |
| 2018–2019 | 3.836 / 649 / 4.284 | 0,50 | 0,4472 | 0,4592 | +0,0120 [+0,0039, +0,0198] |
| 2020–2021 | 6.544 / 1.496 / 5.318 | 0,25 | 0,5279 | 0,5259 | −0,0020 [−0,0095, +0,0059] |
| 2022 trở đi | 11.430 / 1.601 / 2.247 | 0,75 | 0,5973 | 0,6030 | +0,0057 [+0,0021, +0,0090] |

- **P4.1 và P4.4 đã đối chiếu.** Ba cửa sổ rời có cùng cohort khi so các model trong một hàng. Validation chọn các trọng số khác nhau. Ở mốc 2020, AP validation của trọng số 0,25 chỉ nhỉnh hơn 0 khoảng 0,000055, nên lựa chọn trọng số ở đó nhạy với mẫu validation. Hai cửa sổ có khoảng ΔAP trên 0, trong khi cửa sổ 2020–2021 có điểm giảm. Khoảng bootstrap theo tháng có điều kiện theo scorer đã fit. Bundle triển khai vẫn là Logistic text. [Cohort và ranh giới](../code/runs/study_v4/cohorts.csv) · [Lựa chọn trọng số](../code/runs/study_v4/weights.csv) · [Khoảng ghép cặp theo tháng](../code/runs/study_v4/intervals.csv)
- **P4.2 đã đối chiếu.** Với cùng scorer text ở cửa sổ 2022+, ngưỡng học theo lứa model đổi cost từ 0,461 xuống 0,427, đồng thời tăng cảnh báo từ 19,2% lên 33,8%. Ở 2018–2019 hai ngưỡng raw cho cùng quyết định. Các khoảng chênh cost giữa blend và text đều chứa 0. Kết quả về chi phí phải đọc cùng tỷ lệ cảnh báo. [Bảng chính sách và calibration](../code/runs/study_v4/metrics.csv)
- **P4.3 đã đối chiếu.** Có 23.342 parent trong hai workspace có lịch sử hợp lệ cho điểm, trong đó 17.868 có nhãn hoàn chỉnh (76,5%). Trong 5.474 cửa sổ còn thiếu kết quả, 1.365 chưa có review tiếp theo và 479 đã có ít nhất hai review thấp. Chỉ 17.868 cửa sổ hoàn chỉnh được đưa vào phép đánh giá endpoint chính. [Độ bao phủ](../code/runs/study_v4/coverage.json)

### Mã nguồn và kết quả xác minh

- **C4.1 và C4.3.** Loader kiểm nguồn, tính hữu hạn, lịch sử và khóa dữ liệu phần nhãn. Đã kiểm tra checksum, tái tạo cohort theo `t10`/`t15`, xác nhận trọng số từ bảng AP validation, tái tính score blend và đối chiếu AP, Brier, log loss, cờ cảnh báo và cost trực tiếp từ dự đoán đã lưu. [Mã kiểm tra](../code/study_v4.py) · [Manifest v4](../code/runs/study_v4/manifest.json)
- **C4.2.** `predict` tiếp tục cho score demo bằng 0,320412. `queue` đã được chạy với hai parent có cùng score, theo thứ tự đầu vào đảo ngược. Kết quả ưu tiên `DEMO-A` và tuân mức tối đa một sản phẩm. Các kiểm thử cũng bao quát ID trùng, giới hạn 0, giới hạn vượt số đạt ngưỡng và tie. Cả 23 kiểm thử đạt trên Windows. [Mã hàng đợi](../code/study_model.py) · [Kiểm thử mới](../code/tests/test_study_v4.py)
- **C4.4 và C4.5.** Đã xác minh CRC ZIP và checksum model text/Weka. Từ gói giải nén, đã chạy lại kiểm tra cohort/metric, `predict`, `queue`, J48, SimpleLogistic và tạo lại toàn bộ nội dung PDF. Các lệnh này dùng môi trường Python đã cài của project trên Windows. [Cổng đóng gói](../code/assemble_delivery.py) · [Lệnh chạy](../code/README.md#fixed-vintage-study)

### Báo cáo và đối chiếu yêu cầu

- **R4.1–R4.3.** Abstract giữ kết quả matched và ghi phép thử fixed-vintage. Mục 5.4 có độ bao phủ theo hai mẫu số. Mục 5.6 có cohort, AP, chi phí, công suất và khoảng bất định.
- **R4.4–R4.6.** Phụ lục có lược đồ và ví dụ dự đoán, hướng dẫn xếp hàng, xác minh và xuất lại báo cáo. Phần giới hạn phạm vi Gift Cards và dữ liệu tương lai đã được diễn đạt lại. Đã kiểm tra trực quan 15 trang, ARFF có hai nhãn cùng trang, link GitHub trong Abstract và cấu trúc bảy phần. PDF chính, bản thư mục nộp và bản ZIP khớp SHA-256. [Báo cáo v4](../report.pdf)
