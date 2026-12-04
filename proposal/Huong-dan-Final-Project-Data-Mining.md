# Hướng dẫn final project Data Mining từ đầu đến bản nộp

Đồ án của bạn hỏi một câu cụ thể: **ngay sau đánh giá hợp lệ thứ 10 của một nhóm sản phẩm Amazon, ta có dự đoán được liệu ít nhất 2 trong 5 đánh giá tiếp theo sẽ là 1–2 sao hay không?** Bạn sẽ biến dữ liệu đánh giá thô thành các mẫu có nhãn, chạy ba cấu hình trên cùng 10 fold, giải thích kết quả và nộp chương trình có thể huấn luyện, lưu và nạp lại mô hình.

Mình đã đọc cả hai trang đề bài và toàn bộ 12 mục trong proposal. **PDF quy định yêu cầu chấm và nộp bài. Proposal chọn cách thực hiện**, gồm danh mục `Appliances`, quy tắc 10/5/2, J48, CatBoost, PrefixSpan và các chỉ số. Trong thư mục hiện có hai tài liệu này. Các lệnh, tệp mô hình và bảng kết quả trong proposal là thiết kế để nhóm triển khai. [Project Assignment.2026.pdf](<Project Assignment.2026.pdf>) · [Proposal.md](Proposal.md)

## 1. Đề bài chấm gì và proposal đáp ứng thế nào?

Đây là bài lập trình của môn **IT160IU Data Mining, Fall 2026**, chiếm **20% điểm cuối môn**. Hạn nộp do giảng viên lab xác nhận. Đề muốn bạn hiểu quy trình khai phá dữ liệu, xử lý và biến đổi dữ liệu, triển khai thuật toán và đánh giá phương pháp trên dữ liệu thực. PDF gợi ý ba nguồn gồm Amazon Reviews’23, Electrical Grid Stability và Heart Disease. Nhóm đã chọn Amazon vì mỗi sản phẩm có chuỗi đánh giá theo thời gian và có thể tạo một nhãn dự đoán từ các đánh giá đến sau.

| Hạng mục | PDF yêu cầu | Bằng chứng nhóm có thể đưa ra |
|---|---|---|
| **Bước 1 — Tiền xử lý, 20 điểm** | Làm sạch và chuẩn bị dữ liệu **15 điểm**, phân tích dữ liệu **5 điểm**. Xác định thuộc tính, nhãn và tạo tập train/test. | Mã đọc review thô, quy tắc lọc và gán nhãn, `products.csv.gz`, bộ đếm đối soát, biểu đồ và nhận xét. |
| **Bước 2 — Thuật toán phân loại/dự đoán, 20 điểm** | Dùng **Weka trong mã chương trình** và chuyển đầu vào sang **ARFF**. | Python gọi đúng `weka.classifiers.trees.J48`, đọc hai tệp ARFF và trả điểm dự đoán trên test. |
| **Bước 3 — Phương pháp thứ hai, 20 điểm** | Triển khai thuật toán phân loại/dự đoán thứ hai hoặc giải pháp cải thiện bước trước. Phần tổng quan còn yêu cầu một phương pháp khai phá chuỗi. | CatBoost là bộ phân loại thứ hai. PrefixSpan cung cấp các đặc trưng chuỗi cho một cấu hình CatBoost mở rộng. |
| **Bước 4 — Đánh giá và báo cáo, 20 điểm** | Đánh giá bằng **10-fold cross-validation**, so sánh và nhận xét kết quả. Đề gợi ý đo thời gian dựng mô hình và dự đoán. | Cùng 10 fold cho cả ba cấu hình, bảng dự đoán từng sản phẩm, bảng chỉ số từng fold, bảng tổng hợp và phân tích lỗi. |
| **Phối hợp nhóm và trình bày, 20 điểm** | Làm việc nhóm và trình bày báo cáo. | Phân công có đầu ra, thành viên chạy chéo và demo được quy trình từ dữ liệu đến mô hình đã lưu. |

**Yêu cầu dễ sót nhất nằm ở cuối trang 2.** Chương trình phải xử lý được **cả đường dẫn tuyệt đối lẫn tương đối đến các tệp train và test riêng**, kể cả khi các tệp nằm ngoài thư mục chương trình. Proposal hiện mô tả `evaluate --products ...` để tự sinh fold từ một bảng chung. Khi triển khai, hãy giữ chế độ đó cho đánh giá 10 fold và bổ sung cách truyền **hai tệp riêng**. Ví dụ, `evaluate-split --train <tệp-train> --test <tệp-test>` có thể dùng lại logic của một lượt đánh giá. Tên lệnh là gợi ý triển khai. Khả năng nhận hai tệp qua cả hai kiểu đường dẫn là yêu cầu của PDF. Mục 10 bên dưới giải thích cách thiết kế và thử phần này.

Hai chi tiết khác cần chốt trước khi nộp:

- **Tệp nhị phân và chương trình chạy được.** PDF yêu cầu chương trình sinh tệp nhị phân mang tên tương ứng với phương pháp và lấy `DECISIONTREE` làm ví dụ. Proposal dùng `DECISIONTREE.model` và hai tệp `.cbm`. PDF dùng từ *executable* trong cây thư mục. README nên chỉ rõ lệnh chạy Python và cách cài môi trường. Nếu lab có quy ước riêng về tệp chạy, xác nhận định dạng với giảng viên.
- **Liên kết và dữ liệu trong bản nộp.** Liên kết “Đề bài” trong proposal trỏ tới một tệp `.md`, còn đề thực tế trong thư mục là PDF. Khi làm bản nộp, dùng đúng PDF để rà yêu cầu. Đề yêu cầu kèm datasets trong `code/`. Proposal dự kiến kèm bảng có nhãn đã dùng để đánh giá, kèm nguồn và cách tái tạo từ raw. Với tệp raw lớn, xác nhận quy định dung lượng và liệu lab có yêu cầu kèm chính tệp raw hay chấp nhận bảng đã xử lý cùng hướng dẫn tải nguồn.

## 2. Hiểu bài toán qua một sản phẩm

### Một dòng review và một mẫu học máy là hai cấp dữ liệu

| Từ khóa | Nghĩa trong đồ án |
|---|---|
| **Raw record** — bản ghi thô | Một lượt đánh giá trong tệp Amazon. |
| **Instance / sample** — mẫu | Một nhóm sản phẩm `parent_asin` đủ điều kiện, sau khi gom nhiều review thành một dòng. |
| **Attribute / feature** — thuộc tính / đặc trưng | Một giá trị đầu vào tính từ 10 lượt đầu, chẳng hạn điểm trung bình hoặc cờ có mẫu chuỗi `HLL`. Trong ARFF, cột `class` cũng được khai báo là một thuộc tính, rồi được chỉ định làm cột đích. |
| **Target / label** — biến đích / nhãn | Kết quả thật `RISK` hoặc `NORMAL`, tính từ lượt 11–15. Trong Python, `y` chứa các nhãn. |
| **`X`** | Ma trận đặc trưng. Mỗi hàng là một sản phẩm, mỗi cột là một đặc trưng. |
| **Binary classification** — phân loại nhị phân | Học cách dự đoán một trong hai lớp. Đồ án mã hóa `NORMAL = 0`, `RISK = 1`. |
| **Supervised learning** — học có giám sát | Khi huấn luyện, chương trình nhận đặc trưng và nhãn thật của các sản phẩm train để học mối liên hệ giữa chúng. |
| **Sequence mining** — khai phá chuỗi | Tìm các mẫu có thứ tự, ví dụ `H → L → L`, xuất hiện ở đủ nhiều lịch sử sản phẩm. |

`asin` nhận diện một mặt hàng hoặc biến thể. `parent_asin` gom các biến thể về một mã cha. Proposal dùng mã cha làm đơn vị học, nên nếu hai biến thể thuộc cùng `parent_asin`, review của chúng đi vào cùng lịch sử. Vì vậy, diễn giải kết quả ở cấp **nhóm sản phẩm**, và dùng `parent_asin` để nối dự đoán về hồ sơ hoặc kiểm tra fold. [Trường dữ liệu Amazon Reviews’23](https://amazon-reviews-2023.github.io/#data-fields)

### Quy tắc 10/5/2

```text
DEMO-A, sau khi làm sạch và sắp theo thời gian

Vị trí    1  2  3  4  5  6  7  8  9 10 │ 11 12 13 14 15
Điểm      5  5  4  5  3  5  4  2  5  1 │  4  2  5  1  4
          └────── tính đặc trưng ──────┘ │ └── tính nhãn ─┘
                                         ↑
                                  thời điểm dự đoán
```

- **10** lượt đầu cung cấp mọi thông tin đầu vào.
- **5** lượt tiếp theo cung cấp kết quả thật khi làm thí nghiệm. Đây là cửa sổ theo **số lượt review**. Thời gian để nhận đủ 5 lượt có thể khác nhau giữa các sản phẩm.
- **2** là số lượt 1–2 sao tối thiểu để gán `RISK`. Sản phẩm có 0 hoặc 1 lượt thấp được gán `NORMAL`. Với `DEMO-A`, điểm thấp nằm ở vị trí 12 và 14, nên `future_low_count = 2` và nhãn là `RISK`.

Hãy thử sửa riêng điểm ở vị trí 12 từ `2` thành `4`. Cửa sổ tương lai còn một điểm thấp, nên nhãn chuyển thành `NORMAL`. Cả sáu đặc trưng và mọi cờ mẫu chuỗi vẫn cho đúng giá trị cũ vì 10 lượt đầu giống hệt. Đây là phép kiểm đơn giản để phát hiện chương trình vô tình cho đầu vào nhìn sang tương lai.

Cũng cần phân biệt **có thể dự đoán** và **có thể chấm dự đoán**. Một sản phẩm vừa có 10 lượt có thể đưa vào `predict` ngay. Để đưa vào thí nghiệm có nhãn, dữ liệu phải quan sát đủ 15 lượt hợp lệ và xác định được thứ tự. Ví dụ, sản phẩm có 14 lượt chỉ cho thấy 4 lượt sau mốc dự đoán. Nếu bốn lượt đó có đúng một lượt thấp, lượt thứ 15 vẫn có thể quyết định nhãn. Proposal dùng quy tắc đủ 15 nhất quán cho toàn bộ thí nghiệm.

## 3. Tiền xử lý — biến dữ liệu Amazon thành bảng sản phẩm

### Đọc đúng nguồn và đúng đơn vị thời gian

Tệp cần dùng là **review thô theo danh mục `Appliances`**. Tệp metadata là một nguồn riêng, chứa thông tin cấp sản phẩm. Nguồn phát hành thống kê khoảng **2,1 triệu lượt đánh giá** cho danh mục này và bản JSONL chưa nén trên Hugging Face được ghi khoảng **929 MB**. Số sản phẩm thực sự đủ điều kiện phải lấy từ lần chạy `prepare` của nhóm. [Thống kê từ McAuley Lab](https://amazon-reviews-2023.github.io/#grouped-by-category) · [Tệp review Appliances](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/main/raw/review_categories/Appliances.jsonl)

- **JSONL** nghĩa là mỗi dòng chứa một object JSON độc lập. Đọc tuần tự bằng vòng lặp và `json.loads(line)`. `.gz` là lớp nén, nên `gzip.open(..., "rt", encoding="utf-8")` cho phép đọc lần lượt mà không cần tạo trước một bản giải nén lớn.
- **Schema** là tên trường và kiểu dữ liệu mà bộ xử lý mong đợi. Xem vài dòng từ **chính tệp đã tải** để xác nhận `parent_asin`, `asin`, `user_id`, `rating` và trường thời gian. Ví dụ raw trên trang phát hành dùng `sort_timestamp`, còn fixture của proposal dùng `timestamp`. Ghi tên trường và đơn vị xác nhận được vào cấu hình.
- **Timestamp** là mốc thời gian biểu diễn bằng số. Chuẩn hóa về `timestamp_ms`. Nếu nguồn dùng giây, nhân `1.000`. Nếu nguồn đã là mili giây, giữ giá trị. Kiểm tra vài giá trị bằng cách đổi sang UTC và xem năm có hợp lý. Chênh lệch **86.400.000 ms** tương ứng một ngày.
- **SHA-256** là dấu vân tay của nội dung tệp. Ghi nguồn, tên tệp và hash để người khác xác định bản đầu vào. Bản `.jsonl` và `.jsonl.gz` có hash riêng vì byte của chúng khác nhau. [Ví dụ review thô của bộ dữ liệu](https://amazon-reviews-2023.github.io/#load-user-reviews)

### Làm sạch từng review rồi mới gom nhóm

| Thứ tự | Quy tắc | Lý do |
|---|---|---|
| 1 | JSON lỗi hoặc JSON hợp lệ nhưng có dạng khác object → `invalid_json`. | Chương trình cần truy cập trường theo tên. |
| 2 | Một trong ba mã thiếu hoặc rỗng → `missing_id`. | Cần mã cha để gom nhóm, mã biến thể và mã người dùng để xét trùng. |
| 3 | Chỉ nhận giá trị số thuộc `{1, 2, 3, 4, 5}`. Chuẩn hóa `5.0` về `5`, loại Boolean → `invalid_rating` nếu sai. | `True` trong Python có thể so sánh bằng `1`, nên cần chặn rõ trước khi kiểm tra tập giá trị. |
| 4 | Kiểm tra dấu thời gian nguyên hợp lệ theo đơn vị đã chốt → `invalid_timestamp` nếu sai. | Thời gian quyết định thứ tự, mốc dự đoán và `span_days`. |
| 5 | Sau chuẩn hóa, khử trùng bằng bộ `(parent_asin, timestamp_ms, asin, user_id, rating)`. | Hai người khác nhau có thể cho cùng điểm vào cùng thời điểm. Bộ khóa giúp phân biệt hai sự kiện đó với bản sao chính xác. |

Một dòng lỗi chỉ tăng bộ đếm của **lý do đầu tiên** gặp phải. Nhờ vậy, khi cộng các nhóm lỗi và dòng sạch, mỗi dòng thô được tính đúng một lần.

**SQLite** là cơ sở dữ liệu lưu trên đĩa, dùng được qua `sqlite3` của Python. Nó hữu ích vì review của cùng một sản phẩm có thể nằm xa nhau trong JSONL. Proposal đề xuất dùng khóa chính gồm năm trường để khử trùng xuyên suốt tệp, ghi bằng `executemany` theo lô khoảng 10.000 dòng hợp lệ, đếm số dòng thêm được qua chênh lệch `connection.total_changes`, rồi đọc theo `ORDER BY parent_asin, timestamp_ms, asin, user_id, rating`. `itertools.groupby` gom các dòng liền nhau có cùng mã cha sau khi truy vấn đã sắp theo mã. Có thể đếm toàn bộ lượt cho biểu đồ và chỉ giữ tối đa **16 lượt đầu** của mỗi nhóm để tạo mẫu.

**Tại sao cần lượt thứ 16?** Nếu lượt 15 và 16 cùng thời điểm, việc chọn lượt nào là cuối cửa sổ tương lai có thể đổi nhãn. Ví dụ, nhóm đã có một điểm thấp ở lượt 11–14, còn hai review đồng thời là `2` và `5`. Nếu điểm `2` vào ô 15 thì nhãn là `RISK`. Nếu điểm `5` vào ô đó thì nhãn là `NORMAL`. Proposal loại sản phẩm có hai đánh giá cùng timestamp trong 15 lượt đầu hoặc có lượt 15 và 16 cùng timestamp. Các trường phụ trong `ORDER BY` giúp thứ tự truy vấn lặp lại được. Quy tắc loại xử lý phần bất định về thứ tự review thực tế.

### Đầu ra và những số phải đối soát

`products.csv.gz` giữ một hàng cho mỗi sản phẩm đủ điều kiện. Hai cột lịch sử chứa danh sách JSON bên trong ô CSV. `label` là đích học, `future_low_count` giúp kiểm tra cách gán nhãn, `parent_asin` phục vụ nhận diện mẫu. Chương trình tạo `X` bằng **danh sách cho phép** chỉ gồm sáu đặc trưng cơ sở và các cờ chuỗi của cấu hình mở rộng. Cách này đáng tin cậy hơn việc lấy toàn bộ cột rồi cố nhớ cột nào cần bỏ.

Ba phép đối soát phản ánh ba cấp khác nhau:

```text
Dòng thô = JSON lỗi + thiếu mã + điểm lỗi + thời gian lỗi + trùng + review sạch
Sản phẩm quan sát được = thiếu 15 lượt + loại vì trùng thời điểm + được dùng
Sản phẩm được dùng = RISK + NORMAL
```

**Fixture** là bộ dữ liệu nhỏ có kết quả biết trước. Fixture trong proposal có **347 dòng thô = 1 JSON lỗi + 1 bản trùng + 345 review sạch**. Có **23 nhóm = 1 thiếu lượt + 2 trùng thời điểm + 20 được dùng**, gồm 10 `NORMAL` và 10 `RISK`. Ngoài việc đối chiếu tổng, thử các ranh giới 14/15 lượt, 1/2 điểm thấp, đảo dòng nguồn, trùng 15–16 và thay điểm tương lai. Fixture lặp lại các lịch sử mẫu giữa nhiều sản phẩm, nên dùng để xác nhận đường đi của phần mềm. Số hiệu năng trong báo cáo lấy từ `Appliances`.

**EDA** (*exploratory data analysis*) là khám phá dữ liệu trước khi huấn luyện. Proposal yêu cầu hai biểu đồ:

1. `reviews_per_product.png` đếm nhóm sản phẩm theo các khoảng `1–4`, `5–9`, `10–14`, `15–29`, `30+`. Giải thích tỷ lệ nhóm thiếu lịch sử và việc bộ lọc 15 lượt ảnh hưởng đến tập đánh giá thế nào.
2. `label_distribution.png` cho số lượng và tỷ lệ `NORMAL`, `RISK` trong tập được dùng. Giải thích lớp nào ít hơn, liệu có đủ mẫu của cả hai lớp cho 10 fold và tại sao cần xem Recall/AP bên cạnh Accuracy.

Trong báo cáo, một nhận xét theo dạng “X% nhóm thiếu 15 review, nên kết quả được đánh giá trên Y% nhóm còn lại sau các bước lọc” giải thích được phạm vi của thí nghiệm. X và Y lấy từ `data_profile.json`.

## 4. Sáu đặc trưng và mô hình J48 của Weka

### Từ 10 lượt review sang một hàng số

| Đặc trưng | Cách tính và ý nghĩa | `DEMO-A` |
|---|---|---:|
| `mean_rating` | Tổng điểm chia 10. Mức đánh giá chung. | `3.9` |
| `low_ratio` | Số lượt 1–2 sao chia 10. Tần suất điểm thấp trong lịch sử. | `0.2` |
| `neutral_ratio` | Số lượt 3 sao chia 10. | `0.1` |
| `high_ratio` | Số lượt 4–5 sao chia 10. | `0.7` |
| `last_rating` | Điểm lượt thứ 10. Tóm tắt sự kiện gần nhất tại thời điểm dự đoán. | `1` |
| `span_days` | `(t₁₀ − t₁) / 86_400_000`. Số ngày trải qua để quan sát lịch sử này. | `9.0` nếu các lượt cách đúng một ngày |

Có 10 lượt nhưng có 9 khoảng giữa chúng. Ba tỷ lệ phải cộng thành 1 trong sai số số thực. Sáu cột này là lựa chọn của proposal. Chúng dễ kiểm bằng tay, giữ mức sao, tỷ lệ, điểm gần nhất và độ dài lịch sử theo thời gian. `base_features` nên là **cùng một hàm** được gọi khi đánh giá, huấn luyện bản cuối và dự đoán. Số cột, đơn vị và thứ tự đều là một phần của giao diện mô hình.

### Weka, JVM và ARFF làm việc với nhau ra sao?

**Weka** là thư viện Java cung cấp các thuật toán học máy. **JDK** cung cấp môi trường Java, trong đó **JVM** là máy ảo chạy mã Java. **`python-weka-wrapper3`** cho phép chương trình Python gọi Weka trong JVM. Vì vậy luồng chạy của nhóm là `main.py → wrapper → Weka J48`. Có thể dùng Weka GUI để xem thử dữ liệu, nhưng bằng chứng đáp ứng Bước 2 nằm ở lời gọi Weka từ mã chương trình. [Hướng dẫn dùng API Weka](https://waikato.github.io/weka-wiki/use_weka_in_your_java_code/) · [Tài liệu wrapper](https://fracpete.github.io/python-weka-wrapper3/examples.html)

**ARFF** (*Attribute-Relation File Format*) là tệp văn bản có phần khai báo tên bảng, tên cột và kiểu cột, tiếp theo là các dòng dữ liệu. Một hàng train minh họa:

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

Weka cần được chỉ định `class_index="last"` để hiểu cột cuối là đích. Các tệp train, test và dự đoán cần tương thích về kiểu, tên và thứ tự thuộc tính, kể cả thứ tự giá trị `{NORMAL,RISK}`. Với thứ tự này, `distribution_for_instance(row)[1]` là điểm cho `RISK`. Với đầu vào dự đoán mới, điền `?` ở giá trị lớp. Khi đánh giá, giữ nhãn thật để đối chiếu sau khi chấm điểm các hàng test. [Định dạng ARFF](https://waikato.github.io/weka-wiki/formats_and_processing/arff_stable/) · [Ví dụ đọc và dự đoán bằng wrapper](https://fracpete.github.io/python-weka-wrapper3/examples.html)

### J48 học gì?

**J48** là triển khai C4.5 trong Weka. Nó học **cây quyết định**: mỗi nút đặt một câu hỏi về một đặc trưng, mỗi nhánh ứng với một câu trả lời, còn lá cung cấp dự đoán. Ví dụ, một cây tưởng tượng có thể hỏi `low_ratio > 0.25?`, sau đó hỏi tiếp `last_rating <= 2?`. Các ngưỡng thực tế được J48 tìm từ train. [Tài liệu Weka J48](https://weka.sourceforge.io/doc.dev/weka/classifiers/trees/J48.html)

- **Entropy** đo độ lẫn nhãn. Một nhóm toàn `RISK` có entropy 0. Một nhóm chia đều hai lớp có entropy 1 bit. Tách một nhóm 5 `RISK` và 5 `NORMAL` thành hai nhánh tỷ lệ 4–1 và 1–4 giúp nhãn trong mỗi nhánh đồng nhất hơn.
- **Information gain** là entropy trước khi tách trừ entropy trung bình có trọng số của các nhóm sau khi tách. **Gain ratio** trong C4.5 điều chỉnh độ lợi theo thông tin của chính phép chia, giúp hạn chế thiên hướng thích thuộc tính tạo quá nhiều nhóm.
- **Pruning** là cắt tỉa các nhánh ít được dữ liệu hỗ trợ để cây bớt bám vào nhiễu của train. **Overfitting** xảy ra khi mô hình học quá sát các chi tiết của train và dự đoán kém hơn trên mẫu mới.

J48 là **baseline**, tức mốc tham chiếu của thí nghiệm. Lợi thế thực tế là nhóm có thể mở cây và giải thích một sản phẩm đã đi qua các điều kiện nào. Trong mỗi fold, tạo đối tượng J48 mới, `build_classifier(train_data)`, lấy phân bố cho test và kiểm tra số hàng trả ra khớp thứ tự mã sản phẩm.

## 5. PrefixSpan — khai phá phần thứ tự mà các số tổng hợp bỏ qua

Mã hóa điểm `1–2 → L`, `3 → M`, `4–5 → H`. Mỗi sản phẩm đóng góp một chuỗi dài 10. `DEMO-A` thành `HHHHMHHLHL`. Mẫu `HLL` xuất hiện ở vị trí **7, 8, 10**. Nó là **subsequence**, tức dãy con giữ thứ tự và cho phép bỏ qua vị trí 9. Một **substring** yêu cầu các ký hiệu nằm liền nhau.

Hai lịch sử sau có cùng điểm trung bình, ba tỷ lệ, điểm cuối và, nếu dùng cùng dãy timestamp, cùng `span_days`. Cờ chuỗi phân biệt được chúng:

| Lịch sử | Chuỗi | Có `HLL`? |
|---|---|---|
| `5,5,4,5,3,5,4,2,5,1` | `HHHHMHHLHL` | `1` |
| `2,5,5,4,5,3,5,4,5,1` | `LHHHHMHHHL` | `0` |

Ở hàng thứ hai, điểm thấp đầu tiên xuất hiện trước mọi `H`. Sau một `H` chỉ còn một `L`, nên không đủ để khớp `HLL`. Đây là lý do có cơ sở để thử thêm đặc trưng chuỗi. Việc cờ này có giúp dự đoán `RISK` hay không được trả lời bằng thí nghiệm B và C.

### Support và cách PrefixSpan phát triển từ tiền tố

**Support count** là số **sản phẩm train** chứa mẫu ít nhất một lần. **Support ratio** là support count chia số sản phẩm train. Một mẫu lặp ba lần trong một lịch sử vẫn đóng góp 1. Hai sản phẩm khác nhau có lịch sử giống hệt nhau đóng góp mỗi sản phẩm 1. Với ba chuỗi train `HMLL`, `LHL`, `HHM`:

| Chuỗi | Chứa `HL` | Chứa `HLL` |
|---|---:|---:|
| `HMLL` | 1 | 1 |
| `LHL` | 1 | 0 |
| `HHM` | 0 | 0 |
| **Support** | **2/3** | **1/3** |

Ở ngưỡng 50%, số lượng tối thiểu là `ceil(0.5 × 3) = 2`, nên giữ `HL`. Proposal dùng **5%** trên train của từng fold. Ví dụ, train có 101 sản phẩm thì cần ít nhất `ceil(5.05) = 6` sản phẩm chứa mẫu.

**Prefix** là mẫu đang được mở rộng. **Suffix** là phần chuỗi còn lại sau vị trí khớp. **Projected database** là tập các phần còn lại của những chuỗi chứa prefix. Có thể lưu mỗi phần dưới dạng `(chuỗi gốc, vị trí bắt đầu tìm tiếp)`:

1. Bắt đầu từ prefix rỗng. Thử nối `H`. Trong từng chuỗi, tìm `H` sớm nhất và giữ phần sau nó nếu tìm thấy.
2. Từ các phần còn lại của `H`, thử nối `L`. Các chuỗi tìm được `L` sau `H` đóng góp support của `HL`. Ví dụ `HMLL → MLL → L`.
3. Từ phần còn lại của `HL`, thử nối `L` lần nữa để xét `HLL`. Trong mô hình dữ liệu của nhóm, mỗi sự kiện có một ký hiệu và khoảng cách tùy ý. Khớp sớm nhất để lại nhiều vị trí nhất cho việc nối tiếp, nên đủ để kiểm tra sự tồn tại của các phần mở rộng.
4. Nếu `HL` dưới ngưỡng, dừng nhánh đó. Mọi sản phẩm chứa `HLL` đều chứa `HL`, nên mẫu dài hơn có support tối đa bằng mẫu tiền tố.
5. Proposal xét mẫu dài 1 để mở rộng, lưu mẫu dài **2–3**. Với ba ký hiệu, tối đa có `3² + 3³ = 36` cột chuỗi.

Đây là cách áp dụng PrefixSpan cho chuỗi đơn ký hiệu của đồ án. Sau khi khai phá, mỗi mẫu được chuyển thành một cột, ví dụ `pattern_H_L_L = 1` khi lịch sử chứa `HLL`, bằng `0` trong trường hợp còn lại. `patterns.json` ghi mẫu, tên cột, số lượng và tỷ lệ support theo thứ tự cố định. Ngưỡng support chỉ đo **độ phổ biến**. CatBoost mới học xem một cột mẫu có giúp phân biệt hai nhãn hay không. Vì mẫu ở đây cho phép khoảng cách tùy ý, khi diễn giải `HLL`, hãy nói “một lượt cao xuất hiện trước hai lượt thấp theo thứ tự”. [Bài báo gốc về PrefixSpan](https://hanj.cs.illinois.edu/pdf/span01.pdf)

## 6. CatBoost và logic của ba cấu hình

**CatBoost** là một thuật toán **gradient boosting trên cây quyết định**. Nó xây một tập hợp cây theo từng lượt. Mỗi cây bổ sung một phần hiệu chỉnh cho điểm dự đoán hiện có, dựa trên hướng làm giảm hàm mất mát. Điểm tích lũy được chuyển thành xác suất dự đoán cho hai lớp. CatBoost có hỗ trợ đặc trưng phân loại, nhưng đầu vào theo proposal đều là số hoặc cờ `0/1`. [Bài báo CatBoost](https://proceedings.neurips.cc/paper_files/paper/2018/hash/14491b756b3a51daac41c24863285549-Abstract.html) · [API CatBoostClassifier](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier)

| Thiết lập ban đầu | Ý nghĩa |
|---|---|
| `iterations = 300` | Số lượt xây cây trong cấu hình thí nghiệm. |
| `depth = 4` | Độ sâu cấu hình cho mỗi cây. Cây sâu hơn có thể biểu diễn nhiều tương tác hơn. |
| `learning_rate = 0.05` | Thu nhỏ mức đóng góp của mỗi lượt cập nhật. |
| `loss_function = "Logloss"` | Hàm mất mát dùng khi huấn luyện. Với một mẫu thật là `RISK`, loss là `−log(p_risk)`. Dự đoán sai với độ tự tin cao chịu phạt lớn. |
| `task_type = "CPU"`, `thread_count = 2` | Cấu hình chạy train trên CPU với hai luồng. |
| `random_seed = 42` | Seed của CatBoost. Seed chia fold cũng là 42 nhưng điều khiển một bước khác. |
| `allow_writing_files = false`, `verbose = false` | Giảm tệp phụ và log từ thư viện. Nhóm tự ghi kết quả thí nghiệm. |

Các giá trị trên là **hyperparameters**, tức thiết lập nhóm chọn trước khi gọi `fit`. Cây, ngưỡng và giá trị tại các lá là những thứ mô hình học. `Logloss` là mục tiêu trong huấn luyện, còn **Average Precision** là chỉ số chính để đánh giá kết quả. Sau `fit(X_train, y_train)`, `predict_proba(X_test)` trả một cột cho mỗi lớp. Tìm vị trí lớp `1` từ `classes_` để lấy `p_risk`. [Tham số CatBoost](https://catboost.ai/docs/en/references/training-parameters/common) · [API `predict_proba`](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_predict_proba)

### Hai phép so sánh, mỗi phép đổi một yếu tố

| Cấu hình | Mô hình và đầu vào | Câu hỏi trả lời |
|---|---|---|
| **A — `j48`** | Weka J48 với 6 đặc trưng cơ sở. | Mốc tham chiếu của Bước 2 là bao nhiêu? |
| **B — `catboost`** | CatBoost với đúng 6 đặc trưng cơ sở. | **B − A:** thay thuật toán ảnh hưởng thế nào khi giữ dữ liệu, fold và đầu vào? |
| **C — `catboost_prefixspan`** | CatBoost cùng cấu hình với B, thêm cột mẫu chuỗi. | **C − B:** đặc trưng chuỗi đóng góp gì với thiết lập CatBoost này? |

**Ablation study** là phép so sánh có và bỏ một thành phần. B so với C là phép ablation cho nhóm đặc trưng chuỗi. Nếu chỉ so C với A, kết quả gộp cả tác động đổi thuật toán và đổi đặc trưng. Một fold có thể chỉ tìm được các cờ rất phổ biến hoặc không giữ được mẫu nào qua ngưỡng. Ghi số cột thật trong log. Nếu C dùng đúng ma trận như B ở một fold, đó cũng là thông tin khi giải thích kết quả.

## 7. 10-fold cross-validation và rò rỉ dữ liệu

**Train** là phần dùng để học. **Test** là phần dùng để chấm dự đoán trên sản phẩm được giữ lại. **Validation** là phần dùng để chọn cấu hình, ngưỡng hoặc số lượt huấn luyện nếu nhóm quyết định tinh chỉnh.

Trong **10-fold cross-validation**, chia sản phẩm thành 10 phần. Lượt 1 dùng phần 1 làm test và 9 phần còn lại làm train. Lượt 2 dùng phần 2 làm test, tiếp tục đến lượt 10. Một sản phẩm xuất hiện trong train của chín lượt và có đúng **một dự đoán ngoài tập huấn luyện** cho mỗi cấu hình. **Stratified** nghĩa là cố giữ tỷ lệ hai lớp gần nhau giữa các fold. Nó giữ gần tỷ lệ gốc, chẳng hạn 80/20, chứ tỷ lệ lớp sau chia không cần là 50/50. Để mỗi test fold có mẫu của cả hai lớp, cần ít nhất 10 sản phẩm ở mỗi lớp. Nếu chỉ vừa đủ, một ca bỏ sót có thể làm Recall của cả fold thay đổi mạnh. [Tài liệu `StratifiedKFold`](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)

Sắp bảng sản phẩm theo mã, kiểm tra mã duy nhất, rồi tạo `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` một lần. Lưu `folds.csv` và cho A, B, C dùng lại cùng chỉ số hàng. `--fold 1` vẫn tạo phép chia 10 phần, sau đó thực thi riêng lượt 1 để kiểm thử đường đi. Mỗi lượt đầy đủ diễn ra như sau:

```text
9 fold train                              1 fold test
────────────                              ───────────
Tính 6 đặc trưng từ lịch sử               Tính 6 đặc trưng từ lịch sử
Học J48 và CatBoost cơ sở                 Chấm điểm bằng hai mô hình đã học

Khai phá PrefixSpan từ train
         │
         └── danh sách mẫu cố định ──────► Dựng cột chuỗi test
Dựng cột chuỗi train
Học CatBoost mở rộng ────────────────────► Chấm điểm cấu hình C

Điểm test + nhãn thật của test ──────────► Chỉ số của fold
```

**Data leakage** là khi chương trình học hoặc chọn thứ gì đó bằng thông tin vốn chỉ nên có khi chấm hoặc sau thời điểm dự đoán. Có hai ranh giới cần kiểm riêng:

| Ranh giới | Ví dụ sai | Cách thiết kế đúng |
|---|---|---|
| **Lịch sử và tương lai của một sản phẩm** | Đưa `future_low_count`, điểm lượt 11–15, tổng lượt trọn đời hoặc điểm trung bình metadata vào `X`. | Mọi đầu vào mô hình được tính từ lượt 1–10. Nhãn được tạo riêng từ lượt 11–15. |
| **Train và test của một fold** | Chạy PrefixSpan trên tất cả sản phẩm rồi mới chia. Dùng test để chọn ngưỡng hoặc dừng sớm. | Học danh sách mẫu từ train mỗi fold, sau đó áp danh sách đã chốt lên test. Nếu tinh chỉnh, dùng validation bên trong phần train hoặc vòng đánh giá lồng nhau. |

PrefixSpan có thể gây rò rỉ **dù khi khai phá nó chỉ đọc chuỗi và không đọc nhãn**. Ví dụ, `LLL` chỉ phổ biến nhờ các sản phẩm test. Việc dùng toàn bộ chuỗi để quyết định giữ cột `LLL` đã đưa thông tin từ test vào bước xây đặc trưng. Tạo một ca thử có `LLL` chỉ trong test và kiểm tra mẫu đó vắng trong `patterns.json` của fold.

Có thể tính sáu đặc trưng cơ sở trước khi chia vì công thức cố định và mỗi hàng chỉ dùng lịch sử của một sản phẩm. Danh sách mẫu PrefixSpan phụ thuộc vào cả tập dùng để khai phá, nên phải học lại theo từng fold. Với quy trình hiện tại một mẫu tương ứng một mã cha. Nếu sau này tạo nhiều cửa sổ cho một mã cha, tất cả cửa sổ của mã đó phải đi cùng một phía trong mỗi lần chia.

## 8. Đọc chỉ số và thời gian chạy

### Điểm số, ngưỡng và ma trận nhầm lẫn

`p_risk` là điểm mô hình trả về cho lớp `RISK`, nằm trong `[0, 1]`. Proposal đặt **`p_risk >= 0.5` → cảnh báo `RISK`**. Điểm `0.5` là ngưỡng quyết định. Quy tắc “ít nhất 2 điểm thấp” dùng để tạo **nhãn thật**. Một điểm 0,8 cho biết mô hình chấm trường hợp này cao theo thang của nó. Muốn diễn giải chính xác “80 trong 100 sản phẩm tương tự xảy ra sự kiện” cần kiểm tra thêm **calibration**, tức mức độ điểm dự đoán phù hợp với tần suất quan sát được.

Với hàng là nhãn thật, cột là nhãn dự đoán và thứ tự `[NORMAL, RISK]`:

| | Dự đoán `NORMAL` | Dự đoán `RISK` |
|---|---:|---:|
| Thật `NORMAL` | **TN = 90** — bình thường đúng | **FP = 20** — cảnh báo nhầm |
| Thật `RISK` | **FN = 10** — bỏ sót | **TP = 30** — cảnh báo đúng |

Các số ở đây là ví dụ minh họa. Từ bảng có thể tự tính:

| Chỉ số | Công thức và cách đọc | Giá trị ví dụ |
|---|---|---:|
| **Precision của `RISK`** | `TP / (TP + FP)`. Trong các cảnh báo phát ra, bao nhiêu cảnh báo đúng? | `30/50 = 0.60` |
| **Recall của `RISK`** | `TP / (TP + FN)`. Trong các ca rủi ro thật, bắt được bao nhiêu? | `30/40 = 0.75` |
| **F1 của `RISK`** | `2 × TP / (2 × TP + FP + FN)`. Gộp Precision và Recall bằng trung bình điều hòa. | `60/90 ≈ 0.667` |
| **Macro-F1** | Tính F1 riêng cho `RISK` và `NORMAL`, rồi lấy trung bình. Hai lớp có trọng số ngang nhau. | `(0.667 + 0.857)/2 ≈ 0.762` |
| **Accuracy** | `(TP + TN) / tổng số mẫu`. Tỷ lệ dự đoán đúng chung. | `120/150 = 0.80` |

Nếu một tập có 90% `NORMAL`, bộ dự đoán luôn `NORMAL` đạt Accuracy 90% và Recall của `RISK` bằng 0. Đó là lý do biểu đồ nhãn và ma trận nhầm lẫn quan trọng. Khi đổi ngưỡng, số cảnh báo thay đổi. Hạ ngưỡng có thể bắt thêm ca `RISK` và cũng có thể làm tăng cảnh báo nhầm. Đọc trực tiếp các ô FP và FN để nói chính xác điều gì đã xảy ra.

### Average Precision đo chất lượng xếp hạng

**AP của `RISK`** dùng `y_true` và **điểm `p_risk` trước khi áp ngưỡng**. Nó tổng hợp Precision tại các mức ngưỡng, lấy mức tăng Recall làm trọng số. Hãy tưởng tượng sắp bốn sản phẩm theo điểm từ cao xuống thấp:

| Hạng | `p_risk` | Nhãn thật | Điều xảy ra khi lấy đến hạng này |
|---:|---:|---|---|
| 1 | `0.90` | `RISK` | Bắt được ca rủi ro đầu tiên. Precision `1/1`, Recall `1/2`. |
| 2 | `0.80` | `NORMAL` | Thêm một cảnh báo nhầm. Recall vẫn `1/2`. |
| 3 | `0.70` | `RISK` | Bắt ca thứ hai. Precision `2/3`, Recall `2/2`. |
| 4 | `0.40` | `NORMAL` | Recall vẫn `2/2`. |

Có hai lần Recall tăng, mỗi lần tăng `0.5`. Vậy `AP = 0.5 × 1 + 0.5 × (2/3) ≈ 0.833`. Ở ngưỡng `0.5`, Precision riêng của bộ cảnh báo trên lại bằng `2/3`. AP trả lời chất lượng **xếp ca rủi ro lên đầu danh sách** qua nhiều ngưỡng. Precision tại `0.5` trả lời chất lượng của **một quy tắc ra quyết định**. Với trường hợp trùng điểm, để `average_precision_score` xử lý các mức điểm. Dùng tên `ap_risk` và phương pháp đó nhất quán, vì diện tích đường Precision–Recall tính bằng hình thang dùng một công thức khác. [Định nghĩa Average Precision của scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

### Tổng hợp và diễn giải kết quả

- Mỗi mô hình có **10 giá trị AP**, 10 giá trị Macro-F1 và tương tự cho các chỉ số khác. Tính **trung bình và độ lệch chuẩn mẫu** qua 10 fold, dùng mẫu số `10 − 1` khi tính phương sai mẫu. Độ lệch chuẩn cho thấy kết quả dao động bao nhiêu giữa các lượt. Nó chưa đủ để khẳng định một chênh lệch nhỏ có ý nghĩa thống kê.
- Cộng **từng ô** TN, FP, FN, TP qua các fold để thấy tổng số lỗi theo loại. Chỉ số tính lại từ ma trận đã gộp có thể khác trung bình của 10 chỉ số theo fold vì mẫu số và trọng số khác nhau. Bảng chính của proposal dùng trung bình theo fold.
- So **B − A** và **C − B trên từng fold tương ứng**. Nếu AP từ `0.41` lên `0.44`, chênh lệch là `0.03`, tức 3 điểm phần trăm trên thang 0–100. Xem chênh lệch xảy ra ở phần lớn fold hay tập trung ở vài lượt.
- Nếu C tăng Recall nhưng giảm Precision, xem có bao nhiêu **FN giảm** và **FP tăng**. Nếu AP cao hơn mà Recall ở ngưỡng 0,5 thấp hơn, mô hình có thể xếp hạng tốt hơn trong tổng thể nhưng phát ít cảnh báo đúng hơn ở ngưỡng đang dùng. Hai phát hiện có thể cùng đúng.

### Đo tốc độ đúng phạm vi

Dùng `time.perf_counter()`, lấy chênh lệch rồi nhân `1.000` ra mili giây. Tách `mine_ms`, `transform_train_ms`, `transform_test_ms`, `fit_ms`, `predict_ms`. `predict_ms / n_test` là thời gian dự đoán trung bình trên một sản phẩm theo cách gọi đã đo. Với C, báo thêm `(transform_test_ms + predict_ms) / n_test` để đưa chi phí tạo cờ chuỗi vào phép so sánh. Thời gian khởi động JVM, đọc/ghi ARFF và ghi CSV có thể đo trong một số toàn quy trình riêng.

**Chi tiết cần bổ sung vào proposal:** `thread_count=2` trong cấu hình huấn luyện CatBoost và tham số `thread_count` của lời gọi `predict_proba` là hai thiết lập riêng. `predict_proba` mặc định `-1`, dùng số luồng theo số lõi xử lý. Nếu muốn ghi rõ CatBoost dự đoán bằng hai luồng, truyền `predict_proba(X_test, thread_count=2)` và ghi vào `run_info.json`. Đồng thời ghi Weka đang chấm từng dòng còn CatBoost chấm theo lô, để kết luận tốc độ đúng với cách triển khai đã đo. [Tham số dự đoán CatBoost](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_predict_proba#thread_count)

## 9. Hiểu các tệp và trình tự triển khai

Proposal chia mã hợp lý theo trách nhiệm. `preparation.py` lo raw, làm sạch, nhãn và thống kê. `features.py` lo sáu đặc trưng và ARFF. `prefixspan.py` lo tìm mẫu và kiểm tra chuỗi. `models.py` gọi thư viện, lưu và nạp. `evaluation.py` lo fold, chỉ số, thời gian, bảng kết quả. `main.py` dùng `argparse` nhận lệnh và kết nối các phần.

| Chặng | Làm gì | Dấu hiệu đã xong |
|---|---|---|
| **1. Môi trường và smoke test Weka** | Dùng Python 3.11 x64 và JDK x64 theo proposal, tạo `.venv`, cài wrapper và thư viện. Chạy thử J48 với ARFF nhỏ. | Đọc ARFF, `fit`, `predict`, lưu và nạp lại đều chạy. `pip check` kiểm tra phụ thuộc. Ghi phiên bản đã thử vào README và `requirements.txt`. |
| **2. `prepare` trên fixture** | Chạy cùng bộ xử lý sẽ dùng cho dữ liệu thật. | Khớp 347 dòng thô, 345 review sạch, 20 nhóm được dùng, hai lớp 10/10. Các ca biên đúng. |
| **3. `prepare` trên `Appliances`** | Đọc vài dòng để chốt schema, chạy làm sạch, xuất bảng và EDA. | Có `products.csv.gz`, `data_profile.json`, hai biểu đồ, đủ mẫu mỗi lớp và ba đẳng thức đối soát đúng. |
| **4. `evaluate --fold 1`** | Chạy A, B, C trên một lượt. | Có ARFF train/test, `patterns.json`, đủ dự đoán, cùng mã test và đúng thứ tự. Ca kiểm tra mẫu chỉ có ở test chạy đúng. |
| **5. `evaluate` đầy đủ** | Chạy cả 10 lượt trên dữ liệu thật. | Với `N` sản phẩm, có **`3 × N` dòng** dự đoán, **30 dòng** `metrics_by_fold.csv`, **3 dòng** `summary.csv`, tính ngoài header. |
| **6. `train` rồi `predict`** | Huấn luyện bản cuối trên toàn bộ bảng có nhãn và nạp lại trong tiến trình mới. | Ba mô hình đọc được từ đĩa, trả điểm hợp lệ và cho điểm khớp trước/sau khi lưu với sai số nhỏ. |
| **7. Báo cáo, demo và đóng gói** | Lấy số từ lần đánh giá đầy đủ, rà đường dẫn và chạy lại theo README từ bản nộp. | Một thành viên khác cài, chạy và giải thích được kết quả bằng dữ liệu, mã và hướng dẫn trong gói. |

**Smoke test** là phép chạy rất nhỏ để chứng minh đường đi cơ bản hoạt động. Kiểm tra cả vòng lưu/nạp trong smoke test Weka giúp phát hiện lỗi Java và wrapper sớm. Dùng `& .\.venv\Scripts\python.exe` trong PowerShell để chắc chắn chạy đúng môi trường. Nếu thiếu `weka`, kiểm tra gói `python-weka-wrapper3` bằng chính Python của `.venv`. Nếu JVM chưa lên, kiểm tra `java -version`, kiến trúc và `JAVA_HOME`. Trong một tiến trình đánh giá, khởi động JVM một lần, dùng cho cả các fold và tạo J48 mới ở từng lượt. [Cài `python-weka-wrapper3` trên Windows](https://fracpete.github.io/python-weka-wrapper3/install.html#windows)

Các tệp kết quả nên cho phép lần ngược mọi con số:

- **`folds.csv`** lưu mã sản phẩm, fold test và nhãn. Kiểm tra giao mã giữa train/test rỗng và mỗi mã có đúng một fold test.
- **Từng `fold_XX/`** có ARFF cơ sở, ARFF mở rộng và `patterns.json` của chính lượt đó. Sáu cột của ARFF cơ sở cũng là sáu cột số dùng cho CatBoost cơ sở.
- **`predictions.csv`** có `fold_id,parent_asin,model,y_true,y_pred,p_risk`. Dùng bảng này để tính lại chỉ số và tìm ca đúng, cảnh báo nhầm, bỏ sót.
- **`metrics_by_fold.csv`** lưu chỉ số, số mẫu, số cột, thời gian theo lượt và mô hình. **`summary.csv`** tổng hợp để đưa vào báo cáo.
- **`run_info.json`** lưu cấu hình thực tế, phiên bản thư viện, seed, máy, số luồng và hash đầu vào. Một seed cố định giúp tái lập phép chia khi dùng cùng dữ liệu, thứ tự và môi trường. Các con số thời gian vẫn chịu ảnh hưởng của máy và tải lúc đo.

Khi đặt tham số trong `config.json`, hãy truyền giá trị thực sự vào chương trình hoặc kiểm tra và báo lỗi nếu đoạn mã chỉ hỗ trợ một giá trị. Ví dụ, hàm PrefixSpan mẫu trong proposal giới hạn độ dài 2–3 bằng số viết trực tiếp. Nếu cấu hình cho đổi độ dài, hàm cần nhận các giới hạn đó. Nguyên tắc tương tự áp dụng với 10 lượt lịch sử, 5 lượt tương lai và ngưỡng 2 lượt thấp.

## 10. Mô hình nhị phân, dự đoán mới và yêu cầu đường dẫn

### Hai việc khác nhau sau khi đã có code

**`evaluate`** huấn luyện lại trên 9 fold trong mỗi lượt để đo khả năng dự đoán sản phẩm giữ lại. **`train`** dùng toàn bộ dữ liệu có nhãn để tạo bản cuối phục vụ nộp và demo. Với cấu hình C, `train` khai phá lại từ toàn bộ lịch sử của tập huấn luyện bản cuối và lưu **`patterns_final.json`**. Các số hiệu năng trong báo cáo lấy từ `evaluate`. Bản cuối đã học trên toàn bộ dữ liệu có nhãn, nên chấm lại ngay trên bảng đó sẽ đo khả năng khớp train.

| Tệp | Vai trò |
|---|---|
| `DECISIONTREE.model` | J48 đã **serialize** — chuyển trạng thái mô hình thành tệp — kèm header Weka để đối chiếu schema. |
| `CATBOOST.cbm` | CatBoost cơ sở, lưu ở định dạng nhị phân gốc của thư viện. |
| `CATBOOST_PREFIXSPAN.cbm` | CatBoost có cột chuỗi. |
| `patterns_final.json` | Từ điển mẫu chuỗi theo đúng thứ tự bản CatBoost mở rộng đã học. |
| `model_metadata.json` | Ánh xạ tên mô hình sang tệp, thứ tự đặc trưng và nhãn, ngưỡng, cách mã hóa và thông tin môi trường. |

Với `predict`, đọc `demo_history.json`, kiểm tra đúng 10 điểm sao và 10 timestamp tăng nghiêm ngặt, gọi lại `base_features`, thêm cờ chuỗi nếu cần, nạp mô hình và trả `parent_asin`, `model`, `p_risk`, `threshold`, `predicted_label`. Thử dùng cùng một lịch sử để so điểm trước khi lưu với điểm sau khi nạp từ **một tiến trình mới**. `DEMO-A` có nhãn minh họa `RISK`, còn mô hình được phép dự đoán một trong hai lớp. Phép thử lưu/nạp đang kiểm tra tính nhất quán, bằng chứng về độ chính xác nằm ở các fold test. [Lưu và nạp mô hình Weka](https://fracpete.github.io/python-weka-wrapper3/examples.html#serialization) · [Định dạng nhị phân CatBoost](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_save_model)

### Làm cho hai đường dẫn train/test thực sự có tác dụng

Một thiết kế phù hợp với pipeline hiện tại là nhận hai tệp **cùng schema bảng sản phẩm có nhãn**, có lịch sử để C tạo đặc trưng. Tái sử dụng logic của một lượt đánh giá, gồm sinh ARFF trong nhánh Weka và khai phá PrefixSpan chỉ từ tệp train. In hoặc ghi rõ hai đường dẫn đã đọc. Nếu lab cung cấp trực tiếp ARFF, chế độ J48 có thể nhận cặp ARFF tương thích. Cấu hình C cần có lịch sử review để tự tạo cột chuỗi theo đúng tập train.

Ví dụ giao diện đề xuất, với chương trình và dữ liệu nằm ở những thư mục khác nhau:

```powershell
python ".\code\main.py" evaluate-split --train ".\dataset\train.csv.gz" --test ".\dataset\test.csv.gz"
python ".\code\main.py" evaluate-split --train "D:\Data Mining Data\train.csv.gz" --test "D:\Data Mining Data\test.csv.gz"
```

Đường dẫn **tương đối** được hiểu từ thư mục làm việc hiện tại của PowerShell. Đường dẫn **tuyệt đối** bắt đầu từ ổ đĩa hoặc gốc. Dấu ngoặc kép giúp truyền mỗi đường dẫn có khoảng trắng như một đối số. `pathlib.Path` xử lý cả hai kiểu. Nếu có `config.json` mặc định đi cùng code, định vị tệp cấu hình theo vị trí chương trình hoặc hỗ trợ tham số chỉ định cấu hình, để chương trình vẫn chạy được khi gọi từ thư mục khác. Khi thử bản nộp, đặt train và test ngoài `code/`, gọi từ vị trí khác, thử cả hai kiểu đường dẫn và kiểm tra chương trình đọc đúng từng tệp. Giữ chế độ 10 fold làm nguồn kết quả chính của báo cáo.

## 11. Viết báo cáo, giới hạn kết luận và chuẩn bị demo

PDF yêu cầu **introduction, body, conclusions, references**. Có thể tổ chức chúng thành các phần sau:

1. **Mở đầu.** Nêu bài toán 10/5/2, một mẫu là một `parent_asin`, thời điểm dự đoán và giả thuyết rằng thứ tự điểm sao có thể bổ sung thông tin.
2. **Dữ liệu và tiền xử lý.** Dẫn nguồn `Appliances`, mô tả trường sử dụng, quy tắc lọc/trùng thời gian, bảng đếm và nhận xét hai biểu đồ. Giải thích `DEMO-A` bằng tay.
3. **Phương pháp.** Trình bày sáu đặc trưng, đoạn ARFF, cách Python gọi J48, thông số CatBoost và cách PrefixSpan tạo một cột mẫu. Bảng A/B/C giúp người đọc thấy ngay yếu tố nào thay đổi.
4. **Thiết kế đánh giá.** Ghi cách chia 10 fold phân tầng, seed, đơn vị chia, cách tránh rò rỉ, ngưỡng, chỉ số và phạm vi đo thời gian.
5. **Kết quả và thảo luận.** Điền số thật từ `summary.csv`, thống kê theo fold và ma trận nhầm lẫn. Chọn một ca đúng và một ca bỏ sót hoặc cảnh báo nhầm từ `predictions.csv`. Đối chiếu lịch sử của chúng để đưa ra giả thuyết giải thích, đồng thời ghi những gì số liệu chưa xác nhận.
6. **Kết luận và tài liệu tham khảo.** Trả lời riêng câu hỏi đổi thuật toán và câu hỏi thêm mẫu chuỗi. Có thể kết luận rằng mẫu chuỗi cho lợi ích nhỏ, dao động, hoặc tốn thời gian hơn mức cải thiện quan sát được. Dẫn bộ dữ liệu, tài liệu Weka, CatBoost, PrefixSpan và thư viện đánh giá.

**Giới hạn quan trọng nhất thuộc về cách chọn mẫu.** Kết quả mô tả nhóm sản phẩm `Appliances` có đủ review và xác định được thứ tự trong dữ liệu quan sát. “10 lượt đầu” nên viết là “10 lượt hợp lệ đầu tiên quan sát được trong tệp”. Những sản phẩm ít review hoặc chưa có đủ lượt tiếp theo nằm ngoài tập đánh giá có nhãn. Ngoài ra, chia fold ngẫu nhiên theo sản phẩm đánh giá khả năng dự đoán trên **sản phẩm được giữ lại trong cùng bộ dữ liệu**. Để kết luận về triển khai ở một giai đoạn lịch tương lai, cần thí nghiệm theo thời gian với mốc train và test rõ ràng, bao gồm việc nhãn train đã được quan sát trước thời điểm triển khai giả định.

**Demo nên kể một câu chuyện từ đầu đến cuối.** Chiếu 10 điểm đầu của `DEMO-A`, hỏi người nghe họ sẽ dùng dấu hiệu nào, rồi mở 5 điểm tiếp theo và tự tạo nhãn. Chỉ vị trí 7, 8, 10 để giải thích `HLL`. Mở một fold và chỉ ra hai ARFF, danh sách mẫu train và một hàng dự đoán. Trình bày B − A, C − B cùng chi phí thời gian. Kết thúc bằng việc chạy `predict` với mô hình nhị phân đã nạp. Phân công theo ba phần dữ liệu, phương pháp, đánh giá/tích hợp, rồi đổi người chạy lại từng phần để cả nhóm có thể trả lời câu hỏi của giảng viên.

**Gói nộp** theo mẫu `yourMemberIDs_Names/` chứa `report.pdf` và `code/`. Trong `code/`, kèm chương trình chạy được, README, cấu hình, danh sách phụ thuộc, dữ liệu dùng để đánh giá, mô hình nhị phân và các tệp đi kèm cần để nạp lại. Lưu bảng chia fold và kết quả giúp giảng viên đối chiếu báo cáo. Chạy thử từ chính thư mục dự định nén, rồi nộp ZIP lên **IU Blackboard** theo hạn lab thông báo.

### Tự kiểm tra trước khi trình bày

- **Vì sao phải có 15 review để xây tập huấn luyện dù lúc dự đoán chỉ cần 10?** Vì 10 lượt đầu tạo `X`, còn 5 lượt sau cung cấp nhãn thật để học và chấm.
- **Vì sao dùng cùng fold cho cả ba cấu hình?** Vì chênh lệch kết quả cần được đo trên cùng sản phẩm với cùng độ khó.
- **Vì sao khai phá PrefixSpan trong từng train fold?** Vì danh sách cột chuỗi được học từ dữ liệu và phải được chốt trước khi áp vào các sản phẩm test.
- **Vì sao có cả AP và Recall?** AP đánh giá xếp hạng qua các ngưỡng. Recall tại `0.5` cho biết tỷ lệ ca rủi ro mà quy tắc cảnh báo đã bắt được.
- **Nếu CatBoost + PrefixSpan kém hơn CatBoost cơ sở thì viết gì?** Ghi chênh lệch theo fold, số ca lỗi, số mẫu được giữ và chi phí bổ sung. Kết luận theo bằng chứng rằng cấu hình chuỗi đã thử cho kết quả như thế nào.
- **Tại sao còn phải nạp lại tệp mô hình sau khi đã có bảng kết quả?** Vì bảng kết quả chứng minh chất lượng dự đoán trên các fold. Lần nạp lại chứng minh chương trình bàn giao có thể tái dựng đúng đầu vào và dùng mô hình từ đĩa.
