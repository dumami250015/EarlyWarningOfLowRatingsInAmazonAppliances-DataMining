# Proposal cảnh báo đánh giá thấp trên Amazon Reviews’23

Nhóm xây dựng chương trình dự đoán liệu một nhóm sản phẩm Amazon có nhận **ít nhất hai đánh giá 1–2 sao trong năm đánh giá tiếp theo** hay không, ngay sau đánh giá hợp lệ thứ 10 quan sát được trong dữ liệu. Dùng **J48 của Weka** làm mốc của Bước 2, **CatBoost** làm thuật toán thứ hai, **XGBoost** làm đối chứng boosting và **PrefixSpan** để khai phá chuỗi điểm sao. Nhóm viết quy trình bằng Python và gọi Weka trên JVM qua `python-weka-wrapper3`. [Đề bài](<Project Assignment.2026.pdf>) · [Mẫu báo cáo](<Data Mining Project Report template.pdf>) · [Pipeline triển khai](Pipeline-Final-Project-Data-Mining.md)

Thực hiện theo thứ tự **dữ liệu thử nhỏ → dữ liệu thật → một fold → đủ 10 fold → lưu và nạp mô hình → báo cáo và nộp bài**. Mỗi chặng dưới đây có đầu ra để đối chiếu trước khi đi tiếp.

## 0. Đối chiếu với đề bài

| Căn cứ | Điểm cần hoàn thiện trong kế hoạch | Cách thực hiện và bằng chứng |
|---|---|---|
| Đề bài tr. 1, Bước 1 | Phân biệt 15 điểm làm sạch và chuẩn bị với 5 điểm phân tích. | Lưu quy tắc lọc, bảng đối soát, biểu đồ số lượt và phân bố lớp. Mô tả dữ liệu thiếu, trùng, điểm/timestamp ngoài quy tắc và lý do giữ giá trị hợp lệ nhưng hiếm. |
| Đề bài tr. 1–2, Bước 2 và phần tổng quan | Trong mã phải dùng Weka và đầu vào ARFF. Đồ án còn có một phương pháp khai phá chuỗi. | Python tạo ARFF và gọi J48 thật. Nhóm cài PrefixSpan cho chuỗi một ký hiệu mỗi lượt, xuất mẫu/support và dùng mẫu trong hai cấu hình mở rộng. |
| Đề bài tr. 2, Bước 3–4 | Có thuật toán thứ hai, so sánh đủ 10 fold và nhận xét số liệu. | CatBoost đáp ứng Bước 3. XGBoost là đối chứng nhóm bổ sung. Dùng chung fold, báo AP, Accuracy, Macro-F1, Precision, Recall, ma trận nhầm lẫn và thời gian. Kết luận theo kết quả đo được. |
| Đề bài tr. 2, Double check, và mẫu báo cáo | Giao diện cũ chỉ tự chia một tệp sản phẩm. | Bổ sung `evaluate-split --train ... --test ...` nhận hai tệp khác nhau, thử đường dẫn tuyệt đối và tương đối từ ngoài thư mục code. Hỗ trợ cặp bảng sản phẩm cho cả năm cấu hình và cặp ARFF tương thích cho J48. |
| Đề bài tr. 2, tổ chức và nộp | Cần chương trình chạy được, dữ liệu và tệp mô hình nhị phân theo tên phương pháp. | Có `run.cmd`, mã Python, hướng dẫn cài, dữ liệu thực dùng đánh giá, cặp train/test mẫu và mô hình nạp lại được. Xác nhận với lab nếu có quy ước riêng về dạng executable hoặc tệp raw. |
| Mẫu báo cáo Mục 2, 3, 5 và phần trình bày | Cần mô tả dữ liệu thô, giá trị bất thường, kết quả cơ sở và đánh giá đầy đủ. | Ghi Accuracy, Precision, Recall và runtime của J48. Trình bày F1, phân tích đánh đổi, nguồn tham khảo, phân công và demo chạy lại. |

Đồ án chiếm 20% điểm cuối môn. Hạn nộp do giảng viên lab xác nhận. Nhóm nộp ZIP lên IU Blackboard. Pipeline là đặc tả chi tiết cho các giao diện, định dạng tệp và phép nghiệm thu.

## 1. Chốt bài toán và các cấu hình

### 1.1. Quy tắc tạo mẫu

| Thành phần | Quy tắc cụ thể |
|---|---|
| Nguồn dữ liệu | Amazon Reviews’23, danh mục `Appliances`. |
| Đơn vị phân loại | Một `parent_asin` là một mẫu. Mã này gom các biến thể của một sản phẩm. |
| Thời điểm dự đoán | Ngay sau đánh giá hợp lệ thứ 10 quan sát được trong dữ liệu của sản phẩm. |
| Lịch sử | Đánh giá thứ 1 đến thứ 10, sắp theo thời gian tăng dần. |
| Cửa sổ gán nhãn | Đánh giá thứ 11 đến thứ 15, tính theo số lượt đánh giá. |
| Nhãn `RISK` | Có ít nhất 2 điểm sao thuộc `{1, 2}` trong cửa sổ gán nhãn. Mã số là `1`. |
| Nhãn `NORMAL` | Có tối đa 1 điểm sao thuộc `{1, 2}` trong cửa sổ. Mã số là `0`. |
| Điều kiện vào thí nghiệm | Có đủ 15 đánh giá hợp lệ sau khi xử lý bản ghi trùng và xác định được thứ tự cần thiết. |

Bộ dữ liệu cung cấp mã sản phẩm, điểm sao và dấu thời gian. Phạm vi kết luận của đồ án là các nhóm sản phẩm đủ điều kiện trong danh mục đã chọn. [Tài liệu Amazon Reviews’23](https://amazon-reviews-2023.github.io/#data-fields)

Dùng sản phẩm giả lập `DEMO-A` xuyên suốt việc kiểm tra chương trình.

```text
Vị trí 1–10   5  5  4  5  3  5  4  2  5  1  → đầu vào
Vị trí 11–15  4  2  5  1  4                 → gán nhãn RISK
```

Nếu sửa một điểm trong cửa sổ tương lai từ 2 sao thành 4 sao, nhãn đổi thành `NORMAL` và sáu đặc trưng cơ sở phải giữ nguyên giá trị. Dùng chính phép thử này để phát hiện rò rỉ thông tin khi viết code.

### 1.2. Cấu hình phải chạy

| Mã | Mô hình | Đặc trưng | Phép so sánh |
|---|---|---|---|
| `j48` | J48 của Weka | 6 đặc trưng cơ sở | Mốc của Bước 2. |
| `catboost` | CatBoost | Cùng 6 đặc trưng cơ sở | So với `j48` để đo tác động của việc đổi thuật toán. |
| `catboost_prefixspan` | CatBoost | 6 đặc trưng cơ sở và các cột mẫu chuỗi | So với `catboost` để đo phần đóng góp của mẫu chuỗi. |
| `xgboost` | XGBoost | Cùng 6 đặc trưng cơ sở | So với `catboost` để đối chiếu hai mô hình boosting trên cùng đầu vào. |
| `xgboost_prefixspan` | XGBoost | Cùng 6 đặc trưng và từ điển mẫu với CatBoost mở rộng | So với `xgboost` và `catboost_prefixspan`. |

Giữ cấu hình giống nhau giữa bản cơ sở và bản mở rộng của từng họ boosting trong thí nghiệm chính. Dùng **Average Precision của `RISK`** làm chỉ số chính. Báo cáo thêm Accuracy, Macro-F1, Precision, Recall, ma trận nhầm lẫn và thời gian chạy. MLP và CNN 1D là thí nghiệm bổ sung sau khi đủ bản chính. Với CNN, cho các mô hình bảng đối chứng đọc cùng 10 điểm và 9 khoảng thời gian.

## 2. Chuẩn bị thư mục và môi trường Windows

### 2.1. Tạo cấu trúc làm việc

Từ thư mục đang chứa đề bài, tạo thư mục `code` và bố trí các tệp dự kiến như sau. Các tên tệp trong kế hoạch là giao diện nhóm sẽ triển khai theo từng chặng.

```powershell
New-Item -ItemType Directory -Force -Path '.\code\data\raw', '.\code\data\fixtures' | Out-Null
Set-Location -LiteralPath '.\code'
```

```text
code/
├── main.py                   # prepare, evaluate, evaluate-split, train, predict
├── config.py                 # Đọc và kiểm tra cấu hình
├── data_io.py                # Hợp đồng CSV/JSON, hash và tệp đầu ra
├── run.cmd                   # Gọi Python của môi trường ảo, giữ thư mục làm việc
├── preparation.py            # Đọc JSONL, kiểm tra, nhóm, gán nhãn, xuất thống kê
├── features.py               # Đặc trưng của 10 đánh giá và xuất ARFF
├── prefixspan.py             # Khai phá mẫu chuỗi và kiểm tra mẫu xuất hiện
├── models.py                 # Weka J48, CatBoost, XGBoost, lưu và nạp mô hình
├── evaluation.py             # Chia fold, đo chỉ số và xuất kết quả
├── make_fixture.py
├── smoke_weka.py
├── tests/
├── config.json               # Schema, ngưỡng, seed và cấu hình mô hình
├── requirements.txt          # Phiên bản thư viện đã kiểm tra khi làm bản nộp
├── README.md                  # Cài đặt, nguồn dữ liệu, lệnh chạy và mô tả đầu ra
├── data/
│   ├── raw/                   # Tệp Amazon đã tải xuống
│   ├── demo_history.json      # 10 đánh giá giả lập để thử predict
│   └── prepared/              # products.csv.gz, data_profile.json, biểu đồ dữ liệu
├── runs/                      # ARFF, kết quả và log theo lần chạy
└── models/                    # Tệp nhị phân và metadata để dự đoán
```

### 2.2. Cài các thư viện trong môi trường ảo

Mở PowerShell tại thư mục `code`. Môi trường đề xuất là **Python 3.11 x64 và JDK x64**. Tài liệu của wrapper dùng OpenJDK 11 làm cấu hình tham khảo. Kiểm tra phiên bản Java thực tế bằng phép thử JVM bên dưới. Khi dùng một JDK khác, ghi đúng phiên bản đã chạy vào README. [Hướng dẫn cài wrapper trên Windows](https://fracpete.github.io/python-weka-wrapper3/install.html#windows)

```powershell
python --version
python -c "import struct; print(struct.calcsize('P') * 8)"
java -version
python -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip
& .\.venv\Scripts\python.exe -m pip install 'python-weka-wrapper3==0.3.3' catboost xgboost numpy scikit-learn matplotlib
& .\.venv\Scripts\python.exe -m pip check
```

Lệnh kiểm tra kiến trúc phải in `64` nếu dùng JDK 64 bit. Gọi trực tiếp Python trong `.venv` giúp mọi thành viên dùng đúng môi trường. Sau khi chạy thử thành công, lưu phiên bản để tái lập bằng lệnh `& .\.venv\Scripts\python.exe -m pip freeze | Set-Content -Encoding ascii requirements.txt`. Người chạy lại cài bằng `-m pip install -r requirements.txt`. [Gói python-weka-wrapper3](https://pypi.org/project/python-weka-wrapper3/)

### 2.3. Kiểm tra Weka trước khi tải dữ liệu lớn

Tạo tạm một tệp `smoke_weka.py` khi triển khai. Mục tiêu là chứng minh Python mở được JVM, đọc ARFF, gọi đúng J48 và lưu được mô hình. Đoạn kiểm tra tạo tệp trong thư mục tạm.

```python
from pathlib import Path
from tempfile import TemporaryDirectory

import weka.core.jvm as jvm
from weka.classifiers import Classifier
from weka.core.converters import Loader

arff = """@RELATION smoke
@ATTRIBUTE mean_rating NUMERIC
@ATTRIBUTE class {NORMAL,RISK}
@DATA
5.0,NORMAL
4.8,NORMAL
4.6,NORMAL
2.0,RISK
2.2,RISK
2.4,RISK
"""

jvm.start(packages=False, max_heap_size="512m")
try:
    with TemporaryDirectory() as folder:
        data_path = Path(folder) / "smoke.arff"
        model_path = Path(folder) / "DECISIONTREE.model"
        data_path.write_text(arff, encoding="ascii")
        loader = Loader(classname="weka.core.converters.ArffLoader")
        data = loader.load_file(str(data_path), class_index="last")

        j48 = Classifier(classname="weka.classifiers.trees.J48")
        j48.build_classifier(data)
        probabilities = [float(value) for value in j48.distribution_for_instance(data.get_instance(0))]
        j48.serialize(str(model_path), header=data)
        restored, _ = Classifier.deserialize(str(model_path))
        restored_probabilities = [float(value) for value in restored.distribution_for_instance(data.get_instance(0))]

        assert len(probabilities) == 2
        assert abs(sum(probabilities) - 1) < 1e-9
        assert probabilities == restored_probabilities
        assert model_path.stat().st_size > 0
        print("Weka J48: load ARFF, fit, predict, save and reload OK")
finally:
    jvm.stop()
```

Chạy `& .\.venv\Scripts\python.exe smoke_weka.py`. Nếu JVM chưa khởi động, kiểm tra `java -version`, kiến trúc của Python và JDK, rồi đặt `$env:JAVA_HOME` về thư mục cài JDK nếu wrapper chưa tìm thấy JVM. Nếu Python báo `ModuleNotFoundError: weka`, chạy `& .\.venv\Scripts\python.exe -m pip show python-weka-wrapper3` để kiểm tra cài đúng môi trường. [Ví dụ chính thức của wrapper](https://fracpete.github.io/python-weka-wrapper3/examples.html) · [Khắc phục lỗi JPype trên Windows](https://jpype.readthedocs.io/en/stable/install.html)

**Hoàn thành chặng này khi** phép thử in `OK` và `pip check` báo môi trường nhất quán. Trong các lệnh thực nghiệm, chỉ khởi động JVM một lần mỗi tiến trình Python. Dùng chung JVM cho các fold, tạo một đối tượng J48 mới mỗi fold và gọi `jvm.stop()` khi tiến trình xong.

## 3. Tải dữ liệu và kiểm tra định dạng

### 3.1. Tải bản đánh giá thô

Tải `Appliances.jsonl.gz` theo liên kết `review` ở dòng `Appliances` trên trang của McAuley Lab vào `code/data/raw/`. Có thể dùng bản `Appliances.jsonl` trên Hugging Face do cùng nhóm phát hành. Bản Hugging Face ghi dung lượng khoảng 929 MB. Đọc `.gz` bằng `gzip.open` và `.jsonl` bằng `open`, đều ở chế độ text UTF-8. JSONL chứa mỗi đánh giá trên một dòng. [Danh mục và tệp nén](https://amazon-reviews-2023.github.io/#grouped-by-category) · [Tệp Appliances trên Hugging Face](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/blob/main/raw/review_categories/Appliances.jsonl)

Tạo `data/raw/` trước. Khi tải bản nén, lấy URL trực tiếp từ trang danh mục. Lệnh dưới tải bản JSONL của Hugging Face. Tải vào tệp tạm rồi chỉ đổi sang tên chính sau khi kiểm tra thành công.

```powershell
curl.exe --fail --location --output '.\data\raw\Appliances.jsonl.part' 'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/8625e87e5ec693ccba0a00931016df5e8884cab7/raw/review_categories/Appliances.jsonl'
```

Kiểm tra mã thoát của `curl.exe`, dung lượng, SHA-256 và vài dòng JSON trước khi đổi tên tệp. Nếu nguồn công bố hash của bản đã tải, đối chiếu với hash cục bộ. Ghi URL, tên tệp, dung lượng và SHA-256 thực tế trong manifest dữ liệu và `data_profile.json`. [Quy trình tải và kiểm tra](Pipeline-Final-Project-Data-Mining.md)

### 3.2. Đọc vài dòng trước khi viết bộ lọc

Chạy từ `code`. Đoạn này in tên trường và một vài giá trị kỹ thuật để xác nhận cấu trúc file.

```powershell
@'
import gzip
import json
from itertools import islice
from pathlib import Path

path = Path("data/raw/Appliances.jsonl.gz")
if not path.exists():
    path = Path("data/raw/Appliances.jsonl")
opener = gzip.open if path.suffix == ".gz" else open
with opener(path, "rt", encoding="utf-8") as source:
    for line in islice(source, 3):
        row = json.loads(line)
        print(sorted(row))
        print({key: row.get(key) for key in ("rating", "timestamp", "sort_timestamp")})
'@ | & .\.venv\Scripts\python.exe -
```

Xác nhận `parent_asin`, `asin`, `user_id`, `rating` và trường thời gian thực tế. Dùng `timestamp` hoặc `sort_timestamp` theo cấu trúc tệp đã xác nhận. Một ví dụ chính thức có timestamp 13 chữ số theo mili giây. Ghi rõ trường và đơn vị nguồn trong `config.json`, rồi chuẩn hóa về `timestamp_ms`. [Ví dụ đánh giá và bảng mô tả trường](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023)

## 4. Tiền xử lý dữ liệu thô và tạo nhãn

### 4.1. Chuẩn hóa từng đánh giá

Trong `preparation.py`, đọc theo dòng, gọi `json.loads` và chuyển sang một bản ghi gồm `parent_asin`, `asin`, `user_id`, `timestamp_ms`, `rating`. Áp dụng theo thứ tự dưới đây. Mỗi dòng lỗi chỉ tăng bộ đếm của lý do đầu tiên để tổng số dòng có thể đối soát.

1. Dòng lỗi UTF-8, JSON sai cú pháp, literal ngoài chuẩn như `NaN`, hoặc giá trị cấp cao nhất không phải object → `invalid_json`.
2. Thiếu một trong ba mã, hoặc mã rỗng sau khi bỏ khoảng trắng → `missing_id`. Các mã dùng để gom sản phẩm và xét trùng.
3. Điểm sao chỉ hợp lệ nếu là số thành viên của `{1, 2, 3, 4, 5}`. Chấp nhận `5.0`, chuẩn hóa thành `5` và loại giá trị Boolean. Dòng sai tăng `invalid_rating`.
4. Dấu thời gian phải là số nguyên JSON, loại Boolean, theo đơn vị đã chốt cho nguồn. Với giây, nhân 1.000. Với mili giây, giữ giá trị. Áp dụng cửa sổ UTC có cấu hình và kiểm tra vài dòng chuyển sang ngày để bắt nhầm đơn vị. Dòng sai tăng `invalid_timestamp`. Đánh giá hiếm nhưng hợp lệ, như 1 sao hoặc lịch sử có khoảng cách dài, được giữ. Dùng phân vị `span_days` trong phân tích dữ liệu thay cho việc loại theo phân vị.
5. Sau chuẩn hóa, kiểm tra trùng theo cả năm trường. Hai lượt có cùng điểm sao và thời gian nhưng khác người đánh giá có thể là hai sự kiện riêng.

### 4.2. Gom và sắp xếp bằng SQLite

Dùng `sqlite3` có sẵn trong Python để lưu bản ghi gọn ra đĩa. Cách này đọc tuần tự dữ liệu lớn và giữ nguyên lịch sử qua các phần khác nhau của file. Bảng dự kiến có năm cột sau.

```sql
CREATE TABLE reviews (
    parent_asin TEXT NOT NULL,
    timestamp_ms INTEGER NOT NULL,
    asin TEXT NOT NULL,
    user_id TEXT NOT NULL,
    rating INTEGER NOT NULL,
    PRIMARY KEY (parent_asin, timestamp_ms, asin, user_id, rating)
) WITHOUT ROWID;
```

1. Tạo cơ sở dữ liệu tạm cho mỗi lần chạy. Dùng `executemany` và `ON CONFLICT(parent_asin, timestamp_ms, asin, user_id, rating) DO NOTHING` với lô khoảng **10.000 dòng đã hợp lệ**. Chỉ bỏ qua xung đột của khóa khử trùng, để lỗi ràng buộc khác hiện ra. Số dòng hợp lệ trừ chênh lệch `connection.total_changes` sau lô là số dòng trùng.
2. Chạy truy vấn `SELECT parent_asin, timestamp_ms, rating FROM reviews ORDER BY parent_asin, timestamp_ms, asin, user_id, rating`.
3. Duyệt cursor bằng `itertools.groupby` theo `parent_asin`. Với mỗi nhóm, đếm tất cả lượt đánh giá để làm EDA. Chỉ cần giữ 16 bản ghi đầu trong bộ nhớ để tạo nhãn và kiểm tra ranh giới từ 15 sang 16.
4. Chốt kết quả của một sản phẩm trước khi chuyển sang mã tiếp theo. Ghi hàng đủ điều kiện thẳng vào CSV nén bằng `gzip.open(..., "wt", encoding="utf-8", newline="")` và `csv.DictWriter`.

### 4.3. Tạo dữ liệu có nhãn theo từng trường hợp

1. Có dưới 15 đánh giá sạch → tăng `products_under_15` và bỏ qua mẫu huấn luyện.
2. Có hai đánh giá khác nhau cùng dấu thời gian trong 15 đánh giá đầu, hoặc đánh giá thứ 15 và 16 có cùng dấu thời gian → tăng `products_tied_timestamp` và bỏ qua mẫu. Đây là quy tắc thiết kế giúp xác định rõ thứ tự và ranh giới cửa sổ.
3. Với sản phẩm đủ điều kiện, lấy `reviews[:10]` làm lịch sử và `reviews[10:15]` làm cửa sổ gán nhãn.
4. Tính `future_low_count = sum(rating <= 2 for rating in future_ratings)`. Gán `RISK` nếu `future_low_count >= 2`. Gán `NORMAL` cho các trường hợp còn lại.
5. Lưu một dòng trong `data/prepared/products.csv.gz`. Các danh sách trong CSV được mã hóa thành chuỗi JSON bằng `json.dumps` và đọc lại bằng `json.loads`.

| Cột | Giá trị cho `DEMO-A` hoặc quy tắc |
|---|---|
| `parent_asin` | `DEMO-A`. Dùng để chia fold và đối chiếu. |
| `history_ratings` | `[5,5,4,5,3,5,4,2,5,1]`. |
| `history_timestamps_ms` | 10 dấu thời gian tăng dần, cùng thứ tự với điểm sao. |
| `future_low_count` | `2`. Dùng để kiểm toán cách gán nhãn. |
| `label` | `RISK`. Cột mục tiêu. |

Chỉ truyền hai cột lịch sử vào hàm tạo đặc trưng. Khi tạo bảng mô hình, chọn các cột đặc trưng theo danh sách cho phép. Giữ `parent_asin`, `future_low_count` và các cột nhãn phục vụ theo dõi ở bảng gốc. Điểm trung bình và số lượt đánh giá tổng hợp trong metadata của Amazon có thể bao gồm sự kiện sau mốc dự đoán. [Mô tả metadata của Amazon](https://amazon-reviews-2023.github.io/#for-item-metadata)

### 4.4. Viết bộ dữ liệu thử trước khi chạy toàn bộ

Tạo các nhóm nhỏ với mã giả, dấu thời gian tăng dần và số điểm thấp được biết trước. Chèn bản ghi sai và đảo thứ tự đầu vào có chủ đích để kiểm tra bước làm sạch và sắp xếp. Đối chiếu từng hàng đầu ra với bảng mong đợi.

| Ca thử | Đầu ra mong đợi |
|---|---|
| Sản phẩm có 14 lượt sạch | Bị loại, tăng `products_under_15`. |
| Có đúng 15 lượt, cửa sổ tương lai có 0 hoặc 1 điểm thấp | `NORMAL`. |
| Có đúng 15 lượt, cửa sổ có 2 hoặc 5 điểm thấp | `RISK`. |
| Thêm bản sao của một dòng | Số lượt sạch của sản phẩm giữ nguyên, bộ đếm trùng tăng 1. |
| Hai lượt còn lại trùng thời điểm trong 15 lượt đầu | Tăng `products_tied_timestamp`. |
| Lượt thứ 15 và 16 trùng thời điểm | Tăng `products_tied_timestamp`. |
| Đảo thứ tự dòng nguồn | Lịch sử và nhãn giống lần chạy trước. |
| Thay điểm ở lượt 11–15 | `future_low_count` và nhãn cập nhật theo quy tắc. Lịch sử và đặc trưng cơ sở giữ nguyên. |

Để có ngay một bộ thử đủ hai lớp cho 10 fold, chép đoạn sau vào `make_fixture.py` và chạy bằng Python trong `.venv` từ `code`. Bộ này tạo 10 sản phẩm `NORMAL`, 10 sản phẩm `RISK` và ba sản phẩm cần loại.

```python
import json
from pathlib import Path

DAY_MS = 86_400_000
START_MS = 1_700_000_000_000
records = []


def add_product(product_id, ratings, tied_positions=None):
    tied_positions = tied_positions or {}
    for position, rating in enumerate(ratings):
        day = tied_positions.get(position, position)
        records.append({
            "parent_asin": product_id,
            "asin": f"{product_id}-variant",
            "user_id": f"{product_id}-reviewer-{position}",
            "timestamp": START_MS + day * DAY_MS,
            "rating": rating,
        })


normal = [5, 5, 4, 5, 3, 5, 4, 4, 5, 5, 4, 2, 5, 4, 4]
risk = [5, 5, 4, 5, 3, 5, 4, 2, 5, 1, 4, 2, 5, 1, 4]
for number in range(1, 11):
    add_product(f"NORMAL-{number:02}", normal)
    add_product(f"RISK-{number:02}", risk)

add_product("UNDER-15", normal[:14])
add_product("TIE-10", normal, {9: 8})
add_product("TIE-16", normal + [5], {15: 14})
records.append(records[0].copy())

path = Path("data/fixtures/reviews.jsonl")
path.parent.mkdir(parents=True, exist_ok=True)
with path.open("w", encoding="utf-8") as destination:
    for record in reversed(records):
        destination.write(json.dumps(record) + "\n")
    destination.write("{bad json\n")
```

Với `timestamp_field` là `timestamp` và `timestamp_unit` là `ms`, kiểm tra đầu ra gồm `347` dòng thô, `1` dòng JSON lỗi, `1` bản ghi trùng và `345` đánh giá sạch. Có `23` nhóm sản phẩm, trong đó `1` nhóm thiếu lượt, `2` nhóm có thời gian trùng và `20` nhóm được dùng. Dữ liệu này để kiểm tra phần mềm và số liệu đối soát. Báo cáo hiệu năng dùng dữ liệu `Appliances`.

### 4.5. Xuất thống kê và biểu đồ

Xuất `data_profile.json` với các trường `raw_rows`, bốn bộ đếm dòng lỗi, `duplicates_removed`, `clean_reviews`, `products_total`, `products_under_15`, `products_tied_timestamp`, `products_used`, `risk_count`, `normal_count` và thông tin tệp nguồn. Kiểm tra ba đẳng thức trước khi chạy mô hình.

```text
raw_rows = invalid_json + missing_id + invalid_rating + invalid_timestamp + duplicates_removed + clean_reviews
products_total = products_under_15 + products_tied_timestamp + products_used
products_used = risk_count + normal_count
```

Vẽ `reviews_per_product.png` theo nhóm `1–4`, `5–9`, `10–14`, `15–29`, `30+`. Vẽ `label_distribution.png` với số lượng và tỷ lệ `NORMAL`, `RISK`. Nếu một lớp có dưới 10 mẫu, dừng trước khi chạy 10 fold và kiểm tra lại nguồn, luật lọc và số sản phẩm. Cần ít nhất 10 mẫu mỗi lớp để có thể đặt mẫu của cả hai lớp trong từng fold. Nếu vừa đủ, ghi rõ chỉ số dễ dao động vì lớp đó có ít mẫu kiểm thử. [Cách chia StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)

**Hoàn thành Bước 1 khi** `products.csv.gz` có đúng một dòng cho mỗi mã đủ điều kiện, thống kê khớp, hai biểu đồ có số liệu thật và cả nhóm tự gán nhãn được cho một vài sản phẩm bằng tay.

## 5. Tạo đặc trưng cơ sở và xuất ARFF

### 5.1. Viết một hàm dùng chung cho huấn luyện và dự đoán

Trong `features.py`, viết hàm `base_features(ratings, timestamps_ms)`. Kiểm tra hai danh sách cùng có 10 phần tử, điểm sao hợp lệ và thời gian tăng nghiêm ngặt. Trả về sáu giá trị theo **đúng thứ tự** trong bảng.

| Cột | Công thức | Kết quả cho `DEMO-A` |
|---|---|---:|
| `mean_rating` | `sum(ratings) / 10` | 3,9 |
| `low_ratio` | Số lượt có 1 hoặc 2 sao chia 10 | 0,2 |
| `neutral_ratio` | Số lượt có 3 sao chia 10 | 0,1 |
| `high_ratio` | Số lượt có 4 hoặc 5 sao chia 10 | 0,7 |
| `last_rating` | `ratings[-1]` | 1 |
| `span_days` | `(timestamps_ms[-1] - timestamps_ms[0]) / 86_400_000` | 9,0 nếu các lượt cách nhau đúng một ngày |

Kiểm tra tổng ba tỷ lệ bằng 1 trong sai số số thực. Lưu thứ tự sáu cột ở một nơi trong chương trình và dùng lại cho ARFF, CatBoost và metadata mô hình. Dùng dấu chấm thập phân khi ghi số ra tệp.

### 5.2. Viết bộ xuất ARFF

Tạo hàm `write_arff(path, feature_names, feature_rows, labels)`. Ghi `@RELATION` theo một tên cố định, một `@ATTRIBUTE` cho mỗi đặc trưng, `@ATTRIBUTE class {NORMAL,RISK}` ở cuối và các dòng sau `@DATA`. Phần dữ liệu của một dòng minh họa trông như sau. [Hướng dẫn định dạng ARFF](https://waikato.github.io/weka-wiki/formats_and_processing/arff_stable/)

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

Dùng một bộ ghi cho `train_base.arff` và `test_base.arff`. Ma trận đầu vào của CatBoost lấy đúng các cột số đã dùng để ghi hai file này. Khi dự đoán với Weka, ghi `?` ở cột `class` vì chưa có nhãn thật. Các mục còn lại trong header giữ cùng tên, thứ tự, kiểu và danh sách lớp với lúc huấn luyện.

### 5.3. Gọi J48 của Weka từ Python

Đặt phần này trong `models.py`. Dùng cùng `Loader` để đọc hai file, đặt lớp là cột cuối và huấn luyện bằng file train. Lấy phân bố xác suất bằng `distribution_for_instance`. Với thứ tự lớp `{NORMAL,RISK}`, phần tử ở chỉ số `1` tương ứng với `RISK`. Kiểm tra header trước khi lấy phần tử đó. [Cách gọi bộ phân loại và đọc phân bố xác suất](https://fracpete.github.io/python-weka-wrapper3/examples.html#build-classifier-on-dataset-output-predictions)

```python
from weka.classifiers import Classifier
from weka.core.converters import Loader

loader = Loader(classname="weka.core.converters.ArffLoader")
train_data = loader.load_file(str(train_arff_path), class_index="last")
test_data = loader.load_file(str(test_arff_path), class_index="last")
j48 = Classifier(classname="weka.classifiers.trees.J48")
if not train_data.equal_headers(test_data):
    raise ValueError("Header ARFF train/test không tương thích")
j48.build_classifier(train_data)
risk_scores = []
for row in test_data:
    row.set_missing(row.class_index)
    risk_scores.append(float(j48.distribution_for_instance(row)[1]))
```

`train_arff_path` và `test_arff_path` là đường dẫn do vòng lặp fold truyền vào. JVM phải đang chạy. Giữ nhãn thật trong Python trước khi đánh dấu lớp thiếu ở instance để chấm. Xác nhận rõ thứ tự `{NORMAL,RISK}` trước khi chọn cột 1. Giữ mặc định J48 trong thí nghiệm chính và ghi tùy chọn vào `run_info.json`.

**Hoàn thành Bước 2 khi** một fold sinh được cặp ARFF, Weka đọc cả hai file, và số xác suất J48 trả về bằng đúng số dòng trong test.

## 6. Cài PrefixSpan cho chuỗi điểm sao

### 6.1. Mã hóa và kiểm tra định nghĩa mẫu

Tạo chuỗi một ký hiệu mỗi đánh giá bằng `L` cho 1–2 sao, `M` cho 3 sao và `H` cho 4–5 sao. `DEMO-A` trở thành `HHHHM HHLHL` khi thêm một khoảng trắng để dễ nhìn, hay `HHHHMHHLHL` trong chương trình.

Mẫu `H → L → L` khớp `DEMO-A` ở vị trí 7, 8 và 10. Mẫu chuỗi là **chuỗi con có thứ tự**, nên có thể bỏ qua đánh giá ở giữa. Độ phổ biến tính theo số sản phẩm chứa mẫu. Một sản phẩm chứa cùng mẫu nhiều lần chỉ đóng góp 1. [Bài báo PrefixSpan](https://www.cs.sfu.ca/~jpei/publications/spg.pdf)

### 6.2. Viết bộ khai phá bằng hậu tố

Mỗi phần tử trong tập chiếu gồm một chuỗi và chỉ số bắt đầu xét phần còn lại. Khi thử nối một ký hiệu, tìm lần xuất hiện sớm nhất của ký hiệu đó trong đoạn còn lại. Chuỗi nào tìm thấy thì chuyển sang tập chiếu mới, với vị trí bắt đầu ngay sau ký hiệu vừa khớp. Cách dùng lần khớp sớm nhất áp dụng cho chuỗi một ký hiệu mỗi sự kiện và cho phép khoảng cách tùy ý, vì vị trí sớm hơn để lại phần hậu tố dài hơn cho các lần mở rộng tiếp theo.

Trong `prefixspan.py`, có thể bắt đầu bằng đoạn sau. Ngưỡng trong thí nghiệm là **5% số sản phẩm của fold huấn luyện**. Giữ mẫu độ dài 2–3. Độ dài 1 vẫn được xét để mở rộng tiền tố. Với ba ký hiệu, có tối đa 36 mẫu độ dài 2–3.

```python
from decimal import Decimal
from math import ceil


def mine_patterns(sequences, min_support=0.05):
    if not sequences:
        raise ValueError("Cần ít nhất một chuỗi huấn luyện")
    min_count = ceil(Decimal(str(min_support)) * len(sequences))
    selected = {}

    def extend(prefix, projected):
        for symbol in "LMH":
            next_projected = []
            for sequence, start in projected:
                position = sequence.find(symbol, start)
                if position != -1:
                    next_projected.append((sequence, position + 1))

            support_count = len(next_projected)
            if support_count < min_count:
                continue

            candidate = prefix + symbol
            if len(candidate) >= 2:
                selected[candidate] = support_count
            if len(candidate) < 3:
                extend(candidate, next_projected)

    extend("", [(sequence, 0) for sequence in sequences])
    return sorted(selected.items(), key=lambda entry: (len(entry[0]), entry[0]))


def contains_pattern(sequence, pattern):
    start = 0
    for symbol in pattern:
        position = sequence.find(symbol, start)
        if position == -1:
            return False
        start = position + 1
    return True
```

Duy trì đúng một chuỗi cho mỗi sản phẩm. Nếu hai sản phẩm khác nhau có lịch sử giống hệt, giữ cả hai chuỗi. Chúng là hai đơn vị quan sát khác nhau và mỗi đơn vị được tính vào support.

### 6.3. Biến danh sách mẫu thành cột

1. Sau khi khai phá, ghi `patterns.json` theo đúng thứ tự bộ khai phá trả về. Mỗi mục chứa `pattern`, `feature_name`, `support_count` và `support_ratio`. Ví dụ, `HLL` sinh tên cột `pattern_H_L_L`.
2. Với mỗi sản phẩm, duyệt danh sách mẫu đã lưu. Tạo giá trị `1` nếu `contains_pattern` trả về `True`, ngược lại là `0`. Nối các giá trị vào sau sáu đặc trưng cơ sở.
3. Áp dụng cùng danh sách và thứ tự cho train lẫn test của fold. Nếu không có mẫu qua ngưỡng, C dùng cùng các cột như B ở fold đó. Ghi số mẫu bằng 0 vào log và tiếp tục.
4. Xuất thêm `train_sequence.arff` và `test_sequence.arff` cho fold 1 để dễ đối chiếu. Hai mô hình boosting lấy các cột từ cùng ma trận số tương ứng.

Thử bằng tay với `HMLL`, `LHL`, `HHM`. Số sản phẩm chứa `HL` phải bằng 2. Số sản phẩm chứa `HLL` phải bằng 1. Với ngưỡng 50%, `HL` được giữ và `HLL` bị loại. Kiểm tra thêm `contains_pattern("HLHL", "HLL")` cho `True` và `contains_pattern("HLM", "LL")` cho `False`.

**Hoàn thành phần chuỗi khi** các phép thử trên cho kết quả đúng và cùng một tệp `patterns.json` có thể dựng lại chính xác các cột đã tạo trong lần chạy trước.

## 7. Huấn luyện CatBoost và XGBoost

### 7.1. Chốt các tham số khởi đầu

Trong `config.json`, lưu luật gán nhãn, tham số chuỗi, seed chia fold và cấu hình huấn luyện. Đổi `timestamp_field` nếu kết quả đọc tệp nguồn cho thấy cần dùng `sort_timestamp`. Các số dưới đây là điểm xuất phát để chạy thí nghiệm, cần đánh giá trên dữ liệu thật.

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
  "prefixspan": {
    "min_support": 0.05,
    "min_length": 2,
    "max_length": 3
  },
  "catboost": {
    "iterations": 300,
    "depth": 4,
    "learning_rate": 0.05,
    "loss_function": "Logloss",
    "task_type": "CPU",
    "thread_count": 2,
    "random_seed": 42,
    "allow_writing_files": false,
    "verbose": false
  },
  "xgboost": {
    "n_estimators": 300,
    "max_depth": 4,
    "learning_rate": 0.05,
    "objective": "binary:logistic",
    "eval_metric": "logloss",
    "tree_method": "hist",
    "device": "cpu",
    "n_jobs": 2,
    "random_state": 42
  }
}
```

Phiên bản project cố định quy tắc 10/5/2, 10 fold và độ dài mẫu 2–3. Chương trình từ chối cấu hình đổi các ràng buộc này cho đến khi hợp đồng dữ liệu và đặc trưng được cập nhật đồng bộ. Ngưỡng hỗ trợ, seed, kích thước lô, trường và đơn vị thời gian, heap và thiết lập mô hình được đọc từ cấu hình. Cửa sổ UTC mặc định bao gồm cả fixture.

`iterations` hoặc `n_estimators` đặt số lượt thêm cây. `depth` hoặc `max_depth` giới hạn độ sâu theo cách mỗi thư viện xây cây. `learning_rate` kiểm soát mức đóng góp của mỗi cây. Trong mỗi họ, dùng cùng thiết lập trên hai bộ đặc trưng. Các giá trị là mốc khởi đầu. Dùng `thread_count=2` cho CatBoost khi huấn luyện lẫn khi gọi dự đoán, và `n_jobs=2` cho XGBoost. [Tham số CatBoost](https://catboost.ai/docs/en/references/training-parameters/common) · [Tham số XGBoost](https://xgboost.readthedocs.io/en/stable/parameter.html)

### 7.2. Tạo ma trận đầu vào và dự đoán

1. Ánh xạ `NORMAL → 0`, `RISK → 1` cho `y_train` và `y_test`. Dùng mảng NumPy số cho các đặc trưng. Kiểm tra không có mã sản phẩm, cửa sổ tương lai hay nhãn trong `X`.
2. Với mỗi họ boosting, tạo đối tượng mới cho mỗi cấu hình ở mỗi fold. Bản cơ sở có 6 cột. Bản chuỗi có `6 + số mẫu` cột. Hai bản chuỗi dùng chung ma trận mở rộng trong cùng fold.
3. Gọi `fit(X_train, y_train)`. Dùng `predict_proba` để lấy xác suất. Tìm vị trí nhãn `1` từ `classes_` trước khi chọn cột.

```python
from catboost import CatBoostClassifier

model = CatBoostClassifier(**config["catboost"])
model.fit(X_train, y_train)
risk_index = list(model.classes_).index(1)
risk_scores = model.predict_proba(X_test, thread_count=config["catboost"]["thread_count"])[:, risk_index]
```

Với XGBoost, dùng `XGBClassifier(**config["xgboost"])`, gọi `fit` và lấy cột lớp 1 từ `classes_`. Dùng cùng quy tắc `RISK` khi `p_risk >= 0.5` trong đánh giá và dự đoán. Cấu hình chính giữ trọng số lớp mặc định. Nếu tinh chỉnh, dùng validation **bên trong** phần train. Học lại từ điển mẫu từ inner train trước khi chấm inner validation, rồi học lại từ điển từ toàn bộ outer train khi refit. Outer test chỉ dùng để chấm lượt cuối. [CatBoostClassifier.fit](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_fit)

## 8. Chạy 10 fold và xuất kết quả

### 8.1. Sinh một bảng chia fold cho tất cả mô hình

Đọc `products.csv.gz`, kiểm tra `parent_asin` duy nhất và sắp theo mã tăng dần. Tạo `y` với `RISK=1`. Dùng `StratifiedKFold(n_splits=10, shuffle=True, random_state=42)` một lần để phân bổ sản phẩm. Lưu `folds.csv` có `parent_asin,fold_id,label` với `fold_id` từ 1 đến 10. [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)

Trước khi huấn luyện, in bảng số mẫu mỗi lớp trong mỗi fold. Kiểm tra giao mã train/test rỗng và mỗi mã xuất hiện đúng một lần ở test qua 10 lượt. Tất cả cấu hình dùng đúng các chỉ số hàng của cùng lượt.

### 8.2. Thực hiện các thao tác trong từng lượt

1. Lấy chín phần train và một phần test. Tạo thư mục `fold_01` cho lượt 1, tương tự đến `fold_10`.
2. Tạo ma trận sáu đặc trưng và cặp ARFF cơ sở. Dùng thứ tự dòng đó để giữ ánh xạ từ dự đoán về mã sản phẩm.
3. Huấn luyện rồi dự đoán bằng J48. Lưu điểm `RISK` và thời gian.
4. Huấn luyện và chấm điểm CatBoost, XGBoost trên sáu đặc trưng.
5. Mã hóa điểm sao lịch sử. Khai phá mẫu **chỉ từ chuỗi của train** một lần và ghi `patterns.json`. Dùng cùng danh sách để sinh hai ma trận mở rộng. Xuất ARFF mở rộng khi cần kiểm tra.
6. Huấn luyện và chấm điểm CatBoost, XGBoost trên đầu vào mở rộng. Lưu dự đoán, chỉ số, thời gian và chênh lệch theo fold. Tạo lại mô hình và từ điển ở lượt kế tiếp.

Để kiểm tra quy tắc ở bước 5, tạo một bộ nhỏ trong đó `LLL` chỉ xuất hiện ở tập test. Sau khai phá, xác nhận `LLL` vắng trong `patterns.json` dù chương trình nhìn thấy chuỗi test lúc tạo cột.

### 8.3. Ghi đúng nội dung từng tệp

| Tệp | Nội dung |
|---|---|
| `folds.csv` | Mã sản phẩm, fold kiểm thử và nhãn. |
| `fold_01/train_base.arff`, `fold_01/test_base.arff` | Hai phần với sáu đặc trưng cơ sở và nhãn. Các fold sau có cặp tệp tương ứng. |
| `fold_01/train_products.csv.gz`, `fold_01/test_products.csv.gz` | Cặp bảng có lịch sử và nhãn để chạy lại lượt 1 từ hai đường dẫn. |
| `fold_01/train_sequence.arff`, `fold_01/test_sequence.arff` | Hai phần cùng các cột mẫu chuỗi của fold 1. |
| `fold_01/patterns.json` | Danh sách mẫu học từ train của fold 1 cùng số mẫu chứa và tỷ lệ support. |
| `predictions.csv` | `fold_id,parent_asin,model,y_true,y_pred,p_risk`. Dùng mã 0/1 nhất quán cho `y_true` và `y_pred`. |
| `metrics_by_fold.csv` | Một dòng mỗi mô hình mỗi fold. Lưu chỉ số, số mẫu, số cột và thời gian theo phần việc. |
| `stage_times_by_fold.csv`, `paired_deltas.csv` | Thời gian công đoạn dùng chung và chênh lệch chỉ số theo các cặp mô hình. |
| `summary.csv` | Một dòng mỗi mô hình, gồm trung bình và độ lệch chuẩn qua 10 fold cho từng chỉ số. |
| `run_info.json` | Config thực tế, phiên bản Python và thư viện, seed, máy chạy, số luồng và mã băm dữ liệu đầu vào. |

Nếu có `N` sản phẩm, lần chạy đủ năm cấu hình và 10 fold có `5 × N` dòng `predictions.csv`, 50 dòng `metrics_by_fold.csv` và 5 dòng `summary.csv`. Tính ngoài header. Khi chạy tập con, dùng số cấu hình và tổng kích thước test của các fold đã chạy để đối chiếu.

### 8.4. Tính từng chỉ số từ cùng bảng dự đoán

| Chỉ số | Cách tính trong Python |
|---|---|
| **Average Precision của `RISK`** | `average_precision_score(y_true, p_risk)`. Tính từ điểm dự đoán trước khi áp ngưỡng. |
| **Macro-F1** | `f1_score(y_true, y_pred, labels=[0, 1], average="macro", zero_division=0)`. |
| **Precision, Recall của `RISK`** | Dùng `precision_score` và `recall_score` với `pos_label=1, zero_division=0`. |
| **Ma trận nhầm lẫn** | `confusion_matrix(y_true, y_pred, labels=[0, 1])`. Thứ tự là `[[TN, FP], [FN, TP]]`. |
| **Accuracy** | `accuracy_score(y_true, y_pred)`. Dùng thêm để trình bày tổng quan. |

Ghi `ap_risk` theo `average_precision_score` cho tất cả cấu hình và gọi là **Average Precision** trong báo cáo. Chỉ số được tính từ điểm trước ngưỡng. [Tài liệu Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

Ví dụ, có `TP=30`, `FP=20`, `FN=10`, `TN=90`. Precision của `RISK` là `30 / 50 = 0,60`. Recall là `30 / 40 = 0,75`. Có 10 ca rủi ro bị bỏ sót và 20 cảnh báo nhầm. Cộng từng ô ma trận qua 10 fold để báo cáo tổng số ca. Tính trung bình và độ lệch chuẩn mẫu của AP, Macro-F1 và các chỉ số còn lại từ 10 giá trị theo fold.

### 8.5. Đo thời gian nhất quán

Dùng `time.perf_counter()` và đổi chênh lệch sang mili giây. Đo trên cùng máy và cùng tập dữ liệu. Ghi số luồng thực tế, Weka dự đoán theo dòng, hai mô hình boosting dự đoán theo lô. Với CatBoost, truyền số luồng vào `predict_proba` vì lời gọi có mặc định riêng. Bên cạnh tốc độ theo lô, dùng bộ đầu vào chung để đo độ trễ một sản phẩm nếu đánh giá demo tương tác.

- `mine_ms` đo thời gian tìm mẫu chỉ trên train.
- `transform_train_ms` và `transform_test_ms` đo thời gian sinh các cột mẫu.
- `fit_ms` đo từ ngay trước đến ngay sau `build_classifier` hoặc `fit`.
- `predict_ms` đo thời gian gọi bộ phân loại để lấy toàn bộ điểm của test.
- `predict_ms_per_product` bằng `predict_ms / n_test`. Với mỗi cấu hình chuỗi, báo thêm `(transform_test_ms + predict_ms) / n_test`. Hai cấu hình dùng lại cùng từ điển và ma trận. Khi tổng hợp thời gian chạy cả pipeline, cộng các công đoạn dùng chung đúng một lần.

Việc nạp JVM, ghi ARFF và ghi kết quả diễn ra ngoài các khoảng đo trên. Nếu muốn báo thời gian toàn quy trình, đo riêng từ lúc chạy lệnh đến lúc hoàn tất và ghi rõ các công đoạn bao gồm trong số đo đó.

**Hoàn thành Bước 4 khi** đủ 10 fold, số dòng khớp, mọi mô hình dự đoán cùng danh sách mã sản phẩm mỗi fold, và có thể tính lại bảng tổng hợp chỉ từ các tệp kết quả.

## 9. Huấn luyện bản cuối và nạp lại để dự đoán

### 9.1. Tạo năm tệp mô hình

Sau khi đã chốt kết quả 10 fold, triển khai lệnh `train` để huấn luyện lại trên **toàn bộ tập có nhãn**. Lệnh này tạo mô hình để nộp và demo. Các chỉ số trong báo cáo lấy từ lần chạy `evaluate`.

1. J48 đọc một ARFF gồm sáu đặc trưng và nhãn của toàn bộ tập. Sau `build_classifier`, gọi `j48.serialize(str(path), header=train_data)` để xuất `DECISIONTREE.model`.
2. CatBoost cơ sở huấn luyện trên sáu cột của toàn bộ tập. Gọi `save_model(str(path), format="cbm")` để xuất `CATBOOST.cbm`.
3. XGBoost cơ sở huấn luyện trên cùng sáu cột và lưu bằng `save_model("XGBOOST.ubj")`.
4. Chạy PrefixSpan trên toàn bộ lịch sử dùng huấn luyện bản cuối. Lưu `patterns_final.json`, tạo ma trận mở rộng theo đúng thứ tự này và dùng cho `CATBOOST_PREFIXSPAN.cbm` và `XGBOOST_PREFIXSPAN.ubj`.
5. Ghi `model_metadata.json` với bảng ánh xạ tên mô hình sang tệp, thứ tự cột và nhãn, ngưỡng, cách mã hóa `L/M/H`, phiên bản môi trường, nguồn dữ liệu, tệp mẫu và SHA-256 của các thành phần. Thử mở và dự đoán từ thư mục mô hình mới trước khi bàn giao.

Tệp `.model` của Weka chứa mô hình đã tuần tự hóa. `.cbm` là định dạng nhị phân CatBoost và `.ubj` là UBJSON của XGBoost. [Lưu và đọc mô hình Weka](https://fracpete.github.io/python-weka-wrapper3/examples.html#serialization) · [CatBoost save_model](https://catboost.ai/docs/en/concepts/python-reference_catboost_save_model) · [XGBoost Model IO](https://xgboost.readthedocs.io/en/latest/tutorials/saving_model.html)

### 9.2. Tạo đầu vào cụ thể cho lệnh `predict`

Đặt nội dung sau vào `data/demo_history.json`. Timestamp cách nhau một ngày, nên `span_days` mong đợi bằng `9.0`.

```json
{
  "parent_asin": "DEMO-A",
  "history_ratings": [5, 5, 4, 5, 3, 5, 4, 2, 5, 1],
  "history_timestamps_ms": [
    1700000000000, 1700086400000, 1700172800000, 1700259200000,
    1700345600000, 1700432000000, 1700518400000, 1700604800000,
    1700691200000, 1700777600000
  ]
}
```

1. Đọc JSON và kiểm tra có đúng 10 điểm sao cùng 10 dấu thời gian tăng dần. Bắt lỗi bằng thông báo cụ thể, chẳng hạn `Cần đúng 10 dấu thời gian, nhận được 9`.
2. Gọi lại `base_features` và kiểm tra thứ tự cột theo `model_metadata.json`. Với hai cấu hình có chuỗi, đọc `patterns_final.json` và nối đúng các cột mẫu.
3. Với `j48`, dùng `Classifier.deserialize` và đọc ARFF một dòng có cột nhãn `?`. Dùng `CatBoostClassifier().load_model` hoặc `XGBClassifier().load_model` cho bản tương ứng rồi lấy cột lớp 1 từ `predict_proba` trên ma trận một dòng. [Đọc lại mô hình Weka](https://fracpete.github.io/python-weka-wrapper3/examples.html#serialization) · [CatBoost load_model](https://catboost.ai/docs/en/concepts/python-reference_catboost_load_model)
4. In JSON gồm `parent_asin`, `model`, `p_risk`, `threshold`, `predicted_label`. `p_risk` phải nằm từ 0 đến 1. Áp cùng ngưỡng 0,5 đã dùng trong đánh giá.
5. So sánh xác suất trước khi lưu với xác suất của tiến trình mới. Thử đủ năm mô hình, sai số số thực nhỏ, và tệp đầu vào thiếu điểm sao. Chạy lại sau khi di chuyển cả thư mục mô hình để kiểm tra tính di động.

`DEMO-A` có nhãn minh họa `RISK` theo cửa sổ tương lai đã đặt ở Mục 1. Chương trình có thể dự đoán `RISK` hoặc `NORMAL` tùy mô hình đã học. Phép thử nạp tệp kiểm tra tính nhất quán của chương trình. Kết quả dự đoán đúng hay sai được đánh giá trên 10 fold.

## 10. Thiết kế lệnh chạy và thực hiện theo thứ tự

Trong `main.py`, dùng `argparse` để khai báo năm lệnh con. Mỗi lệnh xác thực đầu vào và trả mã lỗi khác 0 khi thất bại. `predict` in JSON kết quả ra stdout và đưa thông báo chẩn đoán ra stderr. Các lệnh minh họa từ thư mục `code` trong PowerShell, riêng Mục 10.5 cố ý chạy từ bên ngoài.

### 10.1. Chuẩn bị dữ liệu

Kiểm tra dữ liệu giả lập trước. Hai lệnh sau tạo tệp nguồn nhỏ và chạy cùng bộ xử lý sẽ dùng cho `Appliances`.

```powershell
& .\.venv\Scripts\python.exe make_fixture.py
& .\.venv\Scripts\python.exe main.py prepare --raw .\data\fixtures\reviews.jsonl --out .\data\fixtures\prepared
```

Đối chiếu số đếm với Mục 4.4, rồi chuẩn bị dữ liệu thật.

```powershell
& .\.venv\Scripts\python.exe main.py prepare --raw .\data\raw\Appliances.jsonl.gz --out .\data\prepared
```

Dùng `config.json` ở thư mục `code`, hoặc truyền `--config` cho bản đã kiểm tra tên trường, đơn vị và phạm vi UTC. Dùng `--source-url` ghi nguồn thực tế cho lần chạy dữ liệu thật. Kiểm tra `products.csv.gz`, `data_profile.json` và hai biểu đồ. Đổi `--raw` nếu dùng bản `.jsonl`.

### 10.2. Chạy thử một fold rồi chạy đủ 10 fold

```powershell
& .\.venv\Scripts\python.exe main.py evaluate --products .\data\prepared\products.csv.gz --out .\runs\smoke --fold 1
& .\.venv\Scripts\python.exe main.py evaluate --products .\data\prepared\products.csv.gz --out .\runs\experiment_01
```

Lệnh `--fold 1` vẫn chia thành 10 phần và chỉ thực thi lượt 1. Kiểm tra train và test có đúng cột, năm cấu hình đủ điểm dự đoán và `patterns.json` có các mẫu đúng. Chạy đủ thì đối soát 50 dòng chỉ số và `5 × N` dự đoán.

### 10.3. Xuất mô hình và chạy thử dự đoán

```powershell
& .\.venv\Scripts\python.exe main.py train --products .\data\prepared\products.csv.gz --out .\models
& .\.venv\Scripts\python.exe main.py predict --model j48 --model-dir .\models --input .\data\demo_history.json
& .\.venv\Scripts\python.exe main.py predict --model catboost --model-dir .\models --input .\data\demo_history.json
& .\.venv\Scripts\python.exe main.py predict --model catboost_prefixspan --model-dir .\models --input .\data\demo_history.json
& .\.venv\Scripts\python.exe main.py predict --model xgboost --model-dir .\models --input .\data\demo_history.json
& .\.venv\Scripts\python.exe main.py predict --model xgboost_prefixspan --model-dir .\models --input .\data\demo_history.json
```

Mỗi lệnh `predict` là một tiến trình mới. Mô hình phải được nạp từ `models`, cùng metadata và danh sách mẫu cần thiết. Đóng cửa sổ dùng khi huấn luyện và chạy lại các lệnh từ cửa sổ PowerShell mới để kiểm tra bản nộp hoạt động độc lập.

### 10.4. Chẩn đoán các lỗi thường gặp

| Dấu hiệu | Việc kiểm tra đầu tiên |
|---|---|
| Đọc file nguồn lỗi ngay dòng đầu | Kiểm tra file đã tải đúng định dạng, có phải trang báo lỗi hoặc tệp tải dở. Đối chiếu tên trường và đơn vị thời gian. |
| Ít sản phẩm hoặc gần như mọi dòng có timestamp sai | In vài dòng thô, xác nhận trường `timestamp` hay `sort_timestamp` và kiểm tra cấu hình giây hoặc mili giây. |
| Weka không thấy `weka` hoặc JVM | Xác nhận đang dùng `.venv`, chạy `pip show`, `java -version` và kiểm tra kiến trúc. Dùng phép thử ở Mục 2 trước khi xem lỗi mô hình. |
| Weka báo train và test không tương thích | So từng dòng `@ATTRIBUTE`, kiểu, thứ tự cột và thứ tự `{NORMAL,RISK}`. Xuất hai file từ cùng hàm. |
| CatBoost thấy nhãn train chỉ có một lớp | In số mẫu mỗi lớp theo fold, kiểm tra ánh xạ `RISK=1`, quy tắc lọc và tập train lấy đúng chín fold. |
| Cấu hình chuỗi báo thiếu cột | Kiểm tra `patterns_final.json`, hash và đúng thứ tự theo metadata của tệp mô hình. |
| Accuracy cao nhưng Recall của `RISK` gần 0 | Xem ma trận nhầm lẫn và tỷ lệ `RISK`. Nếu triển khai chỉnh ngưỡng hoặc trọng số, dùng validation trong phần train. |

### 10.5. Chạy với hai tệp train và test

Cặp tệp do một fold xuất có thể dùng để tái chạy chính lượt đó bằng chế độ `evaluate-split`. Cặp `train_products.csv.gz` và `test_products.csv.gz` chứa lịch sử và nhãn cho cả năm cấu hình. Cặp ARFF cơ sở chỉ dùng J48. Chế độ này chấm đúng cặp cung cấp. Báo cáo chính dùng kết quả của `evaluate` đủ 10 fold.

Từ thư mục gốc project, dùng hai lệnh sau sau khi đã xuất fold 1. Đối số người dùng được giải theo thư mục làm việc hiện tại. `config.json` mặc định đi cùng `main.py`. `run.cmd` chỉ tìm trình Python và script theo vị trí của chính nó.

```powershell
$foldPath = '.\code\runs\experiment_01\fold_01'
& '.\code\run.cmd' evaluate-split --input-format products --train "$foldPath\train_products.csv.gz" --test "$foldPath\test_products.csv.gz" --out '.\code\runs\split-relative'
$absoluteFold = (Resolve-Path -LiteralPath $foldPath).Path
& '.\code\run.cmd' evaluate-split --input-format products --train (Join-Path $absoluteFold 'train_products.csv.gz') --test (Join-Path $absoluteFold 'test_products.csv.gz') --out '.\code\runs\split-absolute'
& '.\code\run.cmd' evaluate-split --input-format arff --train (Join-Path $absoluteFold 'train_base.arff') --test (Join-Path $absoluteFold 'test_base.arff') --out '.\code\runs\split-weka'
```

Nghiệm thu bằng **chính một cặp bảng sản phẩm** ở lần gọi đường dẫn tương đối và tuyệt đối để kiểm tra AP và dự đoán khớp. Thử thêm cặp ARFF để kiểm tra chế độ J48. Đặt một bản sao train/test bên ngoài `code/` có khoảng trắng trong đường dẫn, và kiểm tra lỗi khi hai tệp trùng hoặc có trùng mã sản phẩm.

## 11. Viết báo cáo và chuẩn bị demo

### 11.1. Điền từng phần của báo cáo

| Phần | Nội dung cần điền từ chương trình |
|---|---|
| Mở đầu | Mục tiêu, một mẫu là gì, thời điểm dự báo và giả thuyết về mẫu chuỗi. |
| Dữ liệu và tiền xử lý | Link dữ liệu, quy tắc 10/5/2, bảng đối soát từ dữ liệu thô đến số sản phẩm, hai biểu đồ và một ví dụ tạo nhãn. |
| Phương pháp | Sáu đặc trưng, ví dụ ARFF, J48 gọi từ Python, cấu hình CatBoost và XGBoost, thuật toán và support PrefixSpan. |
| Thiết kế đánh giá | Cùng 10 fold phân tầng theo sản phẩm, seed, cách khai phá chỉ từ train và định nghĩa từng chỉ số. |
| Kết quả | Trung bình và độ lệch chuẩn, Accuracy, Precision, Recall, Macro-F1, AP, ma trận nhầm lẫn và thời gian. So từng họ boosting có và không có PrefixSpan, so hai họ cùng đầu vào và so với J48. |
| Thảo luận | Một ca cảnh báo đúng, một ca bỏ sót hoặc cảnh báo nhầm, số lỗi giảm hoặc tăng, và chi phí xử lý chuỗi. |
| Kết luận và tài liệu tham khảo | Trả lời giả thuyết bằng kết quả thật, nêu phạm vi `Appliances` và điều kiện đủ lịch sử. Dẫn nguồn dữ liệu, Weka, CatBoost, XGBoost và PrefixSpan. |

Dùng bảng kết quả mẫu này khi viết báo cáo. Điền số từ `summary.csv`. Thêm các cột đo thời gian theo Mục 8 nếu cần.

| Cấu hình | AP của `RISK` | Accuracy | Macro-F1 | Precision của `RISK` | Recall của `RISK` | Huấn luyện ms | Dự đoán ms mỗi sản phẩm |
|---|---:|---:|---:|---:|---:|---:|---:|
| J48 |  |  |  |  |  |  |  |
| CatBoost |  |  |  |  |  |  |  |
| CatBoost + PrefixSpan |  |  |  |  |  |  |  |
| XGBoost |  |  |  |  |  |  |  |
| XGBoost + PrefixSpan |  |  |  |  |  |  |  |

Nếu PrefixSpan tăng Recall nhưng giảm Precision, ghi cụ thể số ca bỏ sót giảm và số cảnh báo nhầm tăng. Nếu hai cấu hình gần nhau, nêu chênh lệch theo từng fold và chi phí bổ sung. Việc chia fold theo sản phẩm cho biết kết quả trên sản phẩm được giữ lại trong cùng danh mục. Muốn kết luận về một giai đoạn tương lai, nhóm cần thêm phép đánh giá tách theo thời gian.

### 11.2. Chuẩn bị trình bày

1. Mở đầu bằng `DEMO-A` và yêu cầu người nghe chỉ nhìn 10 đánh giá đầu. Cho thấy nhãn thật được gán từ năm đánh giá sau.
2. Minh họa nhóm mã hóa `H/M/L`, chỉ ra `HLL` ở vị trí 7, 8 và 10 và giải thích một cột 0/1 được tạo thế nào.
3. Mở một thư mục fold, chỉ ra hai file ARFF cơ sở và `patterns.json` được tạo từ train của fold đó.
4. Trình bày bảng kết quả thật. So với J48, so hai họ boosting trên cùng đầu vào và giải thích đóng góp của PrefixSpan cùng chi phí.
5. Chạy lại `predict` bằng mô hình nhị phân đã xuất. Chuẩn bị một ảnh hoặc đoạn log của lần chạy thành công để đưa vào báo cáo.

## 12. Phân công và kiểm tra bản nộp

### 12.1. Lịch thực hiện theo đầu ra

| Buổi | Việc thực hiện | Điều kiện chuyển tiếp |
|---|---|---|
| 1 | Chuẩn bị môi trường, chạy thử Weka và đọc vài dòng dữ liệu | J48 chạy từ Python, xác định được trường và đơn vị thời gian. |
| 2 | Làm sạch, loại trùng và gán nhãn trên dữ liệu giả lập | Các trường hợp 14/15 lượt, trùng và ngưỡng 1/2 điểm thấp cho kết quả đúng. |
| 3 | Chuẩn bị `Appliances` và làm biểu đồ | Đẳng thức đối soát đúng và thấy đủ mẫu cho 10 fold. |
| 4 | Viết đặc trưng, ARFF, J48, CatBoost và XGBoost cơ sở | Ba bộ phân loại cơ sở đọc cùng một tập nhỏ, xác suất truy về đúng sản phẩm. |
| 5 | Cài PrefixSpan và chạy thử một fold | Đếm support đúng, mẫu chỉ có ở test vắng trong danh sách mẫu. |
| 6 | Chạy đủ 10 fold và phân tích lỗi | Có 50 dòng chỉ số, bảng tổng hợp và thời gian từng công đoạn. |
| 7 | Lưu, nạp lại, viết báo cáo và chuẩn bị demo | Cả năm mô hình nạp lại được, báo cáo từ kết quả đã lưu. |
| 8 | Chạy lại từ thư mục nộp và rà soát | Một thành viên có thể cài và chạy chỉ với README. |

Phân theo ba phần việc nếu nhóm có ba người. Người phụ trách dữ liệu bàn giao `products.csv.gz`, quy tắc lọc và thống kê. Người phụ trách phương pháp bàn giao J48, CatBoost, PrefixSpan và phép kiểm tra lưu mô hình. Người phụ trách đánh giá bàn giao 10 fold, bảng dự đoán, chỉ số và phần tích hợp. Nếu số thành viên khác, giữ các đầu ra này và chia lại theo người. Mỗi phần nên được một thành viên khác chạy lại.

### 12.2. Cấu trúc gói nộp

```text
yourMemberIDs_Names/
├── report.pdf
└── code/
    ├── main.py và các mô-đun Python
    ├── run.cmd, README.md, requirements.txt, config.json
    ├── data/
    │   ├── demo_history.json
    │   └── prepared/
    │       ├── products.csv.gz
    │       ├── data_profile.json và biểu đồ
    │       └── source_manifest.json
    ├── models/
    │   ├── DECISIONTREE.model
    │   ├── CATBOOST.cbm
    │   ├── CATBOOST_PREFIXSPAN.cbm
    │   ├── XGBOOST.ubj
    │   ├── XGBOOST_PREFIXSPAN.ubj
    │   ├── patterns_final.json
    │   └── model_metadata.json
    └── runs/experiment_01/
        ├── folds.csv
        ├── predictions.csv
        ├── metrics_by_fold.csv
        ├── summary.csv, run_info.json, stage_times_by_fold.csv, paired_deltas.csv
        └── fold_01/                  # Cặp bảng sản phẩm, ARFF và patterns.json
```

Kèm bảng có nhãn **đã thực sự dùng để chạy thí nghiệm**, cặp train/test mẫu, tệp nguồn hoặc manifest có link, SHA-256 và lệnh `prepare`. Giữ bản raw để tái lập và kèm trong ZIP nếu quy định hoặc dung lượng của lab cho phép. Nếu lab có quy định riêng, làm theo hướng dẫn của lab. README cần phiên bản môi trường đã thử và lệnh chạy cả năm chế độ. `run.cmd` chuyển tiếp đối số đến `main.py` và giữ nguyên thư mục làm việc của người gọi.

### 12.3. Danh sách rà soát theo thang điểm

- [ ] **Tiền xử lý 20 điểm.** Có chương trình đọc dữ liệu thô, thống kê làm sạch, cách gán nhãn và biểu đồ phân tích.
- [ ] **Weka 20 điểm.** Có ARFF và mã Python gọi trực tiếp J48 của Weka, kèm hướng dẫn chạy lại.
- [ ] **Thuật toán thứ hai 20 điểm.** Có CatBoost cơ sở và bằng chứng khai phá chuỗi. So CatBoost và XGBoost theo hai bộ đặc trưng.
- [ ] **Đánh giá và báo cáo 20 điểm.** Đủ 10 fold, có dự đoán và chỉ số để đối chiếu, có đo thời gian và đủ các phần của báo cáo.
- [ ] **Phối hợp và trình bày 20 điểm.** Ghi rõ đóng góp, có lần thử chạy chéo và trình bày được quy trình lẫn kết quả.
- [ ] **Tệp nộp.** Có `report.pdf`, chương trình chạy được, dữ liệu và tệp nhị phân đúng tên. Nạp lại mô hình bằng tiến trình mới. Đã chạy train/test riêng bằng đường dẫn tương đối và tuyệt đối từ ngoài thư mục code. [Đề bài](<Project Assignment.2026.pdf>)
