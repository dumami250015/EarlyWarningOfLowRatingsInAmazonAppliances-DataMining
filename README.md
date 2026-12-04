# Early Warning of Low Ratings in Amazon Appliances

Đồ án cuối kỳ **IT160IU – Data Mining**, học kỳ Fall 2026.

Dự án dự báo rủi ro một sản phẩm thuộc danh mục **Amazon Appliances** nhận ít nhất **hai đánh giá 1–2 sao trong năm lượt đánh giá tiếp theo**, tại thời điểm vừa quan sát đủ **mười đánh giá đầu tiên**. Đơn vị dự báo là sản phẩm cha (`parent_asin`), có thể bao gồm nhiều biến thể của cùng một sản phẩm.

Trên **17.868 sản phẩm** và cùng 10 fold kiểm thử, CatBoost đạt **0,5070 Average Precision (AP)** so với **0,3818** của Weka J48. CatBoost + PrefixSpan đạt **0,5074**, cao nhất trong thí nghiệm chính với cấu hình cố định. Mức tăng AP khi thêm PrefixSpan nhỏ so với biến động giữa các fold.

[Báo cáo PDF](report.pdf) · [Chạy nhanh](#chạy-nhanh-trên-windows) · [Kết quả](#kết-quả-thực-nghiệm) · [Hướng dẫn kỹ thuật](code/README.md)

## Bài toán và cách tạo mẫu

| Cửa sổ | Cách sử dụng |
| --- | --- |
| Đánh giá 1–10 | Tạo đặc trưng tại thời điểm dự báo sau lượt thứ 10. |
| Đánh giá 11–15 | Đếm số lượt 1–2 sao để xác định nhãn thực tế. Hai lượt trở lên cho nhãn `RISK`, còn lại cho nhãn `NORMAL`. |

Ví dụ, nếu năm lượt tiếp theo lần lượt là `[4, 2, 5, 1, 4]`, sản phẩm có hai lượt 1–2 sao và được gán nhãn `RISK`. Trong dữ liệu lịch sử, mỗi sản phẩm đủ điều kiện đóng góp một mẫu có nhãn.

## Dữ liệu

Dữ liệu gốc là danh mục Appliances của **Amazon Reviews 2023** do McAuley Lab công bố. Dự án cố định phiên bản nguồn và kiểm tra kích thước cùng SHA-256 khi tải. [Bài báo của bộ dữ liệu](https://arxiv.org/abs/2403.03952) · [Phiên bản nguồn và mã kiểm tra](code/data/prepared/source_manifest.json)

| Giai đoạn | Số lượng |
| --- | ---: |
| Dòng đánh giá trong JSONL gốc | 2.128.605 |
| Đánh giá hợp lệ sau khi bỏ bản ghi trùng | 2.105.948 |
| Sản phẩm cha có đánh giá hợp lệ | 94.319 |
| Sản phẩm bị loại vì có dưới 15 đánh giá hợp lệ | 76.439 |
| Sản phẩm bị loại vì timestamp làm thứ tự cửa sổ mẫu không xác định | 12 |
| Sản phẩm đủ điều kiện | 17.868 |
| Nhãn `NORMAL` | 14.502 (81,16%) |
| Nhãn `RISK` | 3.366 (18,84%) |

Tệp [`products.csv.gz`](code/data/prepared/products.csv.gz) đã có trong repository và đủ để chạy đánh giá, huấn luyện lại hoặc kiểm tra kết quả. Tệp JSONL gốc có kích thước 929.451.412 byte (khoảng 886,39 MiB), được tải riêng khi cần tái tạo bước tiền xử lý. Xem thêm [thống kê tiền xử lý](code/data/prepared/data_profile.json).

![Số lượng sản phẩm thuộc hai nhãn NORMAL và RISK](code/data/prepared/label_distribution.png)

## Phương pháp

1. **Tiền xử lý.** Đọc tuần tự JSONL, kiểm tra ID, số sao và timestamp, rồi dùng SQLite để bỏ bản ghi trùng. Nhóm dữ liệu theo `parent_asin`, sắp xếp theo thời gian và giữ các sản phẩm đủ số lượt với thứ tự xác định trong cửa sổ tạo mẫu.
2. **Tạo sáu đặc trưng cơ bản.** Tính số sao trung bình, tỷ lệ 1–2 sao, tỷ lệ 3 sao, tỷ lệ 4–5 sao, số sao tại lượt thứ 10 và số ngày từ lượt thứ nhất đến lượt thứ 10.
3. **Khai phá chuỗi bằng PrefixSpan.** Ánh xạ lượt 1–2 sao thành `L`, 3 sao thành `M`, 4–5 sao thành `H`. Giữ các chuỗi con có thứ tự dài 2–3 ký hiệu và xuất hiện ở ít nhất 5% số sản phẩm trong tập huấn luyện của fold. Các vị trí có thể cách nhau. Ví dụ, mẫu `H–L–L` có thể khớp các lượt 7, 8 và 10. Mỗi mẫu tạo một cột nhị phân. Tập kiểm thử dùng đúng danh sách mẫu đã học từ tập huấn luyện tương ứng.
4. **So sánh năm cấu hình.** Weka J48 là cây quyết định cơ sở, gọi từ Python qua JVM. CatBoost và XGBoost được chạy trên sáu đặc trưng cơ bản và trên sáu đặc trưng đó kết hợp với các cột PrefixSpan. Trong thí nghiệm chính, mỗi họ boosting giữ nguyên siêu tham số giữa hai cấu hình nhằm đo phần chênh lệch khi thêm đặc trưng chuỗi.
5. **Đánh giá trên cùng phân hoạch.** Chia 10 fold phân tầng theo nhãn ở cấp `parent_asin` với seed 42. Mỗi sản phẩm có đúng một dự báo ngoài tập huấn luyện cho từng cấu hình. Đánh giá 11–15 chỉ dùng để tạo nhãn, còn AP được tính từ điểm rủi ro trước khi áp ngưỡng.

## Kết quả thực nghiệm

### Thí nghiệm chính

AP trong bảng là trung bình ± độ lệch chuẩn qua 10 fold. Accuracy, Macro-F1, Precision và Recall dùng ngưỡng dự báo `RISK` là `0.5`. Precision và Recall được báo cáo cho lớp `RISK`. Mốc AP của cách xếp hạng đồng điểm xấp xỉ tỷ lệ `RISK` là **0,1884**.

| Mô hình | AP của RISK ↑ | Accuracy | Macro-F1 | Precision RISK | Recall RISK |
| --- | ---: | ---: | ---: | ---: | ---: |
| Weka J48 | 0,3818 ± 0,0351 | 83,40% | 0,6213 | 68,28% | 22,49% |
| CatBoost | 0,5070 ± 0,0323 | 83,47% | 0,6261 | 67,81% | 23,32% |
| CatBoost + PrefixSpan | **0,5074 ± 0,0321** | 83,61% | 0,6303 | 68,60% | 23,92% |
| XGBoost | 0,5041 ± 0,0325 | 83,36% | 0,6252 | 66,61% | 23,38% |
| XGBoost + PrefixSpan | 0,5049 ± 0,0333 | 83,61% | **0,6321** | 68,23% | **24,30%** |

CatBoost dùng sáu đặc trưng cơ bản đạt AP cao hơn J48 ở cả 10 fold. Khi thêm PrefixSpan, điểm AP tăng trung bình **0,0003** với CatBoost và **0,0008** với XGBoost, tính từ số liệu chưa làm tròn. CatBoost + PrefixSpan có AP cao nhất trong thí nghiệm chính nhưng ở ngưỡng `0.5` vẫn bỏ sót 2.561 trong số 3.366 trường hợp `RISK`. Nếu dùng điểm để phát cảnh báo, cần chọn ngưỡng trên dữ liệu phát triển dựa trên chi phí bỏ sót và cảnh báo sai. [Bảng kết quả](code/runs/experiment_01/summary.csv) · [Chênh lệch theo từng fold](code/runs/experiment_01/paired_deltas.csv)

### Thí nghiệm mở rộng

| Thí nghiệm | Thiết kế và kết quả |
| --- | --- |
| Tinh chỉnh lồng nhau | Giữ nguyên 10 fold ngoài. Mỗi họ boosting thử chín cấu hình trên ba fold trong, sau đó dùng cấu hình đã chọn cho cả phiên bản cơ bản và phiên bản dùng PrefixSpan. CatBoost đạt AP trung bình **0,5095**. [Kết quả](code/runs/experiment_tuned/summary.csv) |
| Kiểm thử theo thời gian | Dùng mốc **01/01/2021 UTC**. Tập huấn luyện gồm 11.430 sản phẩm đã quan sát đủ kết quả trước mốc. Tập kiểm thử gồm 4.861 sản phẩm đến lượt thứ mười từ mốc trở đi. Có 1.577 mẫu cắt qua mốc bị loại. CatBoost + PrefixSpan đạt AP **0,5538** trên tập kiểm thử có tỷ lệ `RISK` **23,68%**. [Phân hoạch](code/runs/calendar_2021/temporal_info.json) · [Kết quả](code/runs/calendar_2021/summary.csv) |
| So sánh mô hình chuỗi | Conv1D, MLP, CatBoost và XGBoost nhận thông tin lịch sử tương đương, gồm số sao theo vị trí, khoảng cách thời gian và sáu đặc trưng cơ bản. Conv1D đạt **0,5136 AP**, so với **0,5108** của CatBoost và **0,5103** của MLP trong nhóm so sánh cùng đầu vào. [Kết quả](code/runs/neural_comparison/summary.csv) |

### Phạm vi diễn giải

- Nhãn mô tả các lượt chấm sao về sau. Dữ liệu không xác nhận nguyên nhân của điểm thấp hay tình trạng hỏng hóc của sản phẩm.
- Tập có nhãn chỉ gồm sản phẩm đủ 15 đánh giá hợp lệ trong kỳ quan sát. Kết quả áp dụng cho quần thể đã lọc này.
- Cross-validation theo sản phẩm cho phép các giai đoạn lịch trùng nhau giữa tập huấn luyện và kiểm thử. Kiểm thử theo thời gian trả lời một câu hỏi riêng và có tỷ lệ `RISK` khác, nên cần đặt AP của mỗi thí nghiệm cạnh mốc tham chiếu tương ứng.

## Chạy nhanh trên Windows

### 1. Cài môi trường

Cần Git, **Python 3.11 64-bit** và **JDK 64-bit** cho Weka J48. Thí nghiệm chính dùng Python 3.11.0, Java 25.0.4.1 và Weka 3.9.7. Nếu trình chạy Weka không tìm thấy JVM, đặt `JAVA_HOME` trỏ tới thư mục cài JDK.

Mở PowerShell và chạy các lệnh dưới đây. Các lệnh ở phần sau tiếp tục từ thư mục `code`.

```powershell
git clone https://github.com/dumami250015/EarlyWarningOfLowRatingsInAmazonAppliances-DataMining.git
cd .\EarlyWarningOfLowRatingsInAmazonAppliances-DataMining\code
py -3.11 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install -r requirements.txt
& .\.venv\Scripts\python.exe -m pip check
& .\.venv\Scripts\python.exe smoke_weka.py
```

### 2. Dự báo bằng mô hình có sẵn

```powershell
.\run.cmd predict --model catboost_prefixspan --model-dir models --input data\demo_history.json
```

Tệp [đầu vào ví dụ](code/data/demo_history.json) chứa mã sản phẩm `parent_asin`, đúng mười số sao `history_ratings` và mười timestamp Unix tính bằng mili giây `history_timestamps_ms` theo thứ tự tăng dần. Kết quả là JSON có `p_risk`, `threshold`, `predicted_label`, mã sản phẩm và mã mô hình. Khi chuyển mô hình sang máy khác, giữ nguyên cả thư mục [`models`](code/models) để công cụ có đủ tệp mô hình, metadata và danh sách mẫu chuỗi.

Ví dụ trên cho điểm rủi ro khoảng `0.3015`. Với ngưỡng `0.5`, nhãn dự báo là `NORMAL`.

Mã mô hình hợp lệ gồm `j48`, `catboost`, `catboost_prefixspan`, `xgboost` và `xgboost_prefixspan`.

### 3. Kiểm tra một fold

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --fold 1 --out runs\quickcheck
```

Lệnh chạy năm cấu hình trên fold 1 của thí nghiệm chính. Với các lệnh có `--out`, chọn một đường dẫn mới cho mỗi lần chạy. Ví dụ, dùng `runs\quickcheck_02` nếu `runs\quickcheck` đã tồn tại.

## Tái lập thí nghiệm

### Chạy đủ 10 fold và huấn luyện mô hình

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --out runs\reproduced
.\run.cmd train --products data\prepared\products.csv.gz --evaluation-run runs\reproduced --out models_rebuilt
```

Dùng `runs\reproduced\summary.csv` để đối chiếu kết quả với bảng đã lưu. Lệnh `train` tạo các mô hình sử dụng cho suy luận và lưu các tệp đi kèm tại `models_rebuilt`.

### Tạo lại dữ liệu từ JSONL gốc

```powershell
& .\.venv\Scripts\python.exe fetch_data.py
$source = (Get-Content data\prepared\source_manifest.json -Raw | ConvertFrom-Json).source_url
.\run.cmd prepare --raw data\raw\Appliances.jsonl --config config.appliances.json --source-url $source --out data\rebuilt
```

`fetch_data.py` tải và xác thực tệp gốc. Nếu tệp đã có tại đường dẫn mặc định, script xác thực tệp hiện có. Kết quả tiền xử lý ở `data\rebuilt`, gồm bảng sản phẩm, thống kê và thông tin nguồn. Sau khi tạo lại, thay `data\prepared\products.csv.gz` bằng `data\rebuilt\products.csv.gz` trong lệnh đánh giá nếu muốn dùng chính dữ liệu vừa tạo.

### Dùng hai tệp train và test riêng

```powershell
$fold = Resolve-Path .\runs\experiment_01\fold_01
.\run.cmd evaluate-split --train (Join-Path $fold 'train_products.csv.gz') --test (Join-Path $fold 'test_products.csv.gz') --config config.appliances.json --out runs\external_split
.\run.cmd evaluate-split --input-format arff --train (Join-Path $fold 'train_base.arff') --test (Join-Path $fold 'test_base.arff') --out runs\external_weka
```

Chế độ sản phẩm nhận CSV hoặc CSV.GZ với các cột `parent_asin,history_ratings,history_timestamps_ms,future_low_count,label` và có thể chạy cả năm cấu hình. Chế độ ARFF chạy J48, sử dụng sáu cột đặc trưng số và cột nhãn danh mục `{NORMAL,RISK}` ở cuối. Xem [hướng dẫn CLI](code/README.md) để biết cách dùng đường dẫn tương đối và tuyệt đối từ thư mục khác.

### Chạy các thí nghiệm mở rộng

```powershell
.\run.cmd evaluate --products data\prepared\products.csv.gz --config config.appliances.json --folds-file runs\experiment_01\folds.csv --tune --out runs\tune_reproduced
& .\.venv\Scripts\python.exe calendar_split.py --out runs\calendar_reproduced
& .\.venv\Scripts\python.exe -m pip install -r requirements-neural.txt
& .\.venv\Scripts\python.exe neural_extensions.py --out runs\neural_reproduced
```

Tệp phụ thuộc PyTorch đi kèm dùng bản CPU cho Windows x64 và Python 3.11. Chỉ cần cài tệp này khi huấn luyện lại các mô hình neural.

### Kiểm thử và xuất báo cáo

```powershell
& .\.venv\Scripts\python.exe -m unittest discover -s tests -v
& .\.venv\Scripts\python.exe build_report.py --tuned runs\experiment_tuned --temporal runs\calendar_2021 --neural runs\neural_comparison --output report_reproduced.pdf
```

Lệnh xuất PDF đọc các kết quả đã lưu. Có thể chạy lệnh ngay sau khi cài `requirements.txt`, với dữ liệu và kết quả có sẵn trong repository.

## Cấu trúc repository

| Đường dẫn | Nội dung |
| --- | --- |
| [`report.pdf`](report.pdf) | Báo cáo cuối kỳ, gồm phương pháp, kết quả, giới hạn và phụ lục. |
| [`proposal/`](proposal/) | Đề bài, proposal, mô tả pipeline, kế hoạch triển khai và mẫu báo cáo. |
| [`code/main.py`](code/main.py), [`code/run.cmd`](code/run.cmd) | Các lệnh `prepare`, `evaluate`, `evaluate-split`, `train` và `predict`. |
| [`code/preparation.py`](code/preparation.py), [`code/features.py`](code/features.py), [`code/prefixspan.py`](code/prefixspan.py) | Làm sạch, tạo mẫu, tính đặc trưng và khai phá chuỗi. |
| [`code/models.py`](code/models.py), [`code/evaluation.py`](code/evaluation.py) | Tích hợp mô hình và đánh giá theo fold. |
| [`code/config.appliances.json`](code/config.appliances.json) | Quy tắc tạo mẫu, cấu hình CV và siêu tham số thí nghiệm chính. |
| [`code/data/prepared/`](code/data/prepared/) | Bảng sản phẩm, thời điểm lượt 10 và 15 dùng cho kiểm thử theo thời gian, thống kê và manifest nguồn. |
| [`code/models/`](code/models/) | Năm mô hình đã lưu, cùng metadata và mẫu chuỗi để suy luận. |
| [`code/runs/experiment_01/`](code/runs/experiment_01/) | Phân hoạch, dự báo, bảng kết quả và thời gian xử lý của thí nghiệm chính. |
| [`code/tests/`](code/tests/), [`code/runs/verification.json`](code/runs/verification.json) | Kiểm thử và kết quả xác minh tách train/test, đường dẫn và khả năng nạp lại mô hình. |

Để kiểm tra kết quả chi tiết, dùng [`predictions.csv`](code/runs/experiment_01/predictions.csv) cho điểm dự báo của từng sản phẩm, [`metrics_by_fold.csv`](code/runs/experiment_01/metrics_by_fold.csv) cho chỉ số theo fold và [`stage_times_by_fold.csv`](code/runs/experiment_01/stage_times_by_fold.csv) cho thời gian từng công đoạn.

## Thành viên

| Họ và tên | Mã số sinh viên |
| --- | --- |
| Võ Trí Khôi | ITCSIU24045 |
| Trương Minh Trí | ITCSIU24090 |
| Đồng Đức Dũng | ITCSIU24023 |
