# Kế hoạch triển khai đồ án Data Mining trên Amazon Reviews’23

Nhóm xây dựng chương trình Python cảnh báo sản phẩm có nguy cơ nhận **ít nhất 2 đánh giá 1–2 sao trong 5 lượt tiếp theo**, sau khi quan sát 10 lượt hợp lệ đầu tiên. Bản chính gồm **J48 của Weka, CatBoost, CatBoost + PrefixSpan, XGBoost và XGBoost + PrefixSpan**, dùng cùng 10 fold trên danh mục `Appliances`. Đầu ra cuối là chương trình chạy được, dữ liệu thực tế đã dùng, kết quả có thể kiểm tra lại, năm tệp mô hình nhị phân và `report.pdf` trong gói ZIP. [Proposal](Proposal.md) · [Pipeline](Pipeline-Final-Project-Data-Mining.md) · [Đề gốc](<Project Assignment.2026.pdf>)

## 1. Việc phải chốt trước khi triển khai

| Việc cần chốt | Quyết định và đầu ra |
|---|---|
| Tài liệu ưu tiên | Dùng đề PDF gốc để chốt yêu cầu nộp và rubric. Dùng proposal để chốt phạm vi, pipeline để chốt hợp đồng kỹ thuật. Khi một ví dụ code trong tài liệu khác với hành vi API, áp dụng cách sửa ở mục rà soát của kế hoạch và khóa bằng test. |
| Phạm vi bản chính | Python điều phối toàn bộ. J48 chạy Weka thật qua JVM và đọc ARFF. CatBoost là thuật toán thứ hai. XGBoost là đối chứng của nhóm. PrefixSpan do nhóm triển khai. Dùng CPU, tham số cố định và một lần chia 10 fold phân tầng. |
| Đơn vị học | Một `parent_asin` là một sản phẩm. Một mẫu gồm 10 lượt lịch sử, số lượt thấp trong 5 lượt sau và nhãn. Nhãn `NORMAL=0`, `RISK=1`. Dự đoán mới nhận lịch sử 10 lượt. Tập có nhãn cần đủ 15 lượt. |
| Cách đo chính | Chọn Average Precision của `RISK` trước khi xem kết quả. Báo thêm Accuracy, Macro-F1, Precision/Recall của `RISK`, ma trận nhầm lẫn và thời gian. Ngưỡng nhãn dự đoán là `p_risk >= 0.5`. |
| Quy định lớp | Ghi mã và tên thành viên, hạn nộp giảng viên lab xác nhận, giới hạn ZIP và hướng dẫn nộp kèm raw hoặc dạng executable nếu lab có quy định riêng. Chuẩn bị `run.cmd` và lệnh Python để chấm từ Windows. |
| Mẫu báo cáo | Proposal và pipeline dẫn tới `Data Mining Project Report template.pdf`. Tệp này chưa có trong workspace và không tìm thấy trong thư mục môn đã kiểm tra. Dùng bố cục dự kiến ở chặng báo cáo để triển khai song song. Khi nhận được mẫu chính thức, rà lại bố cục và mục bắt buộc trước khi xuất PDF. |

Kế hoạch dùng mốc **10/5/2**, lớp và ánh xạ đã chốt trong proposal. Không lấy dữ liệu tương lai, mã sản phẩm hoặc metadata tổng hợp toàn vòng đời làm đầu vào. Tinh chỉnh, neural, và chia theo lịch là các nhánh mở rộng sau bản chính. Điểm số mô hình chỉ được kết luận từ thí nghiệm với dữ liệu thật.

## 2. Thứ tự làm việc và mốc chuyển tiếp

| Chặng | Chuẩn bị trước khi bắt đầu | Sản phẩm bàn giao và điều kiện chuyển tiếp |
|---|---|---|
| **A. Môi trường** | Python x64, JDK x64, PowerShell, chỗ lưu raw và tệp chạy. | JVM chạy được J48 từ Python. CatBoost và XGBoost nạp được, thử được lưu/nạp trên mảng nhỏ. |
| **B. Khung chương trình** | Hợp đồng CLI, cấu hình, định dạng CSV/JSON và thư mục đích. | Kiểm tra được config, path, kiểu dữ liệu và mã lỗi. Lỗi giữa chừng bảo toàn output cũ. |
| **C. Dữ liệu** | Fixture và nguồn raw đã xác minh. | Fixture đúng 347 dòng thô và 20 mẫu. Raw thật có bảng sản phẩm, EDA, manifest và đủ hai lớp cho 10 fold. |
| **D. Phương pháp** | Bảng fixture và một cặp train/test nhỏ. | Ba mô hình cơ sở và hai mô hình chuỗi cho điểm đúng lớp, cùng thứ tự sản phẩm. |
| **E. Đánh giá** | Các mô hình, fixture, dữ liệu thật, config và bảng chia fold. | Chạy đủ 10 fold trên fixture, chạy lại cặp rời bằng hai loại đường dẫn, rồi có kết quả đầy đủ năm cấu hình trên `Appliances`. |
| **F. Bản cuối** | Run CV hoàn tất, cùng hash dữ liệu và config. | Năm mô hình có metadata, kiểm tra hash và nạp lại được sau khi di chuyển thư mục. |
| **G. Báo cáo và nộp** | Bằng chứng thí nghiệm, tên thành viên, mẫu và yêu cầu lab. | Có `report.pdf`, ZIP đúng cấu trúc, người khác giải nén và chạy lại được từ README. |

Chặng C có thể tải và xác minh dữ liệu song song với việc viết mã sau khi chặng A đã khởi động được. Giữ thứ tự **fixture trước → một fold thật → toàn bộ fold thật** để bắt lỗi với chi phí thấp. Mỗi chặng lưu một dòng nhật ký gồm ngày, người làm, lệnh, dữ liệu/config dùng, đường dẫn kết quả và người kiểm tra.

## 3. Chặng A — cài môi trường và kiểm thử thư viện

**Chuẩn bị.** Mở PowerShell ở thư mục gốc bài tập. Kiểm tra quyền ghi, đường dẫn có khoảng trắng và dung lượng còn trống trên ổ lưu dự án. Raw JSONL ghim gần 929 MB. Cần chỗ cho raw, tệp `.part` khi tải, SQLite tạm, đầu ra, và một bản giải nén để nghiệm thu. Đo đỉnh dung lượng của smoke run rồi cộng phần dự phòng trước khi chạy thật. [Bản Appliances đã ghim](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/commit/8625e87e5ec693ccba0a00931016df5e8884cab7)

1. Chạy `py -0p`, `py -3.11 --version`, `java -version` và `py -3.11 -c "import struct, sqlite3; print(struct.calcsize('P') * 8, sqlite3.sqlite_version)"`. Nếu thiếu `py`, gọi trực tiếp Python x64 đã cài. Python và JDK phải cùng kiến trúc. Dùng phép thử Weka để quyết định JDK đang có có dùng được hay cần trỏ tới một OpenJDK tương thích. [Cài wrapper trên Windows](https://fracpete.github.io/python-weka-wrapper3/install.html#windows)
2. Tạo `code/data/raw`, `code/data/fixtures` và `code/tests`. Các thư mục đầu ra cụ thể như `code/data/prepared`, `code/models` và `code/runs/experiment_01` sẽ do lệnh tạo lúc thành công.
3. Cài trong `.venv`. Kiểm tra mã thoát của từng lệnh cài và phép thử. Khi một lệnh thất bại, xử lý lỗi đó trước khi chạy lệnh phụ thuộc.

```powershell
New-Item -ItemType Directory -Force -Path '.\code\data\raw', '.\code\data\fixtures', '.\code\tests' | Out-Null
Set-Location -LiteralPath '.\code'
py -3.11 -m venv .venv
$python = '.\.venv\Scripts\python.exe'
function Invoke-ProjectPython {
    & $python @args
    if ($LASTEXITCODE -ne 0) { throw "Lệnh Python thất bại với mã $LASTEXITCODE" }
}
Invoke-ProjectPython -m pip install --upgrade pip
Invoke-ProjectPython -m pip install 'python-weka-wrapper3==0.3.3' numpy catboost xgboost scikit-learn matplotlib
Invoke-ProjectPython -m pip check
```

4. Tạo `smoke_weka.py` từ Proposal §2.3. Đọc ARFF nhỏ có hai lớp, đặt class cuối, train J48, lấy hai xác suất, lưu rồi nạp lại mô hình. **Thêm ngay test hai header đúng trả `None` và header sai trả thông báo lỗi** theo Mục 6. Chạy `Invoke-ProjectPython smoke_weka.py` bằng tiến trình riêng. Nếu lỗi module, kiểm tra `pip show` trong `.venv`. Nếu lỗi JVM, kiểm tra kiến trúc và `JAVA_HOME`. Ghi lại đường dẫn Python, phiên bản Python, Java, Weka, wrapper và SQLite đã thực sự chạy. [Ví dụ wrapper](https://fracpete.github.io/python-weka-wrapper3/examples.html) · [Khắc phục lỗi JPype](https://jpype.readthedocs.io/en/stable/install.html)
5. Thử `CatBoostClassifier` với `loss_function="Logloss"` và `XGBClassifier` với `objective="binary:logistic", tree_method="hist", device="cpu"` trên mảng nhỏ có hai lớp. Kiểm tra `predict_proba` cho ma trận `(n, 2)`, lớp `1` đúng và nạp được `.cbm`/`.ubj`. Đặt CatBoost `allow_writing_files=False` để tránh sinh thư mục phụ khi đánh giá. [CatBoostClassifier](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier) · [API XGBoost cho scikit-learn](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)
6. Sau khi các thư viện chạy thành công trên fixture, ghi `$locked = Invoke-ProjectPython -m pip freeze` rồi `$locked | Set-Content -Encoding ascii .\requirements.txt`. Tạo môi trường khác để thử `-m pip install -r requirements.txt`, `pip check` và smoke. Chép các lệnh đã chạy thành công vào README.

**Điều kiện đạt.** J48 gọi được từ Python, cả ba họ mô hình nạp được tệp thử. Tại thời điểm lập kế hoạch, Python 3.11 x64, Java 25 x64, NumPy, Matplotlib, CatBoost và XGBoost đã hiện diện trong môi trường Python toàn hệ thống. `weka`, `jpype` và `sklearn` chưa được tìm thấy trong môi trường đó, nên phải xác minh lại trong `.venv` của project.

## 4. Chặng B — chốt hợp đồng để các phần ghép được

### 4.1 Tạo module theo thứ tự phụ thuộc

| Làm theo thứ tự | Tệp và công việc cụ thể |
|---|---|
| 1 | `config.py` đọc và xác thực config. `data_io.py` định nghĩa `ProductHistory` và `ProductSample`, đọc/ghi bảng, hash và kiểm tra tệp. Viết test độc lập trước. |
| 2 | `preparation.py` triển khai chuẩn hóa raw, SQLite, gán nhãn và EDA. `make_fixture.py` sinh đầu vào thử từ proposal. |
| 3 | `features.py` chứa danh sách sáu cột, hàm dựng ma trận và ghi ARFF. `prefixspan.py` mã hóa, khai phá và áp danh sách mẫu đã học. |
| 4 | `models.py` có một registry năm ID, xây model, chấm điểm, lưu/nạp. Chỉ import thư viện của mô hình được gọi. |
| 5 | `evaluation.py` tái dùng `evaluate_partition` cho CV và cặp sản phẩm. Tách hàm kiểm tra partition, tính chỉ số, tổng hợp và đối soát tệp. |
| 6 | `main.py` có `main(argv=None) -> int`, nối năm lệnh. `run.cmd` gọi `.venv\Scripts\python.exe` và `main.py` theo `%~dp0`, chuyển tiếp `%*` và mã thoát. Giữ nguyên thư mục làm việc của người gọi. |

`ProductHistory` chứa tuple `ratings` và tuple `timestamps_ms`. `ProductSample` chứa `parent_asin`, `history`, `future_low_count`, `label`. Hàm làm đặc trưng chỉ nhận `ProductHistory`. Cách này giúp kiểm được ngay ở giao diện rằng cửa sổ tương lai chỉ đi vào nhãn. [Hợp đồng module trong Pipeline §2](Pipeline-Final-Project-Data-Mining.md#2-cấu-trúc-source-và-hợp-đồng-module)

### 4.2 Viết config có thể tái lập

1. Tạo `config.json` bằng khối JSON của Pipeline §3.3. Tạo `config.appliances.json` từ bản đó sau khi kiểm tra raw thật. Fixture dùng `timestamp`, `ms`, khoảng UTC `[1996-01-01T00:00:00Z, 2024-01-01T00:00:00Z)`. Xác minh lại trường, đơn vị và khoảng thời gian của tệp thực tế trước khi chạy dữ liệu thật. Giữ `history_count=10`, `future_count=5`, `risk_min_low_count=2`, `folds=10`, `split_seed=42`, `risk_threshold=0.5`, ngưỡng PrefixSpan `0.05`, độ dài mẫu `2–3`, lô SQLite `10000` và heap Weka `512m` ban đầu.
2. CatBoost dùng `iterations=300`, `depth=4`, `learning_rate=0.05`, `Logloss`, CPU, `thread_count=2`, `random_seed=42`, `allow_writing_files=false`, `verbose=false`. XGBoost dùng `n_estimators=300`, `max_depth=4`, `learning_rate=0.05`, `binary:logistic`, `eval_metric=logloss`, `tree_method=hist`, `device=cpu`, `n_jobs=2`, `random_state=42`. J48 dùng mặc định và ghi tùy chọn thực tế. Cơ sở và chuỗi cùng họ dùng cùng tham số.
3. Từ chối khóa JSON trùng, khóa ngoài schema, số không hữu hạn và Boolean ở chỗ cần số nguyên. Kiểm tra min UTC nhỏ hơn max UTC, đơn vị thuộc `s/ms`, ngưỡng model thuộc `[0,1]`, support thuộc `(0,1]`, batch và số luồng dương. Báo tên trường khi sai. Giữ ràng buộc 10/5/2, 10 fold và độ dài 2–3 của phiên bản hiện tại.
4. Chuẩn hóa config hiệu lực rồi hash UTF-8 với JSON sắp khóa, dấu phân tách `(",", ":")`, `allow_nan=False`. Test hai bản khác thứ tự khóa/whitespace cho cùng hash. Test đổi seed hoặc threshold cho hash khác. Mỗi lần chạy lưu nguyên config hiệu lực và hash để truy ngược.

### 4.3 Viết CLI, đường dẫn và cơ chế công bố đầu ra

| Lệnh | Đầu vào và đối số |
|---|---|
| `prepare` | `--raw PATH --out DIR`, tùy chọn `--config PATH --source-url URL`. |
| `evaluate` | `--products PATH --out DIR`, tùy chọn `--config`, `--fold 1..10`, `--folds-file`, `--models`, `--tune`. |
| `evaluate-split` | `--train PATH --test PATH --out DIR`, tùy chọn `--input-format products\|arff`, `--config`, `--models`. |
| `train` | `--products PATH --out DIR`, tùy chọn `--config`, `--models`, `--evaluation-run DIR`. |
| `predict` | `--model ID --model-dir DIR --input PATH`. Dùng metadata đã lưu để chọn cột và ngưỡng. |

1. Đường dẫn người dùng đi từ thư mục hiện hành qua `expanduser()` và `resolve()`. `config.json` mặc định đi cùng `main.py`. `--models` mặc định theo thứ tự registry, riêng ARFF chỉ chọn J48. Từ chối ID không có hoặc lặp. Kiểm tra `Path.samefile()` khi yêu cầu hai tệp riêng.
2. Chỉ tạo thư mục cha của `--out` trước. Ghi trong thư mục tạm duy nhất cùng thư mục cha, kiểm tra và đóng file/SQLite. Trên Windows, dùng `Path.rename` để công bố khi đích mới. Đích đã tồn tại phải báo lỗi, kể cả khi được tạo sau lần kiểm tra đầu. Dùng `rename` với hành vi từ chối ghi đè đã kiểm thử trên Windows. [Python `os.rename`](https://docs.python.org/3.11/library/os.html#os.rename)
3. Khi thất bại, thông báo chặng, đường dẫn và lý do ở stderr. Mã thoát `2` cho lỗi đối số/dữ liệu/schema, `1` cho lỗi xử lý, I/O hay thư viện, `0` cho thành công. `predict` thành công chỉ có một object JSON trên stdout. Test lỗi khi ghi giữa chừng, đích cũ, hai tiến trình cùng tên đích, và kết quả dở chưa mang tên đích cuối.
4. Chuẩn hóa đường dẫn thành phần mô hình dựa trên `--model-dir` rồi kiểm tra đích nằm trong thư mục đó. Chấp nhận tên tương đối, từ chối cấu hình trỏ ra ngoài. Hash các tệp đã đóng và kiểm tra hash trước khi nạp.

**Điều kiện đạt.** `--help` mô tả đủ năm lệnh. Test được lỗi đường dẫn, cấu hình và công bố đầu ra mà không phải khởi động JVM. `python -m unittest discover -s tests -v` là lệnh test mặc định.

## 5. Chặng C — tạo và kiểm tra dữ liệu

### 5.1 Làm fixture và thử đường đi trước

1. Chép khối sinh fixture từ Proposal §4.4 vào `make_fixture.py`. Fixture có 10 nhóm `NORMAL`, 10 nhóm `RISK`, một nhóm thiếu lượt, hai nhóm trùng thời điểm và bản ghi lỗi để kiểm thử. Sinh file vào `data/fixtures/reviews.jsonl`. Tạo `data/demo_history.json` từ Proposal §9.2, gồm 10 điểm của `DEMO-A` và timestamp cách một ngày.
2. Chuẩn bị ca test riêng cho UTF-8 hỏng, JSON không phải object, khóa lặp, literal `NaN`, ID sai kiểu, `true`, 2,5 sao, timestamp giây trong file ms, timestamp ở hai đầu cửa sổ và gzip bị cắt. Test để mỗi review sai chỉ góp vào một lý do lỗi. File gzip hỏng là lỗi cả lượt.
3. Chạy `prepare` đúng đường đi như với raw thật. Kiểm tra fixture có **347 dòng thô, 1 JSON lỗi, 1 trùng, 345 review sạch, 23 nhóm, 1 dưới 15, 2 tie, 20 nhóm dùng được**, gồm 10 nhóm mỗi lớp. Đọc lại file CSV nén bằng chính trình đọc phục vụ `evaluate`.

### 5.2 Chọn và xác minh bản `Appliances`

1. Ưu tiên bản JSONL ghim ở revision `8625e87e5ec693ccba0a00931016df5e8884cab7` để các thành viên có cùng byte nguồn. Nếu dùng `.jsonl.gz` từ McAuley Lab, ghi URL và hash riêng của file nén. So hash chỉ với bản phát hành tương ứng. [Danh mục chính thức](https://amazon-reviews-2023.github.io/#grouped-by-category) · [Kích thước và SHA-256 của revision](https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/commit/8625e87e5ec693ccba0a00931016df5e8884cab7)
2. Từ `code`, tải vào `.part`. Nếu tệp chính đã có, kiểm tra byte/hash rồi dùng lại. Nếu bản cũ có hash khác, giữ riêng và đặt tên riêng cho bản mới.

```powershell
$rawUrl = 'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/8625e87e5ec693ccba0a00931016df5e8884cab7/raw/review_categories/Appliances.jsonl'
$rawPath = '.\data\raw\Appliances.jsonl'
$partPath = "$rawPath.part"
$expectedSha = 'd9dd03aa9be0c8e6fea66d8ce99a7e5b359e272d6323186c1aa80f6d36af1dab'
if (Test-Path -LiteralPath $rawPath) { throw 'Tệp đích đã có. Hãy xác minh và dùng lại hoặc chọn tên mới.' }
curl.exe --fail --location --output $partPath $rawUrl
if ($LASTEXITCODE -ne 0) { throw 'Tải tệp Appliances thất bại' }
if ((Get-Item -LiteralPath $partPath).Length -ne 929451412) { throw 'Sai kích thước raw' }
if ((Get-FileHash -LiteralPath $partPath -Algorithm SHA256).Hash -ne $expectedSha) { throw 'Sai SHA-256 raw' }
$firstReview = ConvertFrom-Json -InputObject (Get-Content -LiteralPath $partPath -Encoding UTF8 -TotalCount 1) -ErrorAction Stop
$firstReview.PSObject.Properties.Name
Move-Item -LiteralPath $partPath -Destination $rawPath
```

3. Đọc vài review bằng Python như Proposal §3.2. Xác nhận `parent_asin`, `asin`, `user_id`, `rating`, trường thời gian, kiểu dữ liệu và ngày UTC. Nếu có cả `timestamp` lẫn `sort_timestamp`, so vài cặp. Chọn một trường và đơn vị cho toàn nguồn, ghi số dòng có cả hai và số cặp không khớp khi có thể đối chiếu cùng đơn vị. Chốt `config.appliances.json` từ nội dung đã kiểm tra.
4. Khi `prepare` chạy, lấy kích thước và mốc sửa nanosecond trước/sau khi hash và sau khi đọc hết nguồn. Thấy tệp thay đổi thì báo lỗi và bỏ kết quả chưa công bố. Ghi URL/revision, tệp, byte, SHA-256, trường/đơn vị/cửa sổ UTC vào manifest.

### 5.3 Viết bộ đọc raw và quy tắc từng dòng

1. Chọn `open(..., "rb")` cho `.jsonl`, `gzip.open(..., "rb")` cho `.jsonl.gz`. Đếm mọi dòng. Bỏ BOM ở đầu dòng đầu tiên, giải mã UTF-8 nghiêm ngặt. Dùng hook phát hiện khóa JSON lặp và `parse_constant` từ chối `NaN/Infinity`. Xếp lỗi này và object sai dạng vào `invalid_json`.
2. Kiểm tra từng ID chuỗi, xóa khoảng trắng hai đầu và yêu cầu còn ký tự. Sai thì tăng `missing_id`. Rating chấp nhận đúng mức 1–5 dạng số JSON (`5.0` hợp lệ). Loại Boolean, chuỗi, số ngoài miền hoặc không hữu hạn. Sai thì tăng `invalid_rating`. Chuẩn hóa điểm về `int`.
3. Kiểm tra thời gian là số nguyên JSON khác Boolean. `s` nhân 1.000. `ms` giữ nguyên. Áp khoảng UTC nửa mở của config nguồn. Đếm `missing_timestamp_field`, `invalid_timestamp_type`, `timestamp_out_of_range` và kiểm tổng bằng `invalid_timestamp`. Lưu một số số dòng và loại lỗi để chẩn đoán. Mỗi dòng dừng ở lỗi đầu tiên. Giữ 1 sao và khoảng cách lớn nếu hợp lệ.
4. Ghi dòng hợp lệ vào SQLite tạm với khóa `(parent_asin,timestamp_ms,asin,user_id,rating)`. Dùng `WITHOUT ROWID`, CHECK rating 1–5, tham số `?`, `executemany` 10.000/lô và `ON CONFLICT` đúng khóa `DO NOTHING`. Tính trùng bằng số dòng đã gửi trừ chênh `total_changes` của lô. Chạy `EXPLAIN QUERY PLAN` một lần trên cấu trúc thật để kiểm tra việc quét theo thứ tự khóa trước khi cân nhắc index thêm. [SQLite UPSERT](https://www.sqlite.org/lang_upsert.html)
5. Khi đọc hết file, chạy `ORDER BY parent_asin,timestamp_ms,asin,user_id,rating` và duyệt `itertools.groupby`. Đếm toàn bộ review của nhóm cho EDA, giữ tối đa 16 bản ghi đầu để tạo mẫu và kiểm ranh giới. Một lượt cùng thời gian và cùng điểm với lượt khác vẫn là sự kiện riêng nếu khác khóa.

### 5.4 Tạo mẫu, lưu kết quả và đối soát

1. Nếu nhóm dưới 15 lượt sạch, tăng `products_under_15`. Với nhóm đủ 15 lượt, loại nếu có timestamp trùng trong 15 lượt đầu hoặc `t15==t16`. Tăng `products_tied_timestamp` riêng. Tie ở sau vùng kiểm không tự loại nhóm.
2. Lấy `[:10]` cho lịch sử và `[10:15]` cho nhãn. Đếm số điểm 1–2 trong phần sau. Hai trở lên là `RISK`, còn lại `NORMAL`. Thử `DEMO-A` với lịch sử `5,5,4,5,3,5,4,2,5,1`, 5 lượt sau `4,2,5,1,4`. Kết quả là `RISK`. Đổi điểm 2 tương lai thành 4 thì nhãn đổi, đầu vào giữ nguyên.
3. Ghi `products.csv.gz` UTF-8/LF theo thứ tự mã chuẩn với header `parent_asin,history_ratings,history_timestamps_ms,future_low_count,label`. Hai danh sách là JSON bên trong ô CSV. Bộ đọc chấp nhận BOM, kiểm tra header đúng năm cột, số trường, ID duy nhất, đúng 10 điểm và 10 mốc ms tăng nghiêm ngặt, đếm tương lai 0–5, nhãn khớp đếm. Dùng chung validator lịch sử cho `predict`. Ngày sau 2023 có thể hợp lệ cho lịch sử dự đoán mới. Cửa sổ raw cũ chỉ áp dụng ở `prepare`.
4. Ghi `source_manifest.json` và `data_profile.json` với phiên bản schema, hash bảng và raw. Đồng thời lưu khoảng ngày, tỷ lệ lỗi, histogram số review với bin `1–4`, `5–9`, `10–14`, `15–29`, `30+`, histogram `future_low_count` từ 0 đến 5, tỷ lệ tie trong nhóm đủ lượt, trung vị và phân vị `span_days`. Vẽ `reviews_per_product.png` và `label_distribution.png`. Matplotlib có thể dùng backend `Agg` cho lệnh không mở giao diện.
5. Kiểm `raw_rows = invalid_json + missing_id + invalid_rating + invalid_timestamp + duplicates_removed + clean_reviews`, `products_total = products_under_15 + products_tied_timestamp + products_used` và `products_used = risk_count + normal_count`. Kiểm tổng histogram số lượt bằng `products_total`, và các bin tương lai 2–5 cộng bằng `risk_count`. Đọc lại CSV đã ghi và đối chiếu hash/manifest trước khi công bố.
6. Không có review sạch thì thất bại kèm thống kê. Có review sạch nhưng chưa có sản phẩm đủ điều kiện thì xuất CSV chỉ có header, thống kê và `no_eligible_products`. `evaluate` và `train` từ chối bảng rỗng. `evaluate` yêu cầu ít nhất 10 mẫu mỗi lớp để mỗi fold có đủ hai lớp. Nếu thiếu, chẩn đoán nguồn và bộ lọc, ghi số liệu, xem lại phạm vi cùng nhóm trước khi đổi luật gán nhãn.

Để byte của bảng nén ổn định khi chạy lại trong cùng môi trường, dùng `gzip.GzipFile(filename="", mode="wb", fileobj=raw_out, mtime=0)` với `TextIOWrapper(encoding="utf-8", newline="")`. Ghi các danh sách JSON gọn bằng `separators=(",", ":")`, dùng `lineterminator="\n"` cho CSV và đóng toàn bộ lớp ghi trước khi hash. Đối chiếu ở hai mức. Bảng sau khi giải nén phải có cùng dòng. Hash tệp nén giúp nhận diện chính xác bản đã dùng. [Python gzip](https://docs.python.org/3.11/library/gzip.html#gzip.GzipFile)

**Điều kiện đạt.** Fixture đúng số đã biết. Với dữ liệu thật, mở được hai biểu đồ, rà bằng tay vài ID và nhãn, lưu hash nguồn thực tế, và thấy rõ số sản phẩm đủ điều kiện cùng số lượng hai lớp. Giữ raw để lần lại các ca sai sau này.

## 6. Chặng D — viết đặc trưng, ARFF và ba mô hình cơ sở

### 6.1 Dựng đúng sáu cột

Trong `features.py`, đặt một `BASE_FEATURE_NAMES` theo thứ tự cố định. Hàm `base_features(history)` nhận `ProductHistory` đã kiểm tra. `make_matrix` trả `float64`, số hữu hạn, hình `(n, 6)` ở bản cơ sở và `(n, 6 + số mẫu)` ở bản chuỗi.

| Thứ tự | Cột | Giá trị `DEMO-A` |
|---|---|---:|
| 1 | `mean_rating = sum(ratings) / 10` | 3,9 |
| 2 | `low_ratio = count(1 hoặc 2) / 10` | 0,2 |
| 3 | `neutral_ratio = count(3) / 10` | 0,1 |
| 4 | `high_ratio = count(4 hoặc 5) / 10` | 0,7 |
| 5 | `last_rating = ratings[-1]` | 1 |
| 6 | `span_days = (t10 - t1) / 86_400_000` | 9,0 |

Tính chênh thời gian với số nguyên trước khi chia. Kiểm ba tỷ lệ cộng xấp xỉ 1. Tính ma trận cơ sở và mã hóa lịch sử một lần cho cả run vì hai phép này chỉ phụ thuộc lịch sử của từng sản phẩm. Dùng một danh sách cột cho train, test, ARFF và predict. Test lịch sử 9/11 phần tử, timestamp giây, timestamp bằng nhau và dữ liệu đủ 10 lượt hợp lệ.

### 6.2 Viết ARFF và sửa phép so header J48

1. Dùng `write_arff(path, feature_names, X, labels)` với relation ổn định, sáu cột `NUMERIC`, lớp cuối `@ATTRIBUTE class {NORMAL,RISK}` và `repr(float(value))` hoặc đủ 17 chữ số có nghĩa. Kiểm số dòng, cột, nhãn và số hữu hạn trước khi ghi. Với đầu vào dự đoán mới, lớp là `?`. [Định dạng ARFF](https://waikato.github.io/weka-wiki/formats_and_processing/arff_stable/)
2. Gọi `ArffLoader` từ wrapper với `class_index="last"`. Kiểm **mỗi header** đúng tuyệt đối tên, kiểu, thứ tự và lớp dự kiến. Kiểm tra tiếp độ tương thích của hai header. `equal_headers()` trả `None` nếu khớp, chuỗi lỗi nếu sai, nên dùng điều kiện dưới đây. Hai file có cùng một header sai vẫn phải bị từ chối ở bước kiểm schema. [API `Instances.equal_headers`](https://fracpete.github.io/python-weka-wrapper3/weka.core.html#weka.core.dataset.Instances.equal_headers)

```python
header_error = train_instances.equal_headers(test_instances)
if header_error is not None:
    raise ValueError(f"Header ARFF train/test khác nhau: {header_error}")
```

3. Giữ nhãn thật ở Python trước khi đánh dấu class missing trên instance dùng để chấm. Trong một JVM mỗi tiến trình, tạo `Classifier(classname="weka.classifiers.trees.J48")` mới mỗi lượt rồi gọi `build_classifier`. Lấy `distribution_for_instance`, xác nhận 2 điểm hữu hạn thuộc `[0,1]`, tổng gần 1, rồi lấy phần tử 1 sau khi xác nhận thứ tự class `{NORMAL,RISK}`. [Ví dụ gọi J48 từ Python](https://fracpete.github.io/python-weka-wrapper3/examples.html#build-classifier-on-dataset-output-predictions)
4. Test cặp header đúng phải qua, tên cột sai phải lỗi, thứ tự `{RISK,NORMAL}` phải lỗi và class `?` chỉ hợp lệ khi dự đoán mới. Kiểm cả hai trường hợp giữa train/test khác nhau và hai file giống nhau nhưng đều sai schema.

### 6.3 Thêm CatBoost và XGBoost

1. Registry trong `models.py` dùng thứ tự `j48`, `catboost`, `catboost_prefixspan`, `xgboost`, `xgboost_prefixspan`. Mỗi ID có họ mô hình, loại đặc trưng và tên tệp nhị phân. Dùng chung registry ở CLI và train/predict.
2. Cả hai boosting nhận `X` số theo thứ tự cột và `y` bằng 0/1. Tạo đối tượng mới, `fit(X_train, y_train)`, tính `predict_proba(X_test)`. `classes_` phải đúng tập `{0,1}` trước khi tìm vị trí `1`. Kiểm số hàng, độ dài cột, điểm không hữu hạn và điểm ngoài `[0,1]`. Với CatBoost truyền `thread_count` vào chính lời gọi `predict_proba`. Với XGBoost dùng `n_jobs` của cấu hình. [CatBoost predict_proba](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_predict_proba) · [XGBClassifier](https://xgboost.readthedocs.io/en/stable/python/sklearn_estimator.html)
3. Dùng một hàm chuyển `p_risk` sang `y_pred` và nhãn theo `>= 0.5`. Test điểm ngay dưới, đúng và ngay trên ngưỡng. Trong lần chạy cố định không truyền outer test vào `fit` hoặc early stopping.

**Điều kiện đạt.** Chạy ba mô hình cơ sở trên một lượt fixture. Ba mô hình phải chấm cùng các ID test theo cùng thứ tự. Khi nhận điểm, phải biết nó là của lớp `RISK`.

## 7. Chặng D — triển khai và kiểm tra PrefixSpan

1. Mã `L` cho 1–2, `M` cho 3, `H` cho 4–5. `DEMO-A` cho `HHHHMHHLHL` chứa `HLL` ở vị trí 7, 8, 10. Các vị trí là chỉ số đếm từ 1. Một sản phẩm khớp nhiều lần vẫn chỉ đóng góp một vào support. [Bài báo PrefixSpan](https://www.cs.sfu.ca/~jpei/publications/spg.pdf)
2. Trong `mine_patterns`, tập chiếu ban đầu gồm `(sequence, 0)` cho mỗi sản phẩm train. Với mỗi tiền tố, thử thêm `L/M/H`, tìm lần khớp sớm nhất sau vị trí bắt đầu và giữ phần còn lại. Support count là số sản phẩm còn khớp. Khi support thấp, dừng nhánh. Tính ngưỡng `ceil(Decimal(str(min_support)) * n_train)`. Chỉ xuất mẫu độ dài 2–3. Giữ thứ tự `(len(pattern), pattern)`. Trường hợp một ký hiệu mỗi sự kiện và khoảng cách tùy ý cho phép dùng lần khớp sớm nhất.
3. Ghi `patterns.json` với schema, số train, ngưỡng, khoảng độ dài và danh sách gồm `pattern`, `feature_name`, `support_count`, `support_ratio`. Kiểm mẫu duy nhất, đúng alphabet, tên cột, thứ tự, ngưỡng đếm và support ratio. Tên `HLL` là `pattern_H_L_L`. Giữ mẫu 100% support và ghi số cột hằng khi phân tích.
4. `contains_pattern` chỉ dò dãy con. Tạo cờ 0/1 cho từng mẫu đã học, nối sau sáu cột. Khai phá đúng một lần trên outer train và dùng lại cùng danh sách/cặp ma trận cho CatBoost và XGBoost. Nếu không có mẫu đạt ngưỡng, giữ sáu cột cho hai bản mở rộng và ghi `n_patterns=0`.
5. Test `HMLL`, `LHL`, `HHM` cho `HL=2`, `HLL=1`; ngưỡng 50% chỉ giữ `HL` trong hai mẫu này. Test thêm support ngay biên, hai sản phẩm lịch sử giống nhau, `LLL` chỉ ở test, đổi lịch sử test không đổi từ điển, và đổi tương lai với từ điển cố định không đổi các cờ. Đối chiếu với cách liệt kê vét cạn 36 ứng viên độ dài 2–3 trên fixture nhỏ.

**Điều kiện đạt.** Hai mô hình chuỗi cùng nhận một bộ cột và số hàng. Lưu được từ điển và dựng lại đúng thứ tự cột sau khi nạp. Kết quả test chứng minh không học mẫu từ outer test. Tối ưu gộp chuỗi trùng bằng multiplicity chỉ áp dụng nếu bước khai phá là nút chậm và test chứng minh kết quả tương đương.

## 8. Chặng E — chia fold, tạo kết quả và đo hiệu năng

### 8.1 Viết vòng lặp đánh giá

1. `read_products` kiểm schema, ID, nhãn, lịch sử, hash manifest đi cùng bảng nếu có. Sắp tăng dần theo `parent_asin`. Dựng danh sách `(ID, lịch sử, nhãn)` theo thứ tự chuẩn và giữ cùng chỉ số khi cắt `X`, `y` và chuỗi.
2. Chia bằng `StratifiedKFold(n_splits=10, shuffle=True, random_state=split_seed)`. Lưu `folds.csv` theo cột `parent_asin,fold_id,label`, UTF-8/LF, fold 1–10. `--fold 1` tạo toàn bộ phân hoạch rồi chỉ chạy một lượt. Với `--folds-file`, kiểm header, mã duy nhất, đủ và chỉ chứa mã của bảng gốc, nhãn đúng, fold trong miền và mỗi fold có hai lớp. Chuẩn hóa thứ tự trước khi hash. Lưu hash bảng nguồn khi nhập phân hoạch. [StratifiedKFold](https://scikit-learn.org/stable/modules/generated/sklearn.model_selection.StratifiedKFold.html)
3. Mỗi fold tạo train từ chín phần còn lại và test từ phần của fold. Kiểm giao mã bằng rỗng. Xuất ARFF cơ sở khi có J48 hoặc khi xuất cặp demo fold 1. Xuất bảng sản phẩm train/test của fold 1. Nếu có mô hình chuỗi, fit từ điển chỉ từ train, dựng hai ma trận mở rộng và xuất ARFF mở rộng cho fold 1. Ghi pattern mỗi fold có dùng chuỗi.
4. Với từng model đã chọn, lấy đúng ma trận/ARFF, khởi tạo mới, fit và chấm test. Giữ ID, nhãn thật, điểm và nhãn dự đoán. Trước khi chuyển fold, kiểm mỗi model có đúng danh sách ID test, đúng thứ tự và nhãn khớp bảng chuẩn.
5. Sau khi ghi, mở lại CSV. Khóa `(fold_id,model,parent_asin)` phải duy nhất. Tập khóa bằng tích mỗi model đã chọn với các mã test thực tế. Với CV đầy đủ, mỗi model chấm mỗi mã đúng một lần. Tính lại chỉ số từ điểm đã ghi trước khi đặt `complete_cv=true`. Giá trị `true` nghĩa là chạy đủ 10 fold cho các model khai báo. Run chính còn phải có **đủ năm ID**, dù CV tập con vẫn có thể hoàn tất.

### 8.2 Xuất đủ các tệp bằng chứng

| Tệp | Nội dung cần kiểm |
|---|---|
| `predictions.csv` | `fold_id,parent_asin,model,y_true,y_pred,p_risk`. Hai nhãn mã 0/1. Ghi đủ độ chính xác của điểm. |
| `metrics_by_fold.csv` | `fold_id,model,n_train,n_test,n_positive_test,n_features,n_patterns,accuracy,ap_risk,risk_prevalence,macro_f1,precision_risk,recall_risk,tn,fp,fn,tp,fit_ms,predict_ms,predict_ms_per_product,sequence_plus_predict_ms_per_product`. |
| `stage_times_by_fold.csv` | `fold_id,arff_write_ms,arff_load_ms,mine_ms,transform_train_ms,transform_test_ms`. Mỗi công đoạn chung xuất một lần. |
| `summary.csv` | Một dòng mỗi model, số fold, số fold có AP hợp lệ, trung bình và SD mẫu các chỉ số, tổng TN/FP/FN/TP. |
| `paired_deltas.csv` | `comparison,fold_id,metric,reference_model,candidate_model,delta`. Ghép các model theo đúng fold và dữ liệu. |
| `run_info.json` | Phiên bản, mode, `complete_cv`, danh sách ID/fold, config hiệu lực và hash, hash dữ liệu và fold, chính sách huấn luyện, phiên bản môi trường, số luồng, tham số thực tế, phạm vi đo và hash từng bảng kết quả cốt lõi. |
| `fold_01/` | Bảng train/test sản phẩm, ARFF cơ sở và, khi có cấu hình chuỗi, ARFF mở rộng cùng `patterns.json`. Các fold sau có ARFF cơ sở khi J48 chạy và từ điển khi dùng chuỗi. |

Tính dòng ngoài header. Với đủ 5 model và 10 fold, dự kiến `5 × N` dự đoán, 50 dòng chỉ số, 5 dòng tổng hợp. Với fixture `N=20`, lần đầy đủ cho 100 dự đoán, 50 chỉ số và 5 tổng hợp. Một fold fixture có hai sản phẩm test, cho 10 dự đoán và 5 chỉ số. CSV dùng ô trống cho chỉ số không áp dụng. JSON dùng `null`.

### 8.3 Tính số liệu và giải thích năm phép đối chiếu

1. `ap_risk=average_precision_score(y_true,p_risk)` trước ngưỡng. Tính `risk_prevalence=positive/n_test`, là mốc AP của một điểm dự đoán hằng khi có hai lớp. Gọi đúng tên Average Precision. Với test độc lập một lớp, để AP trống, ghi lý do và giữ dự đoán, Accuracy, ma trận cùng các chỉ số ngưỡng. [Average Precision](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)
2. Dùng `accuracy_score`, `f1_score(..., labels=[0,1], average="macro", zero_division=0)`, `precision_score` và `recall_score` với `pos_label=1, zero_division=0`. Ma trận dùng `confusion_matrix(..., labels=[0,1])` cho `[[TN,FP],[FN,TP]]`. Tổng bốn ô bằng `n_test`. `FP` là cảnh báo nhầm, `FN` là bỏ sót.
3. Lấy mean không trọng số theo fold. SD dùng `ddof=1` khi có ít nhất hai giá trị. Cộng từng ô ma trận qua fold. Nếu tính chỉ số từ ma trận gộp hoặc AP gộp các điểm out-of-fold, ghi tên riêng. Giá trị chính vẫn là mean AP từng fold.
4. Tính chênh ứng viên trừ mốc trên cùng fold cho `catboost−j48`, `xgboost−catboost`, `catboost_prefixspan−catboost`, `xgboost_prefixspan−xgboost` và `xgboost_prefixspan−catboost_prefixspan`. Kiểm cặp có đủ hai model và chỉ số hợp lệ. Báo độ lớn, chiều, độ dao động giữa các fold, FP/FN và chi phí. Cùng fold là thiết kế ghép cặp, các tập train có chồng lấp, vì vậy đọc kết quả theo độ nhất quán quan sát được.

### 8.4 Đo và tối ưu đúng nút thắt

- Dùng `perf_counter()` cho fit, chấm batch, viết/nạp ARFF, khai phá, biến đổi train, biến đổi test. Quy đổi ms. `predict_ms_per_product` là chi phí bình quân khi chấm cả test. Bản chuỗi báo thêm `(transform_test_ms + predict_ms)/n_test`. Khi tính tổng cả run, cộng phần dùng chung đúng một lần.
- Chạy tuần tự trên cùng máy và giữ số luồng boosting như config. Ghi J48 chấm từng hàng, boosting chấm theo lô, phiên bản và thông tin máy. Thời gian khởi động JVM, đọc/ghi và fit là các đại lượng có phạm vi khác nhau. Nếu cần demo độ trễ, đo **một sản phẩm** cùng truy vấn, có làm nóng và số lần lặp cố định, báo median và p95. Ghi cold start riêng nếu đo.
- Tối ưu thứ tự **đo smoke → xác định công đoạn lớn nhất → thay một yếu tố → đối chiếu hash/điểm/kết quả → đo lại**. Trước tinh chỉnh, ưu tiên giữ một JVM, tái dùng ma trận cơ sở, một PrefixSpan mỗi fold, SQLite theo lô, đọc raw tuần tự và tránh lưu mọi model của mọi fold vào RAM. `arff` fold 1 và dữ liệu demo phục vụ kiểm chứng. Các tệp khác có thể tái tạo từ run có provenance.

## 9. Chặng E — nghiệm thu cặp train/test riêng

**Chuẩn bị.** Sau khi có fold 1, dùng cùng cặp dữ liệu đã xuất. Tạo một thư mục có khoảng trắng **ngoài `code`**. Chép bốn tệp `train_products.csv.gz`, `test_products.csv.gz`, `train_base.arff`, `test_base.arff` vào đó. Dùng cấu hình đúng của run cố định để so kết quả. Yêu cầu này nằm ở phần “Double check” của đề PDF gốc. [Đề gốc, trang 2](<Project Assignment.2026.pdf#page=2>)

1. Chế độ `products` nhận `.csv` hoặc `.csv.gz`, kiểm mỗi bảng, train đủ hai lớp, cả hai có mẫu, hai tập ID rời, tệp khác nhau theo `Path.samefile`. Sắp riêng mỗi bảng theo `parent_asin` và dùng chung `evaluate_partition`. Ghi `mode="explicit_split"`, `input_format="products"`, `fold_id=1`, kích thước và hai hash đầu vào.
2. Chế độ `arff` kiểm schema chính xác của sáu cột và lớp, rồi kiểm hai header bằng API đã sửa. Chỉ nhận J48. Lấy nhãn thật trước khi bỏ giá trị lớp, giữ thứ tự hàng và tạo ID `ARFF-000001`… Nếu hai tệp khác nhau có cùng hash, ghi cảnh báo. ARFF cơ sở không có mã sản phẩm, nên việc kiểm giao theo ID thuộc chế độ bảng.
3. Từ thư mục gốc chép tệp fold 1 và chạy các lệnh tương đối, tuyệt đối bên dưới. Chọn thư mục bản sao và tên output mới khi thử lại. Kiểm `$LASTEXITCODE` sau mỗi lần.

```powershell
$outside = '.\Demo Train Test'
$config = '.\code\config.appliances.json'
$sourceFold = '.\code\runs\experiment_01\fold_01'
New-Item -ItemType Directory -Path $outside -ErrorAction Stop | Out-Null
$splitFiles = 'train_products.csv.gz','test_products.csv.gz','train_base.arff','test_base.arff'
foreach ($name in $splitFiles) {
    Copy-Item -LiteralPath (Join-Path $sourceFold $name) -Destination $outside -ErrorAction Stop
}
$absolute = (Resolve-Path -LiteralPath $outside).Path
& '.\code\run.cmd' evaluate-split --input-format products --train "$outside\train_products.csv.gz" --test "$outside\test_products.csv.gz" --config $config --out '.\code\runs\paths-relative'
if ($LASTEXITCODE -ne 0) { throw 'Cặp bảng đường dẫn tương đối thất bại' }
& '.\code\run.cmd' evaluate-split --input-format products --train (Join-Path $absolute 'train_products.csv.gz') --test (Join-Path $absolute 'test_products.csv.gz') --config $config --out '.\code\runs\paths-absolute'
if ($LASTEXITCODE -ne 0) { throw 'Cặp bảng đường dẫn tuyệt đối thất bại' }
& '.\code\run.cmd' evaluate-split --input-format arff --train (Join-Path $absolute 'train_base.arff') --test (Join-Path $absolute 'test_base.arff') --config $config --out '.\code\runs\paths-weka'
if ($LASTEXITCODE -ne 0) { throw 'Cặp ARFF thất bại' }
```

4. So dự đoán `products` theo `(model,parent_asin)`, hash từng tệp, nhãn và điểm trong sai số `rel_tol=1e-6`, `abs_tol=1e-7`. Đối chiếu thêm với fold 1 của CV cố định. Chế độ ARFF so J48 theo thứ tự dòng. Thử xáo hàng CSV và xác nhận output sau chuẩn hóa vẫn cùng thứ tự. Báo riêng thời gian giữa các lần, vì nó có thể dao động.
5. Chạy ca lỗi với đường dẫn thiếu, hai đường dẫn cùng tệp, mã giao nhau, train một lớp, header sai và output đã tồn tại. Chạy test một lớp để kiểm AP trống. Chế độ explicit split có một lượt và `complete_cv=false`. CV 10 fold là nguồn số liệu chính của báo cáo.

## 10. Lệnh chạy fixture và dữ liệu thật

Các lệnh dưới được dùng **sau khi từng module tương ứng đã triển khai**. Chạy từ `code` với `Invoke-ProjectPython` ở Mục 3. Lần chạy lại đặt tên thư mục mới để giữ bằng chứng các lần trước.

### 10.1 Chạy hết đường đi trên fixture

```powershell
Invoke-ProjectPython -m unittest discover -s tests -v
Invoke-ProjectPython smoke_weka.py
Invoke-ProjectPython make_fixture.py
Invoke-ProjectPython main.py prepare --raw .\data\fixtures\reviews.jsonl --out .\data\fixtures\prepared
$fixtureProducts = '.\data\fixtures\prepared\products.csv.gz'
Invoke-ProjectPython main.py evaluate --products $fixtureProducts --out .\runs\fixture-smoke --fold 1
Invoke-ProjectPython main.py evaluate --products $fixtureProducts --folds-file .\runs\fixture-smoke\folds.csv --out .\runs\fixture-full
$fixtureFold = '.\runs\fixture-full\fold_01'
Invoke-ProjectPython main.py evaluate-split --train "$fixtureFold\train_products.csv.gz" --test "$fixtureFold\test_products.csv.gz" --out .\runs\fixture-split
Invoke-ProjectPython main.py train --products $fixtureProducts --evaluation-run .\runs\fixture-full --out .\runs\fixture-models
$ids = 'j48','catboost','catboost_prefixspan','xgboost','xgboost_prefixspan'
foreach ($id in $ids) {
    Invoke-ProjectPython main.py predict --model $id --model-dir .\runs\fixture-models --input .\data\demo_history.json
}
```

Đọc trạng thái, kiểm số dòng Mục 8, đối chiếu cặp sản phẩm với fold 1 và nạp lại đủ năm tệp. Chạy ca `train --evaluation-run` trỏ vào `fixture-smoke` để kiểm chương trình từ chối run thiếu fold. Kết quả fixture chỉ dùng để kiểm phần mềm.

### 10.2 Từ smoke thật đến kết quả dùng trong báo cáo

```powershell
$config = '.\config.appliances.json'
$rawUrl = 'https://huggingface.co/datasets/McAuley-Lab/Amazon-Reviews-2023/resolve/8625e87e5ec693ccba0a00931016df5e8884cab7/raw/review_categories/Appliances.jsonl'
$products = '.\data\prepared\products.csv.gz'
$primaryRun = '.\runs\experiment_01'
Invoke-ProjectPython main.py prepare --raw .\data\raw\Appliances.jsonl --config $config --source-url $rawUrl --out .\data\prepared
# Dừng tại đây để đọc dữ liệu, đối soát và xác nhận đủ hai lớp trước khi chạy tiếp.
Invoke-ProjectPython main.py evaluate --products $products --config $config --out .\runs\appliances-smoke --fold 1
# Kiểm tệp, số hàng, thời gian và bộ nhớ của fold smoke trước khi chạy đủ.
Invoke-ProjectPython main.py evaluate --products $products --config $config --folds-file .\runs\appliances-smoke\folds.csv --out $primaryRun
```

Chạy từng nhóm lệnh và dừng thủ công ở hai mốc ghi chú. Nếu nguồn là `.gz`, dùng đúng đường dẫn và URL thực tế. Trước lần đầy đủ, chốt config và quyết định có làm thí nghiệm tối ưu nội bộ hay giữ phần mở rộng sau. Với run chính, kiểm `complete_cv`, hash, năm ID, số dòng, tính lại chỉ số và chạy nghiệm thu đường dẫn ở Mục 9. Khi đọc smoke thật để chuẩn bị chạy lớn, dùng log cơ khí và timing để phát hiện lỗi và dự toán, giữ thiết kế so sánh đã chốt.

## 11. Chặng F — đóng gói, nạp và dự đoán bằng mô hình bản cuối

### 11.1 Train theo cấu hình đã đánh giá

1. Dùng `mode="cv"` để ghi một run cross-validation. `train --evaluation-run` đọc `run_info.json`, yêu cầu đúng mode này, `complete_cv=true`, hash bảng đầu vào trùng, model được chọn có đủ 10 fold và hash các bảng kết quả cốt lõi khớp. Lấy cấu hình đã lưu. Nếu truyền thêm `--config`, hash hiệu lực phải khớp. `--models` có thể lấy tập con từ run đầy đủ. Với `train` độc lập, dùng config cố định từ người dùng hoặc mặc định.
2. Bản chính lưu `training_policy="fixed_v1"`. Dựng lại sáu cột trên toàn bộ bảng có nhãn. Với cấu hình chuỗi, fit lại **một** từ điển trên toàn bộ dữ liệu huấn luyện cuối, lưu `patterns_final.json` và tái dùng ma trận cho hai họ boosting. Lần hoàn thiện từ run tinh chỉnh áp dụng lại chính sách trong Mục 12.
3. Xuất lần lượt `DECISIONTREE.model`, `CATBOOST.cbm`, `CATBOOST_PREFIXSPAN.cbm`, `XGBOOST.ubj`, `XGBOOST_PREFIXSPAN.ubj`. J48 dùng `Classifier.serialize` với header `Instances.template_instances(train_instances, capacity=0)`, xác nhận có 0 hàng và vẫn giữ class/schema. Hai mô hình CatBoost dùng `save_model(..., format="cbm")`. XGBoost dùng `save_model` với đuôi `.ubj`. [API header Weka rỗng](https://fracpete.github.io/python-weka-wrapper3/weka.core.html#weka.core.dataset.Instances.template_instances) · [CatBoost save_model](https://catboost.ai/docs/en/concepts/python-reference_catboost_save_model) · [XGBoost Model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html)
4. Ghi `model_metadata.json` có phiên bản schema input/feature/model, hash bảng train và config, training policy, hash run info nguồn, phiên bản thư viện, `history_count=10`, `timestamp_unit="ms"`, ánh xạ lớp và ký hiệu. Mỗi model ghi ID, thuật toán, tên và hash tệp, thứ tự cột, ngưỡng, tham số và số luồng thực tế. Model chuỗi ghi thêm đường dẫn tương đối và hash từ điển. Manifest liệt kê thành phần cần tái lập.
5. Ghi `model_verify.json` từ vài lịch sử với xác suất trước khi lưu cho từng model. Nạp lại và chấm qua đúng đường đi của `predict`. Chỉ công bố thư mục khi đã xác nhận cùng xác suất trong sai số `rel_tol=1e-6, abs_tol=1e-7` và cùng nhãn. Thử thay hash, đảo thứ tự cột, đổi tệp mẫu và cho metadata trỏ ra ngoài thư mục, rồi kiểm chương trình báo lỗi trước khi nạp.

### 11.2 Dự đoán ở tiến trình mới

1. Đọc đúng một object JSON có `parent_asin`, `history_ratings` và `history_timestamps_ms`. Dùng validator chung về đúng 10 phần tử, kiểu số sao, timestamp mili giây hợp lệ và thứ tự. Lấy cấu hình suy luận từ metadata của model, kiểm schema và hash trước khi dựng `X`.
2. J48 nạp classifier và header rỗng, tạo ARFF một dòng với lớp `?`, kiểm schema và `equal_headers` theo Mục 6. Boosting dựng `(1,d)`, nạp đúng họ, đối chiếu cột và khôi phục thiết lập CPU/số luồng từ metadata. Với XGBoost, kiểm `device/n_jobs` thực tế sau `load_model`, đặt lại từ metadata nếu cần. Với CatBoost, truyền `thread_count` khi dự đoán. [XGBoost Model IO](https://xgboost.readthedocs.io/en/stable/tutorials/saving_model.html) · [CatBoost predict_proba](https://catboost.ai/docs/en/concepts/python-reference_catboostclassifier_predict_proba)
3. Lấy điểm hữu hạn trong `[0,1]`, áp ngưỡng lưu và in JSON đúng các khóa `parent_asin`, `model`, `p_risk`, `threshold`, `predicted_label`. Kiểm stdout thực tế bằng tiến trình riêng. Nếu JVM ghi log lên stdout, xử lý ở nhánh J48 và kiểm lại. Chuyển Java `System.out` sang `System.err` ngay sau JVM start nếu log phát sinh từ Java; nếu có log giai đoạn khởi động không thể chuyển kịp, chạy nhánh nội bộ qua tiến trình có capture và chỉ tiến trình CLI công bố JSON cuối. Chọn cách đơn giản nhất vượt qua phép thử thực tế.
4. Từ `code`, huấn luyện bản chính bằng `Invoke-ProjectPython main.py train --products $products --evaluation-run $primaryRun --out .\models`. Sau đó sao chép **cả thư mục** sang một vị trí có khoảng trắng ở ngoài `code`. Chạy `run.cmd predict --model <id> --model-dir <thư-mục-mới> --input <demo_history.json>` từ ngoài `code` cho đủ năm ID. So điểm và nhãn với `model_verify.json` theo cùng một lịch sử.

**Điều kiện đạt.** Cả năm nhị phân và metadata dùng được ở đường dẫn mới. `predict` chỉ ghi một object JSON, nhập thiếu phần tử báo mã 2, và run một fold hoặc hash không khớp bị từ chối khi dùng làm nguồn huấn luyện bản cuối.

## 12. Nhánh mở rộng sau bản chính

### 12.1 Tinh chỉnh có kiểm soát

1. Giữ run `fixed_v1` làm bằng chứng chính. Khi kích hoạt `--tune`, tạo run riêng, dùng đúng `folds.csv`. Tên chính sách là `shared_base_grid_v1`. Lưu thứ tự ứng viên và quy tắc chọn từ đầu. Chỉ bật khi có thời gian và máy cho toàn bộ ngân sách.
2. Trong mỗi outer train, chia 3 inner fold phân tầng dùng thứ tự ID chuẩn và cùng seed. Ở mỗi họ boosting được chọn, thử tích của độ sâu `{3,4,6}` với cặp `(learning_rate, số cây)` `(0.03,500)`, `(0.05,300)`, `(0.10,150)`. Dùng **sáu cột cơ sở** trong tìm kiếm kể cả khi chỉ chọn bản chuỗi của họ đó. Vì chính sách tìm trên cột cơ sở, không cần học PrefixSpan trong inner loop. Nếu thử chỉnh support hoặc dùng cột chuỗi lúc tìm, học lại từ điển riêng trên mỗi inner train và đăng ký chính sách khác. [Nested cross-validation](https://scikit-learn.org/stable/auto_examples/model_selection/plot_nested_cross_validation_iris.html)
3. Chọn AP inner trung bình lớn nhất. Sai khác trong `1e-12` so với ứng viên điểm cao nhất thì ưu tiên cây nông, ít cây, rồi thứ tự kê khai. Ghi `inner_search.csv` và `selected_params_by_fold.json`. Refit model trên outer train, hai biến thể cùng họ dùng chung tham số đã chọn. Khai phá từ outer train nếu cần và chỉ chấm outer test một lượt.
4. Với hai họ, dự toán `9 × 3 × 2 = 54` fit tìm kiếm mỗi outer fold, tức **540 fit tìm kiếm** ngoài 50 fit ngoài khi chạy đủ năm cấu hình. Nếu dùng chính sách này cho bản cuối, tìm lại trên toàn bộ dữ liệu huấn luyện bằng inner 3 fold, thêm tối đa 54 fit tìm kiếm và các fit cuối được chọn. Lập lịch theo thời gian đo trên một fold. Ghi thời gian search riêng với fit.
5. Dùng `train --evaluation-run` trỏ vào run chọn để lặp chính sách trên toàn bộ train. Quy tắc chọn một model thắng cũng phải có outer test độc lập với quá trình chọn hoặc đánh giá bằng thủ tục nested bao gồm bước chọn họ. Khi đọc các cấu hình đã định trước, vẫn được báo so sánh ghép cặp của từng cấu hình. Thử trọng số lớp, early stopping và ngưỡng theo các run có giả thuyết riêng và chọn bằng inner validation.

Nếu thực hiện nhánh này, chạy từ `code` với các biến ở Mục 10. Hai lệnh dùng thư mục mới để giữ nguyên bộ kết quả chính.

```powershell
$tunedRun = '.\runs\experiment_tuned'
Invoke-ProjectPython main.py evaluate --products $products --config $config --folds-file "$primaryRun\folds.csv" --tune --out $tunedRun
Invoke-ProjectPython main.py train --products $products --evaluation-run $tunedRun --out .\models_tuned
```

### 12.2 Neural và phép thử theo lịch

- **MLP:** đối chứng trên cùng sáu cột hoặc cùng ma trận mở rộng, dùng `32 → 16 → 1`, ReLU và `BCEWithLogitsLoss`. Fit scaler cột số từ train tương ứng, giữ cờ 0/1 và lưu scaler cùng model. Chọn epoch trên validation trong train. Chạy cùng outer fold và báo thành run riêng.
- **CNN 1D:** đầu vào 10 vị trí gồm one-hot 5 mức sao và `log1p` của khoảng cách ngày, vị trí đầu gap 0. Thử hai Conv1D nhỏ 16 bộ lọc kernel 3, giữ vị trí khi ghép với 6 cột. Để biết kiến trúc có giúp, cho đối chứng cây đọc cùng thông tin gồm 6 cột + 10 điểm theo vị trí + 9 gap, với biến đổi gap tương ứng nếu cần đối chiếu chặt hơn. Ghi hình tensor, seed, scaler, checkpoint, thư viện và điều kiện CPU/GPU.
- **Mô hình bảng học sâu khác:** TabM hoặc TabM-mini chỉ chạy khi đã tái lập xong bản chính và xác định câu hỏi về hiệu năng trên cùng cột. Với ứng viên pretrained như TabPFN hoặc TabICLv2, chốt checkpoint, điều kiện sử dụng, RAM và đường nạp lại trước khi lập run. [TabM](https://arxiv.org/abs/2410.24210)
- **Đánh giá theo lịch:** nếu muốn kết luận về mốc tương lai, lưu `t10` và `t15` trong bảng kiểm toán riêng theo mã. Chọn mốc `T` trước khi xem điểm. Train chỉ lấy `t15 < T`. Test lấy `t10 >= T` và quan sát đủ `t15`. Loại vùng giao mốc và báo số mẫu của mỗi nhóm. Kiểm ID rời và học mẫu từ train. Giữ phép thử này bên cạnh CV theo đề.

## 13. Chặng G — báo cáo, trình bày và nộp

### 13.1 Điền báo cáo bằng đầu ra đã kiểm toán

| Phần dự kiến | Nguồn điền và nội dung cần đạt |
|---|---|
| Introduction | Mục tiêu 10/5/2, `Appliances`, một nhóm `parent_asin` là một mẫu, câu hỏi về giá trị của chuỗi. |
| Data Pre-Processing | `data_profile.json`, manifest, hai biểu đồ, bảng từ raw đến sạch, thiếu/trùng/tie, nhãn, giá trị hợp lệ hiếm và các đẳng thức. Giải thích nhóm 10–14 lượt và nhóm đủ 15. |
| Classification/Prediction Algorithm | Đoạn ARFF, J48 gọi Weka từ Python, Accuracy/Precision/Recall và runtime thực tế của mốc J48. |
| Improvement of Results | Cấu hình CatBoost, XGBoost, cách khai phá và ghép mẫu. Phân tích năm phép đối chiếu, số cột, AP, Precision/Recall và chi phí. |
| Model Evaluation | Chia fold, chống rò rỉ, `summary.csv`, `paired_deltas.csv`, ma trận gộp, độ lệch chuẩn, phạm vi thời gian và ví dụ dự đoán sai. |
| Conclusions và References | Kết luận bằng số đã đo, giới hạn cùng danh mục, điều kiện đủ 15 lượt và chia theo sản phẩm. Dẫn dữ liệu và tài liệu thuật toán. |

Đọc mẫu PDF chính thức khi có. Dùng báo cáo từ run chính, có mã/hash truy ra bảng kết quả. Tìm một `FP` và một `FN` từ `predictions.csv`, lần lại lịch sử và điểm thật, giải thích tín hiệu nào xuất hiện trong đầu vào. Trình bày cả trường hợp PrefixSpan làm kết quả giảm hoặc chi phí tăng. Mở `report.pdf` và rà thứ tự trang, bố cục biểu đồ, font tiếng Việt nếu dùng, số liệu và tài liệu tham khảo trước khi nén.

### 13.2 Phân công và diễn tập

1. Người phụ trách dữ liệu bàn giao fixture, bộ đếm, manifest, EDA và mẫu đối chiếu bằng tay. Người phụ trách phương pháp bàn giao Weka, hai họ boosting, PrefixSpan, registry và kiểm tra lưu/nạp. Người phụ trách đánh giá bàn giao vòng fold, chỉ số, đường dẫn rời, báo cáo và gói nộp. Ghi người rà soát chéo cho từng đầu ra.
2. Demo theo thứ tự 10 lượt `DEMO-A` → cách gán nhãn bằng 5 lượt sau → `HLL` → ARFF và pattern của fold 1 → bảng kết quả thật → chạy một cặp train/test từ ngoài `code` → `predict` từ mô hình nhị phân. Giữ log thật để đối chiếu nếu thời gian demo ngắn.
3. Thử một lần ở máy hoặc tài khoản khác theo README. Người thử chỉ bắt đầu với ZIP, Python/JDK theo hướng dẫn và cặp dữ liệu đi kèm, rồi chạy lại đường dẫn tương đối, tuyệt đối và một mô hình đã di chuyển. Ghi điểm nghẽn vào README hoặc lệnh cài trước khi bàn giao.

### 13.3 Kiểm kê ZIP

```text
yourMemberIDs_Names/
├── report.pdf
└── code/
    ├── run.cmd, main.py, các module, README.md, requirements.txt
    ├── config.json, config.appliances.json
    ├── data/demo_history.json
    ├── data/prepared/                     # bảng đã chạy, manifest, hồ sơ và EDA
    ├── models/                            # năm binary, mẫu cuối, metadata, kiểm tra nạp
    └── runs/experiment_01/                # kết quả CV, hash, fold và cặp train/test mẫu
```

1. Kèm đúng `products.csv.gz` đã chạy, manifest nguồn, `folds.csv`, bảng dự đoán/chỉ số, kết quả đo thời gian và `fold_01` để chấm hai đường dẫn. Nếu giữ hash `run_info.json` trong metadata cuối, ZIP phải kèm đúng run đã dùng, kể cả run tinh chỉnh nếu chọn nó. Kèm raw theo quy định lab khi cần. Bỏ cache, `.venv`, SQLite tạm và run smoke khi đã có bằng chứng cần thiết.
2. Xác minh quy tắc tên thư mục gốc và kích thước ZIP với lab. Từ gói giải nén sang đường dẫn khác có khoảng trắng, tạo môi trường theo README, chạy thử, mở báo cáo và kiểm checksum dữ liệu/model. Đối chiếu số từng hàng bảng báo cáo với kết quả nguồn đã lưu.
3. Người được nhóm phân công nộp ZIP lên IU Blackboard theo hạn của giảng viên lab. Kiểm giao diện xác nhận đã nhận tệp và lưu bằng chứng nộp trong nhật ký nhóm. [Đề gốc, trang 2](<Project Assignment.2026.pdf#page=2>)

## 14. Rà soát kế hoạch với proposal, pipeline và đề gốc

| Kiểm tra | Dấu vết trong kế hoạch và điều kiện nghiệm thu |
|---|---|
| Step 1 — 15 điểm làm sạch, 5 điểm phân tích | Chặng C có raw đã ghim, bộ đếm, EDA, trường hợp bất thường, đầu ra có schema và số liệu đối soát. |
| Step 2 — Weka qua code và ARFF | Chặng A và D có JVM smoke, ARFF, J48, kiểm định header và lưu binary. Sửa `if not ...equal_headers(...)` trong ví dụ Proposal §5.3. Cùng lỗi này cần tránh khi kiểm cặp ARFF và header của mô hình đã lưu. |
| Step 3 — thuật toán thứ hai và khai phá chuỗi | CatBoost đáp ứng phần thuật toán thứ hai. XGBoost là đối chứng bổ sung. Hai bản chuỗi dùng cùng từ điển train và có test support, cột, rò rỉ. |
| Step 4 — 10 CV, số liệu, thời gian và báo cáo | Có chạy đủ 10 fold trên fixture để bắt lỗi tổng hợp rồi chạy đủ trên dữ liệu thật. Ghi `5 × N`, 50, 5 và tái tính chỉ số. Ghi timing theo công đoạn và phân tích FP/FN. |
| Đường dẫn train/test và executable | Mục 9 kiểm hai mode bằng cặp thực, cả tuyệt đối và tương đối từ ngoài `code`, có khoảng trắng và cùng cấu hình. Mục 13 thử ZIP giải nén tại vị trí khác. |
| Phối hợp, trình bày và gói nộp | Phân công, người chạy chéo, demo binary, lưu kết quả, report PDF và ZIP. Mẫu báo cáo PDF và quy định riêng của lab cần xác nhận khi chuẩn bị bản nộp. |

Các điểm đã điều chỉnh sau khi đối chiếu:

- **Lỗi kiểm tra ARFF.** Wrapper trả `None` khi tương thích. Dùng `is not None` để báo lỗi và test cả cặp hợp lệ, cặp khác nhau, cặp cùng sai schema. Lưu header rỗng khi đóng gói J48 và dùng đúng phép kiểm khi nạp lại. [API wrapper](https://fracpete.github.io/python-weka-wrapper3/weka.core.html#weka.core.dataset.Instances.equal_headers)
- **Yêu cầu nộp bổ sung.** Bản Markdown của đề thiếu đoạn kiểm đường dẫn và chỉ dẫn nộp ZIP. Kế hoạch áp dụng PDF gốc và kiểm chức năng này bằng cả hai định dạng đầu vào của pipeline. [Đề gốc](<Project Assignment.2026.pdf>)
- **Chống rò rỉ ở ba ranh giới.** 10 lượt tạo đầu vào, 5 lượt tương lai gán nhãn. Từ điển học từ outer train. Inner search hiện dùng sáu cột nên tránh việc khai phá lặp. Nếu sau này tìm trên cột chuỗi, toàn bộ phép học từ điển chuyển vào từng inner train. [Pipeline §7 và §11](Pipeline-Final-Project-Data-Mining.md)
- **Độ tin cậy khi chạy và tái lập.** Thử hết đường đi trên fixture, kiểm raw ghim bằng byte/hash, công bố output nguyên vẹn, đo chi phí trước khi tối ưu và refit từ đúng run CV. Giữ lần chạy cố định đủ năm model để so sánh và tái tạo từ bảng fold.

Mốc bắt đầu là **Chặng A**, với `smoke_weka.py` chạy đúng trên Windows. Việc dùng dữ liệu thật và nhận xét chất lượng chỉ bắt đầu sau khi fixture, hợp đồng dữ liệu, header Weka và chia fold đã qua các kiểm tra tương ứng.
