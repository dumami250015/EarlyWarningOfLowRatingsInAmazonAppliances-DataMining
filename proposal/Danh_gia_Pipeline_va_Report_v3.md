# Đánh giá lần 3 — "Early Warning of Low Ratings in Amazon Appliances" (report_2681e3.pdf)

> **Phạm vi**
> - Đã đọc: đề bài, template, proposal, kế hoạch triển khai, và bản report mới nhất (`report_2681e3.pdf`), đối chiếu với hai bản trước.
> - **Chưa có source code/log chạy**, nên phần Pipeline dựa trên số liệu và mô tả trong report.
> - Nhãn nhận định:
>   - **[Bằng chứng]**: số liệu có trong report (mình đã tự tính lại, xem Phụ lục).
>   - **[Suy luận]**: hệ quả logic từ số liệu.
>   - **[Giả thuyết]**: cần chạy thực nghiệm mới biết đúng hay không, không phải cam kết tăng điểm.

---

## 0. Tóm tắt điều hành

**Nhận định chung.** Đây là bản report trưởng thành nhất cho đến nay. Hầu hết các điểm lớn ở lần 2 đã được xử lý: có Logistic và so sánh ghép cặp với CatBoost, mô hình văn bản đa góc nhìn, bảng ablation theo nhóm đặc trưng, 5 mốc lịch, split theo cụm tiêu đề, độ trễ suy luận, chính sách theo ngân sách và theo chi phí, hàng chuẩn đối chiếu cho cost, oracle ước lượng từ dữ liệu, link GitHub, References có DOI, schema JSON, và kết luận trung thực. Phần còn lại không còn là "sửa lỗi lớn" mà là **(1) đặt kỳ vọng đúng về trần của bài toán, (2) khai thác nốt phần văn bản theo cách khác hẳn, (3) làm cho report nhất quán quanh mô hình thực sự được triển khai (Logistic text), và (4) vá các lỗ hổng trình bày/đóng góp nhóm.**

### Tình trạng các vấn đề đã nêu ở lần đánh giá trước

| Vấn đề lần 2 | Tình trạng | Ghi chú |
|---|---|---|
| Q1 CatBoost vs Logistic | **Đã xử lý** | Có cặp ghép 30 splits; kết luận Logistic. Còn thiếu vài cặp cần thiết (xem P5) |
| Q2 Văn bản thô | **Đã xử lý phần lớn** | 5 view + 5 điểm review-level; text-only AP 0.5072. Còn dư địa (P2) |
| Q3 Metadata tĩnh | **Đã xử lý** | Thử như sensitivity (+0.0034), loại khỏi bản triển khai |
| Q4 PrefixSpan | **Đã xử lý** | Rich sequences −0.0001, chuyển thành công cụ mô tả |
| Q5 Chính sách vận hành | **Xử lý phần lớn** | Có budget, hàng chuẩn, độ nhạy tỷ lệ chi phí. Còn lẫn CatBoost/Logistic (P6) |
| Q6 Lát cắt `low_count` | **Đã xử lý** | Table 12; còn "specialist" chưa được mô tả |
| Q7 Drift theo thời gian | **Cải thiện nhiều** | 5 mốc + proxy-family split; model nào chưa nêu (P7) |
| Q8 Nhãn / oracle | **Đã xử lý** | Binomial, partial-label, oracle α=0.946, β=6.101; chưa dùng trong kết luận (P1, P9) |
| Q9 Screen Weka | **Đã xử lý** | Nested selector, RF depth 6, đo tie của J48 |
| Q10 Ablation/tuning | **Đã xử lý** | Table 8, tuned CatBoost; kết quả cho thấy cần cắt bớt đặc trưng (P4) |
| Q11 Selection bias | **Đã xử lý** | Partial-label 4,109 sản phẩm: +0.0000 |
| Q12 Timing/latency | **Đã xử lý** | 11.04 ms/sản phẩm; stacking 52 s/fold (P3) |
| Q13 Tái lập | **Cải thiện** | GitHub, JDK 17 duy nhất, schema; Unix chưa kiểm thử |
| Report: **đóng góp thành viên** | **Vẫn chưa có** | Ảnh hưởng 20 điểm |
| Report: "original/revised" | **Đã bỏ** | Nhưng còn 3 chỗ "earlier" trỏ tới nội dung đã bị xóa (B.2) |
| Report: References | **Đã xử lý** | Có DOI; còn mục thiếu/dư (B.5) |

### 10 phát hiện quan trọng nhất của bản mới

| # | Phát hiện | Mục |
|---|---|---|
| 1 | **Đã tiến sát trần.** Oracle mô phỏng (α=0.946, β=6.101) cho AP 0.589; Logistic text đạt 0.5326, tức khoảng **86% oracle** theo AP chuẩn hóa. Dư địa còn lại ≈ 0.056 AP và chỉ một phần nhỏ có thể lấy được. Report **chưa dùng con số này** trong abstract/kết luận. | P1 |
| 2 | **Text và rating trùng thông tin nhiều.** Text-only AP 0.5072 ≈ numeric Logistic 0.5112, nhưng gộp lại chỉ 0.5326 (+0.0214). Probe n-gram cho thấy mô hình text chủ yếu học **sắc thái cảm xúc** (great, perfect, awesome, poor), tức thứ mà số sao đã chứa. | P2 |
| 3 | **Chi phí text cực lớn so với phần còn lại.** Stacking text = 52.25 s/fold, chiếm 98.6% thời gian fold của Logistic text (fit mô hình chỉ 0.74 s). All-text-views (0.5072) gần như bằng một view đơn lẻ (word+char 0.5064). | P3 |
| 4 | **Phần lớn đặc trưng numeric bổ sung không đóng góp.** Trong Table 8, chỉ `recency` giúp rõ (+0.0024); `gaps`, `variant`, `reviewer`, `verified`, `length` không giúp hoặc làm giảm nhẹ. | P4 |
| 5 | **CatBoost không còn lý do tồn tại ở bản triển khai.** Chênh −0.0028 [−0.0080, +0.0024] (cận trên chỉ +0.0024), tốn 6.8 s fit so với 0.74 s. Nhưng Table 5 còn thiếu các cặp cần thiết cho mô hình được chọn (Logistic text vs Logistic context/base, vs Weka). | P5 |
| 6 | **Chính sách vận hành báo cho CatBoost, còn mô hình triển khai là Logistic text.** Abstract trộn hai mô hình (budget của Logistic, F2 của CatBoost). F2 cũng tệ hơn cả ngưỡng 0.5 về cost (0.478 > 0.440). | P6 |
| 7 | **Lợi ích văn bản qua thời gian ổn hơn bản trước** (+0.008 đến +0.017) nhưng 2/5 mốc có CI chứa 0, các tập test chồng lấp, và report không nói model nào được dùng. Split theo cụm tiêu đề giữ được phần lớn lợi ích (+0.0152). | P7 |
| 8 | **Weka J48 "Step 2" là mô hình yếu nhất** (AP 0.3765, thấp hơn cả J48 mặc định 0.3818) và report gọi nó là "interpretable" nhưng **không hiển thị cây**. | P10 |
| 9 | **Figure 4 gây hiểu sai.** Mô hình dường như gần như không phụ thuộc vào `low share` (dải 0.18–0.21), trái với Figure 2 (7% → 63%). Nguyên nhân là can thiệp từng biến trong khi các biến tương quan (|r| đến 0.97) không đổi. | P12 |
| 10 | **Report còn thiếu:** đóng góp nhóm; mô tả phương pháp cho nhiều thí nghiệm chỉ xuất hiện ở phần kết quả (specialist, cụm tiêu đề, decision-date, recency weights, partial-label, binomial, Dirichlet, oracle); XGBoost và Conv1D xuất hiện không có định nghĩa/tham khảo; SD đổi định nghĩa mà không báo. | B |

### Nếu chỉ còn ít thời gian, làm đúng 6 việc

1. Thêm **đóng góp từng thành viên** và một đoạn nêu **oracle gap** vào abstract/kết luận.
2. Đồng bộ mọi bảng chính sách/lát cắt/lịch quanh **Logistic text** (mô hình triển khai), nêu rõ mô hình ở từng bảng.
3. Bổ sung các cặp còn thiếu vào Table 5 (xem P5) và nêu rõ CI chưa hiệu chỉnh Holm.
4. Xóa "earlier", XGBoost/Conv1D mồ côi; thêm mô tả phương pháp cho các thí nghiệm phụ.
5. Thay Figure 4 bằng can thiệp theo nhóm đặc trưng tương quan (hoặc hệ số Logistic).
6. Nếu còn thời gian chạy: thử **mô hình text phụ trợ huấn luyện trên ~2 triệu review** (P2); đây là hướng duy nhất còn nhiều khả năng đem lại lợi ích thật.

---

# PHẦN A — PIPELINE

## A.1. Bức tranh kết quả

### Thang tiến triển AP (10 fold, Table 4 và mục 5.5)

| Cấu hình | AP | AP chuẩn hóa* | % dư địa tới oracle** | Ghi chú |
|---|---:|---:|---:|---|
| Low share / Beta-Binomial | 0.4509 | 0.3234 | 65.5% | Chỉ dùng số review thấp (số liệu lần 2) |
| Dirichlet ordinal (5 mức sao) | 0.5053 | 0.3904 | 79.1% | Histogram sao |
| Weka J48 (default) | 0.3818 | 0.2383 | 48.3% | Chỉ ~15.5 giá trị điểm/fold |
| Weka J48 (Step 2) | 0.3765 | 0.2318 | 47.0% | Yếu nhất |
| Logistic base | 0.5112 | 0.3978 | 80.6% | Baseline tuyến tính |
| CatBoost base | 0.5070 | 0.3926 | 79.5% | Không hơn Logistic |
| Logistic context | 0.5143 | 0.4016 | 81.4% | +0.0031 |
| Logistic text | **0.5326** | 0.4241 | **85.9%** | Mô hình được chọn |
| CatBoost text | 0.5286 | 0.4192 | 84.9% | |
| Oracle (mô phỏng) | 0.589 | 0.4936 | 100% | Giả định độc lập |

\*AP chuẩn hóa = (AP − 0.1884) / (1 − 0.1884). \*\*% = AP chuẩn hóa / 0.4936 (AP chuẩn hóa của oracle). Mình tự tính.

**Cách đọc thẳng thắn:**

- **[Bằng chứng]** Từ "chỉ đếm review thấp" (0.4509) đến Logistic text (0.5326) là +0.082 AP. Từ Logistic base đến Logistic text là +0.0214. Phần lớn "tiến bộ" của dự án so với baseline tuyến tính là ở văn bản.
- **[Bằng chứng]** Khoảng cách tới oracle: 0.589 − 0.5326 = **0.056 AP**. Oracle ở đây biết xác suất thật của từng sản phẩm; mô hình thực chỉ thấy 10 review.
- **[Suy luận]** Ý nghĩa vận hành khiêm tốn hơn ý nghĩa thống kê: text nâng precision tại 5% ngân sách từ 73% lên 75% (khoảng +18 sản phẩm RISK được phát hiện thêm trên toàn cohort 17,868), tại 10% từ 60% lên 63% (khoảng +54).
- **[Bằng chứng]** Chính sách cost cho 0.376/sản phẩm, giảm 33.5% so với "không cảnh báo" (0.565) và 39.6% so với ngẫu nhiên cùng ngân sách (0.623).

### Điểm mạnh nên giữ

- Cross-fitting ở mọi bước học (text, review-level text, calibration, ngưỡng), với toàn bộ review của một sản phẩm luôn ở cùng một fold.
- Quy tắc chọn mô hình **khai báo trước** (cần lợi thế ≥ 0.003 và cận dưới CI > 0) và nhóm đã tuân thủ ngay cả khi kết quả đi ngược kỳ vọng (chọn Logistic).
- Báo kết quả âm: sequences (−0.0001), partial-label (+0.0000), specialist (+0.002), recency weights, decision-date.
- Chẩn đoán điểm hòa của J48 (15.5 giá trị điểm/fold; cận AP 0.3156–0.6943).
- Cost có hàng chuẩn ("No alerts", "Alert all", "Random, matched budget") và độ nhạy theo tỷ lệ chi phí.
- Latency suy luận đo thật (11.04 / 13.34 ms sau khởi động).
- Một sản phẩm cũng được chấm đúng cách trong schema JSON; có kiểm tra checksum và đường dẫn tương đối/tuyệt đối.

---

## A.2. Bản đồ nguyên nhân gốc của các hạn chế còn lại

```
AP ≈ 0.53 và gain nhỏ khi thêm thông tin
 ├─ Gần trần oracle (≈86%) ................................ P1
 ├─ Text trùng với rating (sentiment) ..................... P2
 ├─ Đặc trưng numeric bổ sung ít đóng góp ................. P4
 ├─ Nhãn đã khai thác hết (binomial, partial-label) ....... P9
 └─ Lớp sản phẩm 0–2 review thấp vẫn khó (AP ≈ 0.26) ...... P8
Trình bày / bằng chứng
 ├─ Policy/lát cắt/lịch chưa bám mô hình triển khai ....... P5, P6, P7
 ├─ Step 2 Weka là mô hình yếu nhất ....................... P10
 └─ Thống kê/diễn giải còn chỗ chưa chặt ................... P11, P12
```

**Hệ quả:** tăng AP thêm một cách ý nghĩa cần **thông tin text khác loại** (P2), không phải thêm bộ mô hình hay tuning. Còn lại, giá trị lớn nhất nằm ở **trình bày chặt, nhất quán và trung thực** những gì đã có.

---

## A.3. Phân tích chi tiết từng điểm yếu

### P1. Đã tiến sát trần: cần đặt kỳ vọng và đưa vào kết luận &nbsp;&nbsp;*(Ưu tiên: Cao)*

**Hiện trạng [Bằng chứng].** Mục 5.5: mô hình Beta-Binomial đồng thời cho (đếm review thấp trong 10 review đầu, đếm trong 5 review sau) cho α = 0.946, β = 6.101. Oracle mô phỏng: AP trung bình **0.589** (phân vị 0.572–0.607). Mô hình tốt nhất: 0.5326.

**Phân tích [Suy luận].**
- Trung bình p = α/(α+β) ≈ 0.134 và hệ số tương quan nội lớp ρ = 1/(α+β+1) ≈ 0.124 (mình tự suy từ α, β). Tức là chất lượng thật của sản phẩm khác nhau khá nhiều, nhưng với nhãn nhị thức 5 review, ngay khi biết p thì AP chỉ ≈ 0.59.
- Mô hình đã lấy khoảng 86% "phần dư địa chuẩn hóa" của oracle. Phần còn 14% (≈ 0.056 AP) gồm cả sự bất định của việc ước p từ 10 review, mà chỉ thông tin ngoài (text sâu hơn, metadata) mới cắt giảm được.
- Oracle dựa trên giả định **review độc lập có điều kiện** theo p. Thực tế có phụ thuộc (đợt review dồn, thay đổi nhà cung cấp), nên oracle có thể được vượt về nguyên tắc; vẫn nên coi nó là mốc tham chiếu, không phải biên cứng.

**Khắc phục.**
- Đưa vào **abstract và conclusion** một câu: "Logistic text đạt AP 0.533, so với 0.589 của oracle latent-risk mô phỏng (giả định độc lập)".
- Trình bày thang tiến triển (như bảng A.1) dưới dạng một hình duy nhất: baseline đếm → histogram sao → Logistic base → context → text → oracle. Hình này kể câu chuyện của cả dự án gọn hơn nhiều bảng rời.
- Trong mô tả hướng tương lai, nói rõ **mức tăng thực tế còn lại có lẽ không vượt xa vài phần trăm AP** nếu giữ cùng nguồn dữ liệu.

---

### P2. Text và rating trùng thông tin; text học "sắc thái" &nbsp;&nbsp;*(Ưu tiên: Cao, đây là hướng khai thác còn lại tốt nhất)*

**Hiện trạng [Bằng chứng].**
- Table 7 (text-only): All documents 0.4863; Four word views 0.5044; Word + char 0.5064; Review-level aggregates 0.4787; **All text views 0.5072**; LSA 24 chiều 0.4415.
- Numeric Logistic base: 0.5112; Logistic text (numeric + text): **0.5326**.
- Probe từ (một fold): dương tính (liên quan RISK): *doesn, broke, months, poor, work*; âm tính: *stars, great, perfect, minutes, awesome*.

**Phân tích [Suy luận].**
1. Text-only (không dùng số sao) đã đạt gần bằng mô hình chỉ dùng rating. Nhưng gộp cả hai chỉ tăng +0.0214 so với numeric và +0.0254 so với text-only. Hai nguồn **chồng lấp mạnh**: phần lớn văn bản mang sắc thái cảm xúc tương ứng với số sao.
2. Probe cho thấy "great, perfect, awesome" ở phía âm. Đó là sentiment chung, thứ mà `mean_rating`, `high_ratio` đã nắm. Chỉ *doesn, broke, months* gợi ý nội dung đặc thù lỗi bền (hỏng sau vài tháng).
3. Dùng thêm view không giúp: All views 0.5072 chỉ hơn Word+char 0.5064 (+0.0008) và chỉ hơn Four word views 0.5044 +0.0028; LSA (embedding tuyến tính từ chính 14k sản phẩm) tệ hơn hẳn. Biểu diễn bag-of-words trên ~14k sản phẩm đã gần bão hòa.
4. Mô hình text chỉ được huấn luyện trên **~14–16k nhãn cấp sản phẩm**, tín hiệu rất thưa (nhãn nhị phân nhiễu). Trong khi cùng dữ liệu có **~2.1 triệu review có nhãn sao** (nhãn mật độ cao, ít nhiễu) chưa được dùng để dạy mô hình hiểu văn bản.

**Khắc phục [Giả thuyết, theo thứ tự ưu tiên]:**

| Bước | Mô tả | Lý do |
|---|---|---|
| T1 | **Mô hình text phụ trợ cấp review**, huấn luyện trên ~2M review (nhãn: review đó ≤2 sao, hoặc sao dự đoán từ text), rồi tính cho từng review trong 10 review đầu: xác suất "phàn nàn", **và độ lệch giữa text và số sao** ("hidden dissatisfaction": review 4–5 sao nhưng văn bản tiêu cực). Gộp lên sản phẩm bằng max/mean/top-2/đếm. | Học ngôn ngữ phàn nàn từ nhãn dày thay vì từ 16k nhãn thưa; độ lệch text–sao là thông tin **bổ sung** cho rating thay vì trùng. |
| T2 | **Mô hình text học phần dư** của mô hình numeric: đưa điểm numeric OOF vào như offset (hoặc huấn luyện text trên sản phẩm nhưng với numeric là đồng biến trong cùng Logistic hợp nhất), thay cho stacking sau cùng. | Buộc text học cái rating chưa giải thích. |
| T3 | **Đặc trưng từ vựng bền vững** (lexicon): "after N months/years", "stopped working", "broke", "leak", "doesn't fit", "wrong part"; đếm số **review khác nhau** nhắc cùng một nhóm lỗi. | Rẻ, dễ diễn giải; probe đã gợi ý *months, broke*. |
| T4 | Embedding câu nhỏ sẵn có (tính một lần, không dùng nhãn) rồi Logistic OOF. | Bắt đồng nghĩa mà bag-of-words không bắt được. |
| T5 | Bỏ view thừa (xem P3) để dồn ngân sách tính toán cho T1/T4. | |

**Rào chắn leakage bắt buộc cho T1.** Mô hình phụ trợ chỉ được huấn luyện trên review của **sản phẩm không nằm trong fold test hiện tại**; với holdout lịch, chỉ dùng review **trước mốc cắt**. Với sản phẩm trong outer-train, tạo đặc trưng bằng **cross-fitting theo sản phẩm** (nếu không, mô hình đã "nhìn thấy" chính review đó và phân phối đặc trưng train khác test). Có thể thêm review của ~76k sản phẩm không thuộc cohort (dưới 15 review) làm dữ liệu huấn luyện cho mô hình phụ trợ.

**Gợi ý code T1 (mô hình phàn nàn cấp review, hash + SGD để chạy được trên i7-4790/7.9 GB):**

```python
import numpy as np
from sklearn.feature_extraction.text import HashingVectorizer, TfidfTransformer
from sklearn.linear_model import SGDClassifier

hv = HashingVectorizer(n_features=2**18, ngram_range=(1, 2), alternate_sign=False,
                       stop_words="english", lowercase=True, strip_accents="unicode")

def fit_complaint_model(train_texts, train_stars):
    X = hv.transform(train_texts)
    tf = TfidfTransformer(sublinear_tf=True).fit(X)
    y = (np.asarray(train_stars) <= 2).astype(int)
    clf = SGDClassifier(loss="log_loss", alpha=1e-6, class_weight="balanced",
                        max_iter=20, random_state=42)
    clf.fit(tf.transform(X), y)
    return tf, clf

def review_signals(tf, clf, texts, stars):
    p = clf.predict_proba(tf.transform(hv.transform(texts)))[:, 1]
    stars = np.asarray(stars)
    hidden = p * (stars >= 4)                  # văn bản tiêu cực dù cho 4–5 sao
    gap = p - (stars <= 2).astype(float)       # độ lệch text so với số sao
    return p, hidden, gap

def aggregate_product(p, hidden, gap):           # mảng độ dài 10 cho mỗi sản phẩm
    return {"cmp_max": p.max(), "cmp_mean": p.mean(),
            "cmp_top2": np.sort(p)[-2:].mean(), "cmp_last3": p[-3:].mean(),
            "hidden_max": hidden.max(), "hidden_cnt": float((hidden > 0.5).sum()),
            "gap_mean": gap.mean()}
```

**Kỳ vọng [Giả thuyết].** Tăng AP khả dĩ nhưng không lớn (dư địa tới oracle chỉ 0.056). Hãy đo bằng đúng protocol 3×10 hiện có và chấp nhận kết quả âm.

---

### P3. Chi phí tính toán của text và view dư thừa &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng] (Table 11).**

| Nhánh | Stack/fold | Fit | Score | Fold |
|---|---:|---:|---:|---:|
| Logistic text | 52,250 ms | 736 | 5 | 52,991 |
| CatBoost text | 52,250 ms | 6,801 | 15 | 59,066 |

- Stacking text chiếm **98.6%** thời gian fold của Logistic text.
- Bản trước (Context + text) ghi trung vị 8.25 s/fold; bản này 52 s/fold (~6×), do 5 view + SGD cấp review + chọn (C, min_df) trong fit partition.
- Table 7 cho thấy các view gần như trùng nhau.

**Khắc phục.**
- Ablation **drop-one-view** trong mô hình triển khai (Logistic text): bỏ lần lượt từng trong 10 cột điểm, giữ nhóm nhỏ nhất không làm giảm AP quá ngưỡng định trước (ví dụ ≤ 0.001, kiểm tra bằng paired CI).
- Chọn (C, min_df) bằng lưới nhỏ hơn hoặc dùng một cặp cố định cho các view phụ.
- Ghi vào report chi phí huấn luyện toàn bộ (≈ 9 phút cho 10 fold, ≈ 27 phút cho 3×10) và nêu rõ suy luận một sản phẩm chỉ ~11 ms.
- So sánh nhất quán timing giữa các lần chạy: CatBoost base fit từng là 1,612 ms (bản trước), nay 4,722 ms; hãy nêu điều kiện máy/số luồng nếu khác nhau.

---

### P4. Đặc trưng numeric: phần lớn nhóm bổ sung không đóng góp &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng] (Table 8, Logistic).**

| Nhóm | Thêm vào base | Bỏ khỏi context | Đóng góp tương đối |
|---|---:|---:|---|
| (base = 0.5112; context = 0.5143) | | | |
| dispersion | 0.5122 (+0.0010) | 0.5134 (−0.0009) | Nhỏ, dương |
| recency | 0.5136 (+0.0024) | 0.5120 (−0.0023) | **Nhất quán, rõ nhất** |
| gaps | 0.5108 (−0.0004) | 0.5150 (+0.0007) | Không giúp, bỏ đi còn tốt hơn |
| variant | 0.5110 (−0.0002) | 0.5145 (+0.0002) | Không giúp |
| reviewer | 0.5109 (−0.0003) | 0.5145 (+0.0002) | Không giúp |
| verified | 0.5113 (+0.0001) | 0.5143 (0.0000) | Không giúp |
| length | 0.5114 (+0.0002) | 0.5143 (0.0000) | Không giúp |
| neutral + span | — | 0.5147 (+0.0004) | Bỏ đi hơi tốt hơn |

**Phân tích [Suy luận].**
- Toàn bộ khối context chỉ mang lại +0.0031 (Logistic) và +0.0058 (CatBoost). Phần lớn do `recency`.
- Dirichlet ordinal 5 mức sao (không dùng đặc trưng nào khác) đạt 0.5053, so với 0.5112 của 6 đặc trưng gốc: **histogram sao mang gần hết thông tin numeric**.
- Giữ nhiều cột vô ích (gaps, variant, reviewer, verified, length) là chi phí phức tạp, tăng khả năng drift (đặc biệt `span`, đã lệch phân phối giữa cohort có nhãn và cohort 10–14 review), và làm các so sánh khó đọc.

**Khắc phục.**
- Mô hình triển khai tối giản: histogram sao (n1..n5) + dispersion + recency + (tùy chọn) vài cột text. Kiểm định bằng contrast ghép cặp "pruned vs full context".
- Thêm bảng **hệ số Logistic chuẩn hóa** (odds ratio) của mô hình triển khai: vừa diễn giải được vừa thay cho J48 trong vai trò "interpretable" (P10).
- Thử biểu diễn `low_count` bằng one-hot (0,1,2,3,4+) và tương tác `low_count ≤ 2` × điểm text: Logistic phi tuyến theo cách có kiểm soát, không cần CatBoost [Giả thuyết].
- Mở rộng lưới C (0.01–1) và L1/elastic-net: hiện chỉ {0.05, 0.5, 5}.

---

### P5. So sánh Logistic–CatBoost: kết luận đúng, nhưng thiếu cặp cần thiết &nbsp;&nbsp;*(Ưu tiên: Trung bình–Cao)*

**Hiện trạng [Bằng chứng] (Table 5).**
- CatBoost base vs Logistic base: −0.0039 [−0.0077, −0.0001], Holm p = 0.129.
- CatBoost text vs Logistic text: **−0.0028 [−0.0080, +0.0024]**, Holm p = 0.550.
- Rank blend vs CatBoost text: +0.0035 [+0.0005, +0.0064], Holm p = 0.093.

**Nhận xét.**
- Cận trên +0.0024 < 0.003 (ngưỡng ưu tiên CatBoost nhóm đặt ra): có thể phát biểu **mạnh hơn** kết luận hiện tại ("selection rule selected Logistic") thành: *"với độ tin cậy 95%, CatBoost không hơn Logistic quá +0.0024 AP, và tốn gấp ≈ 9× thời gian fit"*.
- CI của dòng 1 loại trừ 0 nhưng Holm p = 0.129: cần ghi rõ **CI chưa hiệu chỉnh Holm, p đã hiệu chỉnh**; nếu không, người đọc sẽ thấy mâu thuẫn.
- **Rank blend** chỉ so với CatBoost text, trong khi mô hình được chọn là Logistic text: so với Logistic text, blend (0.5325 vs 0.5326 trên 10 fold) **không có lợi gì**. Cần cặp "blend vs Logistic text".
- Các cặp thiết yếu còn thiếu:
  - Logistic text vs Logistic context và vs Logistic base (lợi ích của text *trên chính mô hình triển khai*; ở Table 4 là +0.0183 và +0.0214, nhưng không có CI);
  - Logistic context vs Logistic base và CatBoost context vs CatBoost base (kết luận nêu +0.0056 nhưng không có dòng trong Table 5);
  - Logistic text vs Weka nested selector và vs J48 (cho Step 2/RQ1).

**Khắc phục.** Bổ sung các dòng trên vào Table 5; thêm cột "Unadjusted p" bên cạnh Holm p; phát biểu RQ1 bằng cận trên của CI.

---

### P6. Chính sách vận hành chưa bám mô hình triển khai &nbsp;&nbsp;*(Ưu tiên: Cao, sửa chủ yếu ở trình bày)*

**Hiện trạng [Bằng chứng].**
- Table 10 và Figure 6: **CatBoost text** (raw score). Table 9: nhiều mô hình. Abstract: budget của **Logistic text**, F2 của **CatBoost**. Bundle triển khai: **Logistic text** với ngưỡng cost 0.2569.

| Rule (CatBoost text) | Alert | Precision | Recall | Cost/n | So với "No alerts" (0.565) |
|---|---:|---:|---:|---:|---:|
| half (0.5) | 7.1% | 68.9% | 26.1% | 0.440 | −22% |
| f2 | 53.8% | 29.1% | 83.0% | 0.478 | −15% |
| cost | 23.4% | 45.3% | 56.1% | **0.376** | **−33.5%** |
| Random, matched budget | 23.4% | — | — | 0.623 | |

**Vấn đề [Suy luận].**
1. Report không cho biết **alert rate, precision, recall, cost của chính sách triển khai** (Logistic text, ngưỡng 0.2569). Người chấm sẽ hỏi "mô hình bạn nộp có chính sách gì?".
2. F2 (53.8% cảnh báo) có cost **cao hơn** cả ngưỡng 0.5 (0.478 so với 0.440) ngay trong giả định 3:1 của nhóm. Việc đưa F2 vào abstract như một kết quả chính vẫn dễ gây hiểu nhầm; nên trình bày nó như một điểm đánh đổi, không phải khuyến nghị.
3. Calibration: câu "Calibration of the earlier full-feature score changed Brier only from 0.1219 to 0.1218" nói về một mô hình **không còn trong report**. Với Logistic text, cần reliability diagram và Brier/log-loss của chính nó, vì ngưỡng 0.2569 chỉ có nghĩa nếu điểm gần xác suất.
4. Table 9 không có CI cho precision/recall tại ngân sách.

**Khắc phục.**
- Làm lại Table 10 và Figure 6 cho **Logistic text** (và để CatBoost text làm dòng so sánh nếu muốn).
- Thêm CI bootstrap theo sản phẩm cho precision@k (code mẫu bên dưới) và cho cost.
- Viết abstract chỉ với các con số của mô hình chính; chuyển F2 xuống phần phân tích.

```python
import numpy as np

def precision_at_k_ci(y, s, frac=0.05, n_boot=2000, seed=42):
    rng = np.random.default_rng(seed)
    y, s = np.asarray(y), np.asarray(s)
    n, k = len(y), int(frac * len(y))
    vals = []
    for _ in range(n_boot):
        i = rng.integers(0, n, n)
        top = np.argsort(-s[i], kind="stable")[:k]
        vals.append(y[i][top].mean())
    return np.percentile(vals, [2.5, 50, 97.5])
```

---

### P7. Độ bền theo thời gian: tốt hơn nhưng bằng chứng chưa gọn &nbsp;&nbsp;*(Ưu tiên: Trung bình–Cao)*

**Hiện trạng [Bằng chứng] (Table 13).**

| Cutoff | Test n | Prev | Base → Text (AP) | ΔAP | CI 95% | Lift base/text |
|---|---:|---:|---|---:|---|---|
| 2018 | 11,849 | 21.1% | 0.499 → 0.507 | +0.008 | [−0.001, +0.016] | 2.37 / 2.41 |
| 2019 | 10,160 | 21.8% | 0.507 → 0.523 | +0.016 | [+0.007, +0.025] | 2.33 / 2.40 |
| 2020 | 7,565 | 23.5% | 0.532 → 0.547 | +0.015 | [+0.006, +0.024] | 2.26 / 2.32 |
| 2021 | 4,861 | 23.7% | 0.552 → 0.569 | +0.017 | [+0.006, +0.030] | 2.33 / 2.40 |
| 2022 | 2,247 | 24.4% | 0.595 → 0.605 | +0.010 | [−0.009, +0.028] | 2.44 / 2.48 |

Split theo cụm tiêu đề (5 fold): base 0.5027, text 0.5179 (+0.0152). Tại cutoff 2021: recency weights 0.5655, decision-date 0.5668, store/category 0.5710 (so với text 0.5685).

**Nhận xét.**
- **Tiến bộ rõ so với bản trước**: Δ text ổn định +0.008 đến +0.017; và chỉ mất khoảng 25–30% lợi ích khi tách cụm tiêu đề (+0.0152 so với ≈ +0.021 ở CV ngẫu nhiên [Suy luận]). Bằng chứng cho thấy text không chỉ ghi nhớ họ sản phẩm.
- **[Bằng chứng]** Report **không nêu mô hình** (Logistic hay CatBoost) dùng trong Table 13, proxy-family split, và các biến thể 2021.
- **[Suy luận]** Các tập test **lồng nhau** (test 2018 chứa test 2019, 2020, 2021, 2022). Kết luận "3 trong 5 mốc có CI > 0" vì thế không phải 5 bằng chứng độc lập. Mốc 2018 có tập train nhỏ hơn rất nhiều (chỉ nhãn trước 2018) nên AP không so được trực tiếp với CV 90% dữ liệu.
- Các biến thể tại 2021 (±0.003) chỉ có một giá trị, không CI: không nên diễn giải như bằng chứng.
- Prevalence tăng đều theo mốc (21.1% → 24.4%) nhưng mô hình dùng ngưỡng cố định: nên xem **calibration theo mốc** (đã nhắc ở bản trước nhưng chưa thấy trong báo cáo).

**Khắc phục.**
- Ghi mô hình vào tiêu đề bảng; chuyển Table 13 sang **Logistic text** (mô hình triển khai).
- Thêm kiểm định theo **cửa sổ rời nhau** (ví dụ test 2018–2019, 2020–2021, 2022+) hoặc rolling-origin với train mở rộng để các test không chồng lấp.
- Báo Brier/calibration theo mốc và hiệu quả của ngưỡng cost cố định (alert rate thực tế mỗi mốc).
- Mô tả phương pháp tạo "learned title clusters" (thuật toán, số cụm, kích thước) và báo CI cho +0.0152.

---

### P8. Nhóm sản phẩm ít review thấp (0–2) vẫn khó nhất &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng] (Table 12, CatBoost text).**

| Low count | n | RISK | AP lift | Recall@0.5 | P@5% |
|---:|---:|---:|---:|---:|---:|
| 0 | 7,464 | 539 | 1.79 | 0.0% | 16.8% |
| 1 | 4,876 | 736 | 1.67 | 0.0% | 31.3% |
| 2 | 2,599 | 618 | 1.45 | 1.5% | 45.4% |
| 3 | 1,392 | 511 | 1.41 | 20.7% | 56.1% |
| 4+ | 1,537 | 962 | 1.33 | 80.0% | 98.9% |
| **0–2** | **14,939** | **1,893** | **2.03** | **0.5%** | **33.9%** |

Trong nhóm 0–2 (83.6% sản phẩm; RISK 12.7%): AP của mô hình "specialist" 0.2593 so với 0.2573 của mô hình chung (+0.002).

**Phân tích [Suy luận].**
- So với lần 2, lift trong lát cắt tăng (nhóm 0: 1.56 → 1.79; nhóm 1: 1.58 → 1.67), cho thấy text giúp **đúng nơi cần**. Mô hình hai tầng (specialist) không thêm gì → thông tin có thể lấy từ lát cắt này chủ yếu đã được mô hình chung khai thác.
- Ở ngưỡng 0.5, nhóm 0–2 gần như không bao giờ được cảnh báo (recall 0.5%). Điều này nhất quán với trần nhị thức; chỉ chính sách theo ngân sách/cost mới "chạm" tới nhóm này.
- Report chưa cho biết **text giúp bao nhiêu trong từng lát cắt** (base vs text) và "specialist" chưa được mô tả ở phần phương pháp.

**Khắc phục.**
- Thêm cột AP/P@5% của **Logistic base** và **Logistic text** cho từng lát cắt để chứng minh tác dụng của text ở nhóm 0–2.
- Mô tả specialist (mô hình gì, huấn luyện trên tập nào, cùng đặc trưng?), hoặc bỏ nếu không có đoạn phương pháp.
- Kết hợp với P2-T1: tín hiệu "hidden dissatisfaction" lý thuyết có giá trị cao nhất ở lát cắt này (review 4–5 sao nhưng văn bản có phàn nàn).

---

### P9. Cách tận dụng nhãn đã khai thác hết: nên nêu thành kết luận &nbsp;&nbsp;*(Ưu tiên: Thấp–Trung bình)*

**Hiện trạng [Bằng chứng].**
- Binomial loss (dùng cả k thấp và 5−k không thấp): base 0.5116 so với Logistic base 0.5112; text variant 0.5334 so với 0.5326.
- Thêm 4,109 sản phẩm có 1–4 review sau (partial-label): Δ = **+0.0000** [−0.0007, +0.0008]; câu trong 5.5 ("changes from 0.5116 to 0.5116") nên viết lại.
- Count regression 0.519 (thấp hơn).

**Kết luận [Suy luận].** Các cách "ép thêm thông tin từ nhãn" đều không tăng AP. Điều này khớp với oracle: nhãn đã không còn là nút thắt. Nên **ghi là kết quả** ("label-efficiency is not the bottleneck"), kèm đề xuất dừng hướng này. Report chưa đưa ý này vào kết luận.

---

### P10. Step 2 (Weka): mô hình được nộp là mô hình yếu nhất &nbsp;&nbsp;*(Ưu tiên: Trung bình; ảnh hưởng Step 2: 20 điểm)*

**Hiện trạng [Bằng chứng].**
- Table 4: J48 default 0.3818; **J48 (Step 2) 0.3765**; Weka nested selector 0.5113; SimpleLogistic 0.5115.
- 3.1: J48 `-C .1 -M 20 -A` được chọn là "official Step 2 deliverable" vì "interpretable reference"; selector chọn `simple_logistic` 7/10, `logistic_ridge` 2/10, `logistic` 1/10 (chỉ dùng **2 inner fold**).
- Report **không còn** nêu kích thước cây (số lá, độ sâu, split đầu) mà bản trước có (51 lá, sâu 16).

**Phân tích [Suy luận].**
- Một mô hình "interpretable" nhưng không được hiển thị thì lập luận đó không đứng được; cây 51 lá, sâu 16 (bản trước) cũng khó gọi là dễ diễn giải.
- Vì mọi lựa chọn của selector đều thuộc họ logistic, selector chỉ là "chọn một biến thể Logistic bằng 2 inner fold" (chênh lệch giữa chúng nhỏ hơn nhiễu).
- J48 chỉ có ~15.5 giá trị điểm khác nhau trên mỗi fold, nên AP của nó bị giới hạn bởi cấu trúc điểm hòa (cận 0.3156–0.6943). Sửa tham số `-C/-M/-A` không khắc phục được; ensemble/xác suất mịn hơn mới có thể.

**Khắc phục.**
- Chọn rõ **hai deliverable Weka**: `DECISIONTREE.model` (J48, đáp ứng tên ví dụ của đề, vai trò diễn giải) và `WEKA_LOGISTIC.model` hoặc SimpleLogistic (vai trò hiệu năng). Nêu trong 3.1 và Table 4.
- Nếu giữ J48 làm "interpretable": thêm hình/đoạn mô tả cây (số lá, độ sâu, 3–4 luật đầu); hoặc huấn luyện J48 hạn chế (`-M` lớn hơn, `-C` nhỏ hơn) để có cây thực sự đọc được và báo AP của nó.
- Thêm **Bagging(J48)** vào Table 4: tách tác động của "ensemble" khỏi "xác suất mịn" mà report đã thấy ở 3.3 (tie bounds).
- Nếu chọn selector, tăng inner fold (3–5) hoặc dùng AP làm tiêu chí và báo tần suất chọn.

---

### P11. Cách trình bày thống kê chưa nhất quán &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

| Vấn đề | Bằng chứng | Gợi ý |
|---|---|---|
| **Định nghĩa SD đổi mà không báo** | Table 4: CatBoost base ±0.0306 (bản trước ±0.0323); J48 ±0.0333 (trước ±0.0351). Tỷ lệ = 0.9487 = √(9/10) cho cả hai mô hình [Suy luận]: bản này là SD tổng thể (ddof=0), bản trước là SD mẫu (ddof=1) | Dùng một định nghĩa (khuyến nghị ddof=1) và ghi rõ trong caption |
| **Trộn 10 fold và 30 split** | Abstract: 0.5295 / 0.5323 (30 split). Table 4: 0.5286 / 0.5326 (10 fold). Figure 3: 30 split | Chọn một "analysis chính" (khuyến nghị 30 split) cho abstract; ghi rõ trên từng bảng |
| **CI vs p** | Table 5 CI chưa hiệu chỉnh Holm; p đã hiệu chỉnh | Thêm cột unadjusted p; ghi chú trong caption |
| **Nhiều so sánh** | ~9 cặp trong Table 5 + phân tích phụ | Đánh dấu rõ phân tích chính (khai báo trước) và phân tích khám phá |
| **Table 13 nhiều mốc, chồng lấp** | Xem P7 | Cửa sổ rời nhau |
| **Quy tắc chọn mô hình** | "CatBoost cần ≥ 0.003 và cận dưới > 0" | Đưa quy tắc vào phần phương pháp thay vì để trong kết luận |

---

### P12. Công cụ diễn giải gây hiểu sai &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].**
- Permutation: `Historical low share` +0.0027 [−0.0006, +0.0060] (CI chứa 0); `All-document score` +0.0080 [+0.0026, +0.0133].
- Figure 4: khi đặt `low share` từ 0.0 đến 0.3, điểm RISK trung bình chỉ đi từ khoảng 0.18 lên 0.20–0.21. Figure 2 cho thấy RISK thực tế đi từ ~7% (low count 0) lên ~63% (4+).

**Phân tích [Suy luận].** `Mean`, `Low`, `High` có tương quan |r| 0.91–0.97 (Figure 2 phải). Can thiệp một biến trong khi các biến kia giữ nguyên tạo ra những tổ hợp không tồn tại, và hoán vị một biến để mô hình "đọc" thông tin từ biến tương quan còn lại. Do đó "historical low share" có vẻ vô nghĩa, điều ngược với Table 12/Figure 2. Report có caveat nhưng vẫn để Figure 4 và con số permutation như một kết quả, dễ khiến người đọc kết luận sai.

**Khắc phục.**
- **Hoán vị theo nhóm** các đặc trưng tương quan (mean, low, mid, high, last, dispersion, recency) so với nhóm text, báo AP drop có CI.
- Với Logistic: trình bày **hệ số/odds ratio chuẩn hóa** thay cho PD.
- Nếu giữ PD, dùng **ALE** hoặc can thiệp đồng thời lên cả nhóm tương quan (ví dụ đặt cả 10 sao theo một mẫu đại diện cho low count = 0..4).

```python
import numpy as np
from sklearn.metrics import average_precision_score

def grouped_permutation_ap(predict_proba, X, y, groups, n_repeats=20, seed=42):
    """groups: dict tên -> danh sách chỉ số cột. Hoán vị cả nhóm cùng lúc (giữ tương quan nội nhóm)."""
    rng = np.random.default_rng(seed)
    base = average_precision_score(y, predict_proba(X))
    out = {}
    for name, cols in groups.items():
        drops = []
        for _ in range(n_repeats):
            Xp = X.copy()
            perm = rng.permutation(len(X))
            Xp[:, cols] = X[perm][:, cols]
            drops.append(base - average_precision_score(y, predict_proba(Xp)))
        out[name] = (float(np.mean(drops)), float(np.std(drops)))
    return out
```

---

### P13. Phạm vi suy luận &nbsp;&nbsp;*(Ưu tiên: Thấp–Trung bình)*

- Một danh mục (Appliances), 18.9% sản phẩm có nhãn; report đã nêu trong Threats. Có thể thêm một **kiểm tra chuyển giao** trên một danh mục nhỏ khác (cùng quy trình, không huấn luyện lại tham số) để biết lợi ích text có chuyển được không [tùy chọn].
- Store/category (+0.0034, CI lower +0.0000; +0.0025 tại 2021) là lợi ích còn lại lớn nhất trong nhóm "chưa có bằng chứng chắc". Quyết định loại khỏi bản triển khai là hợp lý, nhưng hãy đưa vào Future Work một phương án rõ ràng (chỉ dùng trường bất biến + kiểm chứng bằng snapshot có phiên bản).
- Giả định "title/text/verified phản ánh đúng tại thời điểm review thứ 10" (không bị chỉnh sửa) đã được nêu; nên thêm ước lượng mức rủi ro (ví dụ tỷ lệ review có thể chỉnh sửa trong bộ 2023 nếu tài liệu dataset nêu).

---

### P14. Tái lập và di động &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

- **[Bằng chứng]** Appendix A: "Unix launcher instructions require platform-specific validation". Trung thực, nhưng nếu máy chấm không phải Windows thì rủi ro cao. Nếu có thể, kiểm thử một lần trên Linux (WSL/Docker) và ghi kết quả; nếu không, tạo `run.sh` tương đương và ghi "chưa kiểm thử".
- Chỉ kiểm thử trên một máy Windows (i7-4790, 7.9 GB). Ghi cấu hình và nêu tổng thời gian chạy lại toàn bộ (prepare → 3×10 → bundle).
- Seeds 42/43/44 (split và mô hình thay đổi đồng thời): đã nêu.
- Bundle có SHA-256 và schema đầu vào: tốt. Bổ sung ví dụ output JSON của `predict` (trường score, threshold, decision, policy).
- Đặt tên artefact thống nhất (đã bỏ "REVISED": tốt).

---

## A.4. Lộ trình cải thiện đề xuất

| Bước | Việc làm | Công sức | Tác động kỳ vọng | Ghi chú |
|---:|---|---|---|---|
| 1 | Đồng bộ Table 10, Fig 6, 12, 13 sang **Logistic text**; thêm CI; ghi mô hình mỗi bảng | 0.5–1 ngày | Báo cáo nhất quán, không đổi mô hình | P6, P7 |
| 2 | Bổ sung các cặp còn thiếu vào Table 5 + cột unadjusted p | 0.5 ngày | RQ1/RQ2 chặt | P5, P11 |
| 3 | Đưa oracle gap + thang tiến triển vào abstract/kết luận | 0.5 ngày | Đặt đúng kỳ vọng, câu chuyện mạnh | P1 |
| 4 | Drop-one-view + pruning numeric; báo AP và thời gian | 0.5–1 ngày | Mô hình gọn, nhanh hơn, AP không giảm [Giả thuyết] | P3, P4 |
| 5 | Mô hình phàn nàn cấp review huấn luyện trên ~2M review + độ lệch text–sao | 2–3 ngày | **Hướng tăng AP khả dĩ nhất** [Giả thuyết] | P2; cross-fit theo sản phẩm; loại review test/sau cutoff |
| 6 | Lexicon độ bền/lỗi + đếm review khác nhau cùng nhắc lỗi | 0.5–1 ngày | Nhỏ–vừa; dễ diễn giải | P2-T3 |
| 7 | Hệ số Logistic + hoán vị theo nhóm thay cho Fig 4 | 0.5 ngày | Diễn giải đúng | P12 |
| 8 | Weka: thêm Bagging(J48), nêu hai deliverable, mô tả cây | 0.5 ngày | Điểm Step 2 chắc hơn | P10 |
| 9 | Test lịch rời nhau + calibration theo mốc | 0.5–1 ngày | Bằng chứng thời gian sạch hơn | P7 |
| 10 | Kiểm thử Linux; đo tổng thời gian chạy lại | 0.5 ngày | Giảm rủi ro khi chấm | P14 |

**Nguyên tắc giữ nguyên:** mọi bước học chỉ fit trên outer-train (cross-fit theo sản phẩm), dùng đúng 10 review đầu cho đặc trưng; giữ `folds.csv`/3×10 để các Δ còn ghép cặp được; khai báo trước chỉ số chính và quy tắc chọn mô hình; báo cả kết quả âm.

---

# PHẦN B — REPORT

## B.1. Đối chiếu với template và đề bài

| Yêu cầu | Hiện trạng | Mức |
|---|---|---|
| 1. Introduction (mục tiêu, định nghĩa DM/ML, RQ) | Có, ngắn gọn | Đạt (có thể thêm động cơ và đóng góp) |
| 2.1 Raw data (số thuộc tính/mẫu, bảng) | Có Table 1 và số lượng; **không có bảng thống kê dữ liệu** (số sản phẩm, phân phối số review/sản phẩm, tỷ lệ verified…) | Gần đạt |
| 2.2 Cleaning (thiếu, trùng, ngoại lai) | Có; funnel chỉ nằm trong văn bản (đã bỏ bảng) | Đạt |
| 2.3 Transformation + Output dữ liệu sạch | Có Table 2 (28 cột) và Table 3 (có cả RISK) | Đạt |
| EDA ("data analysis should be involved") | **Chỉ còn 2 hình** (Fig 1 hai panel, Fig 2); đã bỏ histogram span, thời gian tới outcome, boxplot đặc trưng | Mỏng |
| 3.1 Model selection | Có; J48 là deliverable "interpretable" nhưng không hiển thị cây | Gần đạt |
| 3.2 ARFF, tích hợp Weka, **thách thức** | Có đủ (ARFF có dòng dữ liệu, có đoạn thách thức) | Đạt |
| 3.3 Kết quả (acc, prec, rec, runtime) | Có | Đạt |
| 4.1 Methodology / 4.2 so sánh | Có; phương pháp của nhiều thí nghiệm phụ **chỉ xuất hiện ở phần kết quả** | Gần đạt |
| 5.1 Chỉ số + F1 + runtime cho mọi mô hình | Đủ ở Table 4 | Đạt |
| 5.2 Phân tích/trade-off | Có nhiều tiểu mục (5.2–5.5); diễn giải còn ngắn | Gần đạt |
| 6 Conclusions + lessons + future | Có, nhưng RQ1 viết như quy tắc; chưa nêu oracle, Weka/Step 2, kết quả âm của nhãn | Gần đạt |
| 7 References | Có DOI; còn lỗi (B.5) | Gần đạt |
| Appendix (hướng dẫn chạy, đường dẫn tương đối/tuyệt đối) | Có | Đạt |
| File nhị phân theo tên phương pháp | Có `DECISIONTREE.model` và bundle text | Đạt |
| Sequence mining | Có Table 5/6, Table 17 cũ đã bỏ; bảng vocab đầy đủ không còn | Đạt |
| **Hợp tác và trình bày (20 điểm)** | **Không có phần đóng góp từng thành viên** | **Thiếu** |

---

## B.2. Nội dung và lập luận

### B.2.1. Còn tham chiếu tới nội dung đã bị xóa

| Vị trí | Câu | Vấn đề |
|---|---|---|
| 2.3 | "The **earlier** span distributions overlap considerably." | Hình phân phối span không còn trong report |
| 3.3 | "The **earlier** screening configuration reached 0.3903." | Không có bảng screen cũ trong report |
| 5.1 | "Calibration of the **earlier** full-feature score changed Brier from 0.1219 to 0.1218." | Mô hình/kết quả đó không còn |
| 4.2 | "XGBoost +0.0019 [...]" | XGBoost không được giới thiệu, không có tham khảo, không có số liệu |
| Appendix B | "Conv1D reaches AP 0.5136 ..." | Không có phương pháp/bảng/tham khảo; chỉ 2 câu |

**Cách sửa.** Hoặc đưa lại bằng chứng (bảng ngắn trong Appendix), hoặc xóa câu. Mỗi con số trong report phải kiểm chứng được từ chính report.

### B.2.2. Mô tả phương pháp thiếu so với kết quả

Các thí nghiệm sau xuất hiện ở phần kết quả mà **không có đoạn phương pháp**:
- "specialist" cho nhóm 0–2 (5.2);
- "recency weights", "decision-date feature", "store/category encodings", "learned title clusters" và "proxy-family split" (5.3);
- "partial-label experiment", "binomial loss", "Dirichlet-smoothed ordinal score", "joint beta-binomial fit" và mô phỏng oracle (5.5);
- Phương pháp tạo "five document views" cho từng nhánh (chỉ nêu 4 view + 1 char-gram).

**Gợi ý.** Thêm mục **4.3 Additional experiments** (hoặc một bảng): *tên → mục đích → phương pháp (1–2 câu) → dữ liệu/fold → kết quả chính → CI*. Bảng này cũng giúp người đọc thấy ngay các kết quả âm.

### B.2.3. Thông điệp trong Abstract và Conclusion

- **Abstract** có nhiều con số nhưng thiếu câu "đóng góp chính": không nêu AP của Logistic text (0.533) so với baseline cây (0.382), không nêu Weka, không nêu oracle gap, mô hình trong câu cuối trộn hai mô hình (Logistic budget + CatBoost F2).
- "On matched text inputs across 30 paired splits, mean AP was 0.5295 for CatBoost and 0.5323 for Logistic" khác Table 4 (0.5286/0.5326) vì khác 30 split và 10 fold, **không được giải thích**.
- "text-branch AP change over base ranged from +0.0076 to +0.0170": thiếu "model nào" và "trên mốc nào".
- **Conclusion RQ1**: "The selection rule requires a CatBoost point gain of 0.003 or more … It selected Logistic text." Đây là mô tả quy trình, không phải câu trả lời. Gợi ý: "Nonlinear boosting did not help: CatBoost was at most 0.0024 AP better than Logistic (95% CI upper bound) and typically 0.0028 worse."
- **Conclusion RQ2** trộn hai mô hình (CatBoost: +0.0161; context +0.0056) trong khi mô hình chính là Logistic (text +0.0183 so với context).
- **Threats to validity and lessons** gộp chung; **lessons** gần như chỉ có một câu. Gợi ý thêm: (1) phần lớn tín hiệu ở đếm review thấp; (2) text cùng rating chồng lấp nên lợi ích còn nhỏ; (3) kết quả âm của sequences/partial-label; (4) kiểm tra theo thời gian quan trọng hơn CV ngẫu nhiên; (5) chi phí tính toán nằm ở text.

### B.2.4. Giọng văn và định nghĩa

- Phần Methods dùng **mệnh lệnh** ("Validate…", "Compare…", "Select…", "Average…") trong khi Abstract/Results dùng thì quá khứ. Thống nhất: "We validated…", "We compared…".
- Các nhãn "half", "f2", "cost" (Table 10), "base/context/text", "matched", "Step 2" nên được định nghĩa một lần (Table 4 caption hoặc ngay trước Table 4).
- Table 12: "AP lift" chưa định nghĩa (AP / prevalence trong lát cắt); "P@5%" chưa nói là trong lát cắt.
- Câu "The base count model changes from 0.5116 to 0.5116" → "does not change (0.5116)".

---

## B.3. Hình, bảng, bố cục

| Vấn đề | Chi tiết | Gợi ý |
|---|---|---|
| **EDA mỏng** | Fig 1 chỉ 2 panel; mất histogram span, thời gian outcome, boxplot theo lớp, số review/sản phẩm | Khôi phục 2–3 panel quan trọng trong một hình lớn; viết 3–4 câu "đọc hình" |
| **Thiếu sơ đồ pipeline** | Không có hình luồng dữ liệu: raw → làm sạch → đặc trưng → text cross-fitting → mô hình → chính sách | Thêm một hình một cột (có thể vẽ bằng khối đơn giản); rất hữu ích cho điểm "framework" |
| **Figure 4 gây hiểu sai** | Xem P12 | Thay bằng hệ số Logistic hoặc hoán vị theo nhóm |
| **Figure 5 và 6** | 4–5 đường chồng nhau, không phân biệt được | Vẽ hiệu **Δ so với Logistic base** (precision/gain/cost) hoặc phóng to vùng 0–30% ngân sách |
| **Figure 6** | Đường "No alerts" tăng đến ~1.9 làm các mô hình bị nén | Vẽ "cost tiết kiệm so với No alerts" |
| **Table 13** | Ô ghép "0.499/0.507"; cột "Delta" không nói là text − base; không nêu model | Tách cột, đặt tên cột, ghi mô hình |
| **Table 9** | Ô ghép "71%/4%" | Tách precision/recall hoặc đưa recall ra hình |
| **Khoảng trắng lớn** | Trang 2, 7, 9 trống nhiều (bảng/hình bị đẩy) | Điều chỉnh vị trí float |
| **Table 4** | Dài, trộn Weka/Python/ensemble; không phân nhóm | Chia nhóm: Weka / baseline tuyến tính / boosting / blend; in đậm mô hình chọn |
| **Appendix demo JSON** | Chiếm gần cả trang với 10 bản ghi | Rút còn 2–3 bản ghi, ghi "(10 records)" và đường dẫn file |

---

## B.4. Nội dung nên bổ sung

1. **Team contributions** (ưu tiên số 1): bảng *thành viên → phần việc → module/commit → người rà soát chéo*, nêu rõ ai phụ trách Weka/ARFF, text pipeline, đánh giá thống kê, report.
2. **Hình oracle/thang tiến triển** và một câu "oracle gap" trong abstract/kết luận.
3. **Hệ số Logistic chuẩn hóa** của mô hình triển khai (hoặc top 10 theo |hệ số|).
4. **Mô tả cây J48 hoặc bỏ lập luận "interpretable"** (P10).
5. **Mục 4.3** mô tả các thí nghiệm phụ (B.2.2).
6. **Bảng thống kê dữ liệu**: số sản phẩm sạch, phân phối số review/sản phẩm, tỷ lệ verified, độ dài text, khoảng thời gian.
7. **Table 5 mở rộng** (P5) và Table 10/12/13 cho **Logistic text**.
8. **Sơ đồ pipeline** (B.3).
9. **Ví dụ output của `predict`** (JSON score/decision) và bảng lệnh ngắn (prepare, evaluate, evaluate-split, train, predict) thay cho "see README".
10. **Một câu về chi phí huấn luyện** (≈ 53 s/fold, tổng thời gian chạy lại).

---

## B.5. Tài liệu tham khảo

| Vấn đề | Chi tiết | Sửa |
|---|---|---|
| Dùng "et al." | Pedregosa, F., et al. (2011) | Liệt kê đủ tác giả theo chuẩn bạn chọn |
| Thiếu năm | "McAuley Lab. Amazon Reviews'23…" | Thêm năm/ngày truy cập; nhất quán với trích dẫn "(McAuley Lab, n.d.)" |
| Thứ tự chữ cái | "le Cessie" đặt ở cuối danh sách | Sắp theo họ (L) |
| Thiếu nguồn cho phần mềm/phương pháp đã dùng | python-weka-wrapper3, JPype, CatBoost documentation (chỉ có bài NeurIPS), Weka Logistic/SimpleLogistic | Thêm hoặc lược bỏ mô tả tương ứng |
| Nhắc nhưng không có tham khảo | XGBoost, Conv1D/PyTorch | Thêm tham khảo hoặc bỏ nội dung (B.2.1) |
| Dataset revision | Mục cuối "Dataset revision 8625e8…" | Đưa vào ghi chú của tham khảo dataset |
| Định dạng truy cập | Một số mục có "Accessed December 4, 2026", mục khác không | Nhất quán |

---

## B.6. Gợi ý viết lại

**Abstract (gợi ý):**

> We predict whether at least two of an Amazon Appliances product's next five reviews will be rated one or two stars, using only its first ten reviews. Among 17,868 eligible products, 3,366 (18.84%) are positive. A Weka J48 tree reaches average precision (AP) 0.382, whereas a ridge Logistic model on six rating features reaches 0.511. Adding cross-fitted text scores raises Logistic to 0.533 (30 paired splits; CatBoost 0.530, difference −0.0028, corrected 95% CI [−0.0080, +0.0024]), so nonlinear boosting adds no measurable value. Sequence patterns add nothing after text (ΔAP −0.0001). The text gain over the rating-only model ranges from +0.008 to +0.017 across five forward cutoffs. A simulated latent-risk oracle reaches AP 0.589, so the model captures about 86% of the attainable normalized AP. Reviewing the top 5% of products yields 75.0% precision and 20.1% recall; a 3:1 cost rule cuts expected cost by 33% relative to issuing no alerts. Code: <URL>.

**RQ1 (gợi ý):**

> RQ1. No. On matched text inputs, CatBoost was 0.0028 AP below Logistic (corrected 95% CI [−0.0080, +0.0024]); with 95% confidence it is at most 0.0024 better, below our preset 0.003 margin, while its fit takes about nine times longer. We therefore deploy Logistic text.

**Câu cho phần kết luận về trần:**

> A latent-risk oracle fitted to the joint history/future counts reaches AP 0.589 under independence. Our best model reaches 0.533, i.e., about 86% of the attainable normalized AP, so further gains from the same inputs are likely to be small.

---

## B.7. Checklist trước khi nộp

**Nội dung**
- [ ] Có bảng đóng góp từng thành viên.
- [ ] Abstract/Conclusion bám **một** mô hình chính (Logistic text), nêu oracle gap.
- [ ] Table 5 đủ các cặp (P5), có unadjusted p; ghi rõ CI chưa hiệu chỉnh.
- [ ] Table 10/12/13 ghi mô hình và bám Logistic text.
- [ ] Mô tả phương pháp cho mọi thí nghiệm phụ (mục 4.3).
- [ ] Giải thích "earlier", XGBoost, Conv1D.
- [ ] SD thống nhất (ddof) và ghi trong caption.

**Template/đề**
- [ ] Mô tả cây J48 (hoặc bỏ lập luận "interpretable"); nêu hai deliverable Weka.
- [ ] EDA đủ: tối thiểu span/thời gian outcome/phân phối đặc trưng theo lớp.
- [ ] Hướng dẫn chạy và ví dụ output `predict`.

**Trình bày**
- [ ] Thay Figure 4; làm rõ Figure 5–6; sửa khoảng trắng.
- [ ] Giọng văn thống nhất (quá khứ).
- [ ] References: bỏ "et al.", sắp xếp, nhất quán định dạng.

**Chạy lại**
- [ ] Kiểm thử Linux hoặc ghi rõ chưa kiểm thử; ghi tổng thời gian chạy lại.
- [ ] Giữ `folds.csv`, seeds, SHA-256 bundle.

---

## Phụ lục — Các phép kiểm tra số liệu mình đã tự làm

| Kiểm tra | Kết quả |
|---|---|
| Table 2: 6 + 2 + 7 + 5 + 3 + 5 = 28 cột context; text = 5 view + 5 điểm cấp review = 10 | Khớp |
| ARFF/Table 3: sản phẩm B00006IUV4: mean = 46/10 = 4.6, 0 review thấp, nhãn RISK (future low = 2) | Khớp ARFF dòng 3 |
| Table 3: B00006OAMH, 3 5 4 1 1 2 1 1 3 4 → future low 5, RISK | Khớp |
| Abstract: 0.5323 − 0.5295 = 0.0028 | Khớp Table 5 |
| Table 4: CatBoost text − context = 0.5286 − 0.5128 = 0.0158 (10 fold) vs +0.0161 (30 split) | Khớp (khác nhau do số split) |
| Table 4: Logistic text − base = 0.5326 − 0.5112 = +0.0214; − context = +0.0183 | Không có trong Table 5 |
| Table 4 vs bản trước: SD CatBoost base 0.0323 × √0.9 = 0.0306; J48 0.0351 × √0.9 = 0.0333 | Cho thấy SD đã đổi từ ddof=1 sang ddof=0 |
| Table 8: context 0.5143 − base 0.5112 = +0.0031; recency 0.5136 (+0.0024) | Khớp |
| Table 9: recall = precision × ngân sách / 0.1884: 5% → 0.75×0.05/0.1884 = 19.9%; 10% → 33.4%; 30% → 63.7% | Khớp với 20%, 33%, 64% |
| Table 10: cost policy: 3×0.1884×(1−0.561) + (0.234 − 0.1884×0.561) = 0.2481 + 0.1283 = 0.376 | Khớp |
| Table 10: f2: 3×0.1884×0.17 + (0.538 − 0.1564) = 0.0961 + 0.3816 = 0.478 | Khớp |
| Table 10: "half": 0.4177 + 0.0218 = 0.440 | Khớp |
| Table 10: random, ngân sách 23.4%: 3×0.1884×(1−0.234) + 0.234×0.8116 = 0.4329 + 0.1899 = 0.623 | Khớp |
| Table 12: 7,464 + 4,876 + 2,599 = 14,939; RISK 539 + 736 + 618 = 1,893; 1,893/14,939 = 12.67%; × 2.03 = 0.2573 | Khớp "0.2573" |
| Table 13: ΔAP 2019: 0.523 − 0.507 = +0.016 và tâm CI ≈ 0.016 | Khớp |
| Mục 5.5: α/(α+β) = 0.946/7.047 = 0.134; ρ = 1/(α+β+1) = 0.124 | Do mình suy ra từ α, β |
| AP chuẩn hóa của Logistic text = (0.5326 − 0.1884)/0.8116 = 0.4241; oracle = (0.589 − 0.1884)/0.8116 = 0.4936; tỷ lệ = 85.9% | Do mình tính |

Bộ số liệu nhất quán nội bộ. Những gì còn lại để cải thiện chủ yếu nằm ở **câu chuyện**: chọn một mô hình chính, bám nó xuyên suốt mọi bảng, nói rõ mình đang ở đâu so với trần, và cho người chấm thấy ai trong nhóm làm gì.
