# Đánh giá Final Project IT160IU — "Early Warning of Low Ratings in Amazon Appliances"

> **Phạm vi và cách đọc tài liệu này**
> - Đã đọc đủ 5 tài liệu: đề bài, template, proposal, kế hoạch triển khai và `report.pdf`.
> - **Chưa có source code và log chạy**, nên phần Pipeline đánh giá dựa trên số liệu trong report cùng thiết kế trong proposal/kế hoạch. Chỗ nào cần xem code mới kết luận được thì mình ghi rõ.
> - Mỗi nhận định có một nhãn:
>   - **[Bằng chứng]**: số liệu có sẵn trong report, mình đã tự tính lại.
>   - **[Suy luận]**: hệ quả logic từ số liệu.
>   - **[Giả thuyết]**: cần chạy thực nghiệm mới biết đúng hay sai. Không phải cam kết sẽ tăng điểm.

---

## 0. Tóm tắt điều hành

**Nhận định chung.** Nhóm đã làm tốt về *kỷ luật thực nghiệm*: chống rò rỉ dữ liệu, PrefixSpan học trong từng fold, nested search, đối soát số liệu chặt, có cả holdout theo lịch. Điểm yếu nằm ở **chính mô hình/đặc trưng** (kết quả bị "kẹt" ở AP ≈ 0.51) và ở **cách report kể câu chuyện** (một số kết luận nghe mạnh hơn bằng chứng, thiếu vài mục template/đề bài yêu cầu).

### 10 phát hiện quan trọng nhất

| # | Phát hiện | Phần |
|---|---|---|
| 1 | Mọi mô hình (CatBoost, XGBoost, MLP, Conv1D, cả khi thêm PrefixSpan hay đưa nguyên chuỗi 10 điểm) đều dừng ở **AP 0.50–0.514**. Đây là dấu hiệu **trần thông tin của đầu vào**, không phải thiếu thuật toán. | A.3-P1 |
| 2 | Nhãn "≥2 trong 5 review sau" là biến nhị thức rất nhiễu. Ngay cả khi biết chính xác xác suất 1–2 sao của sản phẩm, vẫn có trần AP và recall thấp ở ngưỡng 0.5. | A.3-P2 |
| 3 | Chỉ 6 đặc trưng, trong đó 3 tỷ lệ cộng bằng 1 (thừa một cột). Chưa dùng độ lệch chuẩn, xu hướng, độ gần của review thấp nhất, khoảng cách thời gian, biến thể (`asin`). | A.3-P3 |
| 4 | Bỏ hẳn **văn bản review, verified purchase, helpful vote, metadata sản phẩm**. Đây là nguồn thông tin mới lớn nhất còn chưa khai thác. | A.3-P4 |
| 5 | PrefixSpan gần như **không mang thông tin mới**: 32/36 mẫu ứng viên đều qua ngưỡng 5% (không chọn lọc), và vì cho phép "gap" nên mẫu như `LL` chỉ tương đương "có ≥2 review thấp" (đã có trong `low_ratio`). | A.3-P5 |
| 6 | Dùng ngưỡng 0.5 cố định, chỉ cảnh báo ~6.5% sản phẩm trong khi 18.84% là RISK. **Bỏ sót ~76%** ca RISK. Chưa tối ưu operating point, chưa calibration, chưa báo precision@k hay PR curve. | A.3-P6 |
| 7 | Baseline chưa đủ công bằng: J48 mặc định, không khảo sát thêm thuật toán Weka (đề yêu cầu "refer to Weka to find the best algorithm"), không có logistic regression hay baseline đơn giản. Kết luận "boosting hơn cây đơn" bị lẫn với "ensemble hơn cây đơn" và "xác suất mịn hơn xác suất lá". | A.3-P7 |
| 8 | Chênh lệch giữa các mô hình boosting (±0.0003–0.0029) nhỏ hơn SD giữa fold (≈0.032). Chưa có CI, chưa repeated CV, chưa kiểm định có hiệu chỉnh. | A.3-P8 |
| 9 | Report **thiếu**: bảng mẫu chuỗi đã khai phá, đóng góp từng thành viên (chiếm 20 điểm), hướng dẫn chạy/đường dẫn tương đối-tuyệt đối, file binary theo tên (DECISIONTREE…), ví dụ ARFF, mẫu dữ liệu sạch, F1 của lớp RISK, giải thích outlier/normalization/feature selection theo template. | B |
| 10 | Một số câu trong report **overclaim hoặc lặp**: abstract nêu "highest AP" cho mức chênh +0.0003; mục 5.2 lặp nguyên văn một câu; kết quả nested cho thấy PrefixSpan làm CatBoost *giảm* (0.5083 < 0.5095) nhưng không được thảo luận. | B.2 |

### Nếu chỉ còn ít thời gian, làm đúng 6 việc này (ưu tiên theo hiệu quả/công sức)

1. Thêm **baseline đơn giản** (logistic regression, "chỉ dùng low_ratio", Bayes–Beta-Binomial) và **vài thuật toán Weka** khác ngoài J48. → Vừa tăng điểm Step 2, vừa làm kết luận có sức nặng.
2. Thêm **phân tích AP/recall theo số review thấp trong lịch sử** (0, 1, 2, 3+) để giải thích trần của mô hình.
3. Thêm **PR curve, precision@k/recall@k, ROC-AUC, F1 của RISK** và **chọn ngưỡng theo dữ liệu train** (F2 hoặc chi phí).
4. Chạy **repeated CV (ví dụ 3×10)** và báo CI/kiểm định có hiệu chỉnh cho các chênh lệch nhỏ.
5. Thử **đặc trưng mở rộng** và, nếu còn thời gian, **đặc trưng văn bản/metadata** (hướng có khả năng tăng AP thật sự).
6. Sửa report theo mục B (đặc biệt: đóng góp thành viên, bảng mẫu chuỗi, hướng dẫn chạy, kết luận trung thực với kết quả PrefixSpan).

---

# PHẦN A — PIPELINE

## A.1. Bức tranh kết quả: số liệu nói gì

Mình tính lại từ Bảng 8–9 của report. Tất cả các tổng TN+FP=14,502 và FN+TP=3,366 đều khớp (xem Phụ lục 1).

| Mô hình | AP | Lift = AP / 0.1884 | Số cảnh báo (TP+FP) | % sản phẩm bị cảnh báo | Recall RISK (gộp) | Bỏ sót (FN/3,366) |
|---|---:|---:|---:|---:|---:|---:|
| Weka J48 | 0.3818 | 2.03× | 1,114 | 6.2% | 22.5% | 77.5% |
| CatBoost | 0.5070 | 2.69× | 1,158 | 6.5% | 23.3% | 76.7% |
| CatBoost + PrefixSpan | 0.5074 | 2.69× | 1,172 | 6.6% | 23.9% | 76.1% |
| XGBoost | 0.5041 | 2.68× | 1,182 | 6.6% | 23.4% | 76.6% |
| XGBoost + PrefixSpan | 0.5049 | 2.68× | 1,199 | 6.7% | 24.3% | 75.7% |

**Đọc kết quả một cách thẳng thắn:**

- **[Bằng chứng]** Accuracy tốt nhất 83.6% so với 81.16% của "luôn đoán NORMAL": hơn **2.4 điểm phần trăm**.
- **[Bằng chứng]** Macro-F1 chỉ 0.62–0.63. F1 của riêng lớp RISK (tính xấp xỉ từ Precision/Recall trung bình fold) khoảng **0.34–0.36**. Report chưa báo con số này, mà template yêu cầu F1.
- **[Suy luận]** Về mặt "cảnh báo sớm", mô hình bắt được chưa tới 1/4 ca RISK. Với nhóm 10 mô hình ở trên, khác biệt giữa chúng nhỏ hơn rất nhiều so với khoảng cách giữa chúng và mức "đủ dùng thực tế".
- **[Bằng chứng]** AP gấp khoảng 2.7 lần mức ngẫu nhiên: có tín hiệu thật, nhưng vừa phải.

### Điểm mạnh nên giữ (để không làm hỏng khi sửa)

- Chia fold theo sản phẩm, phân tầng, cùng một phân hoạch cho mọi mô hình, seed cố định.
- PrefixSpan học trong train của từng fold, rồi áp cho test. Đúng nguyên tắc chống leakage.
- Nested search (540 inner fits) tách riêng khỏi lần chạy cố định.
- Chọn AP làm chỉ số chính từ trước, có so sánh ghép cặp theo fold.
- Báo cả ma trận nhầm lẫn, thời gian và holdout theo lịch (2021-01-01).
- Số liệu làm sạch có đối soát (ví dụ 94,319 − 76,439 − 12 = 17,868).

---

## A.2. Bản đồ nguyên nhân gốc

```
Kết quả bị kẹt ở AP ≈ 0.51
 ├─ (1) Nhãn nhiễu về bản chất ............................. P2
 ├─ (2) Thông tin đầu vào nghèo ............................ P1, P3, P4
 │     ├─ chỉ 6 đặc trưng (thừa 1 cột)
 │     └─ bỏ text / verified / helpful / metadata / biến thể
 ├─ (3) PrefixSpan thiết kế chưa tạo thông tin mới ......... P5
 ├─ (4) Cách "dùng" điểm số chưa tối ưu (ngưỡng 0.5) ....... P6
 └─ (5) Cách chứng minh/so sánh chưa đủ chặt ............... P7, P8, P9, P13
```

**Hệ quả quan trọng:** đổi thuật toán hay tinh chỉnh siêu tham số sẽ không cải thiện nhiều. Nested search của chính nhóm chỉ tăng AP +0.0000 đến +0.0045. Để tăng điểm thật, cần **thông tin mới** (P3, P4) hoặc **cách đánh giá/ra quyết định tốt hơn** (P6), và cần **chứng minh chặt** (P7–P9).

---

## A.3. Phân tích chi tiết từng điểm yếu

### P1. Trần thông tin: mọi mô hình hội tụ về ≈ 0.51 &nbsp;&nbsp;*(Ưu tiên: Cao)*

**Hiện trạng [Bằng chứng].** Bảng 8 và Bảng 12:

| Cấu hình | AP |
|---|---:|
| CatBoost | 0.5070 |
| XGBoost | 0.5041 |
| MLP (base) | 0.5083 |
| MLP + PrefixSpan | 0.5106 |
| MLP (matched history) | 0.5103 |
| Conv1D (matched history) | 0.5136 |
| CatBoost (matched history) | 0.5108 |
| XGBoost (matched history) | 0.5020 |

SD giữa các fold của từng dòng ≈ 0.031–0.032.

**Vì sao là vấn đề.** Năm kiến trúc rất khác nhau (cây boosting, MLP, CNN 1D) cho cùng một mức AP, kể cả khi nhận *toàn bộ 10 điểm sao + 9 khoảng cách thời gian*. Khi đó phần còn thiếu không nằm ở "mô hình đủ phức tạp chưa" mà ở **đầu vào không chứa thêm tín hiệu**. Việc Conv1D hơn CatBoost cùng đầu vào chỉ +0.0028 (rất nhỏ so với 0.032) càng xác nhận điều này.

**Cách khắc phục.**
- Dừng tìm thuật toán thay thế. Đầu tư vào **đặc trưng mới** (P3, P4) và **thiết kế nhãn** (P2).
- Trong report, nêu thẳng đây là **kết quả có ý nghĩa khoa học**: "ranking của rating/timestamp 10 review đầu bão hòa quanh 0.51".
- Kiểm tra trần bằng mô phỏng (xem P2).

---

### P2. Nhãn nhiễu và thiết kế bài toán &nbsp;&nbsp;*(Ưu tiên: Cao)*

**P2.1. Nhãn nhị thức có nhiễu bất khả quy.**

Nhãn là RISK nếu ≥2 trong 5 review sau là 1–2 sao. Nếu một sản phẩm có xác suất p thật sự cho mỗi review mới là 1–2 sao (độc lập), thì P(RISK) = P(Binomial(5, p) ≥ 2):

| p (xác suất 1–2 sao mỗi review) | P(RISK) |
|---:|---:|
| 0.05 | 2.3% |
| 0.10 | 8.2% |
| 0.15 | 16.5% |
| 0.20 | 26.3% |
| 0.30 | 47.2% |
| 0.35 | 57.2% |
| 0.50 | 81.3% |

**[Suy luận]** Ngay cả một "mô hình thần thánh" biết đúng p, phải có p ≳ 0.32 thì mới có P(RISK) ≥ 0.5. Nghĩa là:
- Phần lớn ca RISK đến từ sản phẩm có p trung bình (0.1–0.3), mà xác suất RISK của chúng dưới 50%. Với ngưỡng 0.5 chúng sẽ bị "bỏ sót" kể cả khi mô hình hoàn hảo.
- Ví dụ FN trong Bảng 10 (10 review đều 5 sao, p(RISK) = 0.024, nhưng tương lai có 2 review thấp) là **nhiễu bất khả quy**, không phải lỗi mô hình.

**Khắc phục / kiểm chứng.**
1. **Ước lượng trần**: giả định p ~ phân phối rút từ dữ liệu (ví dụ Beta khớp theo moment từ `low_ratio` quan sát), mô phỏng nhãn rồi tính AP của bộ chấm "oracle". Nếu trần AP mô phỏng gần 0.5–0.6 thì kết quả của nhóm đã sát trần và đây là kết luận có giá trị.
2. **Phân tích lỗi theo `low_count` trong lịch sử** (0, 1, 2, 3, 4+): với mỗi nhóm, báo P(RISK) thực tế, số sản phẩm, recall của từng mô hình. Một biểu đồ cột cho thấy rõ "vùng có thể bắt" và "vùng không thể bắt".
3. Cân nhắc thêm các **nhãn thay thế** (chạy như phân tích bổ sung):
   - Hồi quy/đếm: dự đoán `future_low_count` (0–5), rồi dùng điểm kỳ vọng làm điểm xếp hạng. Nhãn đếm giữ nhiều thông tin hơn nhãn nhị phân cắt ở 2.
   - Cửa sổ dài hơn (10 review sau, ≥3 thấp) để giảm nhiễu.

**P2.2. Cửa sổ nhãn tính theo số review, không theo thời gian.**

**[Suy luận]** "5 review kế tiếp" có thể diễn ra trong vài ngày hoặc vài năm tùy sản phẩm. Với một "cảnh báo sớm", người dùng cần biết *khi nào*. Hiện nhãn ghép lẫn mức độ rủi ro với tốc độ nhận review. Đồng thời, cửa sổ càng dài thì càng có thể bao gồm thay đổi nhà cung cấp/biến thể/chất lượng.

**Khắc phục.** Ít nhất hãy báo phân phối `t15 − t10` (trung vị, phân vị 90) và mối liên hệ với nhãn (prevalence RISK theo tứ phân vị của `t15 − t10`). Có thể thêm một nhãn phụ theo cửa sổ thời gian cố định (ví dụ 180 ngày tới) nếu đủ mẫu.

---

### P3. Bộ đặc trưng cơ sở nghèo và dư thừa &nbsp;&nbsp;*(Ưu tiên: Cao)*

**Hiện trạng [Bằng chứng].** Bảng 4: `mean_rating`, `low_ratio`, `neutral_ratio`, `high_ratio`, `last_rating`, `span_days`.

**Vấn đề.**
- **Cộng tuyến tuyệt đối:** `low_ratio + neutral_ratio + high_ratio = 1`, nên một cột thừa. Cây không bị hại nhiều, nhưng với logistic/MLP có thể gây bất ổn, và ảnh hưởng khi diễn giải độ quan trọng đặc trưng. Template yêu cầu mục "feature selection" và report chưa nói tới điều này.
- `mean_rating` gần như xác định bởi các tỷ lệ (cộng tuyến một phần).
- **Thiếu những tín hiệu mà một chuyên gia sẽ nghĩ tới trước:**
  - độ phân tán (std của 10 điểm), số review đúng 1 sao,
  - xu hướng gần đây (trung bình 3/5 review cuối, độ dốc),
  - số review thấp trong 3/5 vị trí cuối, **khoảng cách từ review thấp gần nhất**, chuỗi thấp liên tiếp dài nhất,
  - nhịp thời gian: khoảng cách giữa các review (min/median/cuối), độ "bùng nổ" (burstiness), `log1p(span_days)`,
  - **biến thể:** số `asin` khác nhau trong 10 review đầu, tỷ lệ review thuộc biến thể phổ biến nhất (cùng một `parent_asin` có thể gộp biến thể tốt và xấu),
  - số người đánh giá khác nhau (phát hiện review lặp từ cùng người).

**Gợi ý code (đủ dùng cho 10 review, thêm vào `features.py`):**

```python
import numpy as np

DAY_MS = 86_400_000

def extra_features(ratings, ts_ms, asins=None, users=None):
    r = np.asarray(ratings, dtype=float)
    t = np.asarray(ts_ms, dtype=np.int64)
    gaps = np.diff(t) / DAY_MS                       # 9 khoảng cách (ngày)
    low = r <= 2
    idx = np.arange(10)

    # chuỗi review thấp liên tiếp dài nhất
    best = run = 0
    for flag in low:
        run = run + 1 if flag else 0
        best = max(best, run)

    pos_low = np.where(low)[0]
    since_last_low = 9 - pos_low.max() if len(pos_low) else 10   # 10 = chưa từng có

    feats = {
        "std_rating": r.std(),
        "n_one_star": float((r == 1).sum()),
        "mean_last3": r[-3:].mean(),
        "mean_last5": r[-5:].mean(),
        "low_last3": float(low[-3:].sum()),
        "low_last5": float(low[-5:].sum()),
        "slope": np.polyfit(idx, r, 1)[0],
        "max_low_run": float(best),
        "since_last_low": float(since_last_low),
        "log_span_days": np.log1p((t[-1] - t[0]) / DAY_MS),
        "median_gap_days": float(np.median(gaps)),
        "last_gap_days": float(gaps[-1]),
        "min_gap_days": float(gaps.min()),
        "gap_cv": float(gaps.std() / (gaps.mean() + 1e-9)),
    }
    if asins is not None:
        vals, counts = np.unique(asins, return_counts=True)
        feats["n_variants"] = float(len(vals))
        feats["top_variant_share"] = float(counts.max() / len(asins))
    if users is not None:
        feats["n_unique_users"] = float(len(set(users)))
    return feats
```

**Lưu ý chống leakage:** chỉ dùng 10 review đầu. Giữ `asin`/`user_id` của 10 review đầu trong bảng `products.csv.gz` (hiện bảng chỉ có điểm và timestamp). Bỏ `neutral_ratio` hoặc `high_ratio` khi dùng mô hình tuyến tính.

**Kỳ vọng [Giả thuyết].** Appendix B (đưa cả 10 điểm vị trí + gap) chỉ nâng AP khoảng +0.003–0.006. Vì vậy nhóm đặc trưng chỉ-từ-rating sẽ tăng khiêm tốn. Tuy vậy vẫn nên làm vì rẻ, và phần "tín hiệu biến thể/người dùng" là thông tin hoàn toàn mới so với những gì Appendix B đã thử.

---

### P4. Bỏ phần lớn nguồn thông tin của dữ liệu &nbsp;&nbsp;*(Ưu tiên: Cao, tiềm năng lớn nhất)*

**Hiện trạng [Bằng chứng].** Mục 2.1: "Title, text, images, helpful votes and verified purchase are excluded from the predictors." Report không giải thích lý do loại bỏ.

**[Giả thuyết]** Đây có thể là nơi có tín hiệu lớn nhất, vì:
- Nội dung các review thấp trong lịch sử (lỗi gì: hỏng, không vừa, giao sai) cho biết vấn đề có lặp lại hay không. Sản phẩm lỗi thiết kế sẽ tiếp tục nhận review thấp; sản phẩm bị giao sai một lần thì không.
- `verified_purchase`: review không xác minh thường cực đoan hơn.
- `helpful_vote` của các review thấp: bằng chứng vấn đề được người khác xác nhận.
- **Metadata sản phẩm** (bộ `meta_Appliances` của cùng nguồn Amazon Reviews'23): giá, danh mục con, thương hiệu/`store`, số biến thể. **Cẩn thận leakage:** không dùng `average_rating` và `rating_number` của metadata vì chúng tổng hợp cả vòng đời (kể cả tương lai). Kế hoạch cũng đã cấm điều này.

**Cách làm an toàn, theo thứ tự rẻ → đắt:**

1. **Aggregate số từ review thô** (dễ nhất): `verified_ratio`, `mean_helpful`, `max_helpful_on_low_reviews`, độ dài text trung bình, độ dài text của review thấp. Không cần NLP.
2. **Target encoding thương hiệu/danh mục, tính trong từng train fold** (và dùng out-of-fold bên trong train để không tự rò rỉ). Với thương hiệu hiếm, co về trung bình toàn cục (smoothing).
3. **Điểm văn bản (stacking):** trong mỗi outer-train, huấn luyện TF-IDF + logistic regression trên văn bản 10 review đầu (hoặc chỉ các review thấp), sinh điểm *out-of-fold* cho train và điểm thường cho test, rồi đưa điểm đó vào làm một cột cho boosting. Đây là cách chuẩn để dùng text mà không rò rỉ.
4. (Tùy chọn) embedding câu cỡ nhỏ thay cho TF-IDF.

**Đối với đề bài:** đề cho phép chọn thuộc tính ("Identify attributes for data mining"). Việc *giải thích vì sao loại/giữ* mỗi thuộc tính còn quan trọng hơn quyết định loại. Nếu không đưa text vào, hãy nêu rõ lý do (phạm vi, thời gian, rủi ro leak) trong report.

---

### P5. PrefixSpan chưa tạo ra thông tin mới &nbsp;&nbsp;*(Ưu tiên: Cao, vì đây là phần "sequence mining" bắt buộc của đề)*

**Hiện trạng [Bằng chứng].**
- Bảng chữ cái L/M/H, mẫu độ dài 2–3, support ≥ 5%, cho phép gap tùy ý, đặc trưng là cờ có/không.
- "Per-fold vocabularies contained 32 patterns".
- Có 3² + 3³ = 9 + 27 = **36** mẫu ứng viên độ dài 2–3. Có tới **32/36 (89%)** vượt ngưỡng 5%.
- Hiệu ứng: ΔAP = +0.0003 (SD 0.0045, 5/10 fold) với CatBoost; +0.0008 (SD 0.0039, 7/10) với XGBoost.

**Vì sao PrefixSpan ở thiết kế hiện tại gần như vô dụng [Suy luận].**

1. **Ngưỡng không chọn lọc.** Khi 89% ứng viên qua ngưỡng thì bước "khai phá" gần như chỉ là liệt kê vét cạn. Support toàn cục 5% không hỏi mẫu có *phân biệt* RISK/NORMAL hay không.
2. **Cho phép gap + chuỗi chỉ dài 10 ⇒ mẫu là hàm của số đếm.**
   - `LL` có mặt ⇔ có ít nhất 2 review thấp ⇔ `low_ratio ≥ 0.2`. Cột này **trùng hoàn toàn** với thông tin đã có.
   - `HH`, `HHH`, `MM`, `LLL`… tương tự: tương đương ngưỡng trên số đếm H/M/L.
   - Chỉ các mẫu thể hiện *thứ tự* như `HL` vs `LH`, `HLH`… mang chút thông tin mới, nhưng tín hiệu đó yếu vì cho phép gap.
3. **Bảng chữ cái quá thô.** Gộp 1 và 2 sao thành `L`, gộp 4 và 5 thành `H`: mất phân biệt 1 sao so với 2 sao, và 5 sao so với 4 sao.
4. **Không có chiều thời gian.** Mẫu không biết 2 review thấp liên tiếp cách nhau 1 ngày hay 1 năm.
5. **Chưa khai thác "mẫu hiếm nhưng phân biệt".** Mẫu như `LLL` ở đuôi chuỗi có thể chỉ chiếm 2–3% sản phẩm nhưng tỷ lệ RISK rất cao; ngưỡng 5% loại ngay.
6. **Report không trình bày các mẫu tìm được.** Đề yêu cầu khung có "one sequence mining method"; việc không có bảng mẫu/support/độ tin cậy khiến phần này khó chấm điểm.

**Cách cải thiện (theo thứ tự nên thử):**

| Hướng | Mô tả | Lý do |
|---|---|---|
| A. Hạ support, chọn theo mức phân biệt | Khai phá với support 1–2% trên train, rồi giữ top-k mẫu theo thông tin tương hỗ / chi-square / lift với nhãn **tính trong train**. | Bắt mẫu hiếm nhưng phân biệt (emerging patterns). |
| B. Ràng buộc gap | Chỉ chấp nhận mẫu **liên tiếp** (n-gram) hoặc gap ≤ 1. | `LL` liên tiếp ≠ "đếm ≥ 2", nên có thông tin thứ tự thật. |
| C. Mẫu chỉ ở phần đuôi | Khai phá trên 5 review cuối (hoặc đánh dấu vị trí khớp muộn nhất). | Tín hiệu gần hiện tại thường quan trọng hơn. |
| D. Bảng chữ cái giàu hơn | 5 mức sao, hoặc thêm ký hiệu khoảng cách thời gian: `s` (gap ngắn) / `l` (gap dài), ví dụ `L_s L`. | Nắm thông tin "bùng nổ review thấp". |
| E. Khai phá có điều kiện lớp | Khai phá riêng trên nhóm RISK và NORMAL của train, giữ mẫu có `support(RISK)/support(NORMAL)` cao. | Đúng tinh thần "discriminative sequence mining". |
| F. Đặc trưng đếm thay vì cờ | Số lần khớp / vị trí khớp muộn nhất thay vì 0/1. | Giữ nhiều thông tin hơn cờ nhị phân. |

**Gợi ý code lựa chọn mẫu phân biệt (chạy trong train fold):**

```python
import numpy as np
from sklearn.feature_selection import mutual_info_classif

def select_patterns(train_seqs, y_train, mined, top_k=12):
    """mined: danh sách (pattern, support_count) đã khai phá với support thấp."""
    X = np.array([[contains_pattern(s, p) for p, _ in mined] for s in train_seqs], dtype=int)
    mi = mutual_info_classif(X, y_train, discrete_features=True, random_state=42)
    order = np.argsort(-mi)[:top_k]
    return [mined[i] for i in order]
```

(Với hướng B, thay `contains_pattern` bằng hàm kiểm tra chuỗi con liên tiếp: `pattern in sequence`.)

**Cách trình bày trung thực nếu vẫn không tăng:** vẫn là kết quả khoa học tốt nếu nhóm giải thích được *vì sao* (điểm 2 ở trên) và có bảng mẫu cùng lift. Hãy đo lift: `P(RISK | có mẫu) / P(RISK)` cho từng mẫu, và đưa top 10 vào report.

---

### P6. Cách dùng điểm số: ngưỡng 0.5, recall thấp, chưa calibration &nbsp;&nbsp;*(Ưu tiên: Cao; sửa nhanh, tác dụng lớn lên Macro-F1/Recall)*

**Hiện trạng [Bằng chứng].** Mọi chỉ số ngưỡng dùng `p ≥ 0.5`. Recall RISK 22.5–24.3%; cảnh báo ~6.5% sản phẩm trong khi RISK là 18.84%.

**Vì sao là vấn đề.**
- Với lớp lệch (18.84%) và nhãn nhiễu (P2), điểm 0.5 là rất "bảo thủ". Mô hình gần như chỉ báo khi gần chắc chắn.
- Báo cáo mô tả đây là "early warning" (bỏ sót tốn kém), nhưng ngưỡng không phản ánh chi phí đó. Report mới *nhắc* "ngưỡng có thể được xem lại" mà chưa làm.
- Không đo calibration (log loss, Brier, reliability curve), nên không biết `p_risk` có nghĩa là xác suất hay chỉ là điểm xếp hạng. Bảng 10 có ca p = 0.977 nhưng nhãn chỉ có 1 review thấp, gợi ý mô hình quá tự tin.
- Chưa dùng class weight (`auto_class_weights="Balanced"` ở CatBoost, `scale_pos_weight` ở XGBoost), chưa thử early stopping.

**Cách khắc phục (đúng quy trình, không leak):**
1. Trong mỗi outer-train, chạy inner CV (3–5 fold) để có điểm out-of-fold trên train.
2. Chọn ngưỡng **trên điểm out-of-fold của train**, theo một tiêu chí khai báo trước (ví dụ tối đa F2 hoặc F1 của RISK, hoặc chi phí FN : FP = 3 : 1).
3. Áp ngưỡng đó cho outer-test. Báo cả "ngưỡng cố định 0.5" lẫn "ngưỡng học từ train".

```python
from sklearn.metrics import precision_recall_curve
import numpy as np

def pick_threshold(y_oof, p_oof, beta=2.0):
    prec, rec, thr = precision_recall_curve(y_oof, p_oof)
    f = (1 + beta**2) * prec[:-1] * rec[:-1] / (beta**2 * prec[:-1] + rec[:-1] + 1e-12)
    return float(thr[np.nanargmax(f)])
```

4. Thêm **calibration** (isotonic hoặc Platt, fit trên điểm out-of-fold) nếu muốn diễn giải `p_risk` như xác suất; báo Brier/log-loss trước và sau.

**Kỳ vọng [Giả thuyết].** AP *không đổi* (xếp hạng giữ nguyên) nhưng Recall/F1/Macro-F1 tăng rõ khi hạ ngưỡng, kèm Precision giảm. Đây là cách minh bạch nhất để cải thiện các chỉ số mà template yêu cầu (Accuracy, F1).

---

### P7. Baseline và so sánh thuật toán chưa đủ công bằng &nbsp;&nbsp;*(Ưu tiên: Cao, ảnh hưởng điểm Step 2 và Step 3)*

**P7.1. Chỉ dùng J48 mặc định trong Weka.**
- Đề: "Able to refer to the Weka library to find the best algorithm". Report chỉ chạy J48 và chưa khảo sát thuật toán Weka nào khác.
- J48 mặc định (cắt tỉa C=0.25, M=2) cho xác suất từ lá có ít giá trị rời rạc ⇒ AP bị thấp do nhiều điểm bằng nhau (tied scores). Một phần khoảng cách 0.3818 → 0.507 có thể đến từ độ mịn của xác suất chứ chưa chắc từ "thuật toán boosting".

**P7.2. Kết luận bị lẫn (confounded).**
Report kết luận "tree boosting improves on a single decision tree". Nhưng cặp so sánh J48 vs CatBoost thay đồng thời: (a) cây đơn → ensemble, (b) boosting, (c) xác suất mịn hơn, (d) thư viện/hệ thống khác nhau. Không tách được nguyên nhân.

**P7.3. Thiếu các baseline đơn giản.** Với 6 đặc trưng gần như tuyến tính theo `low_ratio`, rất có thể logistic regression đã gần 0.50. Nếu đúng, kết luận "cần boosting" sẽ yếu đi, và ngược lại, nếu logistic thấp hơn rõ thì báo cáo mạnh hơn.

**Khắc phục: bảng khảo sát thuật toán dùng chung đúng 10 fold**

| Nhóm | Mô hình đề xuất | Ghi chú |
|---|---|---|
| Baseline tầm thường | Điểm = `low_ratio`; điểm = `mean_rating` đảo dấu | AP của "một đặc trưng", cho biết giá trị tăng thêm của mô hình. |
| Baseline xác suất | **Bayes Beta-Binomial** (xem code bên dưới) | Mô hình 1–2 tham số đúng với cấu trúc nhãn. |
| Weka cây | J48 mặc định; J48 `-A` (Laplace); J48 `-U` hoặc `-M 20`, `-C 0.1`; REPTree | Làm J48 công bằng. |
| Weka ensemble | RandomForest; Bagging + REPTree; AdaBoostM1 + DecisionStump; LogitBoost | Tách "ensemble" khỏi "boosting kiểu CatBoost". |
| Weka khác | Logistic / SimpleLogistic; NaiveBayes; (tùy chọn) MultilayerPerceptron | Baseline tuyến tính & xác suất. |
| Ngoài Weka (đã có) | CatBoost, XGBoost | Giữ nguyên. |

- Chạy tất cả bằng cùng `folds.csv`, cùng chỉ số AP, và đưa **Weka thuật toán tốt nhất** vào làm "Step 2" thay cho (hoặc song song với) J48. Nếu muốn giữ J48 làm mốc, ghi rõ vì sao chọn nó (dễ diễn giải) và cho thấy khoảng cách tới Weka-best.
- Dùng `distribution_for_instance` trên cùng cặp ARFF của mỗi fold như hiện tại để đảm bảo cùng phân hoạch, tránh dùng cross-validation nội bộ của Weka vì nó chia fold khác.

**Baseline Bayes Beta-Binomial (thiết kế mô hình thuận theo cấu trúc nhãn):**

```python
import numpy as np
from scipy.stats import binom

def fit_prior(low_ratios_train, strength):
    m = float(np.mean(low_ratios_train))      # trung bình tiên nghiệm
    return m * strength, (1 - m) * strength   # a, b

def bayes_score(low_count, a, b):
    p_hat = (low_count + a) / (10 + a + b)    # trung bình hậu nghiệm của p
    return 1.0 - binom.cdf(1, 5, p_hat)       # P(>=2 trong 5) = điểm RISK

# 'strength' chọn bằng inner CV trong {2, 5, 10, 20, 50}
```

Nếu mô hình 1 tham số này đã đạt AP gần 0.50 thì kết luận khoa học của nhóm là "6 đặc trưng chỉ mang thông tin của `low_count` + nhiễu", và đó là một phát hiện đáng giá.

---

### P8. Độ chắc chắn thống kê của các so sánh &nbsp;&nbsp;*(Ưu tiên: Trung bình–Cao)*

**Hiện trạng [Bằng chứng].** Bảng 6: Δ AP giữa các mô hình boosting: −0.0029, +0.0003, +0.0008, −0.0025 với SD 0.004–0.006; kết quả "x/10 fold" gần như tung đồng xu (3/10, 5/10, 7/10). Chỉ một seed (42) cho cả chia fold và mô hình.

**Vấn đề.**
- Report cũng thừa nhận chênh lệch nhỏ so với dao động, nhưng vẫn chọn CatBoost + PrefixSpan là "highest AP" trong abstract và conclusion. Đó là xếp hạng gần như ngẫu nhiên.
- Các fold train chồng lấp nhau (≈ 89% dữ liệu giống nhau), nên SD giữa fold *đánh giá thấp* độ bất định thật khi dùng t-test thông thường.
- Không có khoảng tin cậy; không đo độ nhạy theo seed mô hình.

**Khắc phục.**
1. **Repeated stratified 10-fold** (ví dụ 3 lần lặp = 30 lượt, seed phân hoạch khác nhau). `RepeatedStratifiedKFold(n_splits=10, n_repeats=3, random_state=42)`.
2. Kiểm định ghép cặp có **hiệu chỉnh Nadeau–Bengio**:

   `t = mean(Δ) / sqrt( (1/J + n_test/n_train) · s_Δ² )`, với `J` là số lượt (30) và `n_test/n_train ≈ 1/9`.

3. Hoặc **bootstrap theo sản phẩm** trên điểm out-of-fold gộp để có CI 95% cho Δ AP.
4. Báo **khoảng tin cậy** trong Bảng 6/8 và dùng ngôn ngữ phù hợp: "không phân biệt được" thay cho "highest".
5. Chạy thêm vài seed khác nhau cho mô hình (CatBoost/XGBoost) để đo độ nhạy ngẫu nhiên khởi tạo.

**Lưu ý đáng khen cần giữ:** việc nhóm đã thấy và nói thẳng "evidence is clearer for switching the classifier than for adding these patterns" là đúng. Cần đưa nhận định đó lên abstract/conclusion thay vì chỉ để ở mục 4.2.

---

### P9. Bộ chỉ số còn thiếu &nbsp;&nbsp;*(Ưu tiên: Trung bình; dễ làm)*

Đang có: AP, Accuracy, Macro-F1, Precision/Recall RISK, ma trận nhầm lẫn, runtime.

Nên bổ sung:

| Chỉ số / biểu đồ | Vì sao cần |
|---|---|
| **F1 của lớp RISK** | Template mục 5.1 yêu cầu "F1-score". Hiện chỉ có Macro-F1. |
| **PR curve** (một hình gộp 5 mô hình) | AP là diện tích dưới PR; hình giúp thấy vùng precision cao. Hiện Figure 2 chỉ là chấm + thanh SD. |
| **ROC-AUC** | Chuẩn để so sánh nhanh, ổn định hơn AP khi so sánh với tài liệu khác. |
| **Precision@k, Recall@k** (top 1%, 5%, 10%) | Trả lời trực tiếp bài toán "cảnh báo sớm": nếu chỉ xử lý 5% sản phẩm rủi ro nhất thì chính xác bao nhiêu? |
| **Lift/Gain curve** | Cùng mục đích; dễ trình bày với giảng viên. |
| **Log loss, Brier, reliability diagram** | Kiểm tra `p_risk` có đáng tin hay chỉ là điểm xếp hạng. |
| **AP chuẩn hóa** = (AP − prev)/(1 − prev) | Cho phép so sánh giữa CV (prev 18.84%) và holdout lịch (prev 23.68%), vấn đề mà report đã nêu nhưng chưa giải quyết. |
| **Phân tích theo `low_count`** | Xem P2. |
| **Feature importance / SHAP** | Cho biết đặc trưng nào thật sự có tác dụng; phục vụ phần "analysing data" của Step 3 và mục feature selection của template. |

---

### P10. Siêu tham số và tìm kiếm &nbsp;&nbsp;*(Ưu tiên: Thấp–Trung bình)*

**Hiện trạng [Bằng chứng].** Bảng 7: nested search (9 cấu hình mỗi họ) thay đổi AP: CatBoost +0.0025, CatBoost+PS +0.0009, XGBoost +0.0029, XGBoost+PS +0.0045. Không gian tìm kiếm chỉ có độ sâu {3,4,6} × 3 cặp (lr, số cây).

**Nhận xét.**
- Gói tham số chung cho biến thể cơ sở và biến thể chuỗi (chọn trên 6 cột cơ sở) là thiết kế sạch, nhưng làm bất lợi cho biến thể chuỗi: tham số tối ưu cho 6 cột chưa chắc tối ưu cho 6+32 cột.
- Không có tham số chính quy hóa (`l2_leaf_reg`, `min_child_weight`, `subsample`, `colsample`), không có early stopping, không có ràng buộc đơn điệu.
- Kết quả nested cho thấy CatBoost+PS **thấp hơn** CatBoost (0.5083 < 0.5095), ngược chiều với bản cố định (0.5074 > 0.5070). Điều này bằng chứng thêm rằng tác động của PrefixSpan nằm trong nhiễu.

**Khắc phục (nếu còn thời gian, kỳ vọng tăng nhỏ):**
- Thêm chính quy hóa mạnh, `monotone_constraints` (XGBoost) cho `low_ratio`, `mean_rating` (tăng/giảm đơn điệu theo logic) để chống overfit vào nhiễu.
- Tìm kiếm bằng Optuna/random search (30–50 lượt) thay vì lưới 9 điểm.
- Nếu thêm đặc trưng chuỗi/văn bản, tìm kiếm tham số **riêng** cho biến thể đó (hoặc nêu rõ đã dùng chung và hạn chế này).
- Thêm trọng số lớp và early stopping (với validation lấy từ train).

---

### P11. Thiên lệch chọn mẫu và phạm vi suy luận &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** Chỉ 17,868/94,319 = **18.9%** sản phẩm có đủ 15 review. Có thêm 5,474 sản phẩm 10–14 review (đủ lịch sử nhưng chưa đủ nhãn) và 58,638 sản phẩm chỉ 1–4 review.

**Vấn đề [Suy luận].**
- Điều kiện "đủ 15 review" tự nó là một sự kiện tương lai: sản phẩm bán tốt, được review nhiều. Mô hình được huấn luyện và đánh giá trên tập "sống sót" này, nhưng khi triển khai sẽ gặp mọi sản phẩm có 10 review, kể cả loại chưa chắc đạt 15. Report có nhắc "Eligibility favors products that obtained enough reviews" nhưng chưa định lượng.
- 5,474 sản phẩm 10–14 review có thể khác phân phối (ví dụ `span_days` dài hơn). Chưa có kiểm tra độ lệch phân phối đặc trưng giữa nhóm này và nhóm huấn luyện.

**Khắc phục.**
- So sánh phân phối 6 đặc trưng giữa 17,868 sản phẩm huấn luyện và 5,474 sản phẩm 10–14 review (bảng/biểu đồ), nhằm cho thấy mức dịch chuyển.
- Dùng 5,474 sản phẩm làm **tập "triển khai mô phỏng"** để chạy mô hình (không có nhãn) và chỉ ra dự đoán của nó phân bố ra sao.
- Với các sản phẩm 11–14 review, có thể gán **nhãn một phần** (ví dụ chỉ 1–4 review sau). Hoặc dùng cho phân tích bán giám sát.
- Trong phần hạn chế, nêu rõ phần trăm sản phẩm bị loại (≈81%) và hệ quả.

---

### P12. Tính hợp lệ theo thời gian &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** CV chính chia ngẫu nhiên theo sản phẩm; holdout lịch ở mốc 2021-01-01 với prevalence **23.68%** (so với 18.84% toàn bộ).

**Quan sát.**
- Prevalence RISK tăng giữa hai giai đoạn ⇒ có **dịch chuyển phân phối theo thời gian**. Khi mô hình dự đoán RISK với `p ≥ 0.5` trên giai đoạn sau, hiệu chuẩn sẽ lệch. Report đã nêu "different reference levels" nhưng không xử lý.
- Lift trên holdout: AP/prev của CatBoost = 0.5516/0.2368 ≈ 2.33× (thấp hơn 2.69× của CV); AP chuẩn hóa lại là 0.4125 so với 0.3926 của CV. Hai thước đo cho kết luận hơi khác nhau, nên cần nói rõ dùng thước nào.
- Chỉ **một mốc cắt** và không có CI. Dấu của hiệu ứng PrefixSpan trên holdout đều dương (+0.0022 CatBoost, +0.0038 XGBoost) nhưng cỡ rất nhỏ; cần CI (bootstrap sản phẩm) mới kết luận được.

**Khắc phục.**
- Thêm 2–3 mốc cắt (ví dụ 2019, 2020, 2021) hoặc **rolling-origin** (train trước T, test sau T) để thấy xu hướng.
- Báo prevalence theo năm (biểu đồ cột) trong EDA, đồng thời calibration theo giai đoạn.
- Nếu prevalence tăng theo thời gian, xem xét điều chỉnh ngưỡng theo prior mới (prior shift) hoặc huấn luyện lại định kỳ.

---

### P13. So sánh thời gian chạy chưa công bằng &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** Bảng 9: fit J48 = 187.3 ms; CatBoost = 1,568.9 ms. Dòng chú thích: viết ARFF 137.4 ms, **đọc và kiểm ARFF 1,461.7 ms**, khai phá 140.4 ms.

**Vấn đề.**
- Chi phí trọn gói của nhánh J48 mỗi fold ≈ 137.4 + 1,461.7 + 187.3 + 224.6 ≈ **2,011 ms**, lớn hơn CatBoost fit + predict (≈1,572 ms). Người đọc nhìn "187 ms vs 1,569 ms" sẽ hiểu ngược.
- J48 đơn luồng, boosting dùng 2 luồng; J48 dự đoán từng instance qua cầu JPype (0.1257 ms/sản phẩm), boosting theo lô (0.0018 ms/sản phẩm). Hai con số này không so sánh trực tiếp được (report có chú thích, nhưng nên có thêm cột "tổng thời gian end-to-end").
- Không rõ có làm nóng JVM (JIT) hay lặp nhiều lần. Chỉ có một lần đo mỗi fold.
- XGBoost+PS tốn thêm **68%** thời gian fit (430.8 vs 256.1 ms) cho +0.0008 AP, nhưng report không nói thẳng tỷ lệ chi phí/lợi ích.

**Khắc phục.**
- Thêm cột "End-to-end mỗi fold (ms)" = ghi/đọc dữ liệu + (mining) + fit + predict. Báo median và p95 qua các fold, loại fold đầu (warm-up) hoặc báo riêng.
- Báo tỷ lệ chi phí/lợi ích: ΔAP trên mỗi giây tăng thêm.
- Ghi rõ cấu hình máy (CPU, RAM), số luồng, phiên bản JVM.

---

### P14. Phân tích lỗi nông &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** Bảng 10 chỉ có 2 ca: FP và FN **được chọn là xa ngưỡng nhất** trong từng loại. Report tự ghi "selection gives no estimate of their frequency or causes".

**Vấn đề.** Hai ca cực đoan nhất không đại diện cho lỗi điển hình. Kế hoạch (§13.1) yêu cầu "lần lại lịch sử và điểm thật, giải thích tín hiệu nào xuất hiện" nhưng report không giải thích gì thêm.

**Khắc phục.**
- Lấy mẫu ngẫu nhiên 5–10 ca mỗi loại (hoặc quanh ngưỡng), và **bảng phân rã lỗi theo nhóm `low_count`**.
- Với FN: báo tỷ lệ FN có `low_count = 0` trong lịch sử (loại không thể bắt bằng 6 đặc trưng).
- Với FP: có phải sản phẩm có lịch sử xấu nhưng thật sự cải thiện (hồi phục, đổi nhà cung cấp)?
- Nếu thêm văn bản review thấp vào phân tích định tính, FN/FP có thể được giải thích tốt hơn.

---

### P15. Khả năng chạy lại, đóng gói, tính tương thích &nbsp;&nbsp;*(Ưu tiên: Trung bình; rủi ro bị trừ điểm khi chấm)*

**Quan sát từ kế hoạch/report.**
- Môi trường ghi nhận: **Java 25.0.4.1**, Weka 3.9.7, Python 3.11.0. Java 25 rất mới; máy chấm hoặc máy giảng viên nhiều khả năng dùng Java 11/17/21. Mình chưa thể xác nhận phiên bản Weka/wrapper nào hỗ trợ tốt Java 25; hãy chạy thử smoke test với một JDK LTS (17 hoặc 21) và ghi **phiên bản tối thiểu** vào README.
- `run.cmd` chỉ chạy trên Windows. Nếu giảng viên dùng macOS/Linux, nên có thêm `run.sh` hoặc hướng dẫn gọi `python main.py ...` trực tiếp.
- Raw dữ liệu ~929 MB: ZIP nộp bài có thể bị giới hạn dung lượng. Cần xác nhận với giảng viên lab (kế hoạch đã nêu) và chuẩn bị gói "nhẹ" (bảng `products.csv.gz` + manifest + script tải).
- Đề bài yêu cầu chương trình **sinh file binary đặt theo tên phương pháp** (ví dụ `DECISIONTREE`). Kế hoạch có `DECISIONTREE.model`, `CATBOOST.cbm`, … nhưng **report không nói gì** về bước `train`/`predict`, nên người chấm không thấy bằng chứng cho yêu cầu này.
- Checklist của template: "Verify that your program handles both relative and absolute file paths". Report chưa có chứng cứ (log hoặc ảnh chạy `evaluate-split` bằng hai kiểu đường dẫn).

**Khắc phục.**
- Chạy lại toàn bộ từ ZIP trên máy sạch (kế hoạch §13.2 đã nêu) và đính kèm log vào Appendix.
- Thêm vào README bảng "Lệnh → Đầu ra" cho 5 lệnh `prepare/evaluate/evaluate-split/train/predict`.
- Chứng minh model nạp lại: chụp màn hình hoặc log `predict` cho 5 mô hình từ tiến trình mới.

---

### P16. Tiền xử lý và phân tích dữ liệu (Step 1: 15 + 5 điểm) &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** Bảng 3: 0 JSON lỗi, 0 ID thiếu, 0 rating/timestamp lỗi; chỉ có 22,657 bản ghi trùng (≈1.06%); nhóm dưới 15 review (76,439) và 12 nhóm nhập nhằng thứ tự. EDA: **hai biểu đồ** (số review/sản phẩm theo bin, cân bằng lớp) cùng vài con số `span_days`.

**Vấn đề.**
- Phần "cleaning" gần như chỉ là khử trùng; điểm 15/20 của Step 1 đánh giá chất lượng làm sạch/chuẩn bị, nên cần nhấn mạnh các quyết định chuẩn bị có chủ đích (định nghĩa khóa trùng, lý do giữ review hiếm, xử lý tie thời gian, lý do chọn 10/5/2).
- Phần "analysis" (5 điểm) mỏng. Một EDA đầy đủ nên có:
  1. phân phối rating toàn bộ và theo năm,
  2. số review theo năm (xu hướng dữ liệu),
  3. histogram `span_days` (thang log) và ca ngoại lai (ví dụ 10 review trải 15 năm),
  4. phân phối 6 đặc trưng theo lớp RISK/NORMAL (violin/box),
  5. **tỷ lệ RISK theo `low_count` lịch sử** (biểu đồ cột),
  6. ma trận tương quan 6 đặc trưng (cho thấy cộng tuyến),
  7. phân phối `t15 − t10` và quan hệ với nhãn,
  8. prevalence RISK theo năm (để thấy dịch chuyển).
- Template yêu cầu mục "Addressing outliers" và "normalization/encoding/feature selection". Report không nói rõ **vì sao không xử lý ngoại lai** (cây không nhạy), **vì sao không chuẩn hóa** (J48/CatBoost/XGBoost bất biến với thang đo) và **không có bước chọn đặc trưng** (liên hệ P3).

**Khắc phục.** Thêm 4–6 biểu đồ nêu trên (dùng `matplotlib` trong `prepare` hoặc script EDA riêng) và 1 đoạn "Decisions we did *not* make and why" trong mục 2.2–2.3.

---

## A.4. Lộ trình cải thiện đề xuất (xếp theo giá trị/công sức)

| Bước | Việc làm | Công sức | Tác động kỳ vọng | Rủi ro / lưu ý |
|---:|---|---|---|---|
| 1 | Baseline: `low_ratio`, Bayes Beta-Binomial, Logistic; vài thuật toán Weka (RandomForest, AdaBoostM1, LogitBoost, REPTree, J48 biến thể) | 0.5–1 ngày | Tăng điểm Step 2/3, kết luận chặt hơn | Phải dùng đúng `folds.csv` |
| 2 | Phân tích theo `low_count` + ước lượng trần AP bằng mô phỏng | 0.5 ngày | Giải thích kết quả, report thuyết phục | Cần giả định phân phối p |
| 3 | Chỉ số bổ sung: PR curve, ROC-AUC, precision@k, F1-RISK, Brier/log-loss | 0.5 ngày | Đủ yêu cầu template; hình đẹp | Không đổi mô hình |
| 4 | Chọn ngưỡng theo train (F2/chi phí) + class weight + calibration | 0.5–1 ngày | **Tăng Recall/F1 rõ rệt** [Giả thuyết] | Precision giảm; cần báo rõ |
| 5 | Repeated 3×10 CV + CI/Nadeau–Bengio cho các Δ | 0.5–1 ngày | Kết luận có CI | Thời gian chạy ×3 (tính trước) |
| 6 | Đặc trưng mở rộng (`extra_features`) + loại cột thừa | 0.5–1 ngày | Tăng nhỏ AP [Giả thuyết] | Giữ `asin`, `user_id` trong bảng mẫu |
| 7 | Đặc trưng văn bản/verified/helpful/metadata (bước 1–3 ở P4) | 2–4 ngày | **Có khả năng tăng AP đáng kể nhất** [Giả thuyết] | Chống leakage nghiêm ngặt; tăng thời gian chạy |
| 8 | Làm lại PrefixSpan (A, B, C, D, E ở P5) và đo lift từng mẫu | 1 ngày | Biến phần sequence mining thành đóng góp thực | Có thể vẫn nhỏ — vẫn báo trung thực |
| 9 | Nhãn/phụ phân tích: `future_low_count`, cửa sổ thời gian, nhiều mốc lịch | 1–2 ngày | Làm rõ giới hạn bài toán | Mở rộng phạm vi report |
| 10 | Tối ưu siêu tham số rộng hơn, monotone constraints | 0.5 ngày | Tăng nhỏ | Nested để tránh lạc quan |

**Nguyên tắc bắt buộc khi thêm bất kỳ thứ gì (tránh làm hỏng điểm mạnh hiện có):**
1. Mọi bước "học" (từ điển mẫu, target encoding, TF-IDF, ngưỡng, calibration, scaler) chỉ fit trên **outer-train** của fold hiện tại; với đặc trưng stacking dùng **điểm out-of-fold** bên trong train.
2. Không dùng thông tin từ review 11 trở đi, cũng không dùng `average_rating`/`rating_number` của metadata.
3. Giữ nguyên `folds.csv` cho mọi mô hình mới để các Δ vẫn ghép cặp được.
4. Khai báo trước chỉ số chính (AP) và quy tắc chọn mô hình, báo cả những thử nghiệm không có tác dụng.
5. Sau mỗi thay đổi, chạy lại bài kiểm tra "đổi tương lai thì đặc trưng không đổi" (DEMO-A) cho mọi đặc trưng mới.

---

# PHẦN B — REPORT

## B.1. Đối chiếu với template và đề bài

| Yêu cầu (template / đề) | Hiện trạng trong report | Mức |
|---|---|---|
| **1. Introduction**: tổng quan, mục tiêu, phương pháp, *giải thích ngắn khái niệm data mining/ML và ý nghĩa* | Có mục tiêu và câu hỏi nghiên cứu; **không có phần giải thích khái niệm**, không có động cơ ("vì sao cảnh báo sớm hữu ích"), không có tóm tắt đóng góp | Thiếu |
| **2.1 Raw data overview**: số thuộc tính, số mẫu, đặc điểm; bảng tóm tắt | Có 2,128,605 bản ghi, 10 trường, Bảng 2 (chỉ 5 trường giữ lại). **Không liệt kê đủ 10 trường** và đặc điểm (phân phối rating, khoảng thời gian…) | Thiếu một phần |
| **2.2 Cleaning**: thiếu, trùng, ngoại lai | Trùng: có. Thiếu: có (đều 0). **Ngoại lai: không xử lý và không giải thích** | Thiếu một phần |
| **2.3 Transformation**: chuẩn hóa, mã hóa, chọn đặc trưng | Có mô tả tạo đặc trưng. **Không nói về chuẩn hóa/mã hóa/chọn đặc trưng** | Thiếu một phần |
| **2 Output**: "Present the final cleaned dataset" | Không có ví dụ dòng dữ liệu sạch (bảng `products.csv.gz`) | Thiếu |
| **3.1 Model selection + justify** | Có, nhưng chỉ một câu; không so với thuật toán Weka khác | Mỏng |
| **3.2 Convert ARFF + Weka integration + challenges** | Có mô tả test; **không có ví dụ ARFF, tham số J48, cấu hình JVM**; "challenges" chỉ có một ý về `None` | Mỏng |
| **3.3 Results: accuracy, precision, recall, runtime** | Có (Bảng 5) | Đạt |
| **4.1 Methodology**; **4.2 so sánh bảng/biểu đồ** | Có bảng; **không có biểu đồ so sánh ban đầu–cải thiện** ở mục 4 (Figure 2 nằm mục 5) | Tạm |
| **5.1 Metrics: accuracy, F1, runtime cho tất cả** | Có Accuracy, Macro-F1, thời gian; **thiếu F1 của RISK** | Gần đạt |
| **5.2 Analysis: trade-off, insight** | Có, nhưng lặp câu và thiếu giải thích nguyên nhân | Tạm |
| **6. Conclusions: findings, lessons learned, future improvements, reflect objectives** | Một đoạn ngắn; **không có lessons learned**, không phản ánh việc đạt mục tiêu đề bài | Mỏng |
| **7. References** | Có nhưng sơ sài/không nhất quán (xem B.5) | Tạm |
| **Appendix**: code snippets, **instructions for running** | Appendix A tham chiếu README, không có lệnh cụ thể; không có code | Thiếu |
| **Submission checklist**: relative/absolute paths | Không nhắc | Thiếu |
| **Đề: file binary đặt theo tên phương pháp (DECISIONTREE)** | Không nhắc | Thiếu |
| **Đề: Group collaboration & presentation (20 điểm)** | **Không có phần đóng góp từng thành viên** | Thiếu quan trọng |
| **Đề: Step 3 "improve by clustering / other algorithms / analysing data"** | Có thuật toán khác (CatBoost/XGBoost) | Đạt |
| **Đề: "one sequence mining method"** | PrefixSpan có, **nhưng không trình bày mẫu thu được** | Thiếu một phần |
| **Đề: "consider run-time"** | Có | Đạt |

### Khoảng cách giữa kế hoạch của nhóm và report

Kế hoạch tự đặt ra mà report chưa hiện thực hóa:
- "Trình bày cả trường hợp PrefixSpan làm kết quả giảm" → nested search có CatBoost+PS giảm nhưng không được bình luận.
- "Tìm một FP và một FN … giải thích tín hiệu nào xuất hiện trong đầu vào" → chỉ có bảng 2 dòng, không giải thích.
- "Phân công, người rà soát chéo, demo binary" → không có trong report.
- "Đoạn ARFF" (Introduction/Algorithm) → không có.
- "Đồ thị dữ liệu ... một ví dụ tạo nhãn" → có ví dụ nhãn, thiếu các biểu đồ EDA đầy đủ.

---

## B.2. Nội dung và lập luận

### B.2.1. Overclaim/ưu tiên sai thông điệp

| Vị trí | Vấn đề | Gợi ý |
|---|---|---|
| Abstract: "CatBoost + PrefixSpan reaches 0.5074, the highest AP in the fixed comparison" | 0.5074 vs 0.5070 (Δ = +0.0003, SD 0.0045, 5/10 fold). Đây không phải khác biệt có ý nghĩa; "highest" gợi ý chiến thắng | Viết: "CatBoost, CatBoost+PrefixSpan and XGBoost are statistically indistinguishable (AP 0.504–0.507)". |
| Abstract: "The fold-local PrefixSpan features yield small AP gains in both boosting families" | Trong nested search, CatBoost+PS (0.5083) **thấp hơn** CatBoost (0.5095). Chưa phải "gain" ổn định | "…yield changes in AP of +0.0003 and +0.0008 that are within fold-to-fold noise". |
| Conclusion: "CatBoost + PrefixSpan reached 0.5074, the highest mean AP in the fixed comparison" | Như trên; đồng thời Section 4.2 lại nói CatBoost nested "has the highest" (0.5095). Hai "highest" khác nhau gây rối | Chọn **một** phân tích chính (fixed) và nói rõ nested là phân tích độ nhạy. |
| Mục 4.2: "evidence for improvement is clearer for switching the classifier" | Đúng nhưng chưa tách nguyên nhân (P7) | Thêm baseline Weka mạnh hơn và logistic trước khi kết luận về "boosting". |
| Introduction: nêu câu hỏi "Do repeated historical sequences provide incremental signal?" | Conclusion **không trả lời trực tiếp** | Thêm câu: "Answer: No reliable evidence in this setup (ΔAP ≤ +0.0008; CI includes 0)". |

### B.2.2. Lập luận chưa đủ chặt

- **Lý do loại text/verified/helpful** (mục 2.1) chỉ nói "excluded". Người đọc sẽ hỏi "vì sao?" (xem P4). Thêm một câu giải thích (phạm vi, tránh leak, thời gian) và đưa vào "Future work".
- **Mục 3.1** chọn J48 vì "interpretable enough" nhưng không trình bày cây (độ sâu, số lá, các điểm chia). Nếu nói "dễ diễn giải" thì cần chứng minh bằng một hình/đoạn tóm tắt cây.
- **Mục 4.1** giải thích CatBoost/XGBoost rất ngắn, không nói vì sao chúng thích hợp (dữ liệu bảng, quan hệ phi tuyến, nhiễu).
- **Mục 5.1** giải thích AP, tied-score reference; rất hay, nhưng câu "The tied-score AP reference is 18.84%" khó hiểu với người không quen — đổi thành: "A random ranking has expected AP equal to the prevalence, 18.84%".
- **Mục 5.2**: toàn bộ phân tích dừng ở mô tả số (ví dụ "−6 FP và −20 FN"), thiếu **giải thích nguyên nhân** (xem P2, P5). Đoạn "Eligibility favors products…" nói đúng nhưng thiếu lượng hóa.
- **Mục 5.2, đoạn calendar**: "raw AP across these two cohorts requires different reference levels" — nên chuẩn hóa (lift hoặc AP chuẩn hóa) thay vì chỉ cảnh báo.

### B.2.3. Lặp/văn bản thừa

- Mục 5.2 có **hai đoạn lặp nguyên văn** câu "These differences help identify what changes in the operational error profile." Câu này không thêm thông tin; xóa, thay bằng một câu phân tích thật (ví dụ: "Pattern flags convert 20 missed risks into alerts (0.6% recall) at the cost of 6 fewer false alarms, i.e., they shift the ranking but not the overall error balance").
- Chú thích dưới Figure 1: "The cohort additionally contains 5,474 parent products with 10–14 reviews before cohort filtering." Câu mâu thuẫn nội tại ("cohort contains … before cohort filtering"). Viết lại: "Separately, 5,474 products have 10–14 clean reviews; their ten-review history is usable for inference, but the five-review outcome is not yet observed."
- Mục 2.2: "Records with low ratings or large time gaps remain if valid." — nên giải thích vì sao (đây là tín hiệu, không phải nhiễu).

---

## B.3. Cấu trúc và trình bày

| Vấn đề | Chi tiết | Gợi ý sửa |
|---|---|---|
| **Khoảng trống lớn cuối trang 2** | Sau đoạn 2.3 còn nhiều khoảng trắng; Table 4 bị đẩy sang trang 3 | Chỉnh vị trí bảng/hình hoặc dùng `float` hợp lý |
| **Bảng 3 gộp hai loại thống kê** (cấp review và cấp sản phẩm) trong một bảng 4 cột | Khó đọc | Dùng sơ đồ phễu (funnel) hoặc hai bảng: 2,128,605 → 2,105,948 → 94,319 sản phẩm → 17,868 |
| **Figure 1(b) và Figure 2** | Thiếu nhãn tỷ lệ phần trăm trên cột RISK/NORMAL; Figure 2 không có khoảng cách trục cho lift | Thêm nhãn phần trăm; ghi chú đường nét đứt ngay trên hình |
| **Chưa tham chiếu bảng/hình trong văn bản** | Đoạn văn ít khi "see Table x" | Thêm tham chiếu tường minh |
| **Bảng 8 và Bảng 9 dùng hai cách tính khác nhau** | Precision/Recall ở Bảng 8 là trung bình fold; Bảng 9 là đếm gộp (ví dụ J48 precision gộp 757/1,114 = 68.0% ≠ 68.3%) | Ghi chú rõ "mean over folds" và "pooled" hoặc đồng nhất |
| **Bảng 6** có cột "Higher AP" khó hiểu | Tiêu đề: "Higher AP gives the number of folds…" | Đổi tiêu đề cột: "# folds candidate > reference" |
| **Thuật ngữ không nhất quán** | "product", "parent product", "cohort", "sample", "eligible" dùng lẫn lộn | Chốt một thuật ngữ (ví dụ "eligible product") |
| **Câu dài, nhiều mệnh đề** | Ví dụ mục 2.2, 3.2 | Chia câu, bớt từ chuyên ngành không cần thiết |
| **Appendix B không được dẫn từ thân bài** | Neural được nhắc ở references nhưng không ở Introduction/Methods | Thêm một câu trong Section 4.1: "Neural comparisons are in Appendix B". |
| **Ngôn ngữ chưa nhất quán với lớp** | Report tiếng Anh (đúng với template) | Giữ tiếng Anh; kiểm tra chính tả, dấu tên tác giả |

---

## B.4. Những nội dung nhất thiết phải bổ sung

1. **Team contributions (rất quan trọng cho 20 điểm hợp tác)**: bảng *thành viên → phần việc → file/commit → ai rà soát chéo* (Võ Trí Khôi, Trương Minh Trí, Đồng Đức Dũng). Thêm cột phần trăm đóng góp nếu lớp yêu cầu.
2. **Danh sách mẫu PrefixSpan** (Bảng): 32 mẫu, support (%), P(RISK | mẫu), lift. Chú thích 4 mẫu bị loại. Kết luận bằng số (xem P5).
3. **Ví dụ ARFF** (6–8 dòng đầu) và **tham số J48** (số lá, độ sâu, `-C 0.25 -M 2`).
4. **Mẫu dữ liệu sạch** (5 dòng từ `products.csv.gz`).
5. **Bảng "đặc trưng quan trọng"** hoặc cây J48 rút gọn (một hình) để chứng minh "dễ diễn giải".
6. **F1 của RISK** trong Bảng 8; thêm PR curve (một hình gộp).
7. **Appendix hướng dẫn chạy**: bảng lệnh và đầu ra (5 lệnh), bảng phiên bản môi trường (Python/Java/Weka/wrapper), cách chạy bằng đường dẫn tương đối/tuyệt đối, log chứng minh chạy `evaluate-split` thành công, danh sách file `DECISIONTREE.model`, `CATBOOST.cbm`, … và kết quả `predict` mẫu.
8. **Mục Limitations** riêng: sản phẩm ≥15 review (≈19% sản phẩm), chỉ Appliances, nhãn nhiễu, trần thông tin, dịch chuyển theo thời gian.
9. **Mục Lessons learned** trong Conclusions (ví dụ: thuật toán mạnh hơn không thắng được nhiễu nhãn; tầm quan trọng của chống leakage; chi phí/lợi ích của đặc trưng chuỗi).
10. **Lý do loại text/verified/helpful** và dự định tương lai (xem P4).

---

## B.5. Tài liệu tham khảo

| Vấn đề | Chi tiết | Sửa |
|---|---|---|
| Dùng "et al." trong danh mục | Hou, Y., et al. (2024); Pei, J., et al. (2004); Prokhorenkova, L., et al. (2018) | Liệt kê đủ tác giả hoặc theo chuẩn trích dẫn của lớp (IEEE/APA) |
| Thiếu nơi xuất bản/URL/DOI | "Amazon Reviews'23" không có liên kết/arXiv; "(n.d.)" cho Weka/scikit-learn | Thêm URL, ngày truy cập, phiên bản |
| **Thiếu nguồn gốc J48** | J48 là cài đặt C4.5 | Thêm Quinlan (1993), *C4.5: Programs for Machine Learning* |
| **Thiếu tài liệu Weka chuẩn** | Chỉ "University of Waikato (n.d.)" | Thêm Hall et al. (2009), *The WEKA data mining software: an update*, SIGKDD Explorations; hoặc Witten, Frank, Hall & Pal, *Data Mining: Practical Machine Learning Tools and Techniques* |
| Thiếu tham chiếu cho phương pháp thống kê/chỉ số | AP trên dữ liệu mất cân bằng, kiểm định ghép cặp | Nếu dùng: Saito & Rehmsmeier (2015) về PR vs ROC; Nadeau & Bengio (2003) về t-test hiệu chỉnh |
| Thiếu JPype / python-weka-wrapper3 chính thức | Chỉ có "Reutemann (n.d.)" | Thêm liên kết gói và phiên bản |
| PyTorch xuất hiện trong References nhưng neural chỉ ở Appendix | Hợp lý nhưng không được dẫn từ thân bài | Thêm câu dẫn trong thân bài |
| Trích dẫn trong văn bản và danh mục khác kiểu | "(Hou et al., 2024)" vs mục tham khảo không có số | Chọn một kiểu nhất quán |

---

## B.6. Gợi ý viết lại một số đoạn quan trọng (tiếng Anh, giữ phong cách report)

**Abstract (gợi ý):**

> We predict whether at least two of the next five reviews of an Amazon Appliances product will be rated one or two stars, using only its first ten reviews. The eligible cohort contains 17,868 parent products, of which 3,366 (18.84%) are positive. Under product-level stratified 10-fold cross-validation, Weka J48 reaches a mean average precision (AP) of 0.382, whereas CatBoost reaches 0.507, a paired improvement of +0.125 on all ten folds. XGBoost and the PrefixSpan-augmented variants fall within 0.504–0.507 and are statistically indistinguishable from CatBoost: sequence features change AP by +0.0003 to +0.0008, well within fold-to-fold variation (SD ≈ 0.03). At the default 0.5 threshold, the best models flag about 6.5% of products and miss roughly 76% of risky cases. Neural models and richer history encodings reach the same AP range, which suggests that the ratings and timestamps of the first ten reviews carry limited additional signal.

**Conclusion (gợi ý cấu trúc):**

1. *Findings:* chuyển từ J48 sang CatBoost: +0.125 AP, 10/10 fold. PrefixSpan: không có cải thiện đáng tin cậy.
2. *Answers to research questions:* trả lời lần lượt hai câu hỏi trong Table 1.
3. *Lessons learned:* nhiễu nhãn, chống leakage, chi phí/lợi ích, dịch chuyển theo thời gian.
4. *Limitations:* ≈19% sản phẩm đủ điều kiện; chỉ một danh mục; ngưỡng 0.5; chưa dùng text.
5. *Future work:* đặc trưng văn bản/metadata, mẫu chuỗi phân biệt, ngưỡng theo chi phí, nhiều mốc lịch, calibration.

**Ví dụ câu phân tích thay cho câu lặp ở mục 5.2:**

> Adding PrefixSpan flags to CatBoost converts 20 missed risks into alerts and removes 6 false alarms, yet the mean AP changes by only +0.0003. Because the mined patterns are order-aware only through subsequence matching with unrestricted gaps, most of them are monotone functions of the counts of low, neutral and high ratings that the base features already contain.

---

## B.7. Checklist trước khi nộp

**Nội dung**
- [ ] Abstract và Conclusion không dùng "highest" cho các chênh lệch trong nhiễu.
- [ ] Câu hỏi nghiên cứu ở Introduction đều có câu trả lời trực tiếp ở Conclusion.
- [ ] Có F1 của RISK, PR curve, ít nhất một chỉ số xếp hạng theo top-k.
- [ ] Có bảng mẫu PrefixSpan với support và lift.
- [ ] Có baseline đơn giản và ít nhất vài thuật toán Weka khác ngoài J48.
- [ ] Có phần Limitations và Lessons learned.
- [ ] Có Team contributions.

**Template/đề**
- [ ] Đủ 7 mục theo template + Appendix có hướng dẫn chạy.
- [ ] Mục 2 có ví dụ dữ liệu sạch, giải thích ngoại lai/chuẩn hóa/chọn đặc trưng.
- [ ] Mục 3.2 có ví dụ ARFF và thách thức triển khai.
- [ ] Nêu rõ các file binary (`DECISIONTREE`, …) và bằng chứng nạp lại.
- [ ] Có bằng chứng chạy bằng đường dẫn tương đối **và** tuyệt đối.
- [ ] Cấu trúc ZIP: `yourMemberIDs_Names/report.pdf` + `code/` (dữ liệu, mã, file chạy).

**Trình bày**
- [ ] Sửa khoảng trắng trang 2; bảng/hình có tham chiếu trong văn bản.
- [ ] Danh mục tham khảo thống nhất kiểu, đủ tác giả, thêm Quinlan và Weka (Hall et al.).
- [ ] Xóa câu lặp ở mục 5.2.
- [ ] Đọc lại toàn bộ để đồng nhất thuật ngữ.

**Chạy lại**
- [ ] Chạy từ ZIP sạch trên máy khác (ưu tiên JDK LTS), ghi lại phiên bản tối thiểu.
- [ ] Có `run.cmd` và hướng dẫn thay thế cho macOS/Linux.

---

## Phụ lục 1 — Các phép kiểm tra số liệu mình đã tự làm (đều khớp)

| Kiểm tra | Kết quả |
|---|---|
| 2,128,605 − 22,657 = 2,105,948 (review sạch) | Khớp Bảng 3 |
| 94,319 − 76,439 − 12 = 17,868 (sản phẩm đủ điều kiện) | Khớp |
| 14,502 + 3,366 = 17,868; 3,366 / 17,868 = 18.84% | Khớp |
| Figure 1(a): 58,638 + 12,327 + 5,474 + 7,342 + 10,538 = 94,319; 7,342 + 10,538 = 17,880 = 17,868 + 12 | Khớp |
| Bảng 9: TN+FP = 14,502 và FN+TP = 3,366 cho cả 5 mô hình | Khớp |
| Recall J48 = 757 / 3,366 = 22.49% | Khớp Bảng 5 |
| Δ lỗi PrefixSpan: CatBoost FP 367 − 373 = −6, FN 2,561 − 2,581 = −20; XGBoost FP 381 − 395 = −14, FN 2,548 − 2,579 = −31 | Khớp mục 5.2 |
| Holdout lịch: 11,430 + 4,861 + 1,577 = 17,868 | Khớp |
| Δ AP CatBoost − J48 = 0.5070 − 0.3818 = 0.1252 | Khớp Bảng 6 |
| Δ nested vs fixed của CatBoost = 0.5095 − 0.5074 = 0.0021 | Khớp |
| J48 predict ≈ 0.1257 ms × ≈1,787 sản phẩm/fold ≈ 224.6 ms | Khớp Bảng 5 |

Điều này cho thấy phần đối soát số liệu của nhóm **đáng tin cậy** — hãy giữ lợi thế này và dùng nó để làm thông điệp trong report mạnh hơn: kết quả được kiểm chứng kỹ, và chính vì vậy kết luận trung thực "PrefixSpan không tạo khác biệt đáng tin cậy" có sức thuyết phục.

---

## Phụ lục 2 — Mapping nhanh sang rubric chấm (rủi ro mất điểm, theo mình đánh giá)

| Hạng mục (20 điểm mỗi mục) | Rủi ro mất điểm | Lý do chính | Việc cần làm nhất |
|---|---|---|---|
| Step 1: tiền xử lý & phân tích | Trung bình | Cleaning thiên về khử trùng; EDA mỏng | Thêm 4–6 biểu đồ EDA, giải thích ngoại lai/chuẩn hóa/chọn đặc trưng (P16) |
| Step 2: Weka | Trung bình | Chỉ J48 mặc định, chưa khảo sát Weka | Bảng thuật toán Weka + J48 biến thể (P7) |
| Step 3: thuật toán/giải pháp thứ hai | Trung bình | CatBoost mạnh, nhưng PrefixSpan chưa có giá trị và chưa có bảng mẫu | Làm lại PrefixSpan + bảng mẫu/lift (P5) |
| Step 4: đánh giá & report | Thấp–Trung bình | Đủ 10 fold, nhưng thiếu F1-RISK, CI, hướng dẫn chạy, kết luận hơi overclaim | Mục P8–P9 và B |
| Hợp tác & trình bày | **Cao** | Report không nêu đóng góp thành viên | Thêm bảng Team contributions và chuẩn bị demo `predict` (B.4) |

*(Đây là đánh giá định tính để ưu tiên công việc, không phải điểm số dự đoán.)*
