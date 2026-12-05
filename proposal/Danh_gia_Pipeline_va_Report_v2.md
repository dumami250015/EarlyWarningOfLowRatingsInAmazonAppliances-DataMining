# Đánh giá lần 2 — "Early Warning of Low Ratings in Amazon Appliances" (report đã chỉnh sửa)

> **Phạm vi**
> - Đã đọc: đề bài, template, proposal, kế hoạch triển khai, report cũ và **report_1.pdf (bản chỉnh sửa)**.
> - **Chưa có source code/log chạy**, nên phần Pipeline dựa trên số liệu và mô tả trong report.
> - Nhãn nhận định:
>   - **[Bằng chứng]**: số liệu có trong report (mình đã tự tính lại, xem Phụ lục).
>   - **[Suy luận]**: hệ quả logic từ số liệu.
>   - **[Giả thuyết]**: cần chạy thực nghiệm mới biết đúng hay không, không phải cam kết tăng điểm.

---

## 0. Tóm tắt điều hành

**Nhận định chung.** Bản mới tốt hơn bản cũ rất nhiều: thêm đặc trưng văn bản/ngữ cảnh, khảo sát 8 thuật toán Weka, baseline đơn giản, repeated 3×10 CV với CI hiệu chỉnh Nadeau–Bengio và Holm, PR/ROC/Brier/top-budget, chọn ngưỡng theo train, phân tích theo `low_count`, holdout lịch ở 3 mốc, nhãn thay thế, và kết luận trung thực về PrefixSpan. Phần còn lại cần làm không còn là "sửa lỗi", mà là: **(1) khai thác sâu hơn nguồn tín hiệu đang hiệu quả nhất (văn bản), (2) làm chặt các so sánh còn thiếu (đặc biệt với Logistic), (3) chọn thông điệp vận hành trung thực hơn, (4) dọn lại cách trình bày report cho một câu chuyện nhất quán.**

### Tình trạng các vấn đề đã nêu ở lần đánh giá trước

| Vấn đề cũ | Tình trạng | Ghi chú ngắn |
|---|---|---|
| Trần thông tin AP ≈ 0.51 | **Cải thiện một phần** | Full model 0.5267 (+0.0196 so với base); vẫn là mức tăng khiêm tốn |
| Nhãn nhiễu | **Đã định lượng một phần** | Có bảng theo `low_count` và oracle, nhưng khoảng oracle 0.446–0.753 quá rộng để kết luận |
| Đặc trưng nghèo | **Đã xử lý** | Thêm dispersion, recency, low run, gap, variant/reviewer, verified; thiếu bảng mô tả đặc trưng |
| Bỏ văn bản | **Đã xử lý một phần** | Có điểm TF-IDF stacking; metadata tĩnh vẫn bị loại hoàn toàn |
| PrefixSpan | **Đã làm lại, kết quả vẫn bằng 0** | Báo cáo trung thực; nhưng vẫn giữ trong mô hình cuối dù không đóng góp |
| Ngưỡng 0.5 | **Đã xử lý** | F2/cost threshold, nhưng cách chọn "headline" có vấn đề (Q5) |
| Baseline/Weka | **Đã xử lý một phần** | Screen 8 mô hình nhưng toàn bộ dùng tham số mặc định; thiếu Logistic trên bộ đặc trưng đầy đủ |
| Thống kê | **Đã xử lý** | 3×10, CI hiệu chỉnh, Holm; thiếu đối chứng với Logistic |
| Chỉ số thiếu | **Đã xử lý** | F1+, ROC-AUC, PR, Brier, top-k |
| Timing | **Đã xử lý một phần** | Có median/p95; thiếu latency suy luận end-to-end |
| Selection bias, lịch | **Đã xử lý một phần** | Có chẩn đoán dịch chuyển, 3 mốc lịch; kết quả cho thấy lợi ích bị yếu đi theo thời gian |
| EDA | **Đã xử lý** | Figure 1–2 khá đủ, nhưng thiếu lời diễn giải |
| Đóng góp thành viên (20 điểm) | **Chưa xử lý** | Report vẫn không có phần này |
| Tham khảo | **Cải thiện** | Còn placeholder "[source]" |

### 10 phát hiện quan trọng nhất của bản mới

| # | Phát hiện | Mục |
|---|---|---|
| 1 | **CatBoost trên 6 đặc trưng gốc (0.5070) không hơn Logistic (0.5114).** Chưa có Logistic/tuyến tính trên bộ đặc trưng đầy đủ, nên chưa biết boosting còn cần thiết hay không. | Q1 |
| 2 | **Văn bản là đòn bẩy lớn nhất** (+0.0137 AP, importance 18.8, cao gấp đôi đặc trưng kế tiếp) nhưng đang chỉ là **một** điểm số từ TF-IDF hashing. Đây là chỗ nên đầu tư thêm. | Q2 |
| 3 | PrefixSpan ràng buộc vẫn **ΔAP = −0.00002** nhưng vẫn nằm trong mô hình cuối; thêm ~0.35 s fit và ~0.6 s tổng mỗi fold mà không có lợi. | Q4 |
| 4 | Ở ngưỡng 0.5, mô hình **chỉ phát hiện được sản phẩm có ≥3 review thấp** trong lịch sử (recall 0.0%, 0.1%, 1.8% cho nhóm 0, 1, 2). Nhóm `low_count ≤ 1` chiếm 38% số ca RISK. | Q6 |
| 5 | "Headline" của abstract (recall 27% → 80%) đi kèm **49.4% sản phẩm bị cảnh báo**: gần như không còn là triage. Chính sách cost (22.6% cảnh báo, recall 55%) và top-budget (top 5%: precision 75%) mới là thông điệp mạnh. | Q5 |
| 6 | Trên holdout lịch, lợi ích của bộ đầy đủ chỉ còn **+0.007 đến +0.011** (36–56% của +0.0196 ở CV) và 2/3 mốc có CI chứa 0. Có thể là drift hoặc text "ghi nhớ" họ sản phẩm. | Q7 |
| 7 | Beta-Binomial và "Low share" cho **cùng AP 0.4509, cùng SD 0.0292** (cùng là hàm đơn điệu của số review thấp). Report liệt kê như hai baseline khác nhau. | Q8 |
| 8 | Screen Weka dùng **toàn bộ tham số mặc định**; RandomForest AP 0.3903 (thấp hơn Logistic 0.12) là dấu hiệu chưa tinh chỉnh chứ chưa phải "RF kém". | Q9 |
| 9 | Report đọc như **nhật ký chỉnh sửa**: "original", "revised", "revision Weka screen", `CATBOOST_REVISED.cbm`, hai bảng kết quả gốc/mới chồng nhau. | B.2 |
| 10 | Vẫn thiếu: **đóng góp thành viên**, link GitHub (abstract nói có nhưng không có URL), bảng mô tả đặc trưng, thách thức triển khai (template 3.2), placeholder `[source]` trong References, ví dụ dữ liệu toàn dòng NORMAL. | B |

---

# PHẦN A — PIPELINE

## A.1. Bức tranh kết quả mới

| Cấu hình | AP | AP chuẩn hóa* | ROC-AUC | F1+ @0.5 | Ghi chú |
|---|---:|---:|---:|---:|---|
| J48 | 0.3818 | 0.238 | 0.668 | 0.338 | Cây đơn, nhiều điểm bằng nhau |
| Python/Weka Logistic (6 đặc trưng) | 0.5114 | 0.403 | 0.767 | 0.369 | Baseline tuyến tính |
| CatBoost base (6 đặc trưng) | 0.5070 | 0.393 | 0.765 | 0.347 | Không hơn Logistic |
| + Context | 0.5128 | 0.402 | 0.766 | 0.365 | +0.0064 so với History (có ý nghĩa) |
| + Context + text | 0.5269 | 0.419 | 0.776 | 0.390 | +0.0137 so với Context |
| + Context + text + sequences | 0.5267 | 0.417 | 0.776 | 0.387 | Sequences: +0.0003 (CI chứa 0) |
| Tuned full (nested) | 0.5294 | 0.421 | 0.778 | 0.390 | Chưa kiểm định so với fixed |

\*AP chuẩn hóa = (AP − 0.1884) / (1 − 0.1884). Do mình tự tính để dễ so sánh với các nhãn/tập có prevalence khác.

**Cách đọc thẳng thắn:**
- **[Bằng chứng]** Từ J48 → mô hình đầy đủ: AP +0.145, ROC-AUC +0.108. Khoảng cách lớn nhất đến từ việc **bỏ cây đơn** (J48 → Logistic: +0.130), không phải từ boosting hay văn bản.
- **[Bằng chứng]** Phần cải thiện thật sự của dự án (so với baseline tuyến tính): Logistic 0.5114 → Full 0.5267 = **+0.015 AP**, và phần lớn đến từ văn bản.
- **[Suy luận]** Về mặt vận hành, kết quả tốt nhất là ở **đầu bảng xếp hạng**: top 1% → precision 93.9%, top 5% → 75.0%, top 10% → 62.0% (Table 10). Phần giữa/dưới bảng gần với ngẫu nhiên hơn.

### Điểm mạnh nên giữ

- Quy trình chống leakage: stacking text bằng out-of-fold, calibration/threshold chỉ fit trên 3-fold OOF của outer-train, chọn tham số bằng inner CV.
- Hệ thống kiểm định: 30 cặp, Nadeau–Bengio, Holm, ghi rõ "CI chứa 0 không phải bằng chứng tương đương".
- Báo cáo kết quả âm (PrefixSpan, History, calibration gần như không đổi Brier).
- Bảng theo `low_count` (Table 12) và slice FN rất có giá trị diễn giải.
- Chẩn đoán dịch chuyển, 3 mốc lịch, nhãn thay thế, giới hạn nêu rõ.
- Bộ số liệu nhất quán nội bộ (xem Phụ lục).

---

## A.2. Bản đồ nguyên nhân gốc của các hạn chế còn lại

```
AP còn ở ~0.53 và recall ở 0.5 thấp
 ├─ Phần lớn thông tin nằm ở low_count lịch sử ................ Q6
 ├─ Văn bản mới khai thác ở mức 1 điểm số thô ................. Q2
 ├─ Static metadata (brand/category) bị loại ................... Q3
 ├─ Sequence mining dư thừa với summary features .............. Q4
 ├─ Nhãn nhị phân bỏ phí thông tin 0–5 ........................ Q8
 ├─ So sánh còn thiếu (Logistic trên full, Weka có tuning) .... Q1, Q9
 └─ Gain giảm khi kiểm tra theo thời gian ..................... Q7
```

---

## A.3. Phân tích chi tiết từng điểm yếu

### Q1. CatBoost chưa chứng minh được giá trị so với Logistic &nbsp;&nbsp;*(Ưu tiên: Cao, sửa rẻ)*

**Hiện trạng [Bằng chứng].**
- Table 6: Python Logistic 0.5114 > CatBoost base 0.5070 (Δ = −0.0044). Weka Logistic cũng 0.5114.
- Table 7 **không có** cặp "CatBoost base vs Logistic" và "Full vs Logistic".
- Không có Logistic (hoặc mô hình tuyến tính) chạy trên **Context + text**.

**Vì sao là vấn đề.** RQ1 là "CatBoost mạnh đến đâu so với baseline đơn giản và Weka trên cùng predictor". Kết luận hiện tại ("evidence depends on the baseline") đúng nhưng chưa trả lời được câu hỏi quan trọng hơn: *khi có text+context, boosting có còn cần thiết không?* Nếu Logistic + text + context đạt ~0.52, toàn bộ phần phức tạp (CatBoost, tuning, 8–40 s mỗi fold) khó biện minh.

**Khắc phục.**
1. Chạy Logistic (có chuẩn hóa, regularization chọn bằng inner CV) trên: Base, +Context, +Context+text. Thêm cặp vào Table 7 (cùng 3×10, cùng Holm).
2. Thêm **blend**: trung bình rank của Logistic và CatBoost. Blend của hai mô hình khác bản chất thường tăng nhỏ và ổn định [Giả thuyết].
3. Nếu Logistic full ≈ CatBoost full, hãy nói thẳng trong Conclusion: "mô hình tuyến tính trên đặc trưng giàu thông tin gần ngang boosting", và dùng mô hình đơn giản làm bản chính (nhanh hơn, dễ diễn giải).

---

### Q2. Văn bản: tín hiệu mạnh nhất nhưng mô hình văn bản còn thô &nbsp;&nbsp;*(Ưu tiên: Cao, tiềm năng lớn nhất)*

**Hiện trạng [Bằng chứng].**
- Text vào mô hình CatBoost dưới dạng **một** điểm số (logistic trên TF-IDF unigram+bigram, hashing 65,536 cột, 10 review nối lại).
- Importance: text score 18.8 vs mean_rating 8.7 — gấp hơn đôi.
- Context + text: +0.0137 AP (CI [+0.0092, +0.0182]); ROC-AUC 0.766 → 0.776.
- Report không nêu: hệ số regularization C, lowercase/stopword/min_df, class weight, AP/ROC của **text-only**, top n-gram.

**Vì sao còn dư địa [Suy luận].**
- Nối 10 review thành một tài liệu khiến một review phàn nàn quan trọng bị "pha loãng" bởi 9 review tích cực. RISK thường xuất phát từ một vấn đề cụ thể (hỏng, rò, không vừa) lặp lại.
- Một điểm duy nhất không cho cây khả năng kết hợp "văn bản của review thấp" với "vị trí/độ gần của review đó".
- Nhóm `low_count = 0` (41.8% sản phẩm) chỉ có AP trong lát cắt 0.112 so với prevalence 7.2% (lift ≈ 1.56). Ở đây chỉ văn bản của các review 3–5 sao mới có thể giúp được.

**Khắc phục (theo thứ tự đề xuất):**

| Bước | Mô tả | Lý do |
|---|---|---|
| T1 | Tách thành **3–4 điểm text**: (a) toàn bộ 10 review, (b) chỉ review ≤2 sao, (c) 3 review gần nhất, (d) chỉ title | Cho cây thông tin về *loại* và *độ gần* của văn bản |
| T2 | **Multi-instance**: huấn luyện điểm theo **từng review** (gán nhãn của sản phẩm cho review, OOF theo nhóm sản phẩm), rồi gộp bằng max, mean, top-2 mean, điểm của review thấp sao nhất | Một review xấu đủ nâng rủi ro |
| T3 | Điều chỉnh C, `min_df`, thêm char n-gram; chọn bằng inner CV; báo text-only AP | Hiện chưa rõ mô hình text đã tối ưu chưa |
| T4 | Embedding câu nhỏ (ví dụ MiniLM, tính một lần, không có nhãn nên không leak) + logistic OOF | Bắt được ngữ nghĩa ("stopped working" ≈ "died") |
| T5 | Báo cáo **top n-gram dương/âm** của mô hình text | Kiểm tra mô hình học "lỗi sản phẩm" hay chỉ học tên model/brand (xem Q7) |

**Gợi ý code T2 (review-level OOF, gộp lên sản phẩm):**

```python
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import GroupKFold

def review_level_oof(X_rev, y_rev, groups, n_splits=5, C=1.0):
    """X_rev: (n_products*10, d) sparse; y_rev: nhãn sản phẩm lặp 10 lần;
    groups: id sản phẩm cho mỗi review (tránh review cùng sản phẩm ở cả train và val)."""
    oof = np.zeros(len(y_rev))
    for tr, va in GroupKFold(n_splits).split(X_rev, y_rev, groups):
        clf = LogisticRegression(C=C, max_iter=2000, class_weight="balanced")
        clf.fit(X_rev[tr], y_rev[tr])
        oof[va] = clf.predict_proba(X_rev[va])[:, 1]
    return oof

def aggregate(scores_10, stars_10):
    s = np.asarray(scores_10).reshape(-1, 10)
    st = np.asarray(stars_10).reshape(-1, 10)
    low_first = np.where(st <= 2, s, -1.0).max(axis=1)         # điểm cao nhất trong các review thấp
    return {
        "txt_max": s.max(1), "txt_mean": s.mean(1),
        "txt_top2": np.sort(s, 1)[:, -2:].mean(1),
        "txt_last3": s[:, -3:].mean(1), "txt_low_max": low_first,
    }
```

(Trong outer fold: fit review-level model trên outer-train với OOF cho train, và model fit toàn bộ outer-train cho test, như quy trình stacking hiện tại.)

**Kỳ vọng [Giả thuyết].** Đây là hướng có khả năng nâng AP nhiều nhất trong số các hướng còn lại, nhưng mức tăng chưa thể đoán; nên đo từng bước bằng đúng quy trình paired 3×10 đang có.

---

### Q3. Bỏ toàn bộ metadata, kể cả trường bất biến &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** Table 1: "Catalog snapshots were excluded because historical versions were unavailable." Mục 4.1: vote count, tổng sao toàn đời và "unversioned catalog attributes" bị loại.

**Nhận xét.** Lập luận đúng cho `average_rating`, `rating_number`, giá, số vote (đổi theo thời gian). Nhưng **thương hiệu/`store`, danh mục, tiêu đề sản phẩm** hầu như bất biến, và là tín hiệu tiên nghiệm tự nhiên (một số thương hiệu/dòng sản phẩm có tỷ lệ lỗi cao).

**Khắc phục [Giả thuyết cần kiểm chứng].**
- Chỉ thêm **các trường tĩnh** (store/brand, main_category/categories), mã hóa bằng **target encoding tính trong train fold** và làm trơn về trung bình toàn cục.
- Giữ nguyên lập luận loại bỏ cho mọi trường thay đổi theo thời gian; nêu rõ trong report ranh giới giữa hai nhóm.
- Cảnh báo: đây là một nguồn "ghi nhớ họ sản phẩm" tiềm tàng; phải kiểm tra bằng holdout lịch (Q7).

---

### Q4. Sequence mining: kết quả đúng nhưng nên đổi vai trò &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].**
- Bản gốc (Table 7): CatBoost+PS vs CatBoost +0.00058 (p=0.685); XGBoost+PS vs XGBoost +0.00193 (p=0.663).
- Bản ràng buộc (contiguous, 5 mức sao, cờ gap ngắn/dài, 5 review cuối, support ≥1%, top-12 theo MI, đếm + endpoint): ΔAP so với Context = **−0.00002**, CI [−0.0030, +0.0030]; so với Context+text = +0.0003.
- Table 17 xác nhận vấn đề đã nêu trước: `HH` có support 99.5% (lift 0.98), `HHH` 98.8% — gần như hằng số; `LL` tương đương "≥2 review thấp".
- Table 5: các mẫu xếp hạng cao nhất theo MI gồm nhiều mẫu **support rất cao, lift < 1** (`5L 5L` 55%, lift 0.71; `5L 5L 5L` 28.4%, lift 0.58).

**Phân tích [Suy luận].**
1. MI ưu tiên mẫu **phổ biến** vì chúng chia quần thể thành hai phần cân bằng; nhưng các mẫu này là biểu hiện của "toàn 5 sao", đã được `high_ratio`, `mean_rating`, `rating_sd` mô tả.
2. Các mẫu lift cao (`1L 1L`, `1L 1S`, `1S 1S`: lift ≈ 3.1–3.6) tương đương "≥2 review 1 sao liên tiếp/ gần nhau", đã nằm trong `n_one_star`, `max_low_run`, `low_last5`, `min_gap_days` của nhóm Context. Đó là lý do ΔAP = 0.
3. Report tự nhận "useful only if it adds information beyond simple summaries" — đúng, và kết quả là **không**.

**Quyết định cần chốt.**
- Mô hình cuối **không nên chứa** sequence columns nếu chúng không đóng góp: Context+text (0.5269) ≥ Context+text+sequences (0.5267), nhanh hơn (median 8.25 s vs 8.88 s mỗi fold), ít phức tạp hơn. Hiện report vẫn dùng "fixed full configuration" gồm sequences cho inference.
- Đề bài yêu cầu khung có "one sequence mining method": vẫn giữ module PrefixSpan, nhưng định vị là **phân tích khám phá/diễn giải** (bảng mẫu + lift) thay vì đặc trưng bắt buộc.

**Nếu muốn cho sequence mining một cơ hội nữa [Giả thuyết]:**
- Khai phá trên **chuỗi sự kiện giàu hơn**: mỗi event = (mức sao, verified?, sentiment/điểm text của review, cùng biến thể với review trước?, gap). Các mẫu như "review thấp có điểm text cao liền sau review thấp khác biến thể" chứa thông tin không có trong summary.
- Chọn mẫu theo **lift/confidence có điều kiện**, loại mẫu có support > 40% và lift gần 1 trước khi xếp hạng; tách bước "chọn mẫu" khỏi MI thô.
- Kiểm tra bằng **ablation có điều kiện**: sequences + Context + text vs Context + text, đúng Table 7.

---

### Q5. Chính sách vận hành: chọn thông điệp trung thực hơn &nbsp;&nbsp;*(Ưu tiên: Cao, sửa chủ yếu ở trình bày)*

**Hiện trạng [Bằng chứng] (Table 9).**

| Policy | Alerts | Precision | Recall | F1+ | Cost/n |
|---|---:|---:|---:|---:|---:|
| Raw / 0.5 | 7.8% | 66.4% | 27.4% | 0.387 | 0.436 |
| Sigmoid / 0.5 | 7.1% | 68.0% | 25.7% | 0.372 | 0.443 |
| Sigmoid / F2 | **49.4%** | 30.5% | 79.8% | 0.441 | **0.457** |
| Sigmoid / cost | 22.6% | 46.0% | 55.1% | 0.500 | **0.377** |

**Vấn đề.**
1. Abstract nêu chính sách F2 (recall 27.36% → 79.83%) nhưng **không nói 49.4% sản phẩm bị cảnh báo**. Với bài toán "triage một số lượng sản phẩm hạn chế" (câu đầu của Introduction), cảnh báo một nửa số sản phẩm không phải triage. F2 còn có **cost cao hơn** chính sách 0.5 (0.457 > 0.436) ngay trong giả định chi phí 3:1 của nhóm.
2. **Thiếu mốc đối chiếu cho cost.** Tính nhanh [Suy luận từ prevalence]: không cảnh báo gì → 3 × 0.1884 = **0.565**; cảnh báo tất cả → 1 × 0.8116 = **0.812**. Chính sách cost đạt 0.377 (giảm ≈ 33% so với "không cảnh báo"), chính sách 0.5 giảm ≈ 23%, F2 giảm ≈ 19%. Báo cáo chưa cho người đọc con số này.
3. Tỷ lệ chi phí 3:1 là giả định đơn lẻ. Chưa có độ nhạy theo tỷ lệ (1:1, 2:1, 5:1, 10:1).
4. Calibration sigmoid: Brier 0.1219 → 0.1218, log loss 0.3954 → 0.3952, Figure 5b gần đường chéo. **Calibration không đem lại lợi ích**; report vẫn dùng nó trong "inference recipe" mà không biện minh.
5. Top-budget (Table 10) chỉ có cho "raw full score", không có cho J48/Logistic/CatBoost base → không thấy giá trị tăng thêm của text/context ở cùng ngân sách.

**Khắc phục.**
- Đổi thông điệp trung tâm sang **ngân sách xem xét**: precision@k/recall@k cho k = 1, 5, 10, 20, 30% **cho tất cả các mô hình chính** (J48, Logistic, CatBoost base, Context, Full) trong một bảng; kèm gain curve (đã có Fig 5c).
- Thêm hàng chuẩn đối chiếu (không cảnh báo, cảnh báo tất cả, ngẫu nhiên) cho Cost/n; thêm đường **cost theo tỷ lệ FN:FP** cho từng mô hình.
- Trình bày F2 như một **điểm trên đường đánh đổi**, ghi kèm tỷ lệ cảnh báo.
- Nếu calibration không giúp, bỏ khỏi bản chính hoặc chuyển sang phụ lục (giảm độ phức tạp nested).

---

### Q6. Ở ngưỡng 0.5, mô hình thực chất chỉ là "bộ đếm review thấp" &nbsp;&nbsp;*(Ưu tiên: Cao để hiểu giới hạn)*

**Hiện trạng [Bằng chứng] (Table 12).**

| `low_count` | Sản phẩm | % tập | RISK thật | Recall @0.5 | FN | AP trong lát cắt | AP / prevalence |
|---:|---:|---:|---:|---:|---:|---:|---:|
| 0 | 7,464 | 41.8% | 7.2% | 0.0% | 539 | 0.112 | 1.56× |
| 1 | 4,876 | 27.3% | 15.1% | 0.1% | 735 | 0.239 | 1.58× |
| 2 | 2,599 | 14.5% | 23.8% | 1.8% | 607 | 0.330 | 1.39× |
| 3 | 1,392 | 7.8% | 36.7% | 23.5% | 391 | 0.505 | 1.38× |
| 4+ | 1,537 | 8.6% | 62.6% | 82.0% | 173 | 0.819 | 1.31× |

(Cột "AP/prevalence" do mình tính.)

**Phân tích [Suy luận].**
- Ở 0.5, mô hình **gần như chỉ bắt được `low_count ≥ 3`**. Nhóm `low_count ≤ 1` chứa 539+735 = 1,274 trong 2,445 FN (**52.1%**) và khoảng **38% toàn bộ ca RISK**; các ca này chủ yếu nằm ngoài tầm với ở ngưỡng 0.5.
- Trong **cùng một lát cắt** `low_count`, mô hình đầy đủ chỉ xếp hạng tốt hơn ngẫu nhiên 1.3–1.6 lần. Nghĩa là phần lớn AP toàn cục đến từ **đếm review thấp**; các đặc trưng và văn bản chỉ tinh chỉnh bên trong mỗi lát cắt.
- Điều này nhất quán với trần nhị thức (một sản phẩm p = 0.2 mỗi review chỉ có P(RISK) ≈ 26%), nhưng cho biết rõ **ở đâu** còn dư địa: nhóm `low_count` 0–2 (83.6% sản phẩm).

**Khắc phục.**
- Tạo **mô hình/điểm chuyên cho lát cắt thấp**: huấn luyện riêng (hoặc thêm trọng số) cho `low_count ≤ 2` để tập trung học tín hiệu text/variant/gap (Q2, Q3). Đánh giá bằng AP **trong lát cắt** (đã có), vì AP toàn cục bị thống trị bởi `low_count`.
- Thêm vào Table 12 cột "Precision@k trong lát cắt" và lift; vẽ một hình cột "RISK share theo `low_count`" kèm khoảng tin cậy nhị thức (Figure 2 đã có phần này nhưng không có CI).
- Dùng bảng này để **chuyển lập luận sang mức vận hành**: hạ ngưỡng chỉ làm lợi khi tín hiệu trong lát cắt thấp có độ phân biệt; nếu không, tăng recall đồng nghĩa với tăng cảnh báo nhầm gần tuyến tính.

---

### Q7. Lợi ích của bộ đầy đủ giảm khi kiểm tra theo thời gian &nbsp;&nbsp;*(Ưu tiên: Cao)*

**Hiện trạng [Bằng chứng] (Table 13).**

| Mốc | Test n | Prev | Base AP | Full AP | ΔAP | CI 95% (bootstrap) | ΔAP / ΔAP của CV (+0.0196) |
|---|---:|---:|---:|---:|---:|---|---:|
| 2019 | 10,160 | 21.8% | 0.507 | 0.518 | +0.011 | [+0.002, +0.020] | ≈ 56% |
| 2020 | 7,565 | 23.5% | 0.532 | 0.540 | +0.008 | [−0.001, +0.018] | ≈ 41% |
| 2021 | 4,861 | 23.7% | 0.552 | 0.559 | +0.007 | [−0.005, +0.021] | ≈ 36% |

Thêm: Figure 1(e) cho thấy RISK share theo năm review thứ 10 dao động mạnh (khoảng 0.125 → 0.27) và không đơn điệu.

**Phân tích [Suy luận / Giả thuyết].**
1. Trong 3 mốc, 2 mốc (2020, 2021) có CI chứa 0, và độ lớn lợi ích chỉ bằng khoảng 36–56% của CV ngẫu nhiên. Với khả năng triển khai thực tế (dự đoán tương lai), **bộ test theo lịch mới là bằng chứng quan trọng hơn**.
2. Hai cách giải thích có thể đúng cùng lúc:
   - **Drift**: từ vựng, loại sản phẩm, hành vi review thay đổi theo năm; mô hình text học trên giai đoạn cũ chuyển giao kém.
   - **Ghi nhớ họ sản phẩm**: CV ngẫu nhiên đặt sản phẩm "anh em" (cùng thương hiệu/dòng, tiêu đề gần giống, cùng linh kiện lỗi) vào cả train và test. Điểm text khi đó phản ánh tên/model/brand chứ không chỉ "lỗi chất lượng".
3. Prevalence thay đổi theo mốc (21.8% → 23.7%) làm AP thô khó so sánh; report đã có AP chuẩn hóa nhưng chưa dùng nó để so Base vs Full.

**Khắc phục.**
- Làm kiểm tra **không gian**: gom sản phẩm theo cụm văn bản/tiêu đề (hoặc thương hiệu nếu thêm metadata tĩnh) và dùng `GroupKFold`/leave-cluster-out. Nếu lợi ích text giữ nguyên, giả thuyết "ghi nhớ" bị loại.
- Xem top n-gram của mô hình text (T5): tên riêng, mã model, thương hiệu → dấu hiệu ghi nhớ; "broke", "leaking", "wrong size" → tín hiệu thật.
- Thêm các tùy chọn thích nghi theo thời gian: trọng số mới hơn cho train gần (time decay), hoặc huấn luyện lại text model trên cửa sổ gần nhất; kiểm bằng cùng 3 mốc.
- Thêm **mốc thứ 4–5** (ví dụ 2018, 2022) hoặc rolling-origin để thấy xu hướng; báo AP chuẩn hóa/lift cạnh AP thô.
- Cân nhắc đưa `năm của review thứ 10` (hoặc prevalence theo năm tính trong train) làm đặc trưng và **kiểm chứng riêng bằng holdout lịch** (có thể giúp CV nhưng hại khi ngoại suy).

---

### Q8. Cách tận dụng nhãn và baseline "Bayes" &nbsp;&nbsp;*(Ưu tiên: Trung bình–Cao)*

**Q8.1. Beta-Binomial trùng Low share [Bằng chứng].** Table 6: cả hai AP 0.4509, SD 0.0292, ROC-AUC 0.750. Hợp lý: với prior cố định, điểm Beta-Binomial là hàm đơn điệu của số review thấp trong lịch sử, nên thứ tự (và AP) giống hệt. Report cần nói thẳng điều này; hiện người đọc sẽ nghĩ đây là hai baseline độc lập. Ngoài ra "Inverse mean" (0.4974) hơn hẳn "Low share" (0.4509) cho thấy **thông tin theo mức sao** (2 sao nhẹ hơn 1 sao, 3 sao hơi tiêu cực) có giá trị. Baseline Bayes tốt hơn nên dùng **phân phối nhiều mức** (Dirichlet-multinomial/ordinal), không chỉ đếm 1–2 sao.

**Q8.2. Dùng thông tin nhãn đầy đủ.** Nhãn nhị phân "≥2 trong 5" bỏ qua số đếm 0–5 và cấu trúc nhị thức. Table 14 thử "Count (0–5)" cho AP 0.5186 (thấp hơn 0.5267 của phân loại trực tiếp), nhưng không rõ bộ đặc trưng, loại mô hình, hay hàm mất mát. Một cách có cơ sở hơn [Giả thuyết]: huấn luyện **hồi quy nhị thức**, mỗi sản phẩm sinh hai dòng — nhãn 1 với trọng số k (số review thấp tương lai), nhãn 0 với trọng số 5−k — rồi suy ra P(≥2 trong 5) từ p ước lượng. Cách này dùng đủ 5 quan sát/sản phẩm và giảm phương sai của nhãn.

```python
import numpy as np
from catboost import CatBoostClassifier

def binomial_expand(X, k_low, n_future=5):
    X2 = np.vstack([X, X])
    y2 = np.r_[np.ones(len(X)), np.zeros(len(X))]
    w2 = np.r_[k_low, n_future - k_low].astype(float)
    keep = w2 > 0
    return X2[keep], y2[keep], w2[keep]

Xb, yb, wb = binomial_expand(X_train, k_train)          # k_train in {0..5}
model = CatBoostClassifier(**cfg).fit(Xb, yb, sample_weight=wb)
p = model.predict_proba(X_test)[:, 1]                    # xác suất mỗi review mới là 1–2 sao
score_risk = 1 - (1 - p) ** 5 - 5 * p * (1 - p) ** 4     # P(>=2 trong 5), dùng để xếp hạng
```

Cùng ý tưởng áp dụng cho text model (logistic có `sample_weight`). Đánh giá luôn bằng AP của nhãn nhị phân gốc để so sánh công bằng.

**Q8.3. Oracle quá rộng [Bằng chứng].** Mô phỏng cho mean AP 0.446–0.753 qua ba độ mạnh của prior; khoảng này không cho biết mô hình thực đã gần trần chưa. Có thể **ước lượng độ phân tán thật** từ dữ liệu có cả hai phía: dữ liệu có (k_history trong 10, k_future trong 5) cho mỗi sản phẩm, nên fit hợp lý cực đại một mô hình Beta-Binomial **đồng thời** cho hai phía (hai đếm cùng chia sẻ p của sản phẩm). Khi đó độ mạnh prior được xác định từ dữ liệu, và oracle AP có một giá trị (kèm khoảng) thay vì một dải.

**Q8.4. Table 14 mơ hồ [Bằng chứng].** Bảng không nêu mô hình/đặc trưng; ba nhãn có prevalence khác nhau (18.8%, 20.6%, 32.3%) và tập khác nhau (17,868, 14,514, 17,799). Thêm cột AP chuẩn hóa (mình tính: 0.407, 0.426, 0.529) hoặc lift, và nêu rõ cấu hình mô hình.

---

### Q9. Screen thuật toán Weka chưa công bằng &nbsp;&nbsp;*(Ưu tiên: Trung bình; ảnh hưởng điểm Step 2)*

**Hiện trạng [Bằng chứng] (Table 4).** 8 mô hình, AP: J48 0.3818, J48+Laplace 0.3851, REPTree 0.4286, RandomForest 0.3903, **Logistic 0.5114**, NaiveBayes 0.5052, AdaBoostM1 0.4410, LogitBoost 0.4896.

**Vấn đề [Suy luận].**
- Tất cả đều **tham số mặc định**. RandomForest mặc định của Weka (cây sâu, lá nhỏ) trên nhãn nhiễu rất dễ overfit: accuracy 76.7%, precision 37.0%, AP kém Logistic 0.12. Đây là hiện tượng chưa tinh chỉnh chứ khó là kết luận "RF yếu trên bài toán này". AdaBoostM1 (mặc định 10 vòng, DecisionStump) và LogitBoost (10 vòng mặc định) cũng bị hạn chế.
- Report viết "Ties can constrain ranking resolution, although the screen does not isolate…" nhưng việc đo rất dễ: số giá trị điểm khác nhau của J48, AP khi phá hòa theo kiểu lạc quan/bi quan, hoặc so với Bagging+J48.
- Table 4 so sánh accuracy/precision/recall ở ngưỡng 0.5 giữa các mô hình có phân phối điểm rất khác nhau (NaiveBayes recall 45.4%, F1+ 0.473 cao nhất chỉ vì ngưỡng). Chỉ số công bằng là AP/ROC-AUC hoặc precision@k.

**Khắc phục.**
- Tinh chỉnh nhẹ bằng inner CV (hoặc `CVParameterSelection` của Weka, chạy **trong** từng outer-train): J48 (`-M` 20–100, `-C` 0.05–0.25, `-A`), RandomForest (`-depth` 6–10, `-M` 20+, `-I` 300), AdaBoostM1/LogitBoost (vòng 100–300 với shrinkage), thêm SimpleLogistic và Bagging+REPTree.
- Chọn "Weka tốt nhất" bằng **inner CV**, không chọn max trên chính tập báo cáo (report đã nhận ra điểm này; hãy làm thật).
- Nêu rõ **mô hình Weka nào là deliverable chính của Step 2** (J48 `DECISIONTREE.model` như ví dụ đề bài, hay Logistic) và vì sao, để người chấm không phải suy đoán.

---

### Q10. Siêu tham số, đặc trưng và độ giải thích &nbsp;&nbsp;*(Ưu tiên: Trung bình–Thấp)*

- **Tìm kiếm quá nhỏ [Bằng chứng].** "Four inner-fold configurations … 40 candidate-fold summaries" cho Tuned full 0.5294 (+0.0027 so với fixed). Chưa có kiểm định paired cho +0.0027 và chưa báo tham số được chọn theo fold. Với text score là đặc trưng áp đảo, nên thử: giảm độ sâu, tăng `l2_leaf_reg`, `monotone_constraints` cho `low_ratio`/`mean_rating`/text score, và early stopping có validation.
- **Ablation chưa chia nhỏ.** "Context" gộp variant/reviewer count, dominant-variant share, verified flags, log text length, cộng các đặc trưng bổ sung. Biết nhóm nào tạo ra +0.0064 sẽ hữu ích. Làm "add-one-group-in" và "leave-one-group-out" cho: dispersion, recency/low-run, gap, variant, reviewer, verified, độ dài text.
- **Đặc trưng có thể bỏ.** Figure 2 cho thấy `neutral_ratio` và `log(1+span_days)` gần như không khác nhau giữa hai lớp. Kết hợp với dịch chuyển phân phối `span_days` giữa nhóm có nhãn và nhóm 10–14 review (median 280.2 vs 694.3 ngày), loại các cột này có thể tăng độ ổn định khi triển khai [Giả thuyết].
- **Diễn giải.** Importance chỉ liệt kê 5 đặc trưng; thêm SHAP/permutation importance (có CI theo fold), và biểu đồ phụ thuộc từng phần cho `low_ratio`, text score.

---

### Q11. Selection bias và triển khai &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**Hiện trạng [Bằng chứng].** Chỉ 18.9% sản phẩm có nhãn. Nhóm 5,474 sản phẩm có 10–14 review có median span 694.3 ngày (so với 280.2), điểm trung vị 0.155 so với 0.127 trong mẫu. Báo cáo ghi đây là chẩn đoán mô tả.

**Cách tận dụng hơn.**
- Với sản phẩm 11–14 review, **nhãn một phần** có ích: k review thấp trong n < 5 review sau. Với hồi quy nhị thức (Q8.2) mỗi sản phẩm đóng góp trọng số theo n quan sát có sẵn; thêm 5,474 sản phẩm (≈ +31% dữ liệu) và phủ đúng nhóm "chậm" bị thiếu.
- Cân nhắc **trọng số theo xác suất chọn mẫu** (propensity) nếu muốn ngoại suy sang quần thể rộng; nếu không, ghi rõ phạm vi suy luận như report đã làm.

---

### Q12. Chi phí tính toán và độ trễ suy luận &nbsp;&nbsp;*(Ưu tiên: Thấp–Trung bình)*

**Hiện trạng [Bằng chứng] (Table 11).**

| Nhánh | Fold 1 (ms) | Median | p95 | Fit mean | Score mean |
|---|---:|---:|---:|---:|---:|
| CatBoost base | 3,082 | 1,384 | 1,657 | 1,612 | 2 |
| Context + text | 19,511 | 8,254 | 13,317 | 2,255 | 3 |
| Context + text + sequences | 19,099 | 8,882 | 14,249 | 2,405 | 3 |
| Tuned full | 80,339 | 41,355 | 63,765 | 1,210 | 3 |

- **[Suy luận]** Khoảng 6 s mỗi fold của nhánh text nằm ngoài "Fit mean/Score mean" (là phần stacking: vector hóa, OOF logistic). Bảng hiện không giải thích hai cột tổng và hai cột con đo cái gì khác nhau.
- Tuned full có "Fit mean" thấp hơn Context+text (1,210 vs 2,255) — hợp lý do early stopping nhưng nên giải thích.
- **Chưa có độ trễ suy luận end-to-end cho một sản phẩm** (vector hóa text + điểm text + đặc trưng + mô hình) trong khi `predict` là một lệnh nộp bài.

**Khắc phục.** Thêm cột "Stacking/text ms", "End-to-end ms/fold", và đo `predict` cho một sản phẩm (median và p95, có warm-up). Với Q4, bỏ sequences giúp giảm chi phí.

---

### Q13. Tái lập và tính di động &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

- **Java không nhất quán [Bằng chứng].** Appendix A: "Java 17.0.4.1 was used for the revision Weka screen". Bản report trước ghi Java 25.0.4.1 cho các kết quả Weka gốc. Nên chạy lại **toàn bộ** Weka trên cùng một JDK LTS và nêu rõ.
- **Chỉ kiểm thử trên một máy Windows [Bằng chứng].** Lệnh macOS/Linux được mô tả nhưng chưa có kiểm thử; hãy ghi "chưa kiểm thử" hoặc kiểm thử thật.
- **Demo DEMO-A với mô hình có text.** DEMO-A là sản phẩm tổng hợp chỉ có điểm sao/timestamp; report không nói text/verified/`asin`/`user_id` của nó là gì. Hãy mô tả **lược đồ đầu vào của `predict`** (các trường bắt buộc) và cung cấp một ví dụ JSON đầy đủ.
- **Link GitHub.** Abstract nói "The code is available on GitHub" nhưng không có URL; thêm URL, commit/tag, và kiểm tra không còn dữ liệu nhạy cảm hay dữ liệu thô quá lớn.
- **Tên file nhị phân.** `CATBOOST_REVISED.cbm` mang dấu vết của quá trình chỉnh sửa; đổi sang tên có nghĩa (ví dụ `CATBOOST_TEXT.cbm`) và thống nhất trong README/report.

---

## A.4. Lộ trình cải thiện đề xuất

| Bước | Việc làm | Công sức | Tác động kỳ vọng | Ghi chú |
|---:|---|---|---|---|
| 1 | Logistic/linear trên Base, +Context, +Context+text; thêm cặp vào Table 7; blend Logistic + CatBoost | 0.5–1 ngày | Kết luận RQ1 chặt hơn; có thể tăng nhỏ AP | Cùng folds, cùng Holm |
| 2 | Thông điệp vận hành: bảng precision@k/recall@k cho mọi mô hình chính, hàng chuẩn cost, độ nhạy tỷ lệ chi phí | 0.5 ngày | Report mạnh hơn, không đổi mô hình | Bỏ headline F2 một mình |
| 3 | Văn bản v2: nhiều điểm text (T1), multi-instance (T2), tuning C/min_df (T3), top n-gram (T5) | 2–3 ngày | **Dư địa lớn nhất** [Giả thuyết] | Giữ quy trình OOF hiện có |
| 4 | Kiểm tra không gian (group/cluster CV) + thêm mốc lịch; time-decay | 1 ngày | Biết gain thật có chuyển giao không | Q7 |
| 5 | Hồi quy nhị thức dùng đủ k∈{0..5} và nhãn một phần (11–14 review) | 1–1.5 ngày | Giảm nhiễu nhãn [Giả thuyết] | Q8, Q11 |
| 6 | Metadata tĩnh (store/category) bằng target encoding trong fold | 1–2 ngày | Không rõ; cần kiểm chứng | Cần tải thêm meta; cảnh báo ghi nhớ họ sản phẩm |
| 7 | Tune Weka (inner CV), chọn Weka-best đúng cách, đo ties J48 | 0.5–1 ngày | Tăng điểm Step 2, kết luận Weka đáng tin | Q9 |
| 8 | Ablation chi tiết theo nhóm đặc trưng, loại `neutral_ratio`/`span` nếu không đóng góp | 0.5 ngày | Mô hình gọn, ổn định hơn | Q10 |
| 9 | Quyết định về sequences: bỏ khỏi mô hình cuối, giữ làm phân tích; hoặc thử chuỗi event giàu hơn | 0.5–1 ngày | Giảm chi phí; kết luận rõ | Q4 |
| 10 | Chạy lại Weka trên JDK LTS duy nhất, kiểm thử ZIP; đo latency suy luận | 0.5 ngày | Giảm rủi ro khi chấm | Q12, Q13 |

**Nguyên tắc giữ nguyên khi thêm bất kỳ thứ gì:** mọi bước học (TF-IDF, điểm text, encoding, ngưỡng, calibration) chỉ fit trong outer-train với OOF bên trong; chỉ dùng 10 review đầu và các trường tĩnh; giữ `folds.csv`/3×10 để Δ còn ghép cặp; khai báo trước chỉ số chính (AP) và báo cả kết quả âm.

---

# PHẦN B — REPORT

## B.1. Đối chiếu template và đề bài

| Yêu cầu | Hiện trạng | Mức |
|---|---|---|
| 1. Introduction: mục tiêu, định nghĩa data mining/ML, ý nghĩa | Có định nghĩa ngắn, RQ1–3 | Đạt |
| 2.1 Raw data: số thuộc tính/mẫu, bảng | Có Table 1 (10 trường, vai trò, lý do dùng/loại) | Đạt |
| 2.2 Cleaning: thiếu, trùng, ngoại lai | Có; ngoại lai giải thích ("preserve valid extreme values") | Đạt |
| 2.3 Transformation: chuẩn hóa, mã hóa, chọn đặc trưng | Có mô tả; **không có bảng đặc trưng**; câu về "TF-IDF terms selection" mâu thuẫn với hashing (xem B.2) | Gần đạt |
| 2 Output: dữ liệu sạch | Table 3, nhưng **cả 5 dòng đều NORMAL**; mô tả "five-column cleaned table" đã lỗi thời vì giờ có text/verified/asin/user | Tạm |
| 3.1 Model selection | Có, Weka screen 8 mô hình | Đạt (xem Q9) |
| 3.2 ARFF, tích hợp, **thách thức** | Có thông tin phiên bản, check header; **ARFF chỉ có header, không có dòng `@DATA`**; **không nêu thách thức triển khai** | Thiếu một phần |
| 3.3 Kết quả: Acc, Prec, Rec, runtime | Table 4 | Đạt |
| 4.1/4.2 Method + bảng/biểu đồ so sánh | Có Table 5–7, Fig 3–4 | Đạt |
| 5.1 Chỉ số + F1 + runtime | Đủ | Đạt |
| 5.2 Phân tích, trade-off | Nhiều phân tích nhưng chưa tổ chức (B.2) | Tạm |
| 6 Conclusions + lessons + future | Có Lessons Learned và Limitations | Đạt (còn mỏng) |
| 7 References | Có, nhưng placeholder `[source]` | Tạm |
| Appendix: hướng dẫn chạy, relative/absolute | Có Table 15 và lệnh mẫu | Đạt |
| Đề: file nhị phân theo tên phương pháp | Có (`DECISIONTREE.model`, …) | Đạt |
| Đề: sequence mining | Có, kèm vocab Table 17 và Table 5 | Đạt |
| **Đề: hợp tác và trình bày (20 điểm)** | **Không có phần đóng góp từng thành viên** | **Thiếu** |

---

## B.2. Nội dung và lập luận

### B.2.1. Report đọc như một "bản nhật ký chỉnh sửa"

Thuật ngữ **"original"/"revised"/"revision"** xuất hiện lặp lại: "original-fold evaluation", "original fixed CatBoost sequence contrast", "revision Weka screen", `revision_package_verification.json`, `CATBOOST_REVISED.cbm`, "revised ablations", "Original model", "Original matched-history". Người chấm không biết hay quan tâm có bản đầu hay không; họ cần **một nghiên cứu hoàn chỉnh**.

**Cách sửa.**
- Thay "original/revised" bằng tên có nghĩa: ví dụ "6-feature models", "ablations", "fold-1 partition".
- Hợp nhất Table 4, Table 6, Table 8 thành **một bảng kết quả chính** (mô hình, AP ± SD, ROC-AUC, F1+, fit, score) cùng một bảng ablation. Hiện cùng một con số (CatBoost 0.5070, J48 0.3818) lặp ở ba bảng.
- Đổi tên các file/artefact (xem Q13).

### B.2.2. Mâu thuẫn và chỗ chưa rõ

| Vị trí | Vấn đề | Gợi ý |
|---|---|---|
| 2.3: "Train-only selection of sequence columns and TF-IDF terms" vs 4.1: "Stateless hashing … 65,536 columns; IDF fitted only on training split" | Hashing không chọn từ; câu 2.3 mâu thuẫn | Sửa 2.3: "Train-only fitting of sequence columns and IDF weights" |
| 2.3: "form the five-column cleaned table" | Bảng đã có thêm text, verified, asin, user cho 10 review đầu | Mô tả lại cấu trúc dữ liệu sạch và bổ sung một lược đồ (field, kiểu) |
| 3.2 ARFF | Chỉ có `@RELATION…@DATA`, không có dòng dữ liệu | Thêm 3 dòng dữ liệu thật (ít nhất một RISK) |
| 3.1/Table 4 vs deliverable | Logistic tốt nhất nhưng J48 là mô hình Step 2 chính thức? | Nêu rõ mô hình Weka chính thức và lý do |
| Table 4 "F1+" | Ký hiệu chưa định nghĩa lúc xuất hiện | Chú thích: F1 của lớp RISK |
| Table 6 "History", "Context" | Không giải thích tập đặc trưng của từng nhóm | Thêm bảng đặc trưng (nhóm, tên, định nghĩa, số cột) |
| Table 6 "Beta-Binomial" = "Low share" | AP/SD giống hệt, không giải thích | Một câu: cùng thứ tự xếp hạng vì điểm là hàm đơn điệu của số review thấp |
| Table 6 "Tuned full" | Nằm trong bảng "fixed ablations" | Tách ra và ghi rõ là nested search |
| Table 7 caption | "Holm applied separately to six revised and two original contrasts" khó hiểu | "Holm applied within each family of contrasts" |
| Table 14 | Không nêu mô hình/đặc trưng; AP không so sánh được giữa nhãn | Thêm cột AP chuẩn hóa, nêu cấu hình |
| Table 11 | Cột "Median/p95" (tổng fold) và "Fit/Score mean" đo hai phạm vi khác nhau | Chú thích hoặc thêm cột "Stacking ms" |
| Câu cuối Table 16 | "followed by 1 low future ratings" | Sửa ngữ pháp |
| Abstract | "The code is available on GitHub" | Thêm URL/commit |

### B.2.3. Thông điệp và kết luận

- **Abstract** nêu F2 (recall 27.36% → 79.83%, precision 66.41% → 30.50%) mà không nêu tỷ lệ cảnh báo; chưa có kết quả cho "utility of sequence mining" và "calendar shift" (chỉ nói "We examine"). Nên có một câu cho mỗi ý (ví dụ: sequence features thêm −0.00002 AP, CI [−0.0030, +0.0030]; lợi ích giảm còn +0.007–0.011 trên holdout lịch).
- **Conclusion RQ3** dựa vào F2; hãy dẫn **top-budget** (top 5%: precision 75%, recall 20%) và chính sách cost (22.6% cảnh báo, cost giảm ≈ 33% so với "không cảnh báo").
- **Câu "Retaining the sequence miner satisfies the framework objective"** nghe như biện hộ. Viết lại như một phát hiện: "Sequence features did not add information beyond summary features; we retain the miner as an analysis tool."
- **Chưa trả lời trực diện RQ2 theo từng nguồn:** nên có một câu xếp hạng đóng góp: text (+0.0137) > context (+0.0064) > history (≈ 0) ≈ sequences (≈ 0).
- **Lessons learned** quá ngắn (3 câu). Thêm: phần lớn tín hiệu nằm ở đếm review thấp; kết luận phụ thuộc baseline; giá trị của kiểm tra theo thời gian; chi phí của text stacking.
- **Phân tích 5.2 hiện gom quá nhiều chủ đề** (FN slice, horizon, selection bias, shift, calendar, nhãn thay thế, oracle) trong một mục không chia nhỏ. Tách thành:
  - 5.2 Error analysis (Table 12, 16)
  - 5.3 Temporal robustness (horizon, Table 13)
  - 5.4 Selection bias và shift
  - 5.5 Sensitivity to label definition (Table 14, oracle)

### B.2.4. Diễn giải EDA còn thiếu

Section 2 mô tả Figure 1–2 mà chưa nêu **phát hiện**. Gợi ý các câu "đọc hình":
- Phân phối sao dạng chữ J, 5 sao chiếm áp đảo (Fig 1a) → lý do chọn 1–2 sao làm tín hiệu.
- RISK share tăng đơn điệu theo số review thấp trong lịch sử, từ 7.2% lên 62.6% (Fig 2) → đặc trưng chính.
- `log(1+span_days)` gần như trùng hai lớp (Fig 1c, Fig 2) → ít giá trị dự đoán.
- RISK share theo năm biến động mạnh (Fig 1e) → cần kiểm tra theo thời gian.
- Ma trận tương quan (Fig 1f) → ba tỷ lệ sao phụ thuộc nhau, vì vậy Logistic bỏ `high_ratio`.

---

## B.3. Hình, bảng, bố cục

| Vấn đề | Chi tiết | Gợi ý |
|---|---|---|
| Figure 1 và 5 chữ nhỏ | Lưới 6 ô và 3 ô chứa nhiều chú giải nhỏ, khó đọc khi in | Tăng cỡ chữ; tách Fig 1 thành hai hình hoặc dùng 2 hàng 3 cột lớn hơn |
| Fig 1(f) heatmap | Không có colorbar, không có giá trị số | Thêm colorbar và số trong ô |
| Fig 3 | Trục x chỉ 0.510–0.525, chỉ có điểm, không có khoảng bất định → phóng đại khác biệt nhỏ | Bắt đầu từ 0.50, thêm CI hiệu chỉnh, nhãn giá trị |
| Fig 4 và Fig 5a | PR curve hai nơi, cùng ý | Gộp: một hình PR cho các mô hình chính |
| Fig 5 chú giải rất nhỏ | Khó đọc | Phóng to chú giải |
| Table 3 | Cả 5 dòng NORMAL | Chọn dòng đa dạng, có ít nhất một RISK |
| ARFF snippet | Bị tách trang và thiếu dữ liệu | Giữ cùng trang; thêm dòng dữ liệu |
| Bảng/hình ít được tham chiếu | Nhiều chỗ chỉ có "Table x" ở đầu đoạn | Dẫn tham chiếu rõ trong câu phân tích |
| Mật độ thông tin | Nhiều số trong cùng đoạn (Section 5.2) | Chuyển một số số liệu sang bảng; mỗi đoạn một ý chính |

---

## B.4. Nội dung nên bổ sung

1. **Team contributions** (rất quan trọng cho 20 điểm hợp tác): bảng *thành viên → phần việc → bằng chứng (module/commit) → người rà soát chéo*.
2. **Bảng đặc trưng**: nhóm, tên, định nghĩa, số cột (base 6; dispersion; recency/low-run; gap; variant/reviewer; verified; text length; text score; sequence).
3. **Chi tiết mô hình text**: tiền xử lý, `C`, class weight, min_df; AP/ROC-AUC của text-only; **top n-gram** dương/âm.
4. **Thách thức triển khai** (template 3.2): ví dụ khác biệt JDK, JPype/JVM, so khớp header ARFF, thứ tự lớp, stdout của JVM, tách OOF để không leak, thời gian chạy text stack.
5. **Lược đồ đầu vào của `predict`** và ví dụ JSON đầy đủ (kèm text).
6. **Bảng top-budget cho nhiều mô hình** và **đường cost theo tỷ lệ FN:FP** (Q5).
7. **So sánh với Logistic** trong Table 7 (Q1).
8. **Đo tie của J48** (số điểm khác nhau; AP lạc quan/bi quan) hoặc xóa câu mơ hồ.
9. **URL GitHub và commit** trong Abstract/Appendix A.
10. **Một đoạn "Threats to validity"** gom: chọn mẫu (18.9%), drift, ghi nhớ họ sản phẩm (nếu chưa loại bỏ), giả định review độc lập trong mô phỏng, giả định chi phí.

---

## B.5. Tài liệu tham khảo

| Vấn đề | Sửa |
|---|---|
| Mỗi mục kết thúc bằng chữ **"[source]"** (có thể là siêu liên kết bị mất khi xuất PDF) | In URL/DOI thật; kiểm tra bản PDF in ra có đọc được |
| Thiếu nguồn cho phương pháp đã dùng | Thêm: Holm (1979); Weinberger et al. (2009) về hashing; Pedregosa et al. (2011) scikit-learn; Weka Logistic (le Cessie & van Houwelingen, 1992) |
| Dữ liệu | Thêm URL trang Amazon Reviews'23 và revision đã ghim |
| Mục tham khảo có "Accessed December 4, 2026" cho tài liệu phần mềm | Tốt; nhất quán định dạng ngày tháng cho mọi mục |
| Trích dẫn trong văn bản vs danh mục | Kiểm tra mọi trích dẫn có mặt trong danh mục và ngược lại |

---

## B.6. Đoạn gợi ý viết lại

**Abstract (gợi ý):**

> We predict whether at least two of an Amazon Appliances product's next five reviews will be rated one or two stars, using only its first ten reviews. Among 17,868 eligible products, 3,366 (18.84%) are positive. Under paired 3×10 cross-validation, a Weka Logistic baseline reaches AP 0.511 and J48 0.382. CatBoost with historical, contextual and text-derived inputs reaches 0.527, +0.020 over its six-feature version (corrected 95% CI [0.012, 0.027]); the text score contributes most. Sequential patterns mined with PrefixSpan add no measurable signal (ΔAP −0.00002, CI [−0.003, +0.003]). On calendar holdouts the gain over the base model shrinks to +0.007–0.011. At a budget of 5% of products, 75% of alerts are correct and 20% of risky products are found; an F2-optimal rule reaches 80% recall but flags 49% of products. Code: <URL>.

**Câu thay cho "Retaining the sequence miner satisfies the framework objective…":**

> Sequence features did not add information beyond the summary features. We keep the miner as an interpretable analysis of low-rating patterns (Tables 5 and 17), but the recommended model excludes it.

**Câu giải thích Table 6 (Beta-Binomial và Low share):**

> The Beta-Binomial score is a monotone function of the historical low count, so it ranks products exactly as the low share does; both therefore have identical AP.

---

## B.7. Checklist trước khi nộp

**Nội dung**
- [ ] Table 7 có cặp với Logistic (Base và Full).
- [ ] Abstract nêu tỷ lệ cảnh báo của chính sách F2 và kết quả sequence/calendar.
- [ ] Bảng top-budget cho ít nhất 4 mô hình; hàng chuẩn cost.
- [ ] Mô hình Weka chính thức của Step 2 được nêu rõ.
- [ ] Bảng mô tả đặc trưng và chi tiết mô hình text.
- [ ] Phần đóng góp thành viên.

**Template/đề**
- [ ] ARFF có dòng dữ liệu; có phần "challenges".
- [ ] Table 3 có ít nhất một RISK; mô tả dữ liệu sạch đã cập nhật.
- [ ] Appendix có lược đồ `predict` và ví dụ đầy đủ.
- [ ] Tên file nhị phân không còn "REVISED".

**Trình bày**
- [ ] Bỏ "original/revised"; một bảng kết quả chính.
- [ ] Tách mục 5.2 thành các tiểu mục.
- [ ] Hình đủ lớn, Fig 3 có CI, Fig 1f có colorbar.
- [ ] References có URL/DOI thật, không còn "[source]".

**Chạy lại**
- [ ] Toàn bộ kết quả Weka trên một JDK LTS; nêu phạm vi đã kiểm thử (Windows).
- [ ] Link GitHub và commit/tag.

---

## Phụ lục — Các phép kiểm tra số liệu mình đã tự làm

| Kiểm tra | Kết quả |
|---|---|
| 94,319 − 76,439 − 12 = 17,868; 14,502 + 3,366 = 17,868 | Khớp Table 2 |
| Table 12: 7,464 + 4,876 + 2,599 + 1,392 + 1,537 = 17,868 | Khớp |
| Table 12: RISK = Σ(sản phẩm × tỷ lệ) ≈ 3,365 | Khớp 3,366 (làm tròn) |
| Table 12: ΣFN = 539 + 735 + 607 + 391 + 173 = 2,445; 539 / 2,445 = 22.04% | Khớp câu "22.04%" |
| Recall từ FN: 1 − 2,445 / 3,366 = 27.4% | Khớp Table 9 "Raw / 0.5" |
| TP ≈ 3,366 − 2,445 = 921; từ các lát cắt: 0.235×511 + 0.82×962 + ... ≈ 921 | Khớp |
| Cost/n @0.5: (3×2,445 + FP≈473)/17,868 ≈ 0.437 | Khớp 0.436 |
| Table 10: top 1% ≈ 179 sản phẩm × 93.89% ≈ 168 TP ≈ 5.0% recall | Khớp |
| Table 17: 16 + 16 mẫu đạt ngưỡng + 4 mẫu dưới 5% = 36 | Khớp (3² + 3³) |
| Table 13: AP chuẩn hóa 2019 = (0.518 − 0.218)/0.782 = 0.384 | Khớp |
| Table 13: ΔAP bằng tâm CI (±0.0005) | Khớp |
| Table 6: Python Logistic = Weka Logistic (AP 0.5114, F1+ 0.369) | Khớp Table 4 |
| Table 11/13/14: các phép tính AP chuẩn hóa/ lift do mình thêm | Chỉ dùng prevalence trong report |

Bộ số liệu nhất quán nội bộ. Đây là tài sản lớn của report; các góp ý ở trên chủ yếu nhằm (i) làm các so sánh còn thiếu và (ii) làm cho câu chuyện trong report khớp với bằng chứng, nhất là phần vận hành và phần theo thời gian.
