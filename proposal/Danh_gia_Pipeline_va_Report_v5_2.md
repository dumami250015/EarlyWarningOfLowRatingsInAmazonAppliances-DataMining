# Đánh giá lần 5 — "Early Warning of Low Ratings in Amazon Appliances" (report_49e5d7.pdf)

> **Phạm vi**
> - Đã đọc: đề bài, template, proposal, kế hoạch triển khai, bản report mới nhất (`report_49e5d7.pdf`) và đối chiếu với bốn bản trước.
> - **Chưa có source code/log chạy**, nên phần Pipeline dựa trên số liệu và mô tả trong report.
> - Nhãn nhận định:
>   - **[Bằng chứng]**: số liệu có trong report (mình đã tự tính lại, xem Phụ lục).
>   - **[Suy luận]**: hệ quả logic từ số liệu.
>   - **[Giả thuyết]**: cần chạy thực nghiệm mới biết đúng hay không, không phải cam kết tăng điểm.
> - Các con số có ghi "≈" hoặc "mình tính" được suy ra từ số liệu làm tròn trong report; hãy thay bằng số chính xác từ artefact của nhóm.

---

## 0. Tóm tắt điều hành

**Nhận định chung.** So với lần 4, report thêm ba thứ đáng kể: (1) mục **5.6 Fixed-vintage evaluation** (rolling origin, mô hình đóng băng theo "vintage", trộn base–text theo trọng số chọn trên validation, so sánh các luật ngưỡng, Table 16–18); (2) mục **5.4** đo độ phủ nhãn (23,342 sản phẩm có lịch sử hợp lệ, 76.5% có nhãn đầy đủ; Table 13 về cửa sổ chưa hoàn tất); (3) Appendix A.1 về **hàng đợi theo sức chứa** (`queue`) và lệnh tái tạo report. Phần 5.6 đi đúng hướng: nó đã áp dụng khuyến nghị về ngưỡng chi phí lý thuyết 0.25 (Elkan, 2001) và hiệu chuẩn sigmoid, đồng thời tự nhận đây là so sánh hồi cứu.

**Nhưng hai điều quan trọng chưa được xử lý:**
1. **Kết luận chưa theo kịp bằng chứng mới.** 5.6 cho thấy trộn base–text tốt hơn text đơn thuần ở 2/3 cửa sổ, và hiệu chuẩn sigmoid + ngưỡng 0.25 cho chi phí thấp hơn ngưỡng đóng băng ở cả 3 cửa sổ, nhưng phần Kết luận vẫn "kept the full Logistic text bundle" với chính sách điểm thô + ngưỡng 0.2569, và RQ2 vẫn chỉ ghi "less stable".
2. **Hầu hết các lỗi trình bày nêu ở lần 4 vẫn còn nguyên**, và có thêm nhiều nhãn "v3/v4" mới (xem B.1).

### Mức độ áp dụng góp ý lần 4

| Góp ý lần 4 | Tình trạng | Ghi chú |
|---|---|---|
| P1 Text không lợi theo thời gian | **Bổ sung bằng 5.6, kết luận chưa đổi** | Text − base vẫn không dương ổn định; blend được thử |
| P2 Đặt kỳ vọng/gom kết quả âm | Chưa | Vẫn rải trong 4.3, 4.4, 5.3, 5.5 |
| P3 Làm lại MiniLM theo khuôn stacking | Chưa | |
| P4 Quy tắc dung sai −0.001 | Chưa | Vẫn dùng làm lý do giữ thiết kế 36.4 s |
| P5 Rút gọn khối text | Chưa | |
| P6 Ngưỡng 0.25, prior shift | **Đã làm một phần** | Sigmoid + 0.25 và ngưỡng theo vintage (Table 18); chưa đưa vào bundle |
| P7 Đối chứng 5-fold ngẫu nhiên cho split cụm | Chưa | |
| P8 Step 2 Weka (RandomForest, cây nhỡ) | Chưa | RandomForest vẫn "fixed outer comparator" không có số |
| P9 Diễn giải (hệ số dấu lạ) | Chưa | |
| P10 Lát cắt `low_count` (caption, specialist) | Chưa | Caption vẫn nhắc "AP lift" |
| P11 Thống kê | Một phần | Table 17 nêu rõ "bỏ qua phương sai huấn luyện" |
| P12 Tái lập (đường dẫn, file nhị phân) | Một phần | Có `queue` và lệnh tái tạo report; vẫn thiếu bằng chứng đường dẫn tương đối/tuyệt đối |
| Đóng góp thành viên | **Vẫn chưa có (lần thứ 4)** | Ảnh hưởng 20 điểm |

### 10 phát hiện quan trọng nhất

| # | Phát hiện | Mục |
|---|---|---|
| 1 | **Bằng chứng forward vẫn không ủng hộ text đơn thuần.** Text − base (vintage): −0.0082, +0.0088, −0.0014; (refit, Table 12): −0.003, +0.012, −0.001. Trung bình theo n ≈ +0.001 đến +0.004 (mình tính), so với +0.0206 trong CV ngẫu nhiên. | P1 |
| 2 | **Blend base–text ≥ base ở cả 3 cửa sổ** (+0.0038, +0.0068, +0.0043; mình tính), nhất quán với việc "co" text về phía base. Report chỉ công bố blend − text và Abstract chỉ nêu cửa sổ 2022+ (+0.006), bỏ qua +0.012 (2018–19) và −0.002 (2020–21). | P1, P2 |
| 3 | **Trọng số blend (0.50/0.25/0.75) chọn trên validation rất nhỏ** (649/1,496/1,601 sản phẩm) với lưới 5 điểm. Độ lệch chuẩn AP ở cỡ này ≈ 0.04–0.06 (ngoại suy), lớn hơn nhiều chênh lệch giữa các trọng số, nên lựa chọn gần như ngẫu nhiên. | P2 |
| 4 | **Chính sách "sigmoid + 0.25" thắng ngưỡng đóng băng ở cả 3 cửa sổ** (0.385/0.474/0.432 so với 0.405/0.530/0.461) và gần ngang ngưỡng học. Nhưng bundle dùng điểm thô + 0.2569, và 5.1 kết luận hiệu chuẩn không có lợi (kết luận đó chỉ đúng trong CV). | P3 |
| 5 | **Ngưỡng học theo vintage không ổn định** (0.332 → 0.237 → 0.215; tỷ lệ cảnh báo 8.1% → 17.7% → 33.8%). Đây là dấu hiệu prior shift và là lý do nên dùng 0.25 trên điểm đã hiệu chuẩn hoặc hàng đợi theo sức chứa. | P3 |
| 6 | **Mô hình cũ (stale) và mô hình huấn luyện lại cho kết quả gần như bằng nhau** (chênh ≤ 0.007 AP; Table 12 so với Table 16). Điều này làm yếu giả thuyết "drift là nguyên nhân chính" và gợi ý phương sai/độ nhiễu của text mới là vấn đề. | P4 |
| 7 | **Hiệu năng tuyệt đối giữ được theo thời gian.** Mức cải thiện log-loss so với tiên nghiệm là 18.8% cả ở CV và ở 2022+ (mình tính). Phần mong manh là **phần cộng thêm của text**, không phải toàn bộ pipeline. | P5 |
| 8 | **28 cột context không bền**: context − base = +0.0020, +0.0064, −0.0137 trên 3 cửa sổ; trong CV chỉ +0.0028 (không có ý nghĩa). | P6 |
| 9 | **Table 18 thiếu mốc đối chiếu** (prevalence và chi phí "No alerts" từng cửa sổ). Theo mình suy ra: ≈ 0.506, 0.694, 0.732, tức quy tắc sigmoid tiết kiệm ≈ 24%, 32%, 41%. | P3 |
| 10 | **Report:** vẫn thiếu đóng góp thành viên; câu bị vỡ ở 5.3, caption Table 11, RandomForest, ARFF vs Table 3, hàng 2022 trùng… chưa sửa; thêm "v3/v4", "frozen/fixed vintage" lẫn lộn, "blend" dùng cho hai thứ khác nhau, Table 16 có caption trỏ vào cột không tồn tại. | B |

### Nếu chỉ còn ít thời gian, làm 7 việc này

1. Thêm **đóng góp từng thành viên**.
2. Sửa **Abstract/RQ2/Conclusion** theo bằng chứng 5.6: nêu đủ 3 cửa sổ, không chỉ 2022+; nói rõ quyết định triển khai và lý do.
3. Chọn **một chính sách triển khai**: điểm đã hiệu chuẩn + ngưỡng 0.25 (hoặc hàng đợi theo sức chứa), thay cho điểm thô + 0.2569; ghi lý do bằng Table 18.
4. Thêm **blend − base** (kèm CI) vào Table 17 và thêm prevalence/No-alerts vào Table 18.
5. Chọn trọng số blend bằng **CV trong tập fit** thay vì validation nhỏ (P2).
6. Sửa các lỗi tồn đọng: câu vỡ 5.3, nhãn "v3/v4", caption Table 11 và Table 16, RandomForest, ARFF/Table 3, hàng trùng.
7. Đổi tên "blend" thành hai tên khác nhau và thống nhất "fixed-vintage".

---

# PHẦN A — PIPELINE

## A.1. Bức tranh kết quả

### A.1.1. Kết quả forward theo vintage (Table 16) — mình thêm các cột hiệu số

| Cửa sổ | Fit n | Val n | Test n | w text | Base | Context | Text | Blend | text−base | ctx−base | blend−base | blend−text |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| 2018–19 | 3,836 | 649 | 4,284 | 0.50 | 0.4554 | 0.4574 | 0.4472 | 0.4592 | **−0.0082** | +0.0020 | **+0.0038** | +0.0120 |
| 2020–21 | 6,544 | 1,496 | 5,318 | 0.25 | 0.5191 | 0.5255 | 0.5279 | 0.5259 | **+0.0088** | +0.0064 | **+0.0068** | −0.0020 |
| 2022+ | 11,430 | 1,601 | 2,247 | 0.75 | 0.5987 | 0.5850 | 0.5973 | 0.6030 | **−0.0014** | −0.0137 | **+0.0043** | +0.0057 |

Cột "blend − text" khớp Table 17 (+0.0120, −0.0020, +0.0057). Các cột còn lại do mình tính, **không có CI trong report**.

**Cách đọc [Suy luận].**
- Text không vượt base ổn định (âm, dương, âm). Blend cao hơn base ở cả 3 cửa sổ nhưng chỉ +0.004 đến +0.007, và không có CI.
- Context không bền: tăng nhẹ ở hai cửa sổ đầu, **giảm 0.0137 ở 2022+**.

### A.1.2. Huấn luyện lại (Table 12) so với vintage cũ (Table 16)

| Cửa sổ | Base: refit / vintage | Text: refit / vintage | Text−base: refit / vintage |
|---|---|---|---|
| 2018–19 | 0.457 / 0.4554 | 0.454 / 0.4472 | −0.003 / −0.0082 |
| 2020–21 | 0.520 / 0.5191 | 0.532 / 0.5279 | +0.012 / +0.0088 |
| 2022+ | 0.599 / 0.5987 | 0.598 / 0.5973 | −0.001 / −0.0014 |

**[Suy luận]** Mô hình cũ 1–3 năm chỉ kém mô hình huấn luyện lại khoảng 0.001–0.007 AP. Việc **huấn luyện lại thường xuyên không phải đòn bẩy lớn**; sự bất ổn của text nhiều khả năng là do phương sai (mô hình text có nhiều tham số so với dữ liệu) hơn là do drift.

### A.1.3. Hiệu năng tuyệt đối giữ được theo thời gian (mình tính)

| Thước đo | CV 10 fold | Cửa sổ 2022+ |
|---|---:|---:|
| Prevalence | 18.84% | 24.4% |
| Log loss (Logistic text) | 0.3930 | 0.4514 |
| Entropy tiên nghiệm | 0.4838 | 0.5556 |
| **Cải thiện log loss so với tiên nghiệm** | **18.8%** | **18.8%** |
| Brier (Logistic text) | 0.1210 | 0.1434 |
| Brier skill | 20.9% | 22.3% |

**[Suy luận]** Về mặt xác suất, mô hình chuyển sang giai đoạn sau không xấu đi. Đây là điểm mạnh nên đưa vào report: nó cho thấy pipeline tổng thể bền, và chỉ riêng phần cộng thêm của text chưa chứng minh được.

### A.1.4. Chi phí theo chính sách (Table 18) — thêm mốc đối chiếu (≈, suy từ Table 12)

| Cửa sổ | Prev (≈) | No alerts | Ngưỡng đóng băng 0.332 | Ngưỡng học | **Sigmoid + 0.25** | Top 5% | Tiết kiệm của sigmoid so với No alerts |
|---|---:|---:|---:|---:|---:|---:|---:|
| 2018–19 | 16.9% | 0.506 | 0.405 | 0.405 | **0.385** | 0.426 | ≈ 24% |
| 2020–21 | 23.1% | 0.694 | 0.530 | 0.488 | **0.474** | 0.589 | ≈ 32% |
| 2022+ | 24.4% | 0.732 | 0.461 | **0.427** | 0.432 | 0.615 | ≈ 41% |

Prevalence 2018–19 và 2020–21 mình suy bằng cách trừ các hàng chồng lấp của Table 12 (số RISK = prevalence × n của từng mốc); nên thay bằng số chính xác.

### Điểm mạnh nên giữ

- **5.6 là một thiết kế đánh giá tốt:** mô hình đóng băng theo vintage, validation tách biệt, weight chọn trước trên validation, hòa thì ưu tiên trọng số text thấp; CI bootstrap theo **tháng** (giữ cấu trúc thời gian); tự nhận "retrospective" và dẫn Cawley & Talbot (2010).
- Đã áp dụng ngưỡng chi phí lý thuyết 0.25 (Elkan, 2001) và so với ngưỡng học và top-5%.
- Có thêm độ phủ nhãn (Table 13) và chỉ ra "cửa sổ chưa hoàn tất có thể đã đủ điều kiện RISK" (479 sản phẩm).
- Có **hàng đợi theo sức chứa** (`queue`) tất định; có lệnh tái tạo report (`--output report_reproduced.pdf`).
- Mọi điểm mạnh cũ giữ nguyên: cross-fitting theo sản phẩm, quy tắc chọn mô hình khai báo trước, báo kết quả âm, CI cho precision@k và cost.

---

## A.2. Bản đồ nguyên nhân gốc

```
Text +0.02 trong CV nhưng ~0 khi forward
 ├─ Text có nhiều tham số/ít nhãn → phương sai cao ............. P1, P2
 ├─ Chọn trọng số trên validation rất nhỏ .......................... P2
 └─ Các phép so sánh forward có nhiễu lớn (n=2,247–5,318) ..... P1, P7
Chính sách vận hành
 ├─ Bundle dùng điểm thô + 0.2569; forward cho thấy sigmoid + 0.25 tốt hơn .. P3
 └─ Prior shift (prevalence 16.9% → 24.4%) ......................... P3
Cấu trúc mô hình
 └─ 28 cột context không bền; text/context cần "co" ................ P6
```

---

## A.3. Phân tích chi tiết từng điểm yếu

### P1. Bằng chứng forward cho text chưa đủ để triển khai text đơn thuần &nbsp;&nbsp;*(Ưu tiên: Cao nhất)*

**Hiện trạng [Bằng chứng].** Xem A.1.1 và A.1.2. Hai giao thức forward (huấn luyện lại ở Table 12; vintage ở Table 16) cho **cùng dấu** ở 2/3 cửa sổ và khác nhau về độ lớn ở cửa sổ đầu (−0.003 so với −0.0082). Report vẫn "kept the full Logistic text bundle".

**Phân tích [Suy luận].**
1. **Độ nhiễu của phép đo lớn hơn hiệu ứng.** Với CI ≈ ±0.016 ở cửa sổ 2,247 sản phẩm và ≈ ±0.015 ở 4,284–5,318, các cửa sổ riêng lẻ không thể phát hiện hiệu ứng nhỏ hơn khoảng 0.01. Việc đổi giao thức làm thay đổi ước lượng ở cửa sổ đầu tới 0.005 chứng minh điều đó.
2. **Hiệu ứng gộp ước lượng ≈ +0.001 đến +0.004** (trung bình theo n của text − base, mình tính; AP không cộng được nên chỉ mang tính thô), tức chỉ bằng khoảng 5–20% của +0.0206 trong CV ngẫu nhiên. Gộp các cửa sổ cho một phép đo duy nhất sẽ có lực cao hơn nhiều.
3. **Giả thuyết "text cần nhiều dữ liệu" bị làm yếu.** Fit n = 3,836 → −0.0082; 6,544 → +0.0088; 11,430 → −0.0014: không đơn điệu theo n (nhưng cửa sổ test khác nhau, nên lẫn yếu tố giai đoạn).
4. **Giả thuyết "drift" cũng yếu** (A.1.2: huấn luyện lại không thắng nhiều so với mô hình cũ).
5. Cách giải thích còn lại là **phương sai** của khối text (≈ 38 cột, nhiều điểm được cross-fit từ ~11k–15k nhãn nhiễu): trong CV phương sai được "trả" bằng nhiều dữ liệu, còn khi chuyển thời gian thì phần ổn định của text thu nhỏ lại. Blend cải thiện cả ở 2018–19 (+0.0120 so với text) và 2022+ (+0.0057) phù hợp với giải thích này.

**Khắc phục.**

| Bước | Thí nghiệm | Mục đích |
|---|---|---|
| F1 | **Một phép đo forward gộp**: rolling origin theo năm (ví dụ origin 2016–2022), gộp mọi dự đoán out-of-time, bootstrap ghép cặp theo tháng cho text − base, ctx − base, blend − base | Đủ lực để kết luận; thay cho 3 cửa sổ riêng lẻ |
| F2 | **Cố định cửa sổ test 2022+ và thay đổi kích thước fit** (3,836 / 6,544 / 11,430, lấy mẫu ngẫu nhiên từ cùng tập fit) | Tách ảnh hưởng của kích thước khỏi giai đoạn |
| F3 | **Learning curve trong CV ngẫu nhiên** (2.5k, 5k, 8k, 11k, 14k): AP base và AP text | Xem lợi ích text có phụ thuộc n không |
| F4 | **Co khối text** (P2) và đánh giá bằng F1 | Giảm phương sai |
| F5 | **Quy tắc triển khai khai báo trước:** chỉ đưa text (hoặc mức trộn) vào bản triển khai nếu lợi ích gộp ≥ 0.003 và cận dưới CI > 0 | Nhất quán với quy tắc CatBoost đã dùng |

**Quyết định cần nói rõ trong report.** Hiện lý do giữ "full Logistic text" là "a prospective holdout would be required to promote a new scorer". Đây là lập luận quy trình, không phải bằng chứng. Hãy viết: bằng chứng ủng hộ text đơn thuần (CV, cụm, Gift Cards) khác với bằng chứng forward; lý do chọn mô hình là X; rủi ro là Y.

---

### P2. Chọn trọng số blend trên validation quá nhỏ &nbsp;&nbsp;*(Ưu tiên: Cao)*

**Hiện trạng [Bằng chứng].** Trọng số text chọn từ {0, 0.25, 0.5, 0.75, 1} bằng AP trên validation n = 649, 1,496, 1,601; kết quả 0.50, 0.25, 0.75.

**Phân tích [Suy luận].**
- Table 4 cho SD của AP giữa fold ≈ 0.0336 với n ≈ 1,787 mỗi fold. Ngoại suy theo căn bậc hai của cỡ mẫu, SD của AP trên 649, 1,496 và 1,601 sản phẩm lần lượt ≈ **0.056, 0.037, 0.036** (ước lượng thô).
- Chênh lệch AP giữa các trọng số liền kề thường chỉ ở cỡ phần nghìn đến vài phần trăm, nên việc chọn trọng số trong lưới gần như là ngẫu nhiên. Dãy 0.50 → 0.25 → 0.75 trông như nhiễu, không có xu hướng.
- Việc chia riêng một validation nhỏ còn làm giảm dữ liệu huấn luyện (fit n 3,836 đã nhỏ).
- Chỉ so sánh blend với text; trong khi blend − base (A.1.1: +0.004 đến +0.007) mới là hiệu số quyết định xem text có đáng dùng.

**Khắc phục.**
- Chọn trọng số bằng **OOF trên toàn bộ tập fit** (5-fold), ưu tiên trọng số thấp nhất trong khoảng 0.001 của AP tốt nhất.
- Hoặc **co trực tiếp khối text** trong một mô hình duy nhất: nhân các cột điểm text với hệ số s (0 ≤ s ≤ 1) trước khi vào ridge, chọn s bằng OOF (tương đương phạt mạnh hơn cho text).
- Vẽ đường AP theo trọng số (0 → 1) cho từng cửa sổ trên test để xem bề mặt phẳng hay dốc (chỉ để chẩn đoán, không để chọn).

```python
import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score

def choose_text_weight(X_num, X_txt_oof, y, grid=(0.0, 0.25, 0.5, 0.75, 1.0),
                       C=0.5, n_splits=5, seed=42, tol=0.001):
    """Chọn trọng số blend bằng OOF trên toàn bộ tập fit (không dùng validation nhỏ).
    X_txt_oof: điểm text đã cross-fit (OOF) cho tập fit."""
    X_all = np.hstack([X_num, X_txt_oof])
    oof_b, oof_t = np.zeros(len(y)), np.zeros(len(y))
    for tr, va in StratifiedKFold(n_splits, shuffle=True, random_state=seed).split(X_num, y):
        oof_b[va] = LogisticRegression(C=C, max_iter=2000).fit(X_num[tr], y[tr]).predict_proba(X_num[va])[:, 1]
        oof_t[va] = LogisticRegression(C=C, max_iter=2000).fit(X_all[tr], y[tr]).predict_proba(X_all[va])[:, 1]
    ap = {w: average_precision_score(y, w * oof_t + (1 - w) * oof_b) for w in grid}
    best = max(ap.values())
    w_star = min(w for w, s in ap.items() if s >= best - tol)   # ưu tiên w nhỏ nhất gần tối ưu
    return w_star, ap
```

---

### P3. Chính sách vận hành: bằng chứng 5.6 mâu thuẫn với cấu hình triển khai &nbsp;&nbsp;*(Ưu tiên: Cao)*

**Hiện trạng [Bằng chứng].**
- 5.1: "Raw Logistic text gave Brier 0.1210 … sigmoid 0.1211 … The bundle uses raw scores and stores a 3:1 threshold of 0.2569."
- Table 18 (Logistic text, 3 cửa sổ): chi phí

| Cửa sổ | Ngưỡng đóng băng | Ngưỡng học (vintage) | Sigmoid + 0.25 |
|---|---:|---:|---:|
| 2018–19 | 0.405 | 0.405 | **0.385** |
| 2020–21 | 0.530 | 0.488 | **0.474** |
| 2022+ | 0.461 | **0.427** | 0.432 |

- Ngưỡng học: 0.332 → 0.237 → 0.215; tỷ lệ cảnh báo: 8.1% → 17.7% → 33.8%.

**Phân tích [Suy luận].**
1. **Hai kết luận trái nhau.** Trong CV, hiệu chuẩn không mang lại gì (điểm thô đã hiệu chuẩn tốt). Khi prevalence thay đổi theo thời gian, sigmoid + 0.25 là chính sách thấp nhất hoặc gần thấp nhất ở cả 3 cửa sổ (tốt hơn ngưỡng đóng băng 0.020, 0.056 và 0.029). Bundle đang dùng cấu hình tương đương "ngưỡng đóng băng", tức cấu hình kém nhất trong bảng.
2. **Ngưỡng học theo vintage biến động mạnh** vì phụ thuộc vào prevalence và vào validation nhỏ (649–1,601 sản phẩm); trong khi 0.25 không phụ thuộc dữ liệu và chỉ cần một lớp hiệu chuẩn 2 tham số.
3. **Tỷ lệ cảnh báo của ngưỡng học ở 2022+ là 33.8%**: hợp lý khi prevalence 24.4% và FN đắt gấp 3, nhưng đòi hỏi sức chứa lớn. Đó là lý do hàng đợi theo sức chứa là chính sách tự nhiên.
4. **Top-5% là chính sách tệ nhất** (0.426, 0.589, 0.615): ngân sách cố định 5% bỏ sót quá nhiều rủi ro khi prevalence cao. Sức chứa nên được suy ra từ chi phí (hoặc nêu rõ là ràng buộc ngoài).
5. Report không cho prevalence và chi phí "No alerts" của từng cửa sổ (xem A.1.4), nên người đọc không biết 0.385/0.474/0.432 tốt đến đâu.
6. Số liệu nhỏ: Table 12 ghi tỷ lệ cảnh báo 2022+ ở ngưỡng đóng băng là 19.0%, mục 5.6 ghi 19.2% (hai mô hình/vintage khác nhau, nên cần ghi chú).

**Khắc phục.**
- Chuyển bundle sang **điểm hiệu chuẩn (sigmoid/Platt) + ngưỡng 0.25**, kèm quy trình cập nhật hiệu chuẩn định kỳ trên dữ liệu gần nhất; giữ `queue --limit` cho trường hợp có sức chứa cố định.
- Thêm cột prevalence, "No alerts", "Alert all" vào Table 18; thêm CI (bootstrap theo tháng) cho hiệu số chi phí giữa các luật.
- Sửa 5.1 để nói rõ: hiệu chuẩn không cần thiết **trong CV**, nhưng cần khi phân phối thay đổi (dẫn Table 18).

```python
import numpy as np
from sklearn.linear_model import LogisticRegression

def fit_platt(raw_scores, y, eps=1e-9):
    """Hiệu chuẩn sigmoid (Platt) trên điểm validation GẦN NHẤT."""
    p = np.clip(raw_scores, eps, 1 - eps)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    return LogisticRegression(C=1e6, max_iter=1000).fit(z, y)

def decide(raw_scores, platt, c_fn=3.0, c_fp=1.0, eps=1e-9):
    p = np.clip(raw_scores, eps, 1 - eps)
    z = np.log(p / (1 - p)).reshape(-1, 1)
    prob = platt.predict_proba(z)[:, 1]
    return prob >= c_fp / (c_fp + c_fn)      # ngưỡng chi phí lý thuyết = 0.25
```

---

### P4. Vintage cũ gần ngang mô hình huấn luyện lại: hệ quả cho cách giải thích &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**[Bằng chứng].** Xem A.1.2: chênh lệch giữa mô hình vintage (cũ 1–3 năm) và mô hình huấn luyện lại là −0.0068, −0.0041, −0.0007 ở text (so với base: −0.0016, −0.0009, −0.0003).

**Phân tích [Suy luận].**
- Ở lần 4 mình đặt hai giả thuyết (kích thước tập huấn luyện và drift). Bảng này làm giảm trọng số của drift thuần túy. Vậy việc đưa time-decay (+0.0046 tại 2021) vào mô hình ít có khả năng là hướng chính; báo cáo cũng chưa lặp lại thí nghiệm đó ở các mốc khác.
- Nó cũng nghĩa là **không cần** huấn luyện lại thường xuyên để duy trì AP; điều đó giảm áp lực chi phí 36.4 s/fold của text trong triển khai (một lần huấn luyện/năm là đủ), và làm yếu lý lẽ "tốc độ" của quy tắc dung sai −0.001 (xem P4 ở lần đánh giá 4, vẫn chưa được xử lý).

**Khắc phục.** Hoàn thành F2 và F3 (P1); nếu F3 cho thấy lợi ích text tăng theo n, đề xuất "thu thập thêm nhãn" là hợp lý; nếu không, chuyển sang co khối text.

---

### P5. Điểm mạnh nên khai thác: pipeline tổng thể bền theo thời gian &nbsp;&nbsp;*(Ưu tiên: Trung bình, về trình bày)*

**[Suy luận]** A.1.3 cho thấy log-loss skill 18.8% ở CV và 18.8% ở 2022+, Brier skill 20.9% → 22.3%. Đây là kết quả mạnh mà report chưa nêu. Báo cáo hiện làm người đọc có ấn tượng "forward test thất bại", trong khi thực tế là: **mô hình rating-based bền; lợi ích gia tăng của text chưa chứng minh được.** Hãy dùng thước đo chuẩn hóa (AP chuẩn hóa, log-loss skill, Brier skill) trong Table 12/16 để so sánh giữa các giai đoạn có prevalence khác nhau.

---

### P6. Context 28 cột không bền; cần mô hình tinh gọn &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

**[Bằng chứng].** Context − base: +0.0020, +0.0064, **−0.0137** (3 cửa sổ); CV: +0.0028 [−0.0017, +0.0074]. Pruned numeric tương đương context trong CV (+0.0002). Table 8: chỉ `recency` có lợi nhất quán.

**[Suy luận]** Sự sụt 0.0137 ở 2022+ (fit n = 11,430, lớn nhất) cho thấy một số cột context (có thể là gaps/variant/reviewer: các nhóm không có lợi trong Table 8) gây hại khi phân phối thay đổi. Với kích thước mẫu hiện tại, mỗi cột thêm chủ yếu thêm phương sai.

**Khắc phục.**
- Xây dựng **ứng viên tinh gọn**: histogram sao + dispersion + recency + 2–3 điểm text đã co (P2). Đánh giá bằng F1 (forward gộp) và CV, theo quy tắc khai báo trước.
- Trong Table 16 thêm cột "pruned" để so sánh.
- Nếu ứng viên tinh gọn không kém hơn (bootstrap ghép cặp), dùng nó làm mô hình triển khai: ít cột hơn, nhanh hơn, bền hơn.

---

### P7. Độ bất định của các phép so sánh forward &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

| Vấn đề | Bằng chứng | Gợi ý |
|---|---|---|
| Table 16 không có CI | Chỉ Table 17 có CI (blend − text) | Thêm CI cho text − base, ctx − base, blend − base |
| Hai giao thức forward cho kết quả khác nhau | Table 12 (refit) và Table 16 (vintage) | Khai báo trước **một** giao thức chính; giao thức kia là độ nhạy |
| CI theo tháng bỏ qua phương sai huấn luyện | Ghi chú dưới Table 17 | Thêm lặp lại với nhiều hạt giống/mẫu huấn luyện (bootstrap huấn luyện) cho ít nhất blend − base |
| Số khối tháng ít (cửa sổ 2022+) | CI hẹp [+0.0021, +0.0090] | Nêu số tháng; cân nhắc thêm kiểm tra hoán vị |
| Nhiều so sánh | 3 cửa sổ × 2–3 hiệu số + Table 12, 13, 14 | Gom các so sánh khai báo trước vào một họ; các phép còn lại là khám phá |
| Chọn thiết kế sau khi thấy test | Report tự nêu "appeared in earlier diagnostics" | Giữ câu này và thêm vào Limitations; **không đưa kết quả blend thành mệnh đề chính trong Abstract** nếu chưa có kiểm tra tiền cứu |

---

### P8. Độ phủ nhãn và quần thể triển khai &nbsp;&nbsp;*(Ưu tiên: Thấp–Trung bình)*

**[Bằng chứng].** 23,342 sản phẩm có lịch sử hợp lệ; 17,868 (76.5%) có nhãn đầy đủ. Table 13: 5,474 sản phẩm có cửa sổ chưa hoàn tất (1,365/1,172/1,087/971/879 sản phẩm với 0–4 review quan sát), trong đó 479 đã đạt ≥2 review thấp (103 + 168 + 208).

**Nhận xét.**
- 17,868 + 5,474 = 23,342 khớp; 76.5% là phần nhãn trong số sản phẩm có ≥ 10 review, khác với "18.9% parents" ở phần trước (mẫu số 94,319). Nên giải thích rõ hai mẫu số.
- Số liệu dịch chuyển của nhóm 10–14 review (trung vị lịch sử 694 so với 280 ngày; điểm trung vị 0.155 so với 0.127) đã **biến mất khỏi report** (chỉ còn câu định tính). Khôi phục.
- Quần thể triển khai thực tế chính là 5,474 sản phẩm này (và sản phẩm mới). Có thể trình bày một **"shadow run"**: chạy `queue` trên 1,365 sản phẩm chưa có review tương lai, nêu tỷ lệ bị gắn cờ theo luật chi phí và 10 sản phẩm hàng đầu (không có nhãn nên chỉ minh họa).
- Với 479 sản phẩm đã là RISK chắc chắn, có thể làm kiểm tra hợp lý: điểm của chúng so với các sản phẩm còn lại cùng số review quan sát (AUC mô tả); kết quả này không thay thế đánh giá nhưng cho thêm bằng chứng gián tiếp ở quần thể gần triển khai.

---

### P9. Các tồn đọng từ lần 4 ảnh hưởng đến độ tin cậy của pipeline &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

Những điểm sau chưa thay đổi và vẫn là điểm yếu của pipeline/đánh giá (chi tiết ở đánh giá lần 4, mục P3–P10):

- **MiniLM** vẫn được báo như một kết quả âm dù thiết kế yếu (chỉ 3 title cuối + 1 body, 48 token, nối thẳng 384 chiều). Nên làm lại theo khuôn stacking hoặc ghi rõ hạn chế.
- **Quy tắc dung sai −0.001** không thể đạt được với CI Nadeau–Bengio (nửa độ rộng không dưới ≈ 0.003); dùng bootstrap ghép cặp cho kiểm tra không-kém hơn hoặc đổi dung sai.
- **Step 2 Weka**: cây 3 lá (accuracy ≈ 83.7%, mình tính, ngang mọi mô hình), RandomForest depth-6 không có số.
- **Hệ số có dấu lạ** (`reviews since low`, `recent3 mean` dương) chưa được giải thích; Fig 7 chỉ hiển thị 7 hệ số.
- **Lát cắt `low_count`**: caption Table 11 trỏ tới cột "AP lift" không tồn tại; specialist vẫn so với CatBoost.
- **Split theo cụm** lẫn yếu tố 5-fold; chưa có đối chứng 5-fold ngẫu nhiên.

---

### P10. Tái lập và vận hành &nbsp;&nbsp;*(Ưu tiên: Trung bình)*

- **[Bằng chứng]** Có lệnh `study_model.py queue`, `study_v4.py --verify`, `study_v3_report.py --study-v4 --output report_reproduced.pdf`: tái tạo report từ artefact là điểm cộng lớn. Nhưng tên file mang số phiên bản (v3, v4); cần README ánh xạ "file → vai trò" để người chấm không bối rối.
- **[Bằng chứng]** Unix launcher vẫn "unverified on Linux".
- Thiếu bằng chứng so khớp kết quả giữa đường dẫn tương đối và tuyệt đối, và danh sách file nhị phân của bundle triển khai (Logistic text, calibration, ngưỡng); template/đề yêu cầu.
- Appendix A.1 mô tả hàng đợi nhưng **không có ví dụ đầu ra**; thêm một ví dụ (rank, score, selected).
- Nêu cấu hình triển khai: ngưỡng 0.2569 hay (nếu đổi) hiệu chuẩn + 0.25; nơi lưu; cách cập nhật.

---

## A.4. Lộ trình cải thiện đề xuất

| Bước | Việc làm | Công sức | Tác động kỳ vọng | Ghi chú |
|---:|---|---|---|---|
| 1 | Một phép đo forward gộp (rolling origin hàng năm, bootstrap ghép cặp theo tháng) cho text − base, ctx − base, blend − base | 1 ngày | Kết luận có lực; thay cho 3 cửa sổ | P1 |
| 2 | Chọn trọng số blend (hoặc hệ số co s) bằng OOF trên tập fit | 0.5 ngày | Giảm phương sai; có thể tăng AP forward nhỏ [Giả thuyết] | P2 |
| 3 | Chính sách: sigmoid + 0.25 vào bundle; thêm prevalence/No alerts/Alert all, CI cho Table 18 | 0.5 ngày | Chi phí thấp hơn khi prior shift; report chắc hơn | P3 |
| 4 | F2 + F3 (kích thước fit, learning curve) | 1 ngày | Biết text có cần nhiều dữ liệu không | P1, P4 |
| 5 | Ứng viên tinh gọn (hist + dispersion + recency + text co) | 1 ngày | Bền hơn, nhanh hơn | P6 |
| 6 | Khôi phục số liệu dịch chuyển nhóm 10–14 review; shadow run `queue` | 0.5 ngày | Quần thể triển khai rõ hơn | P8 |
| 7 | Dọn các tồn đọng của lần 4 (RandomForest, specialist, MiniLM, dung sai, hệ số) | 1–1.5 ngày | Giảm điểm yếu hiển nhiên | P9 |
| 8 | Bằng chứng tái lập (đường dẫn, file nhị phân, Linux, README tên file) | 0.5 ngày | Giảm rủi ro khi chấm | P10 |

**Nguyên tắc giữ nguyên:** mọi bước học (calibration, trọng số, ngưỡng) chỉ dùng dữ liệu trước thời điểm dự đoán; cross-fit theo sản phẩm; khai báo trước giao thức chính và quy tắc triển khai; báo cả kết quả âm.

---

# PHẦN B — REPORT

## B.1. Tồn đọng từ lần 4 (chưa được sửa) và lỗi mới

| Vị trí | Vấn đề | Tình trạng |
|---|---|---|
| Toàn report | **Không có đóng góp từng thành viên** | Vẫn thiếu (lần 4) |
| 5.3 | Câu vỡ: "paired ΔAP over Logistic text was with time −0.0045 […], decay +0.0046 […], catalog +0.0026" | Chưa sửa |
| Table 6 caption | "Holm covers all **v3** feature trials" | Chưa sửa |
| 5.1 | "The **v3 workers** ran on…" | Chưa sửa |
| Table 18 | Cột "**v3 cut**", caption "Old cost uses the **v3 cutoff**" | **Mới** |
| 5.6 | "the **previously** fitted threshold" | **Mới** |
| 4.4 | "the **previously** validated Logistic design" | Chưa sửa |
| Table 11 caption | "AP lift equals AP divided by slice prevalence" nhưng không có cột | Chưa sửa |
| Table 16 caption | "The text-minus-context contrast isolates…" nhưng không có cột | **Mới** |
| 3.1 | "Depth-six RandomForest was another fixed outer comparator" không có kết quả | Chưa sửa |
| 3.2/Table 3 | ARFF có 3 dòng, Table 3 có 2 sản phẩm | Chưa sửa |
| Table 12 | Hàng 2022 và 2022+ giống hệt | Chưa sửa |
| Table 4 caption | "Ten **locked** folds" | Chưa sửa |
| Abstract | Hai con số cho Logistic text (0.5323 và 0.533); "saved 34%" (tính ra 33.5%) | Chưa sửa |
| Conclusion RQ2 | "less stable on later decisions" | Chưa sửa |
| Appendix A | Thiếu bằng chứng khớp đường dẫn tương đối/tuyệt đối; thiếu danh sách file nhị phân triển khai | Chưa sửa |
| Fig 5 | Chưa có CI cho hiệu số so với Logistic base | Chưa sửa |
| Appendix lệnh | `study_v3_weka`, `study_v3_report.py`, `study_v4.py`, `runs\study_v4` | Giải thích trong README |

---

## B.2. Nội dung và lập luận (phần mới và liên quan)

### B.2.1. Abstract

- **Quá dày:** 12 dòng với khoảng 12 con số và 3 giao thức (30 split, 10 fold, 5 cutoff, "fixed-vintage 2022+") mà người đọc không có định nghĩa.
- **Câu mới "In the fixed-vintage 2022+ replay, the validation-selected blend changed AP by +0.006 versus text."**:
  - chỉ nêu cửa sổ thuận lợi nhất (CI > 0); hai cửa sổ còn lại là +0.012 [+0.004, +0.020] và −0.002 [−0.010, +0.006];
  - "blend" chưa định nghĩa (trong Table 4 "Rank blend" là Logistic + CatBoost, khác hoàn toàn);
  - 5.6 tự nhận là hồi cứu và test windows đã được nhìn thấy trước.
- Đề xuất: Abstract nêu đủ ba cửa sổ hoặc bỏ câu này; chuyển chi tiết sang 5.6.

### B.2.2. Kết luận chưa phản ánh 5.6

- RQ2 vẫn "less stable" dù 5.6 đã thêm bằng chứng (text − base: −0.0082, +0.0088, −0.0014; blend − base luôn dương).
- Đoạn mới ("The fixed-vintage replay tested … We kept the full Logistic text bundle …") **mô tả quy trình**, không nêu phát hiện, không giải thích vì sao giữ text thay vì blend/base, và không nêu quyết định về ngưỡng/hiệu chuẩn.
- RQ3 vẫn dựa trên điểm thô; chưa nêu chi phí theo từng cửa sổ.
- Gợi ý: một bảng "Quyết định triển khai" gồm *thành phần → lựa chọn → bằng chứng → rủi ro* (mô hình: Logistic text/blend/base; ngưỡng: 0.25 hiệu chuẩn hay 0.2569 thô; sức chứa: queue).

### B.2.3. Thuật ngữ nhập nhằng

| Thuật ngữ | Dùng cho | Gợi ý |
|---|---|---|
| "blend" | (a) Rank blend Logistic + CatBoost (Table 4–5); (b) trộn điểm base + text theo trọng số (5.6, Abstract, Table 16–17) | (a) "rank ensemble"; (b) "base–text mixture" |
| "fixed-vintage", "frozen-vintage", "frozen" | Cùng 5.6; "frozen" còn dùng cho "frozen cost threshold" và "froze both Appliances models" | Chọn "fixed-vintage" cho mô hình; "pre-2018 threshold" cho ngưỡng |
| "base", "context", "text" | Định nghĩa rải rác | Định nghĩa một lần trước Table 4 |
| "forward refit" vs "vintage" | Hai giao thức forward | Một bảng so sánh giao thức (huấn luyện lại/đóng băng; khoảng thời gian cách; dữ liệu fit) |
| "origin" | Mốc dự đoán trong 5.6 | Thêm sơ đồ thời gian (fit → validation → test) |

### B.2.4. Cấu trúc và độ dày

- Report đã dài 15 trang, 19 bảng, 8 hình; phần 4–5 gồm ≥ 50 phép so sánh. Câu chuyện chính (J48 → Logistic → text trong CV; bằng chứng forward; chính sách) bị chìm.
- Đề xuất cấu trúc: thân bài 10–11 trang; mục **"Key findings"** (5–6 gạch) ở đầu mục 6; các thí nghiệm âm gom vào một bảng và Appendix; 5.6 giữ Table 16–18 nhưng thêm một hình AP/chi phí theo cửa sổ.
- Giọng văn phòng thủ ("nominal", "exploratory", "descriptive") nên được gộp vào một quy ước ở phần phương pháp.

### B.2.5. Chi tiết 5.6

- "Rolling origins (Tashman, 2000)" dẫn đúng; nhưng chưa nêu **ngày origin** cụ thể và quy tắc "fit parents whose review 15 preceded January 1 of the previous year" → thêm sơ đồ.
- Table 16: Fit n, Val n, Test n nhưng thiếu prevalence và số RISK; thêm.
- Table 17: nêu số tháng mỗi cửa sổ; thêm hàng "blend − base".
- Table 18: thêm prevalence, No alerts, Alert all, CI; thêm alert rate cho ngưỡng sigmoid.
- Câu "This cost reduction requires capacity for additional reviews" tốt; nên kèm số tuyệt đối (số sản phẩm được cảnh báo thêm).

---

## B.3. Đối chiếu với template và đề bài

| Yêu cầu | Hiện trạng | Mức |
|---|---|---|
| 1. Introduction | Có; pipeline figure có | Đạt |
| 2.1–2.3 Dữ liệu, làm sạch, biến đổi | Có Table 1–3, Fig 2–3 | Đạt |
| 3.1–3.3 Weka | Có cây, ARFF, tie diagnostics; RandomForest thiếu số | Gần đạt |
| 4.1–4.4 Improvement | Có; dày | Đạt |
| 5.1–5.6 Evaluation | Rất đầy đủ; kết luận chưa theo kịp | Đạt (cần chỉnh) |
| 6 Conclusions + lessons + limitations | Có nhưng chưa phản ánh 5.6; chưa nêu quyết định triển khai | Gần đạt |
| 7 References | Thêm Cawley, Elkan, Tashman; vẫn thiếu vài nguồn | Gần đạt |
| Appendix (lệnh, schema, output, queue) | Có; thiếu bằng chứng đường dẫn và file nhị phân triển khai | Gần đạt |
| File nhị phân theo tên phương pháp | `DECISIONTREE.model`, `WEKA_LOGISTIC.model`; bundle triển khai chưa liệt kê tên file | Gần đạt |
| **Hợp tác (20 điểm)** | **Không có đóng góp thành viên** | **Thiếu** |

---

## B.4. Hình, bảng, bố cục

| Vấn đề | Chi tiết | Gợi ý |
|---|---|---|
| **Mục 5.6 chỉ có bảng** | Ba bảng số liệu dày, không có hình | Thêm một hình (AP và chi phí theo cửa sổ cho base/context/text/mixture, kèm CI) |
| **Sơ đồ thời gian** | Giao thức fit/validation/test khó hình dung | Thêm sơ đồ trục thời gian cho 3 origin |
| **Table 16** | Caption nhắc cột không tồn tại; thiếu hiệu số và CI | Thêm cột text − base, blend − base |
| **Table 18** | Thiếu prevalence và mốc đối chiếu | Thêm |
| **Khoảng trắng** | Trang 3 (ARFF đẩy sang trang 4), trang 5 (nửa trang trống sau Fig 4), trang 9 | Điều chỉnh vị trí float |
| **Hình 1** | Chưa có nhánh policy/queue, calibration, vintage | Thêm các khối này |
| **Fig 5, Fig 7** | Chưa có CI/chưa cập nhật | Xem lần 4 |
| **Table 4** | Cột "Fit ms" loại trừ dựng đặc trưng (36.4 s) | Thêm cột "feature/stack ms" |
| **Số bảng** | Table 19 (schema) sau Table 18; tham chiếu chéo nhiều | Kiểm tra mọi tham chiếu bảng/hình |

---

## B.5. Nội dung nên bổ sung

1. **Team contributions** (ưu tiên số 1).
2. Bảng **"Quyết định triển khai"** (B.2.2).
3. **Phép đo forward gộp** và CI cho text − base, context − base, blend − base (P1).
4. Prevalence, "No alerts", "Alert all" cho từng cửa sổ trong Table 18.
5. Bằng chứng **đường dẫn tương đối/tuyệt đối** và danh sách **file nhị phân của bundle**.
6. Ví dụ đầu ra của `queue`.
7. Giải thích hai mẫu số 18.9% và 76.5%; khôi phục số liệu dịch chuyển 694/280 ngày.
8. Một đoạn **Limitations** gộp: forward test, giao thức chọn sau khi thấy test, blend/weight chưa kiểm tra tiền cứu, Gift Cards nhỏ, cụm tiêu đề thô.
9. README ánh xạ tên file `v3/v4` sang vai trò.

---

## B.6. Tài liệu tham khảo

| Vấn đề | Gợi ý |
|---|---|
| Thêm mới: Cawley & Talbot, Elkan, Tashman | Đã dùng đúng trong 5.6 |
| Thiếu nguồn cho **sigmoid calibration** | Platt (1999), *Probabilistic outputs for support vector machines…* |
| Thiếu nguồn cho SimpleLogistic | Landwehr, Hall & Frank (2005), *Logistic model trees* |
| MiniLM chỉ có model card | Reimers & Gurevych (2019) hoặc Wang et al. (2020) |
| Bagging, RandomForest, elastic net, MiniBatchKMeans | Breiman (1996, 2001), Zou & Hastie (2005), Sculley (2010) nếu nhắc tên |
| Block bootstrap theo tháng | Kunsch (1989) hoặc Politis & Romano (1994) nếu mô tả là block bootstrap |
| `McAuley Lab (n.d.)` | Thêm năm nếu có |

---

## B.7. Gợi ý viết lại

**Abstract (gợi ý, ngắn gọn hơn, nêu đủ cửa sổ):**

> We predicted whether at least two of an Amazon Appliances product's next five reviews would be rated one or two stars, using only its first ten reviews. Of 17,868 eligible products, 3,366 (18.84%) were positive. A Weka J48 tree reached average precision (AP) 0.382; Weka SimpleLogistic reached 0.512; and a ridge Logistic model with cross-fitted review text reached 0.533 (30 paired splits: 0.532), about 86% of the normalized AP of a latent-risk simulation (0.589). CatBoost did not help (−0.0028, corrected 95% CI [−0.0080, +0.0024]). Text improved AP by +0.021 over rating-only Logistic in cross-validation, but not reliably on forward windows (−0.008, +0.009, −0.001 for fixed-vintage models); mixing text with the rating-only score was at least as good as the rating-only score in all three windows (+0.004 to +0.007). Calibrated scores with a 0.25 cutoff lowered 3:1 expected cost relative to a fixed cutoff in all three windows. Reviewing the top 5% of products gave 75.0% precision and 20.1% recall. Code: <URL>.

**RQ2 (gợi ý):**

> RQ2. Text added +0.0178 AP to Logistic context in cross-validation and +0.0128 when title clusters were held out. On forward windows it did not reliably transfer: text minus the rating-only model was −0.0082, +0.0088 and −0.0014 for fixed-vintage models and −0.003, +0.012 and −0.001 when refit. A validation-weighted mixture of the rating-only and text scores was above the rating-only score in all three windows (+0.0038, +0.0068, +0.0043) but these differences have no interval yet. Sequence patterns, auxiliary review scores, lexicon counts and embeddings added nothing measurable.

**Đoạn thay cho "We kept the full Logistic text bundle…" (gợi ý):**

> The deployed scorer remains the full Logistic text model because its cross-validated and cluster-held-out gains are the only gains established with intervals above zero. Forward evidence is weaker: the base–text mixture was never worse than the rating-only score, and calibrated scores with the cost cutoff 0.25 were cheaper than the pre-2018 cutoff in every window. We therefore recommend deploying calibrated scores with the 0.25 cutoff and a capacity-limited queue, and treat the mixture as a candidate requiring a prospective holdout.

---

## B.8. Checklist trước khi nộp

**Nội dung**
- [ ] Có bảng đóng góp từng thành viên.
- [ ] Abstract nêu đủ ba cửa sổ forward hoặc bỏ câu về blend 2022+; định nghĩa "mixture".
- [ ] RQ2 và đoạn kết luận 5.6 nêu phát hiện và quyết định triển khai.
- [ ] Chính sách triển khai nhất quán với Table 18 (hiệu chuẩn + 0.25 hoặc giải thích vì sao không).
- [ ] Table 17 có blend − base; Table 18 có prevalence/No alerts/Alert all/CI.
- [ ] Sửa 5.1 (hiệu chuẩn chỉ không cần thiết trong CV).

**Lỗi tồn đọng**
- [ ] Câu vỡ ở 5.3.
- [ ] Xóa "v3/v4/previously" trong văn bản (Table 6, 5.1, 4.4, Table 18, 5.6).
- [ ] Caption Table 11 và Table 16.
- [ ] RandomForest depth-6: thêm số hoặc bỏ.
- [ ] ARFF khớp Table 3; hàng 2022/2022+ trùng.
- [ ] Thống nhất 0.5323/0.533; "34%" → "33%".
- [ ] "locked folds", "frozen/fixed vintage", "blend".

**Template/đề**
- [ ] Bằng chứng đường dẫn tương đối/tuyệt đối; danh sách file nhị phân triển khai; ví dụ `queue`.
- [ ] README ánh xạ tên file.

**Trình bày**
- [ ] Hình cho 5.6; sơ đồ thời gian; Fig 1 cập nhật.
- [ ] Rút gọn thân bài, chuyển thí nghiệm âm vào bảng/appendix.
- [ ] Bổ sung tham khảo (Platt, Landwehr, MiniLM, …).

---

## Phụ lục — Các phép kiểm tra số liệu mình đã tự làm

| Kiểm tra | Kết quả |
|---|---|
| 17,868 + 5,474 = 23,342; 17,868 / 23,342 = 76.55% | Khớp 5.4 |
| Table 13: 1,365 + 1,172 + 1,087 + 971 + 879 = 5,474; 1,172 + 1,087 + 971 + 879 = 4,109 (khớp "4,109 partly observed") | Khớp |
| Table 13: 103 + 168 + 208 = 479 sản phẩm đã đủ điều kiện RISK (8.75% của 5,474) | Do mình tính |
| Table 17: blend − text = 0.4592 − 0.4472 = +0.0120; 0.5259 − 0.5279 = −0.0020; 0.6030 − 0.5973 = +0.0057 | Khớp |
| text − base: 0.4472 − 0.4554 = −0.0082; 0.5279 − 0.5191 = +0.0088; 0.5973 − 0.5987 = −0.0014 | Do mình tính |
| context − base: +0.0020; +0.0064; −0.0137 | Do mình tính |
| blend − base: +0.0038; +0.0068; +0.0043 | Do mình tính |
| Trung bình theo n của text − base: vintage ≈ +0.0007; refit (Table 12) ≈ +0.0041 | Thô (AP không cộng được) |
| Prevalence 2018–19 ≈ (0.211×11,849 − 0.235×7,565)/4,284 ≈ 16.9%; 2020–21 ≈ (0.235×7,565 − 0.244×2,247)/5,318 ≈ 23.1% | Mình suy từ Table 12 |
| No alerts: 3 × prevalence ≈ 0.506, 0.694, 0.732; tiết kiệm của sigmoid ≈ 24%, 32%, 41% | Mình tính |
| Table 12 vs 16 (text − base): −0.003 vs −0.0082; +0.012 vs +0.0088; −0.001 vs −0.0014 | Khớp dấu 3/3 |
| Entropy tiên nghiệm: H(0.1884) = 0.4838; H(0.244) = 0.5556; log-loss skill = 1 − 0.3930/0.4838 = 18.8%; 1 − 0.4514/0.5556 = 18.8% | Do mình tính |
| Brier skill: 1 − 0.1210/0.1529 = 20.9%; 1 − 0.1434/0.1845 = 22.3% | Do mình tính |
| SD AP ngoại suy: 0.0336 × √(1,787/649) ≈ 0.056; × √(1,787/1,496) ≈ 0.037; × √(1,787/1,601) ≈ 0.036 | Ước lượng thô |
| Tiết kiệm chi phí 2018–19: ngưỡng đóng băng 0.405 vs sigmoid 0.385 (−0.020); 2020–21: 0.530 vs 0.474 (−0.056); 2022+: 0.461 vs 0.432 (−0.029) | Khớp Table 18 |
| Abstract: (0.565 − 0.376)/0.565 = 33.5% | Abstract ghi 34% |

Bộ số liệu nhất quán nội bộ. Đây là bản report mạnh về phương pháp; điểm cần hoàn tất không còn là thêm thí nghiệm mà là **(1) đưa bằng chứng mới vào kết luận và cấu hình triển khai, (2) dọn các lỗi tồn đọng, (3) bổ sung phần đóng góp thành viên.**
