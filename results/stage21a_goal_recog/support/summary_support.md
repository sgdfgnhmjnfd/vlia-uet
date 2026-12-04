# summary_support: goal-conditioned support-task execution (Stage 21A Phần B, nhánh bổ sung)

Tên thí nghiệm: **goal-conditioned support-task execution**. Robot luôn bắt đầu từ cảnh gốc LIBERO-Goal, không quan sát trạng thái người vừa tạo ra; `support_action` là nhãn mức mục tiêu từ bảng cố định. Không phải "robot hỗ trợ người" hay "collaborative assistance". G02 không có task hỗ trợ (ngoài mẫu số 216); G01 chỉ gần đúng (ngoài câu kết luận chính).

Mọi số là **mô tả** (không có luật PASS/FAIL). CI 95%: bootstrap cụm theo clip (B = 10000, seed = 0; 108 clip / 216 đơn vị, 96 clip / 192 đơn vị khi bỏ G01).

## Tỉ lệ thành công: chính (216, G01 gần đúng)

| điều kiện | thành công | tỉ lệ [CI 95%] |
|---|---:|---|
| L-support | 167/216 | 77.3% [71.3, 82.9] |
| S-oracle | 166/216 | 76.9% [70.8, 82.9] |
| S-person | 36/216 | 16.7% [10.6, 23.1] |
| S-scene | 13/216 | 6.0% [2.3, 10.6] |

| hiệu cặp theo đơn vị | điểm [CI 95%] |
|---|---|
| S-person − S-scene | +10.6 pp [+4.2, +17.6] |
| S-oracle − S-person | +60.2 pp [+51.9, +68.5] |

## Tỉ lệ thành công: bỏ G01 (192) — phạm vi kết luận chính

| điều kiện | thành công | tỉ lệ [CI 95%] |
|---|---:|---|
| L-support | 153/192 | 79.7% [74.0, 85.4] |
| S-oracle | 156/192 | 81.2% [75.5, 86.5] |
| S-person | 31/192 | 16.1% [9.9, 22.9] |
| S-scene | 9/192 | 4.7% [1.0, 9.4] |

| hiệu cặp theo đơn vị | điểm [CI 95%] |
|---|---|
| S-person − S-scene | +11.5 pp [+4.2, +19.3] |
| S-oracle − S-person | +65.1 pp [+56.8, +73.4] |

## ĝ = G02 (tính thất bại, không rollout, trong mẫu số)

| điều kiện | /216 | /192 bỏ G01 |
|---|---:|---:|
| S-person | 20 (9.3%) | 18 (9.4%) |
| S-scene | 72 (33.3%) | 64 (33.3%) |

## Phụ: chỉ các đơn vị có ĝ ≠ G02

| điều kiện | mẫu số | tỉ lệ [CI 95%] | S-oracle trên cùng đơn vị |
|---|---:|---|---|
| S-person | 196 | 18.4% [11.7, 25.5] | 77.6% [71.4, 83.7] |
| S-oracle − S-person (ĝ ≠ G02) | 196 | +59.2 pp [+50.5, +67.9] | |
| S-scene | 144 | 9.0% [3.5, 16.0] | 79.2% [72.2, 86.1] |
| S-oracle − S-scene (ĝ ≠ G02) | 144 | +70.1 pp [+61.1, +78.5] | |

## Phụ: theo task hỗ trợ t (S-oracle và L-support lấy lại từ B1)

| S(g) | t | câu | đơn vị | S-oracle | L-support |
|---|---:|---|---:|---:|---:|
| G02 | 3 | open the top drawer and put the bowl inside | 24 | 10/24 | 14/24 |
| G03 | 8 | put the bowl on the plate | 48 | 38/48 | 38/48 |
| G04 | 1 | put the bowl on the stove | 24 | 20/24 | 19/24 |
| G05 | 4 | put the bowl on top of the cabinet | 48 | 44/48 | 42/48 |
| G06 | 6 | put the cream cheese in the bowl | 24 | 12/24 | 12/24 |
| G08 | 2 | put the wine bottle on top of the cabinet | 24 | 20/24 | 19/24 |
| G10 | 7 | turn on the stove | 24 | 22/24 | 23/24 |

S-oracle (VLIA) và L-support (baseline) là hai model khác nhau: so sánh chỉ để mô tả, không dùng để kết luận về nhận diện.

## Phép xấp xỉ (mô hình, không phải kiểm định)

Dự báo = Σ_u 1[S(ĝ_u) = S(g_u)] × p_oracle(t_u) / N, với p_oracle(t) = thành công S-oracle trên task t.

| điều kiện | phạm vi | dự báo | thật |
|---|---|---:|---:|
| S-person | chính (216, G01 gần đúng) | 17.1% | 16.7% |
| S-person | bỏ G01 (192) — phạm vi kết luận chính | 16.7% | 16.1% |
| S-scene | chính (216, G01 gần đúng) | 5.2% | 6.0% |
| S-scene | bỏ G01 (192) — phạm vi kết luận chính | 4.1% | 4.7% |

Giả định: (a) token chọn sai task → không hoàn thành task đúng; (b) chọn đúng task → thành công không phụ thuộc ĝ đúng hay không; (c) bỏ qua dao động GPU.
**Kiểm (a)** trên rollout mới (chọn sai task): 0/188 khóa duy nhất thành công (0.0%); theo đơn vị × điều kiện: 0/268 (0.0%). Crash (2 lần) tính thất bại: 0.

## Ghi chú bắt buộc (PREREG_SUPPORT §7)

- S-oracle và L-support **lấy lại từ B1**, nên không phải lần đo độc lập với G1. Không cộng chúng thành bằng chứng mới cho G1.
- Ánh xạ nhiều-một và việc dùng lại kết quả làm nhiều đơn vị support dùng chung cùng một kết quả (cùng t, i, token, hoặc cùng u′). Bootstrap vẫn theo cụm clip (clip của đơn vị support), nên không tính đến sự phụ thuộc giữa các clip dùng chung một kết quả.
- Ở các đơn vị chọn đúng task, S-person = S-oracle theo cách dựng. Hiệu S-oracle − S-person vì thế chỉ đến từ các đơn vị chọn sai task hoặc ĝ = G02; giả định (b) đúng theo cách dựng.
- Câu chuẩn của task = câu suy ra từ tên file bddl (trùng npz, là câu B1 đã dùng); trường `:language` trong bddl khác ở 5 task (xem DEVIATIONS_SUPPORT.md).

## Nguồn kết quả

| điều kiện | B1_T-oracle | B1_L-oracle | moi | G02_that_bai |
|---|---:|---:|---:|---:|
| L-support | 0 | 216 | 0 | 0 |
| S-oracle | 216 | 0 | 0 | 0 |
| S-person | 54 | 0 | 142 | 20 |
| S-scene | 18 | 0 | 126 | 72 |

Rollout mới: 188 khóa duy nhất; crash 0.
