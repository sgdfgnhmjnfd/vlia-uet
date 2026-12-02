# STAGE 22 — KIỂM TOÁN THỐNG KÊ ĐỘC LẬP (STATISTICAL AUDIT)

Toàn bộ các con số dưới đây được tính toán lại độc lập từ `predictions_siglip.csv` (1,440 dòng) và `predictions_videomae.csv` (1,440 dòng) trên nhánh `claude/stage21a-goal-recog` (`results/stage22_goal_recognition_ego_ext/`), sau đó đối chiếu với toàn bộ CSV báo cáo và `REPORT.md`. Mọi phân tích ngoài giao thức gốc (McNemar exact test, Holm-Bonferroni, Cohen's `h`/`g`, bootstrap phân tầng theo session/goal, t-CI cấp session `df=2`, so sánh giữa các mốc thời gian `p75 vs p100`, và tách nhóm trước/sau `t_end_s`) đều được gắn nhãn rõ **`[EXPLORATORY]`**.

---

## 1. Đối chiếu toàn vẹn số học giữa dự đoán thô và các file báo cáo

- **Kiểm tra nội tại `predictions_siglip.csv` & `predictions_videomae.csv` (2,880 dòng):**
  - `0` lỗi khớp `clip_id`/`session`/`ground_truth` với `labels_all.csv`.
  - `0` lỗi tổng xác suất (`|sum(scores) - 1| <= 1e-6`).
  - `0` lỗi `argmax(scores) == predicted_goal` và `correct == (predicted_goal == ground_truth)`.
- **Đối chiếu từng bảng (ngưỡng `1e-12`):**
  - `summary_by_view.csv` (24 dòng): **0 sai khác**. *(Lưu ý: vì 10 lớp cân bằng tuyệt đối 12 clip/lớp, `accuracy == balanced_accuracy` ở mọi ô.)*
  - `per_session.csv` (72 dòng) & `c_choices.json`: **0 sai khác**.
  - `per_goal.csv` (240 dòng): **0 sai khác**.
  - 24 file `confusion_matrix_*.csv` (2,400 ô): **0 sai khác**.
  - Cổng tái lập `results/stage22_goal_recognition/summary.csv` & `paired_comparison.csv` (`tren`): **0 sai khác**.
  - Tái chạy công thức `bootstrap_compare()` (`B = 10,000, seed = 0`) trên 12 cặp phương pháp và 24 cặp góc nhìn: **0 sai khác**.
- **Lỗi báo cáo phát hiện trong `paired_comparison_*.csv` và `REPORT.md`:**
  - Hàm `bootstrap_compare()` ghi **`da.mean()` (trung bình mẫu bootstrap)** vào cột `siglip_minus_videomae` và `a_minus_b` thay vì hiệu quan sát chính xác `acc_a - acc_b`. Điều này tạo ra sai lệch nhất quán `0.005–0.12 pp` giữa cột hiệu và hiệu hai cột độ chính xác (ví dụ: `SigLIP ego - tren p25` có `acc_a = acc_b = 15.83%`, hiệu đúng = `+0.00%`, nhưng `REPORT.md` và CSV ghi `-0.12%`; `tren p25` hiệu đúng `-5.00%` ghi thành `-4.92%`; `ego p75` hiệu đúng `-56.67%` ghi thành `-56.73%`).

---

## 2. Bảng tổng hợp mở rộng cho từng mô hình, góc nhìn và mốc quan sát

*(Cột `Acc`, `F1` tái tạo khớp báo cáo gốc; `Kappa`, `Top-2`, `NLL`, `Brier`, `Clip Boot 95% CI`, `Session SD` là thống kê kiểm toán bổ sung `[EXPLORATORY]`.)*

| Method | View | Window | Đúng/120 | Acc (=BalAcc) | Macro-F1 | Kappa | Top-2 | NLL | Brier | Clip Boot 95% CI `[EXPL]` | `s1 / s2 / s3` (%) | Sess Range / SD |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---|---|---:|
| SigLIP | `tren` | `p25` | 19/120 | 15.83% | 0.146 | 0.065 | 24.2% | 3.297 | 1.108 | `[10.0%, 22.5%]` | 15.0 / 20.0 / 12.5 | 7.5 / 3.8 pp |
| SigLIP | `tren` | `p50` | 28/120 | 23.33% | 0.225 | 0.148 | 39.2% | 3.122 | 1.028 | `[15.8%, 30.8%]` | 25.0 / 20.0 / 25.0 | 5.0 / 2.9 pp |
| SigLIP | `tren` | `p75` | 42/120 | 35.00% | 0.343 | 0.278 | 55.0% | 2.810 | 0.912 | `[26.7%, 43.3%]` | 35.0 / 37.5 / 32.5 | 5.0 / 2.5 pp |
| SigLIP | `tren` | `p100` | 46/120 | 38.33% | 0.384 | 0.315 | 53.3% | 2.949 | 0.901 | `[30.0%, 47.5%]` | 32.5 / 42.5 / 40.0 | 10.0 / 5.2 pp |
| SigLIP | `ego` | `p25` | 19/120 | 15.83% | 0.145 | 0.065 | 32.5% | 2.789 | 1.016 | `[10.0%, 22.5%]` | 12.5 / 17.5 / 17.5 | 5.0 / 2.9 pp |
| SigLIP | `ego` | `p50` | 47/120 | 39.17% | 0.380 | 0.324 | 55.0% | 2.912 | 0.952 | `[30.0%, 47.5%]` | 45.0 / 45.0 / 27.5 | 17.5 / 10.1 pp |
| SigLIP | `ego` | `p75` | 47/120 | 39.17% | 0.392 | 0.324 | 58.3% | 1.799 | 0.752 | `[30.8%, 47.5%]` | 32.5 / 52.5 / 32.5 | 20.0 / 11.5 pp |
| SigLIP | `ego` | `p100` | 50/120 | 41.67% | 0.412 | 0.352 | 62.5% | 2.148 | 0.845 | `[33.3%, 50.8%]` | 35.0 / 55.0 / 35.0 | 20.0 / 11.5 pp |
| SigLIP | `tren+ego` | `p25` | 21/120 | 17.50% | 0.165 | 0.083 | 26.7% | 3.205 | 1.074 | `[10.8%, 24.2%]` | 20.0 / 17.5 / 15.0 | 5.0 / 2.5 pp |
| SigLIP | `tren+ego` | `p50` | 39/120 | 32.50% | 0.317 | 0.250 | 50.0% | 2.213 | 0.869 | `[24.2%, 40.8%]` | 35.0 / 35.0 / 27.5 | 7.5 / 4.3 pp |
| SigLIP | `tren+ego` | `p75` | 44/120 | 36.67% | 0.355 | 0.296 | 60.8% | 2.233 | 0.797 | `[28.3%, 45.0%]` | 35.0 / 45.0 / 30.0 | 15.0 / 7.6 pp |
| SigLIP | `tren+ego` | `p100` | 54/120 | 45.00% | 0.458 | 0.389 | 63.3% | 1.731 | 0.697 | `[35.8%, 54.2%]` | 37.5 / 65.0 / 32.5 | 32.5 / 17.5 pp |
| **VideoMAE** | `tren` | `p25` | 25/120 | 20.83% | 0.174 | 0.120 | 29.2% | 3.482 | 1.053 | `[14.2%, 28.3%]` | 15.0 / 32.5 / 15.0 | 17.5 / 10.1 pp |
| **VideoMAE** | `tren` | `p50` | 80/120 | 66.67% | 0.666 | 0.630 | 83.3% | 1.155 | 0.462 | `[58.3%, 75.0%]` | 57.5 / 70.0 / 72.5 | 15.0 / 8.0 pp |
| **VideoMAE** | `tren` | `p75` | 99/120 | 82.50% | 0.822 | 0.806 | 95.0% | 0.797 | 0.355 | `[75.8%, 89.2%]` | 82.5 / 87.5 / 77.5 | 10.0 / 5.0 pp |
| **VideoMAE** | `tren` | `p100` | 93/120 | 77.50% | 0.774 | 0.750 | 87.5% | 0.850 | 0.390 | `[70.0%, 85.0%]` | 60.0 / 92.5 / 80.0 | **32.5 / 16.4 pp** |
| **VideoMAE** | `ego` | `p25` | 53/120 | 44.17% | 0.414 | 0.380 | 64.2% | 1.957 | 0.770 | `[35.0%, 53.3%]` | 45.0 / 45.0 / 42.5 | **2.5 / 1.4 pp** |
| **VideoMAE** | `ego` | `p50` | 103/120 | 85.83% | 0.858 | 0.843 | 95.8% | 0.469 | 0.211 | `[79.2%, 91.7%]` | 85.0 / 87.5 / 85.0 | **2.5 / 1.4 pp** |
| **VideoMAE** | `ego` | `p75` | 115/120 | 95.83% | 0.958 | 0.954 | 100.0% | **0.211** | **0.085** | `[91.7%, 99.2%]` | 97.5 / 95.0 / 95.0 | **2.5 / 1.4 pp** |
| **VideoMAE** | `ego` | `p100` | 109/120 | 90.83% | 0.908 | 0.898 | 98.3% | 0.676 | 0.300 | `[85.0%, 95.8%]` | 92.5 / 90.0 / 90.0 | **2.5 / 1.4 pp** |
| **VideoMAE** | `tren+ego` | `p25` | 46/120 | 38.33% | 0.370 | 0.315 | 60.8% | 2.187 | 0.834 | `[30.0%, 47.5%]` | 35.0 / 52.5 / 27.5 | 25.0 / 12.8 pp |
| **VideoMAE** | `tren+ego` | `p50` | 105/120 | 87.50% | 0.873 | 0.861 | 96.7% | 0.736 | 0.321 | `[81.7%, 93.3%]` | 85.0 / 92.5 / 85.0 | 7.5 / 4.3 pp |
| **VideoMAE** | `tren+ego` | `p75` | 117/120 | 97.50% | 0.975 | 0.972 | 100.0% | 0.327 | 0.113 | `[94.2%, 100.0%]` | 97.5 / 97.5 / 97.5 | 0.0 / 0.0 pp |
| **VideoMAE** | `tren+ego` | `p100` | 112/120 | 93.33% | 0.933 | 0.926 | 97.5% | 0.376 | 0.151 | `[88.3%, 97.5%]` | 95.0 / 92.5 / 92.5 | 2.5 / 1.4 pp |

**Phát hiện quan trọng từ chỉ số hiệu chỉnh (`NLL`, `Brier`) và độ ổn định session:**
1. **`VideoMAE ego` vượt trội về hiệu chỉnh xác suất so với `tren+ego`:** Dù `tren+ego` đúng nhiều hơn `ego` 2 clip ở `p50` và `p75`, `ego` có `NLL` và `Brier` **thấp hơn rõ rệt** (`p50`: `NLL 0.469 vs 0.736`, `Brier 0.211 vs 0.321`; `p75`: `NLL 0.211 vs 0.327`, `Brier 0.085 vs 0.113`). Nguyên nhân: nối đôi chiều (`768 → 1536`) với chỉ 80 mẫu huấn luyện làm tăng độ tự tin sai lệch (overconfidence) dù `C` đã chọn nhỏ.
2. **Độ ổn định xuyên session rất khác nhau giữa `ego` và `tren`:** `VideoMAE ego` giữ biên độ dao động giữa 3 session chỉ đúng **`2.5 pp` (`SD = 1.4 pp`)** ở cả 4 mốc (bất chấp `s1 ego` có khung dọc `608×1080`). Ngược lại, `VideoMAE tren` dao động `10.0–32.5 pp` (`SD = 5.0–16.4 pp`), đặc biệt tụt mạnh ở `s1 p100` (`60.0%` so với `s2 = 92.5%`).

---

## 3. So sánh cặp giữa phương pháp (`SigLIP − VideoMAE`)

*(Hiệu chính xác = `acc_SigLIP - acc_VideoMAE`; `b` = chỉ SigLIP đúng, `c` = chỉ VideoMAE đúng; `p_McN` = exact two-sided McNemar; `p_Holm12` = hiệu chỉnh Holm-Bonferroni cho 12 phép so sánh phương pháp; `h` = Cohen's `h`; `Sess t-CI` = khoảng t 95% theo 3 session `df=2` `[EXPLORATORY]`.)*

| View | Win | Hiệu thật | Báo cáo (boot mean) | Clip 95% CI | Sess-Strat 95% CI `[EXPL]` | Sess t-CI (df=2) `[EXPL]` | `(b, c)` | `p_McN` `[EXPL]` | `p_Holm12` `[EXPL]` | Cohen's `h` |
|---|---|---:|---:|---|---|---|---:|---:|---:|---:|
| `tren` | `p25` | `-5.00%` | `-4.92%` | `[-13.33, +4.17]` | `[-14.17, +4.17]` | `[-21.4, +11.4]` | (12, 18) | `0.362` | `0.362` | `-0.13` |
| `tren` | `p50` | `-43.33%` | `-43.35%` | `[-53.33, -32.50]` | `[-53.33, -32.50]` | `[-66.8, -19.8]` | (6, 58) | `9.0e-12` | `4.5e-11` | `-0.90` |
| `tren` | `p75` | `-47.50%` | `-47.52%` | `[-58.33, -35.83]` | `[-58.33, -35.83]` | `[-53.7, -41.3]` | (8, 65) | `3.2e-12` | `1.9e-11` | `-1.01` |
| `tren` | `p100` | `-39.17%` | `-39.25%` | `[-51.67, -27.50]` | `[-50.85, -26.67]` | `[-67.2, -11.2]` | (14, 61) | `3.8e-08` | `1.5e-07` | `-0.82` |
| `ego` | `p25` | `-28.33%` | `-28.42%` | `[-39.17, -18.33]` | `[-38.33, -18.33]` | `[-37.8, -18.8]` | (7, 41) | `6.2e-07` | `1.9e-06` | `-0.64` |
| `ego` | `p50` | `-46.67%` | `-46.65%` | `[-56.67, -36.67]` | `[-56.67, -36.67]` | `[-70.2, -23.2]` | (4, 60) | `7.4e-14` | `5.2e-13` | `-1.02` |
| `ego` | `p75` | `-56.67%` | `-56.73%` | `[-65.83, -47.50]` | `[-65.00, -47.50]` | `[-87.3, -26.0]` | (1, 69) | `1.2e-19` | `1.3e-18` | `-1.38` |
| `ego` | `p100` | `-49.17%` | `-49.19%` | `[-58.33, -40.00]` | `[-58.33, -40.00]` | `[-79.8, -18.5]` | (1, 60) | `5.4e-17` | `4.8e-16` | `-1.12` |
| `tren+ego` | `p25` | `-20.83%` | `-20.89%` | `[-30.00, -11.67]` | `[-30.00, -10.83]` | `[-51.5, +9.8]` | (7, 32) | `7.0e-05` | `1.4e-04` | `-0.47` |
| `tren+ego` | `p50` | `-55.00%` | `-55.01%` | `[-64.17, -45.83]` | `[-64.17, -45.83]` | `[-65.8, -44.2]` | (1, 67) | `4.7e-19` | `4.7e-18` | `-1.21` |
| `tren+ego` | `p75` | `-60.83%` | `-60.91%` | `[-70.00, -52.50]` | `[-69.17, -51.67]` | `[-79.8, -41.9]` | (0, 73) | `2.1e-22` | `2.5e-21` | `-1.52` |
| `tren+ego` | `p100` | `-48.33%` | `-48.33%` | `[-58.33, -38.33]` | `[-57.50, -38.33]` | `[-93.3, -3.4]` | (4, 62) | `1.0e-14` | `8.0e-14` | `-1.13` |

**Kết luận thống kê phương pháp:** Hiệu ứng VideoMAE vượt SigLIP cực lớn (`|h| = 0.82–1.52` tại `p50–p100`, cỡ hiệu ứng "rất lớn" theo chuẩn Cohen `>= 0.8`), sống sót qua cả Holm-Bonferroni (`p_Holm12 <= 1.5e-7`) và thậm chí qua cả `Sess t-CI` cực bảo thủ với `df = 2` ở toàn bộ 9 ô `p50–p100` và `ego p25`! Riêng `tren p25` không có ý nghĩa (`p = 0.362`).

---

## 4. So sánh cặp giữa các góc nhìn (`ego − tren`, `tren+ego − tren`, `tren+ego − ego`)

### 4.1. VideoMAE (`p_Holm24` hiệu chỉnh trên cả 24 phép so sánh góc nhìn của 2 phương pháp)

| Cặp góc nhìn | Win | Hiệu thật | Báo cáo | Clip 95% CI | Sess-Strat 95% CI `[EXPL]` | Sess t-CI (df=2) `[EXPL]` | `(b, c)` | `p_McN` `[EXPL]` | `p_Holm24` `[EXPL]` | Cohen's `h` |
|---|---|---:|---:|---|---|---|---:|---:|---:|---:|
| `ego − tren` | `p25` | **`+23.33%`** | `+23.38%` | `[+12.50, +34.17]` | `[+12.50, +34.17]` | `[-0.2, +46.8]` | (39, 11) | `9.0e-05` | **`0.0020`** | `+0.51` |
| `ego − tren` | `p50` | **`+19.17%`** | `+19.12%` | `[+10.00, +28.33]` | `[+10.83, +28.33]` | `[+0.2, +38.1]` | (29, 6) | `1.2e-04` | **`0.0023`** | `+0.46` |
| `ego − tren` | `p75` | **`+13.33%`** | `+13.32%` | `[+6.67, +20.00]` | `[+6.67, +20.83]` | `[+0.4, +26.3]` | (18, 2) | `4.0e-04` | **`0.0072`** | `+0.45` |
| `ego − tren` | `p100` | **`+13.33%`** | `+13.27%` | `[+5.00, +21.67]` | `[+5.00, +21.67]` | `[-30.7, +57.4]` | (23, 7) | `0.0052` | `0.0888` (NS) | `+0.37` |
| `tren+ego − tren` | `p25` | `+17.50%` | `+17.56%` | `[+9.17, +25.83]` | `[+9.17, +25.83]` | `[+6.7, +28.3]` | (25, 4) | `1.0e-04` | **`0.0022`** | `+0.39` |
| `tren+ego − tren` | `p50` | `+20.83%` | `+20.81%` | `[+13.33, +29.17]` | `[+13.33, +29.17]` | `[+1.9, +39.8]` | (27, 2) | `1.6e-06` | **`3.9e-05`** | `+0.51` |
| `tren+ego − tren` | `p75` | `+15.00%` | `+14.96%` | `[+9.17, +21.67]` | `[+9.17, +21.67]` | `[+2.6, +27.4]` | (18, 0) | `7.6e-06` | **`1.8e-04`** | `+0.55` |
| `tren+ego − tren` | `p100` | `+15.83%` | `+15.76%` | `[+8.33, +23.33]` | `[+9.17, +23.33]` | `[-28.2, +59.9]` | (22, 3) | `1.6e-04` | **`0.0030`** | `+0.47` |
| `tren+ego − ego` | `p25` | `-5.83%` | `-5.82%` | `[-14.17, +2.50]` | `[-14.17, +2.50]` | `[-35.2, +23.5]` | (11, 18) | `0.265` | `1.000` | `-0.12` |
| `tren+ego − ego` | `p50` | `+1.67%` | `+1.69%` | `[-3.33, +6.67]` | `[-3.33, +6.67]` | `[-5.5, +8.8]` | (6, 4) | `0.754` | `1.000` | `+0.05` |
| `tren+ego − ego` | `p75` | `+1.67%` | `+1.64%` | `[-2.50, +5.83]` | `[-2.50, +5.83]` | `[-1.9, +5.3]` | (4, 2) | `0.688` | `1.000` | `+0.09` |
| `tren+ego − ego` | `p100` | `+2.50%` | `+2.49%` | `[-0.83, +6.67]` | `[-0.83, +6.67]` | `[+2.5, +2.5]` | (4, 1) | `0.375` | `1.000` | `+0.09` |

### 4.2. SigLIP (tóm tắt 12 phép so sánh góc nhìn)

- Duy nhất **`ego − tren` tại `p50`** có clip CI không chứa 0 (`+15.83%`, `[+5.00, +26.67]`, `b=34, c=15`, `p_McN = 0.0094`), nhưng **không còn ý nghĩa sau Holm-Bonferroni (`p_Holm24 = 0.150`)**.
- Tất cả 11 phép so sánh góc nhìn còn lại của SigLIP đều không có ý nghĩa ngay cả chưa hiệu chỉnh (`p_McN = 0.080–1.000`, gồm `ego − tren` tại `p25`: `+0.00%`, `p75`: `+4.17%`, `p100`: `+3.33%`).

### 4.3. So sánh cặp giữa các mốc thời gian cho VideoMAE (`[EXPLORATORY]` — không có trong báo cáo gốc)

| View | So sánh mốc | Hiệu thật | Clip 95% CI | `(b, c)` | `p_McN` | Nhận xét |
|---|---|---:|---|---:|---:|---|
| `tren` | `p75 − p100` | `+5.00%` | `[-4.17, +14.17]` | (19, 13) | `0.377` | **Không có ý nghĩa thống kê** |
| `ego` | `p75 − p100` | `+5.00%` | `[+0.00, +10.83]` | (9, 3) | `0.146` | **Không có ý nghĩa thống kê** |
| `tren+ego` | `p75 − p100` | `+4.17%` | `[-0.83, +9.17]` | (7, 2) | `0.180` | **Không có ý nghĩa thống kê** |
| `tren` | `p75 − p50` | `+15.83%` | `[+6.67, +25.00]` | (26, 7) | `0.0013` | Có ý nghĩa |
| `ego` | `p75 − p50` | `+10.00%` | `[+3.33, +16.67]` | (15, 3) | `0.0075` | Có ý nghĩa |
| `tren+ego` | `p75 − p50` | `+10.00%` | `[+5.00, +15.83]` | (12, 0) | `0.0005` | Có ý nghĩa |

---

## 5. Phân tích lỗi theo từng goal và ma trận nhầm lẫn (VideoMAE)

1. **Cặp nhầm lẫn thống trị ở mọi góc nhìn: `G07 ↔ G08` (đặt chai rượu lên giá vs lên nóc tủ):**
   - Hai tác vụ dùng chung **vật thể mục tiêu (chai rượu)** và chỉ phân định ở đích đến trên cao (`rack` vs `top of cabinet`), đồng thời chứa `4/4` clip có độ trễ đồng bộ `tren–ego > 1 s`.
   - Tại `p100`, cặp `G07 ↔ G08` chiếm **`9/11` (81.8%)** tổng lỗi của `ego` (`G07→G08`: 5, `G08→G07`: 4) và **`7/8` (87.5%)** tổng lỗi của `tren+ego` (`4 + 3`).
   - Tại `p75`, `ego` có `5/120` lỗi (`3/5` là `G07 ↔ G08`: `s1_27_G07→G08`, `s2_11_G08→G07`, `s3_14_G08→G07`, cộng `s2_08_G03→G06` và `s3_03_G06→G01`); `tren+ego` có `3/120` lỗi (`s1_27_G07→G08`, `s2_19_G01→G06`, `s3_25_G10→G04`) — khớp 100% với danh sách lỗi trong `REPORT.md`.
   - Ở `tren p75`, `G08` có recall thấp nhất (`41.7%`, `5/12`, nhầm sang `G07` 4 lần), tiếp theo là `G04` (`66.7%`) và `G07` (`75.0%`).
2. **Các cặp nhầm lẫn phổ biến khác ở `p50`:**
   - `G03 ↔ G06` (bát/đĩa/kem phô mai trong cùng vùng thao tác): `ego p50` nhầm `G03→G06` 4 lần (`G03` recall chỉ `58.3%`).
   - `G01 ↔ G02` (mở ngăn kéo giữa vs mở ngăn kéo trên đặt bát): `tren p50` nhầm `G01→G02` 3 lần (`G01` recall `41.7%`).
   - `G10 ↔ G04` (bật bếp vs đặt bát lên bếp — cùng vị trí bếp): `tren p50` nhầm `G04→G10` 3 lần, `ego p50` nhầm `G10→G04` 2 lần.
3. **Bất thường tại `p25` do nhiễu độ dài video:**
   - `G02` (dài nhất, `14.25 s`) đạt recall `83.3%` (`ego`, `tren+ego`) và `66.7%` (`tren`) tại `p25`, trong khi `G01` (`0.0%` ego), `G04` (`0.0%` tren), `G05` (`0.0%` tren), `G03`/`G06`/`G08` (`25.0%` ego) rất thấp.

---

## 6. Phân tích tách nhóm trước/sau `t_on_s` và `t_end_s` (`[EXPLORATORY]`)

Để kiểm chứng xem độ chính xác Stage 22 có phải chỉ do các clip đã hoàn tất kéo lên hay không, kiểm toán tách tập dự đoán VideoMAE theo tương quan giữa điểm cắt `end_t = duration * p%` và nhãn thời gian thật (`t_on_s`, `t_end_s`):

| View | Window | `end_t <= t_on_s` (chưa cử động tay) | `t_on_s < end_t < t_end_s` (đang thực hiện, trước hoàn tất) | `end_t >= t_end_s` (đã hoàn tất) |
|---|---|---|---|---|
| `tren` | `p25` | `13/76` (`17.1%`) | `12/44` (`27.3%`) | `0/0` |
| `tren` | `p50` | `0/0` | `59/82` (`72.0%`) | `21/38` (`55.3%`) |
| `tren` | `p75` | `0/0` | `2/2` (`100.0%`) | `97/118` (`82.2%`) |
| `ego` | `p25` | **`29/76` (`38.2%`)** | `24/44` (`54.5%`) | `0/0` |
| `ego` | `p50` | `0/0` | **`68/82` (`82.9%`)** | `35/38` (`92.1%`) |
| `ego` | `p75` | `0/0` | `2/2` (`100.0%`) | `113/118` (`95.8%`) |
| `tren+ego` | `p25` | `23/76` (`30.3%`) | `23/44` (`52.3%`) | `0/0` |
| `tren+ego` | `p50` | `0/0` | **`72/82` (`87.8%`)** | `33/38` (`86.8%`) |
| `tren+ego` | `p75` | `0/0` | `2/2` (`100.0%`) | `115/118` (`97.5%`) |

**Nhận xét quan trọng:**
- Tại `p50`, phần lớn clip (`82/120`) thực sự vẫn nằm trước `t_end_s` (dù gần cuối: tiến độ trung vị ~88%), và trên 82 clip này `VideoMAE ego` đạt `82.9%` (`tren`: `72.0%`, `tren+ego`: `87.8%`).
- Đáng chú ý nhất là tại `p25`, trên **76 clip mà `end_t <= t_on_s`** (trước thời điểm nhãn cử động tay), `VideoMAE ego` đã đạt **`38.2%`** (so với `17.1%` của `VideoMAE tren` và `13.2%` của `SigLIP ego`), nhất quán với Stage 21A (`VideoMAE ego Pre = 35.8%` trong khi khung đầu `S = 8.3%`). Lý do hợp lý nhất: camera gắn ngực (`ego`) ghi nhận chuyển động chuẩn bị xoay thân/hướng người về phía vật thể trước khi tay rời vị trí nghỉ (`tay_nghi_s` trung vị `2.5 s`, `t_on_s` bước `0.5 s` trung vị `3.0 s`), cộng hưởng với hiệu ứng độ dài video ở `p25`.

---

## 7. Đánh giá phương pháp bootstrap và đơn vị lấy mẫu

1. **Vấn đề đơn vị lấy mẫu:** `bootstrap_compare()` tái lấy mẫu **120 clip độc lập không phân tầng**. Thực tế 120 clip được lồng trong **3 recording sessions (`s1, s2, s3`)** và **10 goals**, nên các clip trong cùng 1 session có chung ánh sáng, góc camera, độ phân giải và nhịp điệu thao tác.
2. **Độ nhạy kiểm toán (`[EXPLORATORY]`):**
   - **Session-stratified clip bootstrap** (tái lấy mẫu 40 clip trong mỗi session) cho CI gần như trùng khớp với unstratified clip bootstrap (chênh `<= 0.83 pp`), vì độ chính xác `ego` gần như đồng nhất giữa 3 session (`SD = 1.4 pp`).
   - Tuy nhiên, nếu xem **session là đơn vị khái quát hóa ngẫu nhiên** (`n = 3`, `df = 2`, `t_0.975 = 4.303`), khoảng `Sess t-CI` giãn rộng mạnh ở các phép so sánh có dao động lớn theo session: ví dụ `VideoMAE ego − tren` ở `p100` có clip CI `[+5.0%, +21.7%]` nhưng `Sess t-CI = [-30.7%, +57.4%]` (do `tren p100` tụt sâu ở `s1 = 60.0%` và tăng vọt ở `s2 = 92.5%`); ở `p25` là `[-0.2%, +46.8%]`.
   - Ngược lại, ở `p50` và `p75`, `VideoMAE ego − tren` và `SigLIP − VideoMAE` vẫn giữ khoảng `Sess t-CI` không cắt 0.
3. **Khuyến nghị diễn giải thận trọng:** Không thay thế phép bootstrap đã cố định trong giao thức Stage 22, nhưng trong đồ án phải ghi rõ **clip-level bootstrap 95% CI đo độ bất định có điều kiện trên 3 phiên ghi hình cố định của 1 người**, không phải khoảng tin cậy tổng quát hóa sang phiên ghi hình mới hay người dùng mới.
