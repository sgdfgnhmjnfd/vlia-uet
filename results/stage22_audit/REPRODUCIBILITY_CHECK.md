# STAGE 22 — KIỂM TOÁN GIAO THỨC, RÒ RỈ DỮ LIỆU VÀ KHẢ NĂNG TÁI LẬP (REPRODUCIBILITY CHECK)

- **Nguồn mã nguồn được kiểm toán (nhánh `claude/stage21a-goal-recog`, commit `00b2978` / `4d6f3ab`):**
  - `scripts/stage22_goal_recognition.py`
  - `scripts/stage22_ego_extension.py`
  - `results/stage22_goal_recognition/PROTOCOL.md`, `DATA_AUDIT.md`, `config.json`, `summary.csv`, `paired_comparison.csv`
  - `results/stage22_goal_recognition_ego_ext/PROTOCOL.md`, `config.json`, `STATE.md`, `c_choices.json`, `REPORT.md`, các file CSV
  - Dữ liệu gốc (kiểm tra chỉ đọc): `/home/dhqg/Downloads/full-20261202T053038Z-1-001/full/own_libero_goal_full_2026-12-01/own_libero_goal/labels_all.csv`
  - Feature cache (kiểm tra chỉ đọc): `/media/dhqg/d3/vlia_outputs/stage22_goal_recognition/features/*.npz`

---

## 1. Xác minh dữ liệu gốc và tính cân bằng

| Hạng mục kiểm tra | Kết quả | Bằng chứng kiểm toán |
|---|---|---|
| Tổng số video & mục tiêu | **PASS** | `labels_all.csv` có đúng **120** `clip_id` duy nhất, đúng **10** mục tiêu `G01`–`G10`, `valid = 1` ở 120/120 dòng. SHA-256 kiểm chứng trực tiếp = `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747` (khớp 100% `config.json` và `PROTOCOL.md`). |
| Cân bằng theo session & goal | **PASS** | Đúng **3** session (`s1`, `s2`, `s3`), mỗi session 40 clip; bảng chéo `session × goal` có đúng 30 ô, **mọi ô đều đúng 4 clip** (`min = 4, max = 4`). |
| Bản chất dữ liệu | **CẢNH BÁO DIỄN GIẢI** | Đây là video quay **1 người thực duy nhất** thực hiện lại 10 tác vụ của LIBERO-Goal trên bàn thật với 2 camera (`tren` cố định trên cao và `ego` gắn ngực) — không phải robot LIBERO mô phỏng và không phải tập đa người dùng (xác nhận từ `results/stage21a_goal_recog/summary.md` và `DATA_AUDIT.md`). |
| Tính toàn vẹn feature cache `.npz` | **PASS** | Đúng **240** file `.npz` (120 `*_tren.npz` + 120 `*_ego.npz`), `0` giá trị `NaN`/`Inf`, toàn bộ vector `sig_z` và `vm_p{25,50,75,100}` có chuẩn L2 = `1.000000` (sai số tối đa `< 1e-6`), `vm_frame_indices_p*` đơn điệu không giảm ở 240/240 file. |
| Kiểm tra trực quan từng khung hình MP4 sau xoay | **NOT VERIFIED** | Quy tắc không chạy lại giải mã video/xuất ảnh; mã xoay `rotation_for()` (`scripts/stage22_goal_recognition.py:67-77`) khớp bảng hình học `results/stage21a_goal_recog/geometry.csv`, nhưng việc 100% khung hình xoay đúng chiều trên mắt người không được kiểm chứng lại trực tiếp trong audit này. |

---

## 2. Xác minh phân tách LOSO, tiền xử lý và chọn siêu tham số

Kiểm tra trực tiếp hàm `loso()`, `choose_c()`, `fit_predict()`, `lbfgs_fit()` trong `scripts/stage22_goal_recognition.py:241-314` và `evaluate_all()` trong `scripts/stage22_ego_extension.py:145-279`:

1. **Outer LOSO (`loso`, dòng 302–314):**
   - Lặp qua từng session trong `sorted(set(sessions))` (`s1`, `s2`, `s3`).
   - `te = (sessions == session)` (40 clip test), `tr = ~te` (80 clip train).
   - Không có `clip_id` nào xuất hiện đồng thời trong `tr` và `te` của cùng một outer fold.
2. **Inner CV chọn `C` (`choose_c`, dòng 274–299):**
   - Chỉ nhận `X[tr], y[tr], inner` (80 clip thuộc 2 session huấn luyện).
   - Lặp leave-one-training-session-out (mỗi inner fold train trên 40 clip của 1 session và đánh giá trên 40 clip của session còn lại).
   - Hoàn toàn **không chạm tới outer test fold**.
   - **Điểm kỹ thuật cần lưu ý:**
     - `choose_c` chỉ mở rộng biên lưới **đúng 1 bậc** (`0.01 → 0.001` hoặc `100.0 → 1000.0`). Trong 72 outer fold (`c_choices.json`), có **5 fold** chọn đúng biên mở rộng (`SigLIP|tren|p50` s2: `0.001`; `VideoMAE|ego|p100` s2: `0.001`; `VideoMAE|tren+ego|p50` s1: `0.001`; `SigLIP|tren+ego|p75` s1: `1000.0`; `SigLIP|tren+ego|p75` s2: `0.001`) và dừng lại.
     - Ngoài ra có **5 fold** có lưới inner-CV phẳng hoàn toàn (mọi giá trị `C` đạt đúng cùng balanced accuracy, bao gồm `VideoMAE|tren+ego|p75` ở `s1=0.975` và `s3=0.900`), khi đó phép so sánh `if recall > best_score` giữ mặc định `C = 0.01`.
3. **Chuẩn hóa đặc trưng (`fit_predict`, dòng 264–271):**
   - `mu = Xtr.mean(0)`, `sd = Xtr.std(0)`, `sd[sd < 1e-12] = 1.0`.
   - Cả `mu` và `sd` chỉ tính trên `Xtr`, sau đó áp dụng cho `Xte`. **Không có rò rỉ chuẩn hóa.**
   - Ở góc nhìn `tren+ego`, nối đặc trưng `[X_tren, X_ego]` theo trục cột diễn ra trước `fit_predict`, rồi từng chiều được z-score độc lập trên `Xtr` (không có phép chuẩn hóa xuyên fold).
4. **Trích xuất đặc trưng (`Encoders`, dòng 144–186):**
   - Cả SigLIP (`google/siglip-so400m-patch14-384`, snapshot `9fdffc58...`) và VideoMAE (`MCG-NJU/videomae-base-finetuned-ssv2`, snapshot `e3f23b7a...`) đều là trọng số đóng băng (frozen), nạp cục bộ (`local_files_only=True`), chạy ở chế độ `.eval()` và `torch.inference_mode()`.
   - Hai mô hình đều là kiến trúc Vision Transformer dùng LayerNorm (độc lập từng mẫu), không có BatchNorm thống kê xuyên video; hơn nữa `extract_view()` xử lý **từng video một**. **Không có rò rỉ xuyên video khi trích xuất đặc trưng.**
   - VideoMAE khôi phục đúng `q_bias`/`v_bias` và đặt `k_bias = 0` giống Stage 19 (`dòng 155-162`).

---

## 3. Phân tích chi tiết các dạng rò rỉ (5 loại bắt buộc + rò rỉ thời lượng tương lai)

| Loại rò rỉ | Kết luận | Bằng chứng cụ thể |
|---|---|---|
| **1. Rò rỉ giữa các video (video-level leakage)** | **KHÔNG PHÁT HIỆN** | 120 `clip_id` duy nhất, 240/240 file MP4 có SHA-256 duy nhất (`DATA_AUDIT.md`), outer LOSO tách rời hoàn toàn theo session, feature extraction độc lập từng clip. |
| **2. Rò rỉ giữa các frame cùng video (frame-level leakage)** | **KHÔNG PHÁT HIỆN** | Mọi frame của 1 `clip_id` đều nằm trọn trong 1 session (train hoặc test), không cắt 1 video thành nhiều đoạn chia cả train lẫn test. Trong từng cửa sổ `p25/p50/p75/p100`, cả `vm_indices` và `sig_feature` (`times <= end + 1e-8`) chỉ lấy frame `<= end` tính từ frame 0. |
| **3. Rò rỉ do scene/background (static scene leakage)** | **KHÔNG CÓ BẰNG CHỨNG RÒ RỈ (dựa vào Stage 21A; Stage 22 không tự kiểm tra)** | Stage 22 không chạy điều kiện `S` (khung hình đầu tiên) và không chạy kiểm chứng xáo nhãn. Tuy nhiên, trên chính 120 video này ở **Stage 21A** (`results/stage21a_goal_recog/summary.md`), độ chính xác `S` (khung đầu) ở mức ngẫu nhiên (`10%`): `VideoMAE ego S = 8.3%`, `VideoMAE tren S = 14.2%`, `SigLIP ego S = 13.3%`, `SigLIP tren S = 12.5%`, `cat tren S = 10.0%` (`R0 PASS`), và 20 lần xáo nhãn (`negative_control.csv`) cho trung bình `10.33%` (`[6.67%, 13.33%]`). Tuy vậy, cả 3 session đều dùng **cùng 1 bàn và cùng bộ vật thể cố định**, nên mô hình vẫn phụ thuộc hoàn toàn vào bố cục bàn này (không tổng quát hóa sang cảnh mới). |
| **4. Rò rỉ do session / recording setup** | **CÓ NGOẠI LỆ BIÊN NHỎ (1/120 clip) & NHIỄU CẤU HÌNH QUAY** | **(a) Ngoại lệ `s2_20_G02`:** Ghi chú gốc trong `labels_all.csv` cho thấy `s2_20_G02` được **"quay bù lúc 18:45 ngày 1/12 (sau buổi s3), camera trên = IMG_7012"** (ngay trước `s3_26_G03` lúc 19:04 `IMG_7013`). Clip này mang nhãn session `s2` nhưng thực chất dùng chung phiên vật lý, ánh sáng và góc máy `1080×1920` với `s3`. Dù chỉ là 1/120 clip (`0.83%`), đây là điểm phá vỡ nhẹ giả định độc lập hoàn toàn giữa fold `s2` và `s3`.<br>**(b) Khác biệt thiết bị/khung hình theo session:** `s1 ego` là `608×1080` (dọc, xoay 90° CCW) trong khi `s2/s3 ego` là `1920×1080` (ngang); `s3 tren` là `1080×1920` so với `s1/s2 tren` `1920×1080`. Việc chuẩn hóa xoay phụ thuộc các ngoại lệ hardcode theo từng `clip_id` (`s2_20_G02`, `s3_26_G03`).<br>**(c) Lệch đồng bộ `tren–ego`:** `results/stage21a_goal_recog/alignment_tren_ego.csv` ghi nhận độ trễ trung vị `|lag_tren_minus_ego| = 0.4 s` (IQR `[0.175, 0.7] s`), với 4 clip lệch `>1.0 s` (`s2_26_G07`: 1.1 s, `s3_01_G08`: 1.7 s, `s3_30_G08`: 1.1 s, `s3_36_G08`: 2.0 s). |
| **5. Rò rỉ trong chuẩn hóa hoặc chọn tham số** | **KHÔNG PHÁT HIỆN** | `mu`, `sd` và lựa chọn `C` được tính hoàn toàn bên trong `X[tr], y[tr]` cho từng outer fold và từng inner fold (`scripts/stage22_goal_recognition.py:264-314`). |
| **6. Rò rỉ thông tin tương lai / định nghĩa cửa sổ (`temporal / future-duration leakage`)** | **PHÁT HIỆN NGHIÊM TRỌNG (CRITICAL)** | Xem chi tiết Mục 4 bên dưới: (i) cửa sổ `% duration` đòi hỏi biết trước tổng độ dài clip tương lai (`duration_s` có ANOVA `F(9,110) = 13.98`, `eta^2 = 0.534` theo goal); (ii) `p75` rơi **sau `t_end_s` ở 118/120 clip (98.33%)**, và `p50` rơi **tại/sau `t_end_s` ở 38/120 clip (31.67%)**; (iii) lấy mẫu SigLIP trộn thêm `vm_indices[25,50,75,100]` làm dồn khung hình về `Q1` (`32.3%` so với `18.8%` ở `Q4`). |

---

## 4. Kiểm toán định nghĩa cửa sổ `p25`, `p50`, `p75`, `p100` và thông tin tương lai

### 4.1. So sánh trực tiếp mốc cắt Stage 22 (`duration * p%`) với nhãn thời gian thật (`t_on_s`, `t_end_s`)

Dữ liệu đo trực tiếp trên toàn bộ 120 clip (`labels_all.csv` + `duration_s` trong 240 file `.npz`; độ lệch thời lượng `|dur_tren - dur_ego|` trung vị `0.000 s`, tối đa `0.067 s`):
- Tổng thời lượng video `duration_s`: min `6.974 s`, trung vị `11.011 s`, max `17.217 s`.
- Thời điểm bắt đầu cử động tay `t_on_s`: min `1.0 s`, trung vị `3.0 s`, max `5.5 s` (bước 0.5 s).
- Thời điểm phân định `t_disamb_s`: min `1.0 s`, trung vị `4.0 s`, max `6.0 s`.
- Thời điểm hoàn tất hành động `t_end_s`: min `3.5 s`, trung vị `6.0 s`, max `12.0 s`.
- Tỷ số `t_end_s / duration_s` trung vị: `s1 = 0.508`, `s2 = 0.540`, `s3 = 0.533` (tức gần **một nửa** thời lượng video là giai đoạn sau khi hành động đã hoàn tất!).

| Cửa sổ Stage 22 | Số clip `<= t_on_s` | Số clip trong `(t_on_s, t_end_s)` | Số clip **`>= t_end_s` (đã hoàn tất)** | Trung vị `end - t_end_s` (s) | Tiến độ hành động `(end - t_on)/(t_end - t_on)` trung vị [IQR] |
|---|---:|---:|---:|---:|---|
| **`p25`** | **76/120 (63.33%)** | 44/120 (36.67%) | **0/120 (0.00%)** | `-3.06 s` | `-0.097` `[-0.362, +0.088]` |
| **`p50`** | 0/120 (0.00%) | 82/120 (68.33%) | **38/120 (31.67%)** | `-0.31 s` | **`0.883`** `[0.725, 1.036]` |
| **`p75`** | 0/120 (0.00%) | 2/120 (1.67%) | **118/120 (98.33%)** | **`+2.47 s`** | **`1.996`** `[1.624, 2.216]` |
| **`p100`** | 0/120 (0.00%) | 0/120 (0.00%) | **120/120 (100.00%)** | `+5.01 s` | `2.951` `[2.565, 3.419]` |

*(Số liệu trên giống nhau giữa `tren` và `ego` ở mọi ngưỡng đếm clip; trung vị `end - t_end_s` của `ego` là `-3.064 s`, `-0.320 s`, `+2.458 s`, `+5.009 s`.)*

**Nhận xét cốt lõi:**
1. **`p75` KHÔNG PHẢI mốc dự đoán sớm:** Có tới **118/120 clip (98.33%)** đã hoàn tất hoàn toàn hành động trước `p75` (12/12 clip ở tất cả 9 goal `G01, G03–G10` và 10/12 clip ở `G02`). Mốc `p75` thực tế quan sát trọn vẹn hành động cộng thêm `~2.5 s` trạng thái kết quả sau khi đặt vật.
2. **`p50` cũng không phải "giữa hành động":** Mốc `p50` của tổng thời lượng thực chất tương ứng trung vị **88.3%** tiến độ hành động `[t_on, t_end]`, và đã vượt qua `t_end_s` ở **31.67%** số clip (trong đó `G04` và `G06` đều có `7/12` clip đã xong ở `p50`).
3. **Thông tin độ dài tương lai (`future-duration conditioning`):** Vì `duration_s` thay đổi mạnh theo mục tiêu (`ANOVA F(9,110) = 13.98, eta^2 = 0.534`), cửa sổ `p25` cắt ở thời điểm vật lý rất khác nhau giữa các mục tiêu:
   - `G02` (mở ngăn kéo + đặt bát vào trong, dài nhất: `14.25 ± 1.31 s`): `p25 ≈ 3.56 s`, đã vượt qua `t_on` (`2.88 s`) ở **9/12** clip → recall VideoMAE `p25` cao vọt (`83.3%` ego, `66.7%` tren).
   - `G06` (đặt kem phô mai vào bát, ngắn nhất: `9.04 ± 1.18 s`): `p25 ≈ 2.26 s`, chưa chạm `t_on` (`3.21 s`) ở **12/12** clip → recall VideoMAE `ego p25` chỉ `25.0%`.
   - Đồng thời, việc lấy đều 16 khung hình cho VideoMAE trong `[0, p% * duration]` làm tốc độ chuyển động biểu kiến (stride khung hình/giây) phụ thuộc trực tiếp vào `duration` của toàn bộ clip tương lai.
4. **Lỗi lấy mẫu khung hình SigLIP không nhất quán với `config.json`:**
   - `config.json` ghi `"sampling_fps": 4`, nhưng `decode_video()` (`scripts/stage22_goal_recognition.py:116-128`) thêm toàn bộ `vm_indices[25, 50, 75, 100]` vào `sig_indices`.
   - Khi `sig_feature()` tính `(z[chosen] - z1).mean(axis=0)`, mật độ khung hình trung bình qua 4 phần tư là `24.95 / 19.79 / 17.98 / 14.57` (`32.3% / 25.6% / 23.3% / 18.8%`). Điều này làm trọng số của `Q1` (phần chưa hành động) cao gần gấp đôi `Q4` và khiến khung hình đưa vào `sig_feature` ở `p50/p75` bị pha loãng bởi khung hình tĩnh đầu clip.

---

## 5. Kiểm toán khả năng tái lập (Reproducibility)

| Yếu tố tái lập | Trạng thái | Chi tiết & Thiếu sót |
|---|---|---|
| Mã nguồn thực nghiệm | **PASS** | Được commit đầy đủ trên `claude/stage21a-goal-recog` (`scripts/stage22_goal_recognition.py`, `scripts/stage22_ego_extension.py`, commit `4d6f3ab`). |
| Seed & siêu tham số | **PASS** | `SEED = 0`, `B = 10,000`, `C_grid = [0.01, 0.1, 1.0, 10.0, 100.0]` (+ edge extension), chi tiết lựa chọn `C` từng fold lưu trong `c_choices.json`. |
| Định danh checkpoint | **PASS** | Lưu rõ HF model ID và snapshot hash cục bộ (`9fdffc58...` cho SigLIP, `e3f23b7a...` cho VideoMAE). |
| Hash nhãn dữ liệu | **PASS** | `labels_all.csv` SHA-256 = `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747` khớp tuyệt đối khi kiểm chứng trực tiếp trên đĩa. |
| Tái tạo số liệu từ `predictions_*.csv` | **PASS** | Kiểm toán độc lập tái tạo **0 sai khác** (`<= 1e-12`) trên toàn bộ 24 dòng `summary_by_view.csv`, 72 dòng `per_session.csv`, 240 dòng `per_goal.csv`, 24 file `confusion_matrix_*.csv`, 8 dòng cổng tái lập `results/stage22_goal_recognition/summary.csv`, và 36 khoảng tin cậy bootstrap (`seed = 0, B = 10,000`). |
| Tái chạy huấn luyện LBFGS từ `.npz` | **NOT VERIFIED (theo quy tắc audit)** | Quy tắc Mục 2 cấm huấn luyện lại mô hình. Tuy nhiên, `lbfgs_fit` dùng float64 xác định (deterministic trên CPU) và `STATE.md` ghi nhận cổng tái lập `tren` khớp `<= 1e-12` giữa hai lần chạy độc lập (`stage22_goal_recognition.py` và `stage22_ego_extension.py`). |
| Phiên bản thư viện & phần cứng | **FAIL (thiếu trong config)** | `config.json` không ghi phiên bản Python, PyTorch, Transformers, OpenCV, NumPy, CUDA/cuDNN, hoặc git commit hash. |
| Lưu trữ dữ liệu lâu dài | **CẢNH BÁO** | `DATA` trỏ cứng vào `/home/dhqg/Downloads/full-20261202T053038Z-1-001/...` (thư mục tải tạm trên ổ `/` vốn chỉ còn ~4.8 GB trống) thay vì đường dẫn lưu trữ chuẩn trên `/media/dhqg/d3/`. Ngoài ra `Stage 21A PREREG` ghi nhận ZIP tải về có SHA-256 khác hash kỳ vọng ban đầu (dù CRC PASS và `labels_all.csv` khớp hash). |
