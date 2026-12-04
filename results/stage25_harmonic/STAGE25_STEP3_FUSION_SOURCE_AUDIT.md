# STAGE 25 (HARMONIC) — KIỂM TOÁN NGUỒN MÃ FUSION STAGE 24 VÀ TRẠNG THÁI HỆ THỐNG (STEP 3 FUSION SOURCE AUDIT)

- **Ngày kiểm toán:** 2026-12-02 (21:37 VN)
- **Phạm vi:** Kiểm toán chỉ đọc (read-only) nhằm xác định chính xác commit SHA, đường dẫn, SHA-256 và hành vi thực tế của mã nguồn fusion (`cat`, `late`, `cat_2cam`) trên máy lab và trên `origin` (`sgdfgnhmjnfd/vlia-uet`), kèm ảnh chụp trạng thái Git và tài nguyên máy.
- **Giới hạn đã tuân thủ:** Không sửa bất kỳ file cũ nào (`STATE_25.md`, các báo cáo Step 2, dữ liệu/kết quả Stage 22 đều nguyên vẹn), không tải `harmonic_1.0.0_data.tar.gz`, không tự cài đặt lại mã fusion Stage 24, không chạy thực nghiệm, **không commit/push**.

---

## 1. Kết quả rà soát nguồn mã gốc Stage 24

### 1.1. Nguồn được nhắc trong `PROMPT_25.md` nhưng KHÔNG TỒN TẠI (`NOT FOUND`)
1. **`/mnt/project-files/vlia-writing/stage24_ket_hop/`**: Không tồn tại trên máy lab `dhqg-Precision-3680` và không nằm trong repository `sgdfgnhmjnfd/vlia-uet`.
2. **Commit `bb92a12`** (*"Stage 24 part 2 (`bb92a12`)"*, được trích dẫn bên trong `results/stage24_videomae_breakfast/PREREG.md`): Không tồn tại trong object database của `sgdfgnhmjnfd/vlia-uet` (`git cat-file -t bb92a12` → `fatal: Not a valid object name`). Nhiều khả năng nằm trên máy laptop `judy` hoặc repository `vlia-writing` riêng biệt.

### 1.2. Các nguồn CÓ THẬT đã xác minh trên `origin` / máy lab

| Mã nguồn | Nhánh Git | Commit SHA (full) | File cụ thể | SHA-256 của file | Trạng thái trên máy lab |
|---|---|---|---|---|---|
| **S24c** | `origin/claude/stage24-videomae-breakfast` | `53604f08f29e537a1137b06bbbad00bcffbebbde` | `scripts/stage24_videomae_breakfast.py` | `25a8bf80f8aef7ce164d70064b5c9cf91b8fcf5d7d79c11bc125cd7a8feb5fcd` | Đã fetch vào object store `~/vlia-uet` (chưa checkout) |
| **S23-core** | `origin/stage23-breakfast` | `62608a68e174bff0e6f206fa8122b5294c310a7e` | `scripts/stage23_core.py` | `ead9884ec83cded02e765ebafd1436e40c82f3ea67f5a45c2f97cfae3367e604` | Đã fetch vào object store `~/vlia-uet` (phụ thuộc của S24c; **cần `sklearn`**) |
| **S27b** | `claude/stage27-acf-donut` | `cdea5bedc64f0fb8006470c8ab19e3c49b30a0b5` | `scripts/stage27b_acf.py` | `a9a40f97116471d461d8d7c514d5945a362654227641774290d48c7e63b3dd17` | Có sẵn cục bộ tại `/media/dhqg/d3/vlia-acf-donut/scripts/stage27b_acf.py` |
| **S27a** | `claude/stage27-acf-donut` | `cdea5bedc64f0fb8006470c8ab19e3c49b30a0b5` | `scripts/stage27_acf.py` | `d15131e81bbe221d34a54f1580cabda3ff1f9059d92f8c300e28b9068480677c` | Có sẵn cục bộ tại `/media/dhqg/d3/vlia-acf-donut/scripts/stage27_acf.py` |
| **S21A** | `claude/stage21a-goal-recog` | `b8669f6c192a322fd671f370a5bc3fafda2637b1` | `scripts/stage21a_goal.py` | `cff2095a53aa6f6aa9357840ff599d22f30c3178eefe28b968951fa7a4d74fec` | Có sẵn cục bộ tại `/media/dhqg/d3/vlia-goal-recog/scripts/stage21a_goal.py` |
| **S22-ext** | `claude/stage21a-goal-recog` | `b8669f6c192a322fd671f370a5bc3fafda2637b1` | `scripts/stage22_ego_extension.py` | `bfc0eeb3b85b24d6c7bea9e9f6379839b6e7010374165d75cbe08d863056b322` | Có sẵn cục bộ tại `/media/dhqg/d3/vlia-goal-recog/scripts/stage22_ego_extension.py` |

---

## 2. Bảng so sánh chi tiết `cat` / `late` / `cat_2cam` — Chỉ rõ nguồn nào CÓ THẬT

| Phương pháp yêu cầu trong `PROMPT_25.md` | Có thật ở **S24c** (`stage24_videomae_breakfast.py` @ `53604f08`)? | Có thật ở **S27b** (`stage27b_acf.py` @ `cdea5be`)? | Có thật ở **S21A / S22-ext** (`@ b8669f6`)? | Có thật ở `stage24_ket_hop/` (`bb92a12`)? | Sai khác kỹ thuật quan trọng cần lưu ý |
|---|---|---|---|---|---|
| **`cat`** *(ghép khối SigLIP + VideoMAE cùng 1 camera, L2-norm từng khối rồi z-score trong train fold + balanced LogReg)* | **CÓ THẬT** (dòng 30, 155–163): `cat = [siglip S+M, vm S+M]` → `stage23_core.fit_linear` (`StandardScaler` + `sklearn LogisticRegression`, `C ∈ {0.01,0.1,1,10}` + mở rộng 1 bậc). | **CÓ THẬT** (dòng 227–228): `cat_all = np.concatenate([F_[s][:, tok] for s in singles], 1)` → z-score trong train fold + PyTorch float64 LBFGS LogReg. *(Trên `own`: đúng 1 camera `[videomae, siglip]`; trên `donut`: ghép cả 2 camera × 2 encoder.)* | **CÓ THẬT** trong `stage21a_goal.py` (dòng 322–325): `reader == "cat"` ghép `[sig S+M, vm S+M]` cho từng camera + PyTorch float64 LBFGS (`C ∈ {0.01..100}`). *(Không có trong `stage22_ego_extension.py`.)* | **`NOT FOUND`** | **Hai khác biệt lớn cần chốt:**<br>1. **Định dạng đầu vào:** S24c & S21A dùng dạng **delta `S+M` (`[S, M]`)**, còn S27b & `PROMPT_25.md` dùng **vector cửa sổ đơn** (VideoMAE 16 khung trong cửa sổ + trung bình 8 khung SigLIP trong cửa sổ).<br>2. **Bộ giải (solver):** S24c gọi `sklearn` (hiện **KHÔNG có trong env `lerobot`** trên máy lab!), còn S27b & S21A/S22 dùng **PyTorch float64 LBFGS** chạy sẵn trong `lerobot`. |
| **`late`** *(trung bình xác suất OOF của 2 mô hình đơn lẻ SigLIP và VideoMAE)* | **KHÔNG CÓ** (`stage24_videomae_breakfast.py` không lưu hay gộp xác suất `late`; chỉ xuất nhãn `yhat` cho `siglip, i3d, vm, cat`). | **CÓ THẬT** (dòng 289): `R["late_all"] = np.mean([R[s] for s in Dd["singles"]], 0)` (trung bình cộng xác suất OOF trên cùng fold). | **KHÔNG CÓ** (cả S21A và S22-ext không tính `late`). | **`NOT FOUND`** | Chỉ **S27b (`cdea5be`)** có mã thật chạy sẵn cho `late` trong toàn bộ repo `vlia-uet`. |
| **`cat_2cam`** *(`[VideoMAE zed_left, VideoMAE world]` — đối chứng 2 camera)* | **KHÔNG CÓ** (Breakfast Part A chỉ dùng 1 camera/video). | **KHÔNG CÓ dạng VideoMAE-only 2-cam** (`cat_all` trên donut gộp cả SigLIP lẫn VideoMAE của 2 camera). | **CÓ MẪU TƯƠNG ĐƯƠNG** trong `stage21a_goal.py` (dòng 560–565) và `stage22_ego_extension.py` (dòng 102–103): `view == "tren+ego"` nối `[single("tren"), single("ego")]` theo trục cột cho riêng `VideoMAE`, rồi chuẩn hóa z-score trong train fold + PyTorch float64 LBFGS. | **`NOT FOUND`** | Chưa có file nào mang tên `cat_2cam`, nhưng mẫu ghép 2 camera thuần VideoMAE đã tồn tại đầy đủ và chạy chuẩn trong S21A / S22-ext (`tren+ego`). |

### Nhận xét tổng hợp về tính đồng nhất nguồn fusion
- **Không tồn tại một file duy nhất nào trong `vlia-uet` chứa đồng thời cả 3 nhánh (`cat`, `late`, `cat_2cam`) theo đúng đặc tả Stage 25:**
  - Nếu lấy **Stage 24c (`53604f08`)** làm nguồn cho `cat`: gặp 2 xung đột kỹ thuật với máy lab & `PROMPT_25.md` — (i) dùng `sklearn` (vắng trong `lerobot`, mà `AGENT.md` cấm `pip install` vào `lerobot`), và (ii) dùng cấu trúc `S+M` thay vì cửa sổ đơn và thiếu `late`, `cat_2cam`.
  - Nếu ghép hợp pháp 2 nguồn đã xác minh trong `vlia-uet` đều dùng chung **PyTorch float64 LBFGS** (chạy sạch trong `lerobot` không cần cài thêm gói):
    - `cat` + `late` theo chuẩn **`scripts/stage27b_acf.py` (`cdea5be`, SHA-256 `a9a40f97...`)**, kết hợp
    - `cat_2cam` theo chuẩn **`scripts/stage22_ego_extension.py` (`b8669f6`, SHA-256 `bfc0eeb3...`)** (hoặc `stage21a_goal.py`, SHA-256 `cff2095a...`).
  - Hoặc nếu muốn bám **100% đúng bản gốc Stage 24 part 1/2 (`stage24_ket_hop/`, `bb92a12`)**, cần đưa file đó từ laptop `judy` / repo `vlia-writing` lên trước khi mở Bước 3.

---

## 3. Ảnh chụp kiểm tra Git và tài nguyên máy lab (2026-12-02 21:37)

### 3.1. Tài nguyên hệ thống (`dhqg-Precision-3680`)
- **CPU / Load:** 32 luồng, uptime `8:39`, load average `3.94, 3.32, 3.19`.
- **RAM:** `15 GiB` tổng, `4.1 GiB` used, **`10 GiB` available** (Swap `2.0 GiB`, `1.4 GiB` free).
- **GPU:** `NVIDIA RTX 2000 Ada Generation` — `16,380 MiB` tổng, **`15,378 MiB` free** (`16%` util, không có tiến trình chiếm VRAM lớn).
- **Ổ đĩa:**
  - `/`: `221G` tổng, `205G` dùng, **`4.8G` trống (`98%` full)** → tuyệt đối không ghi dữ liệu/tạm vào `/`.
  - `/media/dhqg/d3`: `1.8T` tổng, `358G` dùng, **`1.4T` trống (`21%` used)**.
- **Dung lượng HARMONIC hiện đang dùng trên `/media/dhqg/d3/harmonic/` (tổng `~12.5 GB`):**
  - `harmonic_1.0.0_sample.tar.gz`: `304M`
  - `sample/`: `195M`
  - `harmonic_1.0.0_text.tar.gz`: `4.3G`
  - `text/`: `7.7G`
  - *(Xác nhận KHÔNG có `harmonic_1.0.0_data.tar.gz` hay `harmonic_1.0.0_minimal.tar.gz`.)*
- **HF Cache (`/media/dhqg/d3/hf_cache/hub`):** Đã có sẵn cả `google/siglip-so400m-patch14-384` và `MCG-NJU/videomae-base-finetuned-ssv2`.
- **Python env `lerobot`:** Có `torch 2.11.0+cu130`, `transformers 5.5.4`, `av 15.1.0`, `cv2 4.13.0`, `yaml 6.0.3`; **không có `sklearn` và `gdown`** (không sửa env).

### 3.2. Trạng thái Git (toàn bộ các worktree liên quan)
- **`/media/dhqg/d3/vlia-uet` (nhánh `main` @ `b04e8c0`, sau `origin/main` 21 commit):**
  - Không đổi nhánh, không sửa bất kỳ file tracked nào.
  - Untracked: `results/stage22_audit/`, `results/stage25_harmonic/` (chứa báo cáo mới này), và thư mục có sẵn từ trước `results/v3_stage1_aggfusion__supplementary_untracked_20261027/`.
- **`/media/dhqg/d3/vlia-goal-recog` (nhánh `claude/stage21a-goal-recog` @ `b8669f6`, khớp `origin/claude/stage21a-goal-recog`):** Sạch (`clean`).
- **`/media/dhqg/d3/vlia-stage25-harmonic` (nhánh `claude/stage25-harmonic` @ `61e2c02`, khớp `origin/claude/stage25-harmonic`):** Sạch (`clean`).
- Các worktree khác (`vlia-acf-donut` @ `cdea5be`, `vlia-habit` @ `f25a16a`, `vlia-ego` @ `4942b23`, ...) đều nguyên vẹn.

---

## 4. Trạng thái cuối và cổng quyết định (STOP A — CHƯA MỞ THỰC NGHIỆM)

| Hạng mục | Trạng thái hiện tại |
|---|---|
| Stage 22 Audit | Đã hoàn thành & push lên `claude/stage21a-goal-recog` (`b8669f6`) |
| Stage 25 Step 0 (`_sample.tar.gz`) | Hoàn thành — dừng tại STOP A |
| Stage 25 Step 2 (`_text.tar.gz` audit: Label / Coordinate / Data Integrity) | Đã hoàn thành & push lên `claude/stage25-harmonic` (`61e2c02`) |
| Stage 25 Step 3 Fusion Source Audit (báo cáo này) | **Hoàn thành tại `/home/dhqg/vlia-uet/results/stage25_harmonic/STAGE25_STEP3_FUSION_SOURCE_AUDIT.md` — CHƯA commit/push** |
| Gói `harmonic_1.0.0_data.tar.gz` (`68.38 GiB`) | **CHƯA TẢI** (chờ phê duyệt) |
| Cổng thực nghiệm Stage 25 (trích xuất / huấn luyện / đánh giá) | **ĐANG ĐÓNG (STOP A)** |

### Hai quyết định cần em phê duyệt trước khi mở bất kỳ bước nào tiếp theo
1. **Chốt nguồn mã fusion cho Stage 25:**
   - **Lựa chọn A:** Cung cấp file gốc từ `/mnt/project-files/vlia-writing/stage24_ket_hop/` (hoặc commit `bb92a12`) để đối chiếu và dùng nguyên bản.
   - **Lựa chọn B:** Phê duyệt dùng chuẩn PyTorch float64 LBFGS đã xác minh trên `vlia-uet` (`cat` & `late` theo `scripts/stage27b_acf.py` @ `cdea5be`, `cat_2cam` theo mẫu `tren+ego` của `scripts/stage22_ego_extension.py` @ `b8669f6`, không cần `sklearn`).
   - *(Ghi chú: không khuyến nghị dùng trực tiếp `stage24_videomae_breakfast.py` @ `53604f08` nguyên trạng vì thiếu `late`/`cat_2cam` và phụ thuộc `sklearn` chưa có trong `lerobot`.)*
2. **Đánh giá có cần tải `harmonic_1.0.0_data.tar.gz` (`68.38 GiB`) hay không:**
   - Dung lượng đĩa `/media/dhqg/d3` còn `1.4 TB` trống (đủ thoải mái cả file nén `68.4 GiB` lẫn giải nén `~75–90 GB`), GPU RTX 2000 Ada sẵn sàng `15.4 GB` VRAM.
   - Tuy nhiên, nếu mục tiêu trước mắt **chỉ cần đối chứng phi-video** (gaze/joystick/`p_goal`) thì `harmonic_1.0.0_text.tar.gz` hiện có là đủ; chỉ tải `harmonic_1.0.0_data.tar.gz` nếu em quyết định thực hiện đầy đủ nhánh video (`zed_left.mp4` / `world.mp4`, chấm tay 30 run `human_check_harmonic.csv`, và trích xuất VideoMAE/SigLIP cho bài báo).
