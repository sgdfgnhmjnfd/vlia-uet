# STAGE 25 (HARMONIC) — KIỂM TOÁN NHÃN VÀ QUY ƯỚC CHỈ SỐ (STEP 2 LABEL AUDIT)

- **Ngày kiểm toán:** 2026-12-02
- **Nguồn dữ liệu:** `harmonic_1.0.0_text.tar.gz` (`4,567,474,452` bytes, SHA-256 `6565540819ad1dd6af1ad16eae16da4622060657c9632d8f4dc20598e1c933e5`), giải nén độc lập tại `/media/dhqg/d3/harmonic/text/harmonic_0.5.0/` (`447` thư mục run thuộc `24` người tham gia `p100–p123`).
- **Phạm vi & giới hạn tuân thủ:** Kiểm toán chỉ đọc trên file text gốc; không sửa nhãn gốc, không huấn luyện/đánh giá mô hình nhận diện, **không dùng vị trí đầu xiên để tạo hoặc thay thế nhãn ý định**.

---

## 1. Quy ước chỉ số của `stated_goal` và `morsel_perm` (ĐÃ CHỨNG MINH 100%)

Trong toàn bộ `447/447` file `text_data/morsel.yaml`, bộ khóa hoàn toàn đồng nhất gồm đúng 7 trường:
`any_success`, `goal_success`, `morsel0`, `morsel1`, `morsel2`, `morsel_perm`, `stated_goal`.
*(Lưu ý: tên trường thực tế là `stated_goal`, `goal_success`, `any_success`, khác với tên cũ `morsel_target`, `goal_correct`, `any_correct` trong changelog 0.4.2.)*

### 1.1. Quy ước chính xác của `morsel_perm`
- **Chiều ánh xạ:** `morsel_perm` ánh xạ **từ chỉ số phát hiện thô (`raw_detection_index`) → chỉ số viên kẹo chuẩn hóa (`canonical_morsel_index ∈ {0, 1, 2}`)** — nhiều-tới-một (many-to-one) khi bộ thị giác robot phát hiện trùng nhiều hộp cho cùng 1 viên kẹo, và bỏ qua các chỉ số thô nhiễu không có trong khóa của `morsel_perm`.
- **Công thức liên kết `p_goal_*_raw` → `p_goal_*` trong `assistance_info.csv`:**
  - Với mỗi chỉ số chuẩn hóa `c ∈ set(morsel_perm.values())`, xác suất chưa chuẩn hóa là **trung bình cộng (MEAN)** của các `p_goal_r_raw` thỏa mãn `morsel_perm[r] == c`, sau đó **chuẩn hóa lại để tổng bằng `1.0`**.
  - **Kiểm chứng thực nghiệm trên 447/447 runs:**
    - `MEAN + RENORM`: khớp chính xác `< 1e-4` trên **`447 / 447` runs (`100.00%`, `0` ngoại lệ)**!
    - Trong đó bao gồm toàn bộ **87 runs có hoán vị chu trình bậc 3 (non-involution)** như `p100/003` (`perm = {0: 2, 1: 0, 2: 1}`: `p_goal_0 = p_goal_1_raw = 0.5305`, `p_goal_1 = p_goal_2_raw = 0.1755`, `p_goal_2 = p_goal_0_raw = 0.2940`) và các run nhiều-tới-một như `p100/009` (`perm = {0: 0, 1: 1, 2: 2, 3: 2}`, trung bình `raw[2]` và `raw[3]` rồi chia tổng → khớp `100%`).

### 1.2. Quy ước chính xác của `stated_goal`
**Kết luận:** **`stated_goal ∈ {0, 1, 2}` ĐÃ NẰM SẴN trong không gian chuẩn hóa `{0, 1, 2}`** khớp trực tiếp với `morsel0`, `morsel1`, `morsel2` và `p_goal_0`, `p_goal_1`, `p_goal_2`. **Tuyệt đối không áp dụng `morsel_perm` hay nghịch đảo của `morsel_perm` lên `stated_goal`.**

Ba bằng chứng độc lập khẳng định quy ước này:
1. **Đối chiếu `assistance_info.csv` trên các run có `morsel_perm` song ánh khác đơn vị và `goal_success == True` (`n = 147`):**
   - `argmax(p_goal) == stated_goal`: **`128 / 147` (`87.1%`)**
   - `argmax(p_goal) == morsel_perm[stated_goal]`: `38 / 147` (`25.9%` — mức ngẫu nhiên)
   - `argmax(p_goal) == inv_perm[stated_goal]`: `41 / 147` (`27.9%` — mức ngẫu nhiên)
   - `argmax(p_goal_raw) == stated_goal`: `38 / 147` (`25.9%` — mức ngẫu nhiên)
2. **Đối chiếu hình học 3D ngoài mẫu (`T_world_base` LOPO 24-fold, không fit và test cùng tập — chi tiết tại `STAGE25_STEP2_COORDINATE_AUDIT.md`) trên `non_id_perm` & `goal_success == True` (`n = 154`):**
   - Khớp trực tiếp `stated_goal → morsel{stated_goal}`: **`96.8%`** (sai số trung vị `2.37 cm`).
   - Áp dụng `morsel_perm[stated_goal]` hoặc `inv_perm[stated_goal]`: sụp xuống **`22.9%–23.8%`** (sai số `8.2–8.3 cm`).
3. **Kiểm chứng trên 39 runs bị `morsel{stated_goal}: null`:** Trên 18 run trong số đó có `goal_success == True`, vị trí đầu xiên biến đổi ngoài mẫu vẫn rơi gần tâm vị trí chuẩn hóa của đúng `stated_goal` ở **`16 / 18` (`88.9%`)** trường hợp.

---

## 2. Ánh xạ không gian của 3 nhãn `0, 1, 2` trên đĩa kẹo

Kiểm tra tọa độ 3D của `morsel0`, `morsel1`, `morsel2` trên toàn bộ `328` runs có đủ 3 ma trận 4×4 hợp lệ (hệ tọa độ bàn OpenRAVE, mét):

| Chỉ số chuẩn (`stated_goal`) | Số run có ma trận | Tọa độ trung bình `(x, y, z)` (m) | Độ lệch chuẩn `(x, y, z)` (m) | Khoảng `[min, max]` của `x` (m) | Khoảng `[min, max]` của `y` (m) | Vị trí hình học trên đĩa |
|---|---:|---|---|---|---|---|
| **`0` (`morsel0`)** | 328 (đủ 3) | `(0.7160, -0.0494, 0.7950)` | `(0.0164, 0.0264, 0.0000)` | `[0.6815, 0.7677]` | `[-0.0913, +0.0312]` | Góc `x` lớn nhất, `y` thấp (100% có `x` lớn nhất) |
| **`1` (`morsel1`)** | 328 (đủ 3) | `(0.6258, -0.0513, 0.7950)` | `(0.0208, 0.0243, 0.0000)` | `[0.5878, 0.7233]` | `[-0.1182, +0.0233]` | Góc `x` nhỏ nhất, `y` thấp (`98.2%` có `x` nhỏ nhất) |
| **`2` (`morsel2`)** | 328 (đủ 3) | `(0.6676, +0.0285, 0.7950)` | `(0.0187, 0.0261, 0.0000)` | `[0.5972, 0.7256]` | `[-0.0670, +0.1213]` | Đỉnh lệch `+y` (`+7.9 cm`; `99.4%` có `y` lớn nhất) |

**Hệ quả quan trọng cho định nghĩa nhãn `k ∈ {1, 2, 3}`:**
- Ba viên kẹo xếp thành **tam giác đều cạnh ~7–9 cm** trên mặt đĩa (`z = 0.795 m`), không thẳng hàng tuyệt đối 1D.
- Tuy nhiên, **`morsel0`, `morsel1`, `morsel2` ĐÃ được HARMONIC chuẩn hóa cố định theo 3 góc đĩa**: sắp xếp theo trục `x` tăng dần cho đúng thứ tự `(1, 2, 0)` ở **`322 / 328` runs (`98.2%`)**; chỉ có `6 / 328` runs (`p112/007, 009, 010, 014`; `p119/004, 006`) có đĩa hơi xoay nhẹ làm `x(morsel2) < x(morsel1)` nhưng `morsel2` vẫn nằm ở đỉnh `+y` rõ ràng.
- Vì có tới **`119 / 447` runs (`26.6%`) thiếu 1 hoặc 2 ma trận `morsel` (`null`)**, ta **không thể** sắp xếp lại theo tọa độ từng run để gán nhãn `k` trên tập đầy đủ 447 runs. Thay vào đó, **ánh xạ cố định đơn ánh `k = {1 → 1, 2 → 2, 0 → 3}` (tức thứ tự `morsel1 → morsel2 → morsel0` theo `x` tăng dần, hoặc giữ nguyên nhãn chuẩn hóa `stated_goal ∈ {0, 1, 2}` kèm đối chiếu trực quan trái→phải trên `zed_left.mp4` khi có video)** là nhất quán trên 100% dữ liệu mà không làm mất `119` runs thiếu phát hiện thị giác.

---

## 3. Tính nhất quán và phân bố nhãn qua 447 runs

### 3.1. Phân bố toàn cục và tính hợp lệ logic
- **Nhãn `stated_goal`:** `447/447` là số nguyên hợp lệ `∈ {0, 1, 2}`, không có giá trị thiếu (`None`), không có giá trị ngoài phạm vi:
  - `0`: **`142`** (`31.8%`)
  - `1`: **`130`** (`29.1%`)
  - `2`: **`175`** (`39.1%`) — *nhẹ lệch về đỉnh `2` (`+5.8 pp` so với `33.3%`), do đó metric `balanced accuracy` là bắt buộc cho các bước sau.*
- **Tính hợp lệ logic `goal_success × any_success`:**
  - `(True, True)`: **`277`** (`62.0%`) — xiên đúng mục tiêu `stated_goal`.
  - `(False, False)`: **`152`** (`34.0%`) — không xiên được viên kẹo nào.
  - `(False, True)`: **`18`** (`4.0%`) — **xiên nhầm sang một viên kẹo khác** không phải `stated_goal`.
  - `(True, False)`: **`0`** (`0.0%`) — không có mâu thuẫn logic.

### 3.2. Phân bố theo điều kiện hỗ trợ (`control_mode.txt`)

| `control_mode` | Tổng runs | `stated_goal = 0` | `stated_goal = 1` | `stated_goal = 2` | `goal_success = True` | Tỷ lệ thành công |
|---|---:|---:|---:|---:|---:|---:|
| `0` (direct teleop) | 112 | 36 | 38 | 38 | 76 | 67.9% |
| `1` (low assist) | 115 | 39 | 32 | 44 | 72 | 62.6% |
| `2` (high assist) | 110 | 32 | 26 | 52 | 79 | 71.8% |
| `3` (autonomous) | 110 | 35 | 34 | 41 | 50 | **45.5%** |
| **Tổng cộng** | **447** | **142** | **130** | **175** | **277** | **62.0%** |

*(Lưu ý: ở `control_mode = 3`, tỷ lệ thất bại cao `60/110 = 54.5%` và tỷ lệ khớp hình học đầu xiên ở LOPO thấp nhất `73.3%`, vì trong chế độ tự động cao robot có thể tự lái nhầm sang mục tiêu khác nếu suy luận sai hoặc người dùng hủy.)*

### 3.3. Phân bố theo từng người tham gia (`p100–p123`)

| Participant | Runs | `sg = 0 / 1 / 2` | `cm = 0 / 1 / 2 / 3` | `goal_success=T` | Đủ 3 morsel |
|---|---:|---|---|---|---|
| `p100` | 19 | 6 / 6 / 7 | 5 / 5 / 4 / 5 | 13 | 17 |
| `p101` | 20 | 8 / 5 / 7 | 5 / 5 / 5 / 5 | 17 | 18 |
| `p102` | 20 | 6 / 7 / 7 | 5 / 5 / 5 / 5 | 13 | 15 |
| `p103` | 20 | 9 / 4 / 7 | 5 / 5 / 5 / 5 | 10 | 15 |
| `p104` | **14** | **1 / 7 / 6** | 5 / 5 / 3 / **1** | 13 | 13 |
| `p105` | **10** | 3 / 3 / 4 | 4 / 2 / **1** / 3 | 7 | **5** |
| `p106` | 19 | 5 / 8 / 6 | 5 / 5 / 5 / 4 | 9 | 12 |
| `p107` | 17 | 2 / 5 / 10 | 4 / 5 / 3 / 5 | 8 | **7** |
| `p108` | **14** | 6 / 2 / 6 | 4 / 3 / 4 / 3 | 6 | 12 |
| `p109` | 20 | 7 / 6 / 7 | 5 / 5 / 5 / 5 | 11 | 16 |
| `p110` | 20 | 7 / 5 / 8 | 5 / 5 / 5 / 5 | 13 | 12 |
| `p111` | 20 | 4 / 7 / 9 | 5 / 5 / 5 / 5 | 15 | 12 |
| `p112` | 20 | 6 / 6 / 8 | 5 / 5 / 5 / 5 | 12 | 13 |
| `p113` | 19 | 4 / 6 / 9 | 5 / 5 / 5 / 4 | 10 | 13 |
| `p114` | 20 | 7 / 5 / 8 | 5 / 5 / 5 / 5 | 17 | 18 |
| `p115` | 20 | 8 / 4 / 8 | 5 / 5 / 5 / 5 | 13 | 19 |
| `p116` | 19 | 6 / 8 / 5 | 4 / 5 / 5 / 5 | 9 | 18 |
| `p117` | **16** | 7 / 4 / 5 | **1** / 5 / 5 / 5 | 7 | **9** |
| `p118` | 20 | 7 / 5 / 8 | 5 / 5 / 5 / 5 | 16 | 11 |
| `p119` | 20 | 7 / 6 / 7 | 5 / 5 / 5 / 5 | 12 | 18 |
| `p120` | 20 | 6 / 7 / 7 | 5 / 5 / 5 / 5 | 11 | 15 |
| `p121` | 20 | 8 / 6 / 6 | 5 / 5 / 5 / 5 | 13 | 10 |
| `p122` | 20 | 5 / 4 / 11 | 5 / 5 / 5 / 5 | 11 | 13 |
| `p123` | 20 | 7 / 4 / 9 | 5 / 5 / 5 / 5 | 11 | 17 |

**Lưu ý mất cân bằng cục bộ:** `p104` chỉ có `1` run `stated_goal=0` và `1` run `cm=3`; `p105` chỉ còn `10` runs (`1` run `cm=2`); `p117` chỉ còn `1` run `cm=0`; `p122` có `11/20` runs chọn `stated_goal=2`. Khi gộp 4 người/fold theo 6-fold leave-participant-out ở Bước 4, mọi fold đều có đủ cả 3 lớp.

---

## 4. Các trường hợp bất thường về nhãn cần quyết định rõ trước Bước 3

1. **`119 / 447` runs (`26.6%`) thiếu 1 hoặc 2 ma trận `morsel` (`104` runs còn 2 morsel, `15` runs còn 1 morsel):**
   - Trong đó có **`39 / 447` runs (`8.7%`) mà chính `morsel{stated_goal}` bị `null`** (`18` run vẫn `goal_success = True`, `21` run `goal_success = False`).
   - Nguyên nhân: bộ nhận diện thị giác của robot bỏ sót viên kẹo khi khởi tạo, nhưng người tham gia vẫn có ý định rõ ràng (`stated_goal`) và nhiều trường hợp tự lái tay xiên trúng viên kẹo đó.
   - **Hệ quả:** Không loại bỏ tự động 119 runs này khỏi nhãn `stated_goal`; nhãn ý định **chỉ lấy từ `stated_goal` gốc** (không bao giờ lấy từ vị trí đầu xiên).
2. **`18 / 447` runs (`4.0%`) có `goal_success = False` nhưng `any_success = True` (xiên nhầm viên kẹo khác):**
   - Đối chiếu hình học ngoài mẫu xác nhận đầu xiên chỉ khớp `stated_goal` ở `1/12` (`8.3%`, sai số `8.24 cm`), tức người hoặc robot thực sự kết thúc ở viên kẹo khác với `stated_goal`.
   - Cần quyết định rõ trong PREREG trước Bước 3: giữ toàn bộ `stated_goal` (intention-to-treat) hay tách riêng phân tích độ nhạy loại `18` run xiên nhầm và/hoặc `152` run không xiên trúng (`any_success = False`).
3. **Chưa xác minh được `human_check_harmonic.csv` (30 run chấm tay trên video):**
   - Vì mới tải `_text.tar.gz` (chưa tải video), chưa thể xác minh đồng thuận ≥ 95% với người xem trên `zed_left.mp4` / `world.mp4` và chưa xác nhận trực quan chiều trái→phải của `morsel0/1/2` trong ảnh camera ZED.
