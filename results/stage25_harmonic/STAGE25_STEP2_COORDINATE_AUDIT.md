# STAGE 25 (HARMONIC) — KIỂM TOÁN HỆ TỌA ĐỘ VÀ PHÉP BIẾN ĐỔI `T_world_base` (STEP 2 COORDINATE AUDIT)

- **Ngày kiểm toán:** 2026-12-02
- **Nguyên tắc bắt buộc đã tuân thủ:**
  1. **Không fit và xác nhận `T_world_base` trên cùng một tập dữ liệu:** Mọi đánh giá định lượng đều thực hiện hoàn toàn **ngoài mẫu theo người tham gia** (Disjoint Half-Participant Split `p100–p111 ↔ p112–p123` và 24-fold Leave-One-Participant-Out `LOPO`).
  2. **Không dùng vị trí đầu xiên (`mico_fork_tip`) để tạo hoặc thay thế nhãn ý định:** Phép biến đổi chỉ dùng cho mục đích kiểm toán độ nhất quán hình học độc lập.

---

## 1. Xác minh tồn tại tham số biến đổi tọa độ gốc trong archive

- Kiểm tra toàn bộ `text_data/`, `p*/calib/`, `p*/check/` trong `harmonic_1.0.0_text.tar.gz`:
  - `p*/calib/` (có ở `14/24` người) và `p*/check/` (có ở `24/24` người) **chỉ chứa file hiệu chuẩn mắt kính Pupil Labs** (`gaze_positions.csv`, `pupil_eye0/1.csv`, `pupil_cal_eye0/1.csv`, `world_cal_positions.csv`).
  - **Không có** file URDF, TF static transform hay file calibration nào công bố sẵn ma trận biến đổi `T_world_base` giữa hệ `mico_link_base` (`robot_position.csv`) và hệ thế giới/bàn OpenRAVE (`morsel.yaml`).
- Kiểm tra gốc tọa độ robot: trên toàn bộ `447/447` runs, `mico_link_base_{x,y,z}` luôn bằng `(0.0, 0.0, 0.0)` với sai số `0.0` và `0` giá trị `NaN`/`Inf` ở `mico_fork_tip`. Trong khi đó `morsel0/1/2` luôn ở mặt phẳng `z = 0.7950 m`, `x ∈ [0.588, 0.768] m`, `y ∈ [-0.118, +0.121] m`.

---

## 2. Đánh giá độc lập ngoài mẫu cho phép biến đổi `T_world_base`

Phép biến đổi cứng 3D `SE(3)` (Kabsch/Procrustes, `det(R) = +1`) được ước lượng **chỉ trên tập huấn luyện** gồm các run `goal_success == True` có đủ 3 ma trận morsel của các người tham gia thuộc tập train, sau đó đánh giá hoàn toàn ngoài mẫu trên các người tham gia bị giữ ra (test). Hai mốc vị trí đầu xiên được kiểm tra độc lập: `fork_at_tend` (tại cuối `assistance_info.csv`) và `fork_at_spear_minz` (điểm hạ nĩa thấp nhất sau `t_end`).

### 2.1. Kiểm chứng tách đôi người tham gia (Disjoint Half-Participant Split)

| Điểm mốc & giả thuyết chỉ số | Chiều tách (`train → test`) | `n_tr / n_te` | Sai số 3D trung vị / p90 (cm) | Sai số XY trung vị (cm) | Khớp viên gần nhất XY (toàn test) | Khớp XY trên `non_id_perm` |
|---|---|---:|---:|---:|---:|---:|
| **`fork_at_tend \| direct`** | `p100–p111 → p112–p123` | 94 / 105 | `1.99 / 5.94` | `1.79` | **`96.2%`** | **`96.1%`** (`n=76`) |
| **`fork_at_tend \| direct`** | `p112–p123 → p100–p111` | 105 / 94 | `3.49 / 5.23` | `3.20` | **`93.6%`** | **`94.9%`** (`n=78`) |
| **`fork_at_spear_minz \| direct`** | `p100–p111 → p112–p123` | 94 / 105 | `1.89 / 5.09` | `1.89` | **`96.2%`** | **`96.1%`** (`n=76`) |
| **`fork_at_spear_minz \| direct`** | `p112–p123 → p100–p111` | 105 / 94 | `3.14 / 4.65` | `3.14` | **`93.6%`** | **`94.9%`** (`n=78`) |
| `fork_at_tend \| perm` *(giả thuyết sai)* | `p100–p111 → p112–p123` | 93 / 105 | `8.12 / 13.98` | `6.99` | `30.5%` | `22.4%` (`n=76`) |
| `fork_at_tend \| inv_perm` *(giả thuyết sai)* | `p100–p111 → p112–p123` | 92 / 104 | `6.66 / 10.39` | `6.31` | `44.2%` | `22.7%` (`n=75`) |

- **Độ ổn định tham số `T_world_base` giữa hai nửa độc lập (`fork_at_spear_minz | direct`):**
  - Nửa A (`p100–p111`): `R ≈ xoay quanh trục Z khoảng +7.1°`, `t = [0.3712, 0.2935, 0.7956] m`.
  - Nửa B (`p112–p123`): `R ≈ xoay quanh trục Z khoảng +3.6°`, `t = [0.3980, 0.3230, 0.8054] m`.
  - Chênh lệch tịnh tiến giữa hai nửa chỉ `~2.7 cm` ở `x`, `~3.0 cm` ở `y`, `~1.0 cm` ở `z` (giải thích ở Mục 3 về dịch chuyển hệ thống giữa `p106` và `p107`).

### 2.2. Kiểm chứng chéo 24-fold Leave-One-Participant-Out (LOPO, `fork_at_tend | direct`)

| Nhóm đánh giá ngoài mẫu (đủ 3 morsel, `n=328`) | `n` | Khớp viên gần nhất XY | Sai số XY trung vị (cm) | Sai số XY p90 (cm) | Sai số 3D trung vị (cm) |
|---|---:|---:|---:|---:|---:|
| **`goal_success = True`** | 199 | **`96.0%`** (191/199) | `2.09` | `4.65` | `2.56` |
| — trong đó `non_id_perm` | 154 | **`96.8%`** (149/154) | `2.37` | `4.70` | `2.64` |
| — theo `control_mode` (`gs=True`): `cm=0` | 46 | `87.0%` | `4.19` | — | — |
| — theo `control_mode` (`gs=True`): `cm=1` | 53 | `96.2%` | `1.88` | — | — |
| — theo `control_mode` (`gs=True`): `cm=2` | 62 | **`100.0%`** | `1.55` | — | — |
| — theo `control_mode` (`gs=True`): `cm=3` | 38 | **`100.0%`** | `1.52` | — | — |
| **`goal_success = False & any_success = True`** *(xiên nhầm viên khác)* | 12 | **`8.3%`** (1/12) | **`8.24`** | `11.03` | `8.28` |
| **`any_success = False`** *(không xiên trúng viên nào)* | 117 | `83.8%` (98/117) | `2.23` | `6.38` | `3.09` |
| **Toàn bộ `328` runs đủ 3 morsel** | 328 | **`88.4%`** (290/328) | `2.29` | `5.88` | `2.75` |

- **So sánh `SE(3)` vs `Translation-only` (chỉ tịnh tiến, `R = I`) trên LOPO `gs=True` (`n=199`):**
  - `SE(3)`: khớp `96.0%`, trung vị `2.09 cm`, p90 `4.65 cm`.
  - `Translation-only`: khớp `95.5%`, trung vị `2.14 cm`, p90 `4.54 cm`.
  - Hai trục hệ tọa độ `mico_link_base` và bàn OpenRAVE gần như song song (chỉ lệch góc yaw nhỏ vài độ).
- **Mở rộng ngoài mẫu trên toàn bộ `447` runs** (dùng tâm trung bình của `morsel{i}` tính **chỉ trên tập train 23 người** khi một viên kẹo bị `null` ở test):
  - `goal_success = True` (`n=277`): khớp **`263 / 277` (`94.9%`)**.
  - Toàn bộ `447` runs: khớp **`393 / 447` (`87.9%`)**.
  - Riêng `39` runs có `morsel{stated_goal} = null`: `16 / 18` (`88.9%`) trên `gs=True` và `30 / 39` (`76.9%`) trên tất cả `39` runs.

---

## 3. Phát hiện quan trọng: Dịch chuyển tọa độ phần cứng giữa `p100–p106` và `p107–p123`

Khi xem vector sai số trung bình ngoài mẫu (LOPO) theo từng người tham gia (`fork_at_tend | direct`, đơn vị `cm`):
- Biên độ dịch chuyển XY trung bình theo người: `min = 0.27 cm`, trung vị `1.31 cm`, `max = 3.10 cm` (`p100`).
- **Dịch chuyển hệ thống rõ rệt theo trục `y` sau `p106`:**
  - **`p100–p106` (7 người đầu):** sai số trục `y` **100% dương**: `[+2.52, +1.56, +0.69, +1.88, +0.04, +2.53, +1.99] cm` (trung bình `~+1.60 cm`).
  - **`p107–p123` (17 người sau):** sai số trục `y` chuyển sang âm/gần 0: `[-0.87, -1.52, -0.70, -0.30, -0.75, -1.66, -1.98, -0.81, -0.52, -0.91, +0.10, -0.38, -0.76, -0.41, +0.63, -0.94, +0.63] cm` (trung bình `~-0.66 cm`).
- **Giải thích vật lý:** Giữa `p106` và `p107`, vị trí tương đối giữa xe lăn/đế robot Mico và bàn/camera hiệu chuẩn OpenRAVE đã dịch chuyển cố định khoảng **`2.2–2.5 cm` theo trục `y`**. Vì khoảng cách giữa các viên kẹo chỉ `~7–9 cm`, độ lệch `2–3 cm` này (cộng với sai số dừng tay `~4.2 cm` ở chế độ `cm=0` direct teleop) đủ làm một số run `cm=0` thành công bị gán nhầm sang viên kẹo kế cận nếu dùng một phép biến đổi toàn cục đơn lẻ (ví dụ `p100` `agree_gs = 81.8%`, `cm=0` toàn cục `agree_gs = 87.0%`).

---

## 4. Kết luận về khả năng dùng `T_world_base` độc lập

1. **Có thể ước lượng độc lập ngoài mẫu (`T_world_base`) đủ chính xác để xác nhận quy ước chỉ số và kiểm tra chéo cấp thống kê:** Khớp `96.0%` ngoài mẫu trên `goal_success=True` (`100.0%` ở `cm=2, 3`) và `8.3%` trên các run xiên nhầm (`goal_success=False, any_success=True`) khẳng định tuyệt đối tính đúng đắn của nhãn `stated_goal`.
2. **Không đủ sạch (sai số 2–3 cm do dịch chuyển giữa `p106`/`p107` + 4.2 cm ở `cm=0`) để làm bộ lọc loại bỏ tự động ở mức từng run:**
   - Nếu áp dụng máy móc quy tắc "loại mọi run mà `T(fork_at_tend)` không gần `stated_goal` nhất", ta sẽ **loại nhầm tới `13.0%` các run thành công ở `cm=0`** (chế độ quan trọng nhất — direct teleop!), loại nhầm `16%` runs `any_success=False` (dù người vẫn đang lái về đúng mục tiêu nhưng xiên trượt vài cm), và loại mất toàn bộ `119` runs thiếu ma trận `morsel`.
   - Do đó, **khuyến nghị cho Bước 2/3:** Giữ `stated_goal` là nhãn gốc duy nhất (tuyệt đối không thay thế bằng đầu xiên); dùng `T_world_base` ngoài mẫu **chỉ như báo cáo kiểm toán chất lượng và phân tích nhạy cảm (sensitivity check)**, còn xác minh nhãn ở mức run phải dựa trên chấm tay video (`human_check_harmonic.csv`) sau khi có video.
