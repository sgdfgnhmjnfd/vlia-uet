# STAGE 25 (HARMONIC) — KIỂM TOÁN TOÀN VẸN DỮ LIỆU VÀ ĐIỀU KIỆN SẴN SÀNG (STEP 2 DATA INTEGRITY)

- **Ngày kiểm toán:** 2026-12-02
- **Archive đã tải:** `/media/dhqg/d3/harmonic/harmonic_1.0.0_text.tar.gz` (ID Drive `1G4_fGdH0fB_8JCHj4vCEfcaej-oXs7M4`)
- **Dung lượng nén:** **`4,567,474,452` bytes (`4.2538 GiB`)** — khớp chính xác từng byte với dung lượng trên Google Drive.
- **SHA-256:** `6565540819ad1dd6af1ad16eae16da4622060657c9632d8f4dc20598e1c933e5`
- **Thư mục giải nén độc lập:** `/media/dhqg/d3/harmonic/text/` (**`7.7 GB`** giải nén; thư mục `/media/dhqg/d3/harmonic/sample/` hoàn toàn không bị ghi đè).
- **Đối chiếu mẫu `p122/run/011` giữa `_sample.tar.gz` và `_text.tar.gz`:** SHA-256 khớp **100% (`5/5` file chính)** (`morsel.yaml`, `control_mode.txt`, `ada_joy.csv`, `assistance_info.csv`, `robot_position.csv`).

---

## 1. Kiểm kê tổng thể: 447 runs thực tế (thiếu 33 runs so với 480 danh nghĩa)

Cấu trúc gốc sau giải nén là `harmonic_0.5.0/p100` … `harmonic_0.5.0/p123` (`24` người tham gia). Ngoài `run/`, tất cả 24 người có thư mục `check/` và 14 người có `calib/` (đều là dữ liệu hiệu chuẩn eye-tracker Pupil Labs).

- **Tổng số run hiện có:** **`447 / 480`** (thiếu **`33` runs = `6.88%`** trên `9/24` người tham gia; không có run nào ngoài khoảng `000–019`):

| Participant | Số runs có | Số runs thiếu | Danh sách run ID bị thiếu | Ghi chú mất cân bằng điều kiện |
|---|---:|---:|---|---|
| `p100` | 19/20 | 1 | `014` | Thiếu 1 run `cm=2` |
| `p104` | **14/20** | **6** | `006, 015, 016, 017, 018, 019` | Chỉ còn `1` run `cm=3`, `1` run `sg=0` |
| `p105` | **10/20** | **10** | `004, 006, 009, 010, 011, 012, 013, 017, 018, 019` | Mất 50% thử nghiệm; chỉ còn `1` run `cm=2` |
| `p106` | 19/20 | 1 | `006` | Thiếu 1 run `cm=3` |
| `p107` | 17/20 | 3 | `005, 016, 017` | Thiếu `cm=0` (1) và `cm=2` (2) |
| `p108` | **14/20** | **6** | `002, 003, 009, 012, 014, 017` | Mất đều các điều kiện (`cm=0..3`: 4/3/4/3) |
| `p113` | 19/20 | 1 | `010` | Thiếu 1 run `cm=3` |
| `p116` | 19/20 | 1 | `013` | Thiếu 1 run `cm=0` |
| `p117` | **16/20** | **4** | `016, 017, 018, 019` | Chỉ còn `1` run `cm=0` |

*(15 người còn lại `p101, p102, p103, p109–p112, p114–p115, p118–p123` đều đủ đúng `20/20` runs.)*

---

## 2. Toàn vẹn cấu trúc file bên trong 447 runs

| Nhóm file | Hiện diện & không rỗng | Ghi chú kiểm toán |
|---|---:|---|
| `text_data/morsel.yaml`, `control_mode.txt` | **447 / 447 (100%)** | Đọc YAML/int sạch 100%, không có file lỗi cú pháp. |
| `text_data/ada_joy.csv`, `input_info.csv`, `assistance_info.csv` | **447 / 447 (100%)** | `0` lỗi không đơn điệu thời gian (`nonmono_joy = 0`, `nonmono_ass = 0`), `0` giá trị `p_goal` không hữu hạn. |
| `text_data/robot_position.csv`, `joint_positions.csv` | **447 / 447 (100%)** | `0` giá trị `NaN`/`Inf` ở `mico_fork_tip`; `mico_link_base` luôn bằng `(0, 0, 0)`. |
| `text_data/gaze_positions.csv`, `myo_emg.csv`, `myo_imu.csv`, `myo_ori.csv` | **447 / 447 (100%)** | Có đủ ở mọi run. |
| File OpenPose (`*openpose*` / `*pose*`) | **224 / 447 (50.1%)** | Thiếu hoàn toàn ở 8 người (`p107, p110, p111, p112, p115, p119, p122, p123`) và thiếu một phần ở 7 người khác (`p101, p103–p106, p108, p109, p113, p114, p116–p117, p120`). |
| `stats/` (`run_info.yaml`, `zed_summary_stats.yaml`, `world_summary_stats.yaml`) | **0 / 447 (0%)** | **Không nằm trong `_text.tar.gz`!** Do đó từ `_text.tar.gz` chưa xác định được người tham gia nào bị thiếu video ZED và chưa có `*_timestamps.npy`. |
| `videos/` (`*.mp4`, `*_timestamps.npy`) | **0 / 447 (0%)** | Đúng phạm vi gói text-only. |

---

## 3. Kiểm toán các mốc thời gian (`t_move`, `t_end`) và bất thường

1. **Mốc `t_move` (nhập joystick đầu tiên khác 0 trong `ada_joy.csv`):**
   - Hiện diện: **`444 / 447`** (`min = 0.00 s`, trung vị `2.55 s`, `max = 36.88 s`).
   - **Bất thường — `3 / 447` runs không có bất kỳ nhập joystick nào (`t_move_joy = None`):**
     - `p105/007` (`cm=3`), `p107/012` (`cm=3`), `p107/013` (`cm=3`) — cả 3 đều thuộc chế độ tự động hoàn toàn (`cm=3`), nơi robot tự di chuyển mà người không chạm cần điều khiển!
     - **Hệ quả:** Ở 3 runs này, cửa sổ `Pre` (kết thúc tại `t_move`) và `M(p25/p50)` (theo `[t_move, t_end]`) không xác định từ joystick; cần định nghĩa quy tắc xử lý rõ (loại khỏi phân tích mốc neo `t_move` hoặc rơi về `t_move_exec` từ `assistance_info.csv`).
2. **Mốc `t_end` (kết thúc điều khiển / bắt đầu xiên tự động):**
   - **`assistance_info.csv` (`ass_t_last`) & `input_info.csv` (`input_t_last`):** có đủ **`447 / 447` runs** (`min = 3.31 s`, trung vị `30.59 s`, `max = 205.58 s`).
   - **Thời lượng teleop (`ass_t_last − t_move_joy`, `n=444`):** `min = 1.87 s`, Q1 `16.47 s`, trung vị `27.65 s`, Q3 `46.19 s`, `max = 202.86 s`. Chỉ có **`1 / 444` run ngắn hơn `2.0 s`** (`p118/007`: `1.87 s`, nơi cửa sổ `M(end)` dài `2 s` sẽ chạm trước `t_move` nhẹ `0.13 s`).
   - **Cơ chế nhấn giữ nút `buttons_0` trong `ada_joy.csv`:**
     - Vì ROS `/joy` chỉ ghi bản tin khi trạng thái thay đổi lúc trục joystick đứng yên, việc nhấn giữ `b0 = 1` hơn `500 ms` tạo 2 dạng bản ghi: `152` runs có nhiều dòng `b0=1` liên tiếp (`>= 0.45 s`) và `286` runs có 1 dòng `b0=1` nối tiếp bởi dòng nhả `b0=0` sau `>= 0.45 s` → tổng **`438 / 447` (`98.0%`)** khớp cơ chế giữ nút `> 500 ms` (`ass_t_last − t_b0_press_start` có IQR `[0.525, 0.546] s`, trung vị `0.534 s`!).
     - **`9 / 447` trường hợp ngoại lệ (`b0` < `0.45 s`):**
       - `5` runs (`p107/001`, `p112/009`, `p116/014`, `p116/015`, `p116/016`): `ada_joy` ngừng ghi ngay tại bản tin `b0=1` chưa kịp ghi bản tin nhả `b0=0`, và `ass_t_last − t_b0_press` vẫn đúng `+0.52` đến `+0.56 s`!
       - `4` runs (`p104/002`, `p119/005`, `p123/005`, `p123/017`): có thêm 1 lần bấm nút ngắn **sau khi** `assistance_info.csv` đã kết thúc.
     - **Khuyến nghị mốc `t_end` chuẩn:** Dùng `ass_t_last` (hoặc `t_end_pre_press = ass_t_last − 0.5 s` để bảo đảm cắt tuyệt đối trước khi người bắt đầu nhấn giữ nút xác nhận), không lấy trực tiếp dòng cuối cùng của `ada_joy.csv`.
3. **Bất thường ma trận `morsel.yaml`:**
   - **`119 / 447` runs (`26.6%`)** thiếu 1–2 ma trận morsel (`null`): `104` runs còn 2 morsel, `15` runs còn 1 morsel; trong đó `39` runs có chính `morsel{stated_goal} = null`.
   - **`131 / 447` runs (`29.3%`)** có `morsel_perm` không phải song ánh trên `{0, 1, 2}` (thiếu phần tử, dư hộp phát hiện bị lọc, hoặc nhiều-tới-một); tất cả đều đã giải thích và khớp `100%` (`447/447`) bằng công thức `MEAN + RENORM`.

---

## 4. Các điều kiện CHƯA ĐỦ để chuyển sang Bước 3 (cần phê duyệt riêng)

1. **Chưa có video sạch (`zed_left.mp4`, `world.mp4`), `*_timestamps.npy` và `stats/`:**
   - Gói `_text.tar.gz` không chứa `videos/` và `stats/`. Do đó chưa thể kiểm kê chính xác người tham gia bị thiếu `zed_left.mp4` (bài báo ghi thiếu 1/24 người), chưa kiểm tra tỷ lệ rơi khung hình trên cả 447 runs, và chưa tạo/chấm tay 30 runs cho **`human_check_harmonic.csv`** (yêu cầu đồng thuận ≥ 95% của Bước 2).
   - Cần quyết định phê duyệt tải `harmonic_1.0.0_data.tar.gz` (`68.38 GiB`; `/media/dhqg/d3` còn trống `1.39 TB`).
2. **Cần khóa quy tắc tập mẫu hợp lệ (inclusion/exclusion) trước khi mở Bước 3:**
   - **Nhãn:** Xác nhận dùng trực tiếp `stated_goal ∈ {0, 1, 2}` (không dùng vị trí đầu xiên để tạo/thay nhãn), ánh xạ cố định `1→1, 2→2, 0→3` sau khi đối chiếu hướng trái→phải trên ảnh `zed_left.mp4`.
   - **Tập phân tích chính vs. nhạy cảm:** Vì `T_world_base` có độ lệch phần cứng `2–3 cm` sau `p106` và `119` runs có `morsel` bị `null`, đề xuất **giữ nguyên toàn bộ runs có video hợp lệ theo `stated_goal`** (chỉ loại run thiếu video hoặc thiếu `t_move` ở 3 run `cm=3` nếu cần cho cửa sổ neo `t_move`), đồng thời báo cáo riêng phân tích độ nhạy trên tập con `goal_success = True` (`277` runs) và tập loại `18` runs xiên nhầm (`goal_success = False & any_success = True`).
3. **Cần khóa nguồn code fusion Stage 24 và cấu trúc PREREG:**
   - Xác nhận đường dẫn script fusion Stage 24 (nếu có sẵn trên máy lab) hoặc cho phép tái cài đặt chuẩn theo mô tả Stage 24 (`cat` = ghép block SigLIP và VideoMAE đã L2-norm + z-score trong train fold, `late` = trung bình xác suất OOF) và viết `PREREG.md` trước mọi bước trích xuất/đánh giá.
