# STOP S0 (v3): goal-conditioned support-task execution

04/12/2026, khoảng 18:10. Chỉ dùng CPU (`CUDA_VISIBLE_DEVICES=""`). Không rollout, không dựng env, không dùng GPU, không đụng B2.
Log đầy đủ nằm trong `stop_s0_checks.md`, do `scripts/stage21b_support_s0.py` sinh ra. Bản v2 giữ ở `stop_s0_v2.md`, đã bị thay thế.

**Trạng thái: 1 FAIL theo luật ở mục 3.1, đang chờ Trang xác nhận. Mục 3.3 làm được một phần. Mọi mục khác OK.**

1. **Dữ liệu: OK.**
   - Ghép zip ra sha256 `710afc3518cb1329…`. Gói đã giải nén vào thư mục mới.
   - 160 dòng. 120 dòng s1–s3 trùng bản 01/12 từng ô (1680 ô, 0 ô khác). 4 cột support nằm ở cuối.
   - Bảng support đọc từ CSV khớp mục 2.
2. **Mục 3.1: FAIL theo luật.**
   - Trường `:language` trong bddl của t = 0, 2, 3, 4, 6 khác câu chuẩn.
   - Câu chuẩn lấy từ tên file (`task.language`); đó cũng là câu env đưa cho robot và câu trong npz. Ba nguồn này khớp đúng từng ký tự.
   - Trường `:language` trong bddl không được dùng trong pipeline. Chi tiết ở `stop_s0_v2.md`.
   - **Đề xuất:** lấy câu từ tên file làm chuẩn. Đã ghi vào PREREG §3.
3. **Mục 3.2: OK.** Cả 10 task đều có 50 init state.
4. **Mục 3.3: làm được một phần.**
   - Phần regions / fixtures / objects / init trong bddl trùng từng byte trên 10 task.
   - **Bỏ qua phần dựng env và chụp ảnh:** không có OSMesa, và không được dùng GPU.
5. **Mục 3.4–3.5: OK.**
   - Với mỗi t và mỗi i ∈ 0..23 có đúng 1 đơn vị B1 u′ (kiểm 168 cặp).
   - JSON B1 của T-oracle và L-oracle có đủ cho mọi u′, cùng task / init / seed, không crash. S0 không đọc cột success.
   - `units_support.csv` (v3) có 240 dòng, thêm cột `u_prime, seed_u_prime`; sha256 **`882e2db6d015d5384c1ca5753e7410ad02b77b7a44dfc8a212bfd0b25b693335`**.
6. **Mục 3.6**, tính trên 216 đơn vị:

| bộ đọc | ĝ = G02 | đúng mục tiêu | đúng task hỗ trợ | dùng lại B1 | đơn vị cần chạy mới → khóa duy nhất |
|---|---|---|---|---|---|
| S-person (p50) | 20 | 52 (24,1%) | 54 (25,0%) | 54 | 142 → 128 |
| S-scene (S) | 72 | 14 (6,5%) | 18 (8,3%) | 18 | 126 → 106 |

   Hai bên chung 46 khóa, nên **tổng rollout mới sau khi bỏ trùng là 188**. Có 28 khóa trong số đó trùng đầu vào và seed với B1 T-wrong; theo v3, các khóa này vẫn chạy mới.
7. **Mục 3.7: giờ GPU.**
   - Thời gian trung bình mỗi episode ở B1: VLIA 10,7 s, T-wrong 13,3 s.
   - 188 × 10,7–13,3 s ≈ **0,56–0,70 giờ**, cộng khoảng 2 phút nạp model.
   - L-support và S-oracle dùng lại B1 nên không tốn GPU. Không cần bớt điều kiện nào.

## Thời gian chạy dự kiến (cập nhật 18:03)
- B2 hiện chạy 9,1 s/episode, còn khoảng 1,06 giờ, nên dự kiến xong khoảng **19:05**. Rollout support chỉ bắt đầu sau đó, khi Trang đã gõ "ok support".
- Máy: GPU RTX 2000 Ada 16 GB, B2 chỉ dùng khoảng 2 GB và khoảng 15% GPU. CPU 16 nhân, RAM 15 GB; mỗi tiến trình runner chiếm khoảng 4,7 GB RAM. **Nút thắt là CPU/RAM (mô phỏng MuJoCo), không phải GPU**, nên chạy nhiều tiến trình hơn không làm GPU chạy nhanh hơn.
- 188 rollout mới:
  - 1 tiến trình: khoảng 34–42 phút.
  - **2 tiến trình (tối đa theo RAM): khoảng 20–25 phút**, cộng khoảng 2 phút nạp model.
  - Nếu job CPU `stage21c` vẫn còn chạy thì cộng thêm khoảng 30%.
- Phân tích sau rollout (bootstrap trên CPU) mất vài phút.

## Điều kiện 1 của "ok support" (18:20): 5 cặp câu (chi tiết và `(:goal …)` xem DEVIATIONS_SUPPORT.md)

| t | G | câu trong bddl | câu từ tên file |
|---:|---|---|---|
| 0 | G01 | Open the middle layer of the drawer | open the middle drawer of the cabinet |
| 2 | G08 | Put the wine bottle on the top of the drawer | put the wine bottle on top of the cabinet |
| 3 | G02 | Open the top layer of the drawer and put the bowl inside | open the top drawer and put the bowl inside |
| 4 | G05 | Put the bowl on the top of the drawer | put the bowl on top of the cabinet |
| 6 | G06 | Put the cream cheese on the bowl | put the cream cheese in the bowl |

- Mapping G01–G10 → task trùng B1: units.csv và 480 JSON B1, 0 chỗ khác.
- t = 2, 4 khác đích ("drawer" so với "cabinet"); t = 6 khác quan hệ ("on" so với "in"). Vì vậy **DỪNG theo điều kiện 1, chờ Trang trả lời.**
- `(:goal …)` trong bddl chỉ cùng một đích vật lý ở cả 5 task, nên luật thành công không đổi.
