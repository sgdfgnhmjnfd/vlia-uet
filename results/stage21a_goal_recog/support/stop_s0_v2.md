# STOP S0: goal-conditioned support-task execution (Stage 21A Phần B, bổ sung)

04/12/2026, khoảng 17:50–18:10, máy lab. Chỉ dùng CPU (`CUDA_VISIBLE_DEVICES=""`). Không rollout, không dựng env, không dùng GPU. Không đụng tới job B2 (pid 89268). Chưa commit.
Log đầy đủ của từng bước kiểm tra nằm trong `stop_s0_checks.md`, do `scripts/stage21b_support_s0.py` sinh ra.

**Trạng thái: có 1 FAIL theo luật ở mục 3.1. Đang DỪNG, chờ Trang quyết định trước khi gõ "ok support".**

## Dữ liệu (mục 1)
- Ghép part0 và part1 cho sha256 `710afc3518cb13296fa2…`, khớp tiền tố `710afc3518cb1329`. Gói đã được giải nén sẵn vào `/media/dhqg/d3/datasets/own_libero_goal_2026-12-04/` (thư mục mới, bản 01/12 không bị ghi đè).
- `labels_all.csv` mới có 160 dòng, mỗi phiên s1–s4 40 dòng; sha256 `93be6d6d…`. 4 cột support được thêm ở cuối, đúng thứ tự.
- 120 dòng s1–s3: mọi cột cũ trùng từng ô với bản 01/12 (so 1680 ô, 0 ô khác), cùng thứ tự dòng.
- Trong mỗi mục tiêu g, các cột support không đổi giữa các dòng. Bảng support đọc từ CSV khớp bảng ở mục 2. Câu `support_action` khớp đúng từng ký tự với câu chuẩn và với `task_embeddings_goal.npz`. G01 ghi `co_gan_dung` trong CSV, được ghi thành `gan_dung` trong `units_support.csv`.

## 3.1 Câu lệnh của task: **FAIL theo luật (cần Trang quyết định)**
Ba nguồn khớp đúng từng ký tự với câu chuẩn cho cả 10 task: (a) `task.language` của LIBERO benchmark, (b) `task_embeddings_goal.npz`, (c) bảng ở mục 2 và bảng 10 mục tiêu.

Trường `(:language …)` **bên trong file bddl** khác câu chuẩn ở 5/10 task (không chỉ khác chữ hoa):

| t | G | `:language` trong bddl | câu chuẩn (tên file, npz, env) |
|---:|---|---|---|
| 0 | G01 | Open the middle layer of the drawer | open the middle drawer of the cabinet |
| 2 | G08 | Put the wine bottle on the top of the drawer | put the wine bottle on top of the cabinet |
| 3 | G02 | Open the top layer of the drawer and put the bowl inside | open the top drawer and put the bowl inside |
| 4 | G05 | Put the bowl on the top of the drawer | put the bowl on top of the cabinet |
| 6 | G06 | Put the cream cheese on the bowl | put the cream cheese in the bowl |

5 task còn lại (1, 5, 7, 8, 9) chỉ khác chữ hoa ở đầu câu.

Giải thích: LIBERO lấy `task.language` từ **tên file** bddl (`grab_language_from_filename` trong `libero/libero/benchmark/__init__.py`). Lerobot đặt `task_description = task.language` (`lerobot/envs/libero.py:172`). Runner Phần B kiểm `task_description == CANONICAL` rồi mới chạy. Vì vậy câu robot nhận được (L-support) và câu dùng để tra token (S-*) đều là câu chuẩn. Trường `:language` trong bddl không được dùng ở đâu trong pipeline. Đây là điều có sẵn của bản LIBERO gốc. Nó cũng đúng như vậy với B1 (L-oracle 176/240).

Đề xuất: chấp nhận "câu chuẩn = tên file = `task.language` = npz" làm chuẩn so khớp, và ghi lệch này vào `PREREG_SUPPORT.md`. **Trang quyết.**

Hai bản bddl/init đang cài (bản runner dùng qua `~/.libero/config.yaml` nằm ở `anaconda3/envs/lerobot`, và bản trong `.venv`) trùng từng byte.

## 3.2 Số init state
Cả 10 task đều có 50 init state. 7 task được dùng làm S(g): t = 1, 2, 3, 4, 6, 7, 8 (G04, G08, G02, G05, G06, G10, G03). Cả 7 đều có ≥ 24. **OK.** Sha256 của từng file init xem trong `stop_s0_checks.md`.

## 3.3 Cùng cảnh
- Khai báo trong bddl: `(:regions …)`, `(:fixtures …)`, `(:objects …)` và cả `(:init …)` trùng từng byte trên cả 10 task. **OK.** Chỉ `(:obj_of_interest …)`, `(:goal …)` và `:language` khác nhau, đúng như mong đợi.
- **Bỏ qua phần dựng env và chụp ảnh đầu ở init 0, 5, 23** (kiểm ngăn đóng, bếp tắt, vị trí bát/chai/hộp/đĩa). Lý do: máy không có OSMesa (`MUJOCO_GL=osmesa` báo PyOpenGL không nạp được libOSMesa), còn EGL/GPU thì bị cấm trong lúc B2 chạy. **Phần này còn treo.** Có thể làm sau khi B2 xong, bằng EGL (khoảng 21 lần reset env, không chạy policy, vài phút).

## 3.4 Quy tắc gán init
Đơn vị u (mục tiêu người g, init index i) chạy trong env của task S(g), với **init state thứ i trong file init của task S(g)**, seed = 1000 + u (giữ seed của đơn vị gốc ở Phần B). Init i của task S(g) **khác** init i của task g, vì hai task có hai file `.pruned_init` khác nhau. Vì vậy đơn vị support không bắt đầu từ cùng cảnh với đơn vị Phần B tương ứng.

Hệ quả của ánh xạ nhiều-một: G07 và G08 (cùng ra G05), G06 và G09 (cùng ra G03) dùng chung init 0..23 của cùng một task. Có 48 cặp (S(g), init) được dùng 2 lần; hai lần này chỉ khác nhau ở seed.

## 3.5 `units_support.csv`
- 240 dòng, cột `u, clip_id, session, g, S(g), mapping_status, init_index, seed`.
- `mapping_status`: co 192, gan_dung 24 (G01), khong 24 (G02, S(g) = ngoai_bo, không rollout). Có 216 đơn vị có S(g) hợp lệ.
- Số đơn vị theo S(g): G03 48, G05 48, G02 24, G04 24, G06 24, G08 24, G10 24, ngoai_bo 24.
- **sha256 `2922bcd78bf06a4f1f199cc7080063d9b72220478b7e94f31fa33f2314ea911b`**
- Nguồn: `results/stage21a_partB/units.csv` (sha256 `cac7db05…`, đã kiểm).

## 3.6 Chọn task hỗ trợ từ dự đoán đóng băng (không rollout)
Nguồn là `oof_predictions.csv` (sha256 `e8d3e61c…ac1a`, đã kiểm, không chạy lại), lấy reader cat / view tren / split LOSO.

| bộ đọc | ĝ = G02 (clip /120) | ĝ = G02 (đơn vị /216) | đúng mục tiêu ĝ = g /216 | đúng task hỗ trợ S(ĝ) = S(g) /216 | đúng mục tiêu /192 (bỏ G01) | đúng task hỗ trợ /192 (bỏ G01) |
|---|---|---|---|---|---|---|
| S-person (p50) | 20 (16,7%) | 20 (9,3%) | 52 (24,1%) | **54 (25,0%)** | 40 (20,8%) | 42 (21,9%) |
| S-scene (S) | 41 (34,2%) | 72 (33,3%) | 14 (6,5%) | **18 (8,3%)** | 6 (3,1%) | 10 (5,2%) |

- Đơn vị có ĝ = G02 được tính là chọn sai và tính thất bại, vẫn nằm trong mẫu số 216.
- Lợi từ ánh xạ nhiều-một (ĝ ≠ g nhưng S(ĝ) = S(g)) nhỏ: p50 có 2/216 đơn vị, S có 4/216.
- Tỉ lệ ĝ = G02 trên 240 đơn vị: p50 40 (16,7%), S 82 (34,2%). Với S, bộ đọc đoán G02 cho cả 8 đơn vị của mọi g ≠ G02.

## 3.7 Ước tính giờ GPU (từ thời gian thực của B1, không chạy 20 episode thử)
Số đo B1, lấy từ JSON của 720 episode và mtime của file:
- Baseline (L-oracle): 240 episode chạy trong khoảng 14:55 → 16:13 (đã trừ 1 phút bị ngắt) ≈ 77 phút, tức **≈ 19,3 s/episode theo thời gian thực** (thời gian trong episode trung bình 12,8 s).
- VLIA (T-oracle + T-wrong): 460 episode mới chạy trong 16:13:35 → 17:35:35 = 82 phút, tức ≈ 10,7 s/episode. Thời gian trong episode: token đúng (T-oracle) 8,0 s, token sai (T-wrong, luôn chạy đủ 300 bước) 13,3 s.
- Tính chung, B1 mất khoảng 2,65 giờ cho 720 episode.

Ước tính cho phần support. Đơn vị chọn đúng task tính 8,0 s, chọn sai tính 13,3 s:

| điều kiện | số rollout | ước tính |
|---|---:|---:|
| L-support (baseline) | 216 | 216 × 19,3 s ≈ 1,16 h |
| S-oracle | 216 | 216 × 8,0 s ≈ 0,48 h |
| S-person | 196 (216 − 20 ĝ = G02) | 54 × 8,0 + 142 × 13,3 ≈ 0,64 h |
| S-scene | 144 (216 − 72) | 18 × 8,0 + 126 × 13,3 ≈ 0,51 h |
| **Tổng** | **772** | **≈ 2,8 h ở tốc độ B1** |

B2 hiện chạy 16,0 s/episode, chậm hơn B1, vì có thêm job CPU `stage21c_new_person.py eval` và load ≈ 19. Nếu nhân hệ số 1,5 thì phần support mất khoảng 4,2 h.

Cộng với Phần B: B0 + B1 đã chạy ≈ 2,8 h, B2 dự kiến 3,2 h, nên Phần B ≈ 6,0 h. Cộng thêm support 2,8–4,2 h thì **tổng ≈ 8,8–10,2 h, vượt 8 h.**

Phương án bớt, theo gợi ý: **bỏ L-support** (−1,16 h). Phần support còn ≈ 1,6–2,4 h, tổng ≈ 7,6–8,4 h. Nếu chỉ tính giờ GPU còn lại kể từ bây giờ (B2 còn ≈ 3,2 h, cộng support) thì được 6,0–7,4 h, dưới 8 h kể cả khi giữ L-support. **Trang chọn cách tính và có bỏ L-support hay không.**

## Việc còn treo trước khi rollout
1. Trang quyết định về FAIL ở 3.1 (bddl `:language` khác câu chuẩn).
2. Phần dựng env và chụp ảnh của 3.3: làm sau khi B2 xong, bằng EGL.
3. `PREREG_SUPPORT.md` (mục 5) chưa viết. Sẽ viết và commit local trước rollout, sau khi Trang gõ "ok support".
4. Quyết định giữ hay bỏ L-support (mục 3.7).

## Cập nhật 17:59: B2 bỏ No-token
B2 đã được khởi động lại lúc 17:58 tại commit `f0f7747`, hoãn No-token theo quyết định của Trang. B2 chỉ còn E2E-person và E2E-scene, tức 480 episode; 440 episode chưa chạy.
- B2 còn lại: 440 × 11–16 s ≈ 1,3–2,0 h.
- Phần B tổng cộng ≈ 2,8 h (B0 + B1) + ≈ 2,1 h (B2) ≈ 4,9 h.
- Cộng thêm support (2,8–4,2 h): **tổng ≈ 7,7–9,1 h**. Ở tốc độ B1 thì dưới 8 h; chỉ vượt nếu máy vẫn chậm như lúc đầu B2.
- Bỏ L-support thì tổng ≈ 6,5–7,9 h, dưới 8 h trong mọi trường hợp.
