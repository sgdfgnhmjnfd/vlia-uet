# PREREG_SUPPORT: goal-conditioned support-task execution (Stage 21A Phần B, nhánh đánh giá bổ sung), v3

Viết ngày 04/12/2026, trước mọi rollout support. Đây là nhánh đánh giá bổ sung, **không** thay Phần B chính (`results/stage21a_partB/PREREG_B_reviewed.md`). Commit local, không push.

## 0. Tên gọi và phạm vi kết luận (nguyên văn từ prompt v2)

- Tên thí nghiệm: **goal-conditioned support-task execution**. Câu hỏi: nhận ra mục tiêu của người rồi chọn một task hỗ trợ đã định nghĩa trước, thì VLA có **thực hiện** được task đó không.
- **Không** gọi là "robot hỗ trợ người", "collaborative assistance" hay "hỗ trợ trong cùng không gian". Robot luôn bắt đầu từ cảnh gốc LIBERO-Goal, **không quan sát trạng thái người vừa tạo ra**. Vì vậy thí nghiệm chưa chứng minh robot hiểu trạng thái môi trường hay phối hợp theo thời gian thực.
- `support_action` là nhãn **mức mục tiêu**, suy ra từ `goal` bằng một bảng cố định. Nó không phải nhãn hành động cho từng chuyển động của người.
- Kết luận chỉ áp dụng cho các mục tiêu có task hỗ trợ trong LIBERO-Goal. **G02 không có** (task "đóng ngăn" không có trong bộ). **G01 chỉ gần đúng** (người mở ngăn giữa, task hỗ trợ dùng ngăn trên), nên không đưa G01 vào câu kết luận chính.

## 1. Lịch sử thiết kế và lý do sửa (v2 → v3)

- v2 (04/12 14:30): rollout đủ 4 điều kiện trên 216 đơn vị, seed = 1000 + u, khoảng 860 episode.
- **v3 (04/12 18:00)**: dùng lại kết quả B1 cho S-oracle và L-support, và cho các đơn vị S-person / S-scene chọn đúng task. Chỉ rollout mới các tổ hợp (t, i, token) chọn sai task, sau khi đã bỏ trùng. Lý do: **rút thời gian GPU từ khoảng 860 episode xuống chỉ các episode thật sự mới (188)**.
- Sửa này có trước khi có dữ liệu: khi v3 được viết, prereg support chưa commit và chưa có rollout support nào. Không phải sửa post-hoc.
- STOP S0 của v2 (seed = 1000 + u, `units_support.csv` sha256 `2922bcd7…`) bị thay thế. File cũ giữ ở `stop_s0_v2.md` và `units_support_v2.csv` để đối chiếu.

## 2. Dữ liệu và đầu vào đóng băng

| Thứ | Đường dẫn | sha256 |
|---|---|---|
| labels mới (160 dòng, s1–s4) | `/media/dhqg/d3/datasets/own_libero_goal_2026-12-04/own_libero_goal/labels_all.csv` | `93be6d6d51aa755342beb3c1a7f40b787bd6600dd5014da0b7e5a9d812f25bfb` |
| labels 01/12 (120 dòng) | Phần B `DEFAULTS["labels"]` | `64f923cb…` (120 dòng s1–s3 trùng từng ô với bản mới) |
| units Phần B | `results/stage21a_partB/units.csv` | `cac7db05dfcbe81258cc511e52d9949acf8f357a645f19ab1f887f22b4746361` |
| dự đoán đóng băng | `/media/dhqg/d3/vlia-goal-recog/results/stage21a_goal_recog/oof_predictions.csv` (cat / tren / LOSO, cửa sổ p50 và S) | `e8d3e61cc40b4f19e628a2b54f537598c5c178687f9f0e4c2995f48223c6ac1a` |
| task embeddings | `/media/dhqg/d3/vlia_outputs/stage21/task_embeddings_goal.npz` | `c5209f9deba36d69c0c3803ccd4c1f455e8ff87a6d70230ef21024efbf9f8d74` |
| VLIA 25k R* | như PREREG_B §2 | `add43d0a…` |
| baseline 25k R* | như PREREG_B §2 (chỉ dùng lại kết quả B1) | `b279f008…` |
| kết quả B1 | `/media/dhqg/d3/vlia_outputs/stage21b_partb/episodes/{T-oracle,L-oracle}_u*.json` | Gate G1 PASS, commit `fdfd271` |
| `units_support.csv` (v3) | file này nằm cùng thư mục | `882e2db6d015d5384c1ca5753e7410ad02b77b7a44dfc8a212bfd0b25b693335` |

Phần A không đổi: chỉ dùng 120 clip s1–s3; s4 không dùng ở đây.

## 3. Bảng support (đọc từ cột `support_goal` của CSV, đã đối chiếu với prompt)

G01→G02 (gan_dung), G02→ngoai_bo (khong), G03→G06, G04→G10, G05→G08, G06→G03, G07→G05, G08→G05, G09→G03, G10→G04 (co).
Ánh xạ là nhiều-một. Có 7 task LIBERO-Goal được dùng làm task hỗ trợ: t ∈ {1, 2, 3, 4, 6, 7, 8} (các mã G04, G08, G02, G05, G06, G10, G03).

**Lệch ở S0 mục 3.1 (chờ Trang xác nhận):** trường `(:language …)` bên trong 5 file bddl (t = 0, 2, 3, 4, 6) khác câu chuẩn. Câu chuẩn là câu LIBERO suy ra từ **tên file** (`task.language`), cũng là câu env đưa cho robot và câu trong npz; ba nguồn này khớp đúng từng ký tự. Thiết kế này lấy câu chuẩn đó làm chuẩn so khớp. Trường `:language` trong bddl không được dùng ở đâu trong pipeline. **Không rollout khi Trang chưa xác nhận điểm này.**

## 4. Đơn vị, init, seed (Thay đổi 1)

- Đơn vị support u (0..239) lấy từ `units.csv` Phần B, có mục tiêu người g, clip c, init index i. Task cần làm là t = S(g).
- u′ là đơn vị **B1** có goal = t và init index = i. S0 đã kiểm: với mọi t trong bảng support và mọi i ∈ 0..23 có **đúng một** u′.
- Đơn vị support chạy trong env của task t, **init state thứ i trong file init của task t**, với **seed = seed của u′**. Init i của task t khác init i của task g.
- 24 đơn vị g = G02 có S(g) = ngoai_bo: không rollout, nằm ngoài mẫu số 216.
- `units_support.csv`: `u, clip_id, session, g, S(g), t_task_id, mapping_status, init_index, seed, u_prime, seed_u_prime`. Cột `seed` = `seed_u_prime` là seed dùng khi chạy. Cột `t_task_id` được thêm để tra cứu.

## 5. Bốn điều kiện và nguồn kết quả (Thay đổi 2)

Trên 216 đơn vị có S(g) hợp lệ. Môi trường và luật thành công **luôn là task t = S(g)** ở init i: dùng cờ `success` của env LIBERO cho task t, tối đa 300 bước, giống B1.

| Điều kiện | Model | Đầu vào | Nguồn kết quả |
|---|---|---|---|
| L-support | baseline 25k R* | câu chuẩn của t | **dùng lại** B1 L-oracle của u′ (`nguon = B1_L-oracle`) |
| S-oracle | VLIA 25k R* | câu rỗng, token của t | **dùng lại** B1 T-oracle của u′ (`nguon = B1_T-oracle`) |
| S-person | VLIA 25k R* | câu rỗng, token của S(ĝ_p50(c)) | xem quy tắc bên dưới |
| S-scene | VLIA 25k R* | câu rỗng, token của S(ĝ_S(c)) | xem quy tắc bên dưới |

Quy tắc cho S-person và S-scene, với ĝ là dự đoán đóng băng cho clip c:
- ĝ = G02 → thất bại, không rollout, vẫn trong mẫu số 216 (`nguon = G02_that_bai`).
- S(ĝ) = t → đầu vào và seed trùng B1 T-oracle của u′, nên **dùng lại** kết quả đó (`nguon = B1_T-oracle`). Câu "vẫn chạy rollout riêng" của v2 bị bỏ.
- S(ĝ) ≠ t và ĝ ≠ G02 → **rollout mới** (`nguon = moi`): VLIA 25k R*, env task t, init i, seed của u′, câu rỗng, token = `emb[CANONICAL[task_id(S(ĝ))]]`.
- Các tổ hợp (t, i, token) trùng nhau, giữa S-person và S-scene hoặc giữa các đơn vị khác nhau, **chỉ chạy một lần** và dùng chung kết quả. Vì (t, i) xác định u′, nên (t, i) cũng xác định seed. `rollout_key = moi:t{t}_e{i}_z{task_id token}`. Với kết quả dùng lại, `rollout_key = B1_T-oracle:u{u′}` hoặc `B1_L-oracle:u{u′}`.
- Có 28 khóa mới tình cờ trùng đầu vào và seed với B1 T-wrong của u′ (token = (t+1) mod 10). Theo v3, các khóa này **vẫn rollout mới**, không dùng lại T-wrong.

Số lượng theo S0: S-person có 54 đơn vị dùng lại, 20 đơn vị G02, 142 đơn vị cần chạy mới, gom thành 128 khóa. S-scene có 18 dùng lại, 72 G02, 126 cần chạy mới, gom thành 106 khóa. Hai bên chung 46 khóa. **Sau khi bỏ trùng còn 188 rollout mới**, ước khoảng 0,56–0,70 giờ GPU.

Chạy: dùng runtime như Phần B (`/home/dhqg/lerobot/.venv/bin/python`, `MUJOCO_GL=egl`, `VLIA_RECIPE=official`, cùng rename map, max_steps 300). Cách tiêm token giống `make_intention_select` của `scripts/stage21b_partb.py`. Ghi JSON từng episode bằng cách ghi ra file tạm rồi đổi tên, như Phần B. Kiểm init state từ reset log của env. Script rollout sẽ được commit trước khi chạy; script đó không được đổi gì trong giao thức này.

Song song: được chạy 188 khóa bằng tối đa **2 tiến trình** cùng lúc, chia khóa cố định theo thứ tự (khóa thứ k vào tiến trình k mod 2). Mỗi episode tự đặt seed và init của mình và không phụ thuộc thứ tự chạy, nên việc chia không đổi đầu vào nào. Giới hạn 2 tiến trình là do RAM (máy có 15 GB, mỗi tiến trình runner khoảng 4,7 GB). Nút thắt là CPU/RAM, không phải GPU (B2 chỉ dùng GPU khoảng 15%).

Crash: chạy lại 1 lần với cùng seed. Crash lần hai tính thất bại, và báo số lượng như Phần B. Không train mới, không thêm điều kiện, không đổi checkpoint.

**Điều kiện bắt đầu rollout** (cần cả ba):
1. G1 Phần B đã PASS (đã có, commit `fdfd271`).
2. B2 đã chạy xong E2E-person và E2E-scene, GPU không còn job B2 (`nvidia-smi`), `uptime` load < 8.
3. Trang gõ "ok support".

Không chạy song song với B2.

## 6. Phân tích (mọi dòng là **mô tả**, không có luật PASS/FAIL mới)

CI 95% bằng **bootstrap cụm theo clip**: 108 clip (9 mục tiêu × 12 clip), mỗi clip có 2 đơn vị, B = 10.000, seed = 0. Với phân tích bỏ G01 là 96 clip / 192 đơn vị.

Chính (216 đơn vị, G01 giữ nhưng đánh dấu gần đúng):
1. Tỉ lệ thành công của 4 điều kiện.
2. Hiệu cặp theo đơn vị: S-person − S-scene, và S-oracle − S-person.
3. Số và tỉ lệ ĝ = G02 ở S-person và S-scene (các đơn vị tính thất bại).

Phụ:
4. Bỏ G01 (192 đơn vị): lặp lại 1–2. **Đây là phạm vi của câu kết luận chính.**
5. Chỉ các đơn vị có ĝ ≠ G02: lặp lại 1–2 cho S-person và S-scene, có nêu mẫu số.
6. Theo từng task t (7 task LIBERO; 8 lớp support nếu tính cả ngoai_bo): thành công của S-oracle và L-support.
7. S-oracle (VLIA) so với L-support (baseline): chỉ để mô tả. Hai model khác nhau, nên không dùng để kết luận về nhận diện.

Phép xấp xỉ (mô hình, không phải kiểm định):
8. Dự báo S-person ≈ Σ_u 1[S(ĝ_u) = S(g_u)] × p_oracle(S(g_u)) / 216, với p_oracle(t) là thành công của S-oracle trên task t. In cạnh số thật. Làm tương tự cho S-scene.
   - Giả định (a): khi token chọn sai task, robot không hoàn thành task đúng (thành công ≈ 0).
   - Giả định (b): khi chọn đúng task, thành công không phụ thuộc việc ĝ có đúng hay không.
   - Giả định (c): bỏ qua dao động do GPU giữa các lần chạy.
   - **Kiểm (a):** báo tỉ lệ thành công thật trên các rollout mới (chọn sai task), theo đơn vị và theo khóa duy nhất.

## 7. Câu chữ bắt buộc trong `summary_support.md` (Thay đổi 3)

- S-oracle và L-support **lấy lại từ B1**, nên không phải lần đo độc lập với G1. Không cộng chúng thành bằng chứng mới cho G1.
- Ánh xạ nhiều-một và việc dùng lại kết quả làm nhiều đơn vị support dùng chung cùng một kết quả (cùng t, i, token, hoặc cùng u′). Bootstrap vẫn theo cụm clip (clip của đơn vị support u), và phải ghi rõ điều này.
- Ở các đơn vị chọn đúng task, S-person = S-oracle theo cách dựng. Hiệu S-oracle − S-person vì thế chỉ đến từ các đơn vị chọn sai task hoặc ĝ = G02. Giả định (b) của mục 8 đúng theo cách dựng, nên mục 8 thực chất chỉ kiểm giả định (a).
- Kiểm giả định (a) bằng các rollout mới.

## 8. Đầu ra

Thư mục `results/stage21a_goal_recog/support/`: `summary_support.md`, `recog_rollout.csv`, `per_task.csv`, `paired.csv`, `units_support.csv`, `PREREG_SUPPORT.md`, `stop_s0.md`.

`recog_rollout.csv` có một dòng cho mỗi đơn vị × điều kiện, gồm cả các đơn vị G02 tính thất bại. Các cột: `u, clip_id, g, t_task_id, init_index, seed, u_prime, condition, ghat, S_ghat, token_task_id, nguon, rollout_key, success, crashed`.

**STOP D** khi xong: bảng 4 điều kiện (chính và bỏ G01), hai hiệu cặp kèm CI, số ĝ = G02, kết quả kiểm giả định (a), mã commit. Không push.
