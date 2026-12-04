# DEVIATIONS_SUPPORT: goal-conditioned support-task execution

## 2026-12-04 18:20: S0 mục 3.1, câu `:language` trong bddl khác câu chuẩn

Quyết định của Trang ("ok support", điều kiện 1): câu chuẩn của mỗi task là câu suy ra từ **tên file** bddl. Câu này trùng câu trong npz và là câu B1 đã dùng. Trước khi rollout phải in 5 cặp (câu trong bddl, câu từ tên file). **Nếu cặp nào khác về vật hoặc đích, không chỉ khác chữ hoa hay dấu câu, thì DỪNG và báo.**

Mapping G01–G10 → task trùng đúng mapping B1. Đã kiểm `units.csv` == `GOAL_TO_TASK`, và cả 480 JSON B1 (T-oracle, L-oracle) có `task_id` đúng: 0 chỗ khác.

| t | G | câu trong bddl `(:language …)` | câu từ tên file (npz, B1) | `(:goal …)` trong bddl (luật thành công) | khác ở đâu |
|---:|---|---|---|---|---|
| 0 | G01 | Open the middle layer of the drawer | open the middle drawer of the cabinet | `(Open wooden_cabinet_1_middle_region)` | cách gọi vật: "middle layer of the drawer" so với "middle drawer of the cabinet"; cùng ngăn giữa |
| 2 | G08 | Put the wine bottle on the top of the drawer | put the wine bottle on top of the cabinet | `(On wine_bottle_1 wooden_cabinet_1_top_side)` | **đích: "the drawer" so với "the cabinet"** (goal: mặt trên của tủ) |
| 3 | G02 | Open the top layer of the drawer and put the bowl inside | open the top drawer and put the bowl inside | `(In akita_black_bowl_1 wooden_cabinet_1_top_region)` | cách gọi vật: "top layer of the drawer" so với "top drawer"; cùng ngăn trên |
| 4 | G05 | Put the bowl on the top of the drawer | put the bowl on top of the cabinet | `(On akita_black_bowl_1 wooden_cabinet_1_top_side)` | **đích: "the drawer" so với "the cabinet"** (goal: mặt trên của tủ) |
| 6 | G06 | Put the cream cheese on the bowl | put the cream cheese in the bowl | `(On cream_cheese_1 akita_black_bowl_1)` | **quan hệ với đích: "on" so với "in"**; goal là `On`, khớp câu trong bddl |

**Kết quả: DỪNG theo điều kiện 1.**
- 3 cặp (t = 2, 4, 6) khác về đích, không chỉ khác chữ hoa hay dấu câu.
- 2 cặp (t = 0, 3) chỉ gọi tên khác nhau cho cùng một ngăn kéo.
- Ở cả 5 task, vật và đích **vật lý** trong `(:goal …)` là một: cùng object và region trong cảnh. `(:goal …)` mới là thứ quyết định thành công, và B1 đã chạy với đúng luật thành công này.
- Nếu Trang xác nhận tiếp tục, thứ duy nhất thay đổi là câu chữ ghi trong báo cáo. Đầu vào của robot (câu rỗng + token npz) và luật thành công không đổi.
- Không rollout trước khi Trang trả lời.

## 2026-12-04: quyết định của Trang (đã duyệt)

- **Trang chấp nhận 3 cặp t = 2, 4, 6.** Câu chữ khác nhau, nhưng cùng vật và cùng luật thành công trong bddl: `(On … wooden_cabinet_1_top_side)` cho t = 2, 4; `(On cream_cheese_1 akita_black_bowl_1)` cho t = 6. Robot chỉ nhận câu rỗng + token npz, không nhận câu nào trong bddl. Hai cặp t = 0, 3 chỉ khác cách gọi cùng một ngăn kéo, nên cũng được chấp nhận.
- Trong báo cáo dùng câu theo **tên file** bddl (cũng là câu trong npz và câu B1 đã dùng).
- Chạy launcher ngay khi B2 xong. Nếu load ≥ 8 chỉ do job `stage21c` của Trang thì vẫn chạy. Nếu do job của người khác thì DỪNG và báo. Launcher chờ load < 8 tối đa 5 phút, rồi mới kiểm các tiến trình đang tốn CPU.

## 2026-12-04 19:13–19:14: lần chạy launcher đầu tiên (commit 27b804e) hỏng do lỗi script, không có kết quả

- Tiến trình chờ B2 tự khớp với chính nó (`pgrep -f`), nên support bắt đầu muộn khoảng 15 phút sau khi B2 xong (B2 xong lúc 18:58). Không có rollout nào chạy chồng lên B2.
- Bước chụp ảnh (3.3): bước kiểm "bếp tắt" dùng nhầm đối tượng (`flat_stove_1_cook_region` thay cho `flat_stove_1`), làm hỏng cả 21 lần chụp. Launcher đã ghi lỗi rồi chạy tiếp.
- Cả 2 tiến trình rollout hỏng ngay ở bước đọc tham số (`from __future__ import annotations` làm hỏng `parser.wrap` của lerobot; Phần B từng gặp lỗi này và đã sửa ở `abbc73d`). Lỗi xảy ra trước khi tạo env và trước khi ghi bất kỳ file `.attempts` hay episode nào, nên không có kết quả và không có lần chạy nào được tính.
- Đã sửa cả hai lỗi ở commit kế tiếp. Không đổi giao thức, không đổi `rollout_keys.csv`. Chạy lại launcher.

## 2026-12-04 ~19:37: launcher bị tắt cùng phiên Claude Code (không phải crash của simulator)

- Lần chạy thứ hai (commit `54ec310`, bắt đầu 19:14) chạy bằng 2 tiến trình, tốc độ khoảng 26,6 s/episode mỗi tiến trình. Nó bị tắt khi phiên Claude Code kết thúc, lúc đã có **126/188** episode.
- 2 khóa (`moi:t6_e1_z3`, `moi:t8_e6_z3`) còn dở dang, có file `.attempts` nhưng chưa có JSON. Hai khóa này được chạy lại 1 lần với cùng seed, đúng luật crash. Trường hợp này giống u219 ở B1: tiến trình bị tắt, không phải simulator crash.
- Mục 3.3: kiểm predicate tự động cho kết quả sai (cả 21 đều "NO"), nên được thay bằng kiểm bằng mắt cả 21 ảnh: OK. Xem `frames_s0_3_3.md`.

## 2026-12-04 20:45: chạy tiếp 62 episode còn lại

- GPU đang có job `bosung_c_rerun.py extract` của Trang (thư mục `vlia-cfg-official`; không phải B2; load khoảng 2). Trang đã cho tự xử lý lỗi và chạy tiếp, nên support chạy chung GPU với job này: **1 tiến trình** (RAM trống 8 GB, không đủ cho 2), chạy phần của worker 0 rồi đến phần của worker 1. Danh sách khóa, seed và đầu vào không đổi.
- Launcher chạy tách khỏi phiên (`setsid nohup`), để không bị tắt nếu phiên kết thúc.
- Tốc độ chạy có thể chậm hơn vì chung GPU. Điều này không ảnh hưởng đầu vào hay luật thành công của từng episode.

## 2026-12-04 20:55: support xong

- Có 188/188 rollout mới; 0 crash (không khóa nào crash 2 lần).
- 2 khóa còn dở từ lúc phiên bị tắt được chạy lại đúng 1 lần, cùng seed: `moi:t8_e6_z3` lúc 20:44:58, `moi:t6_e1_z3` lúc 20:51:17. Kết quả của lần chạy lại là kết quả của khóa.
- Job `bosung_c_rerun.py extract` của Trang chạy chung GPU trong khoảng 20:44–20:50, rồi Trang tự dừng nó. Mọi episode đều chạy đủ 300 bước. Tốc độ: khoảng 24 s/episode khi chung GPU, khoảng 6 s/episode khi GPU rảnh.
