# S0 3.3 first frames (images outside git: `/media/dhqg/d3/vlia_outputs/stage21b_support/frames`)

| t | task | init | seed | init predicates true | drawers closed (top/middle/bottom) | stove off | goal already true | image |
|---:|---|---:|---:|---|---|---|---|---|
| 1 | put the bowl on the stove | 0 | 1024 | 6/7 | NO/NO/NO | NO | no | `t1_e0.png` |
| 1 | put the bowl on the stove | 5 | 1029 | 6/7 | NO/NO/NO | NO | no | `t1_e5.png` |
| 1 | put the bowl on the stove | 23 | 1047 | 4/7 | NO/NO/NO | NO | no | `t1_e23.png` |
| 2 | put the wine bottle on top of the cabinet | 0 | 1048 | 3/7 | NO/NO/NO | NO | no | `t2_e0.png` |
| 2 | put the wine bottle on top of the cabinet | 5 | 1053 | 5/7 | NO/NO/NO | NO | no | `t2_e5.png` |
| 2 | put the wine bottle on top of the cabinet | 23 | 1071 | 5/7 | NO/NO/NO | NO | no | `t2_e23.png` |
| 3 | open the top drawer and put the bowl inside | 0 | 1072 | 3/7 | NO/NO/NO | NO | no | `t3_e0.png` |
| 3 | open the top drawer and put the bowl inside | 5 | 1077 | 5/7 | NO/NO/NO | NO | no | `t3_e5.png` |
| 3 | open the top drawer and put the bowl inside | 23 | 1095 | 5/7 | NO/NO/NO | NO | no | `t3_e23.png` |
| 4 | put the bowl on top of the cabinet | 0 | 1096 | 4/7 | NO/NO/NO | NO | no | `t4_e0.png` |
| 4 | put the bowl on top of the cabinet | 5 | 1101 | 4/7 | NO/NO/NO | NO | no | `t4_e5.png` |
| 4 | put the bowl on top of the cabinet | 23 | 1119 | 5/7 | NO/NO/NO | NO | no | `t4_e23.png` |
| 6 | put the cream cheese in the bowl | 0 | 1144 | 4/7 | NO/NO/NO | NO | no | `t6_e0.png` |
| 6 | put the cream cheese in the bowl | 5 | 1149 | 3/7 | NO/NO/NO | NO | no | `t6_e5.png` |
| 6 | put the cream cheese in the bowl | 23 | 1167 | 5/7 | NO/NO/NO | NO | no | `t6_e23.png` |
| 7 | turn on the stove | 0 | 1168 | 3/7 | NO/NO/NO | NO | no | `t7_e0.png` |
| 7 | turn on the stove | 5 | 1173 | 3/7 | NO/NO/NO | NO | no | `t7_e5.png` |
| 7 | turn on the stove | 23 | 1191 | 5/7 | NO/NO/NO | NO | no | `t7_e23.png` |
| 8 | put the bowl on the plate | 0 | 1192 | 5/7 | NO/NO/NO | NO | no | `t8_e0.png` |
| 8 | put the bowl on the plate | 5 | 1197 | 5/7 | NO/NO/NO | NO | no | `t8_e5.png` |
| 8 | put the bowl on the plate | 23 | 1215 | 5/7 | NO/NO/NO | NO | no | `t8_e23.png` |

Errors / differences:
- t1 e0: start state differs from the original scene (see table)
- t1 e5: start state differs from the original scene (see table)
- t1 e23: start state differs from the original scene (see table)
- t2 e0: start state differs from the original scene (see table)
- t2 e5: start state differs from the original scene (see table)
- t2 e23: start state differs from the original scene (see table)
- t3 e0: start state differs from the original scene (see table)
- t3 e5: start state differs from the original scene (see table)
- t3 e23: start state differs from the original scene (see table)
- t4 e0: start state differs from the original scene (see table)
- t4 e5: start state differs from the original scene (see table)
- t4 e23: start state differs from the original scene (see table)
- t6 e0: start state differs from the original scene (see table)
- t6 e5: start state differs from the original scene (see table)
- t6 e23: start state differs from the original scene (see table)
- t7 e0: start state differs from the original scene (see table)
- t7 e5: start state differs from the original scene (see table)
- t7 e23: start state differs from the original scene (see table)
- t8 e0: start state differs from the original scene (see table)
- t8 e5: start state differs from the original scene (see table)
- t8 e23: start state differs from the original scene (see table)

## Kiểm bằng mắt (thay cho kiểm predicate)
Cả 21 lần kiểm predicate đều ra "NO" giống hệt nhau trên mọi task và mọi init: ngăn không đóng, bếp không tắt, 3–6/7 vị trí đúng. Vì vậy bước kiểm tự động này cho kết quả sai, không dùng được: các predicate `close`, `turnoff` và `On … main_table_*_region` không phản ánh đúng trạng thái đầu. Không dùng kết quả của nó.

Đã xem trực tiếp cả 21 ảnh agentview (ghép trong `contact_agentview.png`, nằm ngoài git):
- ba ngăn kéo đều đóng;
- bếp tắt (không có vòng đỏ);
- bát, chai, hộp phô mai, đĩa và giá rượu ở bố cục gốc, chỉ lệch nhẹ giữa các init;
- task chưa hoàn thành sẵn ở bước đầu (`goal already true = no` ở cả 21).

Mục 3.3: **OK theo kiểm bằng mắt.**

Lý do bước kiểm predicate sai: theo `results/stage21_libero_goal/DEVIATIONS.md` mục 7 (nhánh `claude/stage21-libero-goal`), các predicate `is_close` / `turn_off` của LIBERO dùng bất đẳng thức chặt, nên trả về False khi qpos đúng bằng 0. Trong mọi init state, cả ba ngăn kéo và bếp đều ở qpos 0.0, tức là đóng / tắt.
