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
