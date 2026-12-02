# STAGE 22 — ĐỀ XUẤT TÍCH HỢP VÀO ĐỒ ÁN TỐT NGHIỆP (THESIS INTEGRATION)

---

## 1. Vị trí đặt trong đồ án và quy ước đặt tên

1. **Vị trí chương mục đề xuất:**
   - Đặt trong **Chương Thực nghiệm — Mục Nhận diện ý định trên bộ dữ liệu 10 mục tiêu cùng cảnh (`own_libero_goal`)**, **ngay sau** kết quả đối chứng tiền đề **Stage 21A** (nơi đã thiết lập cửa sổ nhân quả `[t_on, t_end]`, kiểm chứng `S` và `label-shuffle`) và **tách riêng** khỏi thực nghiệm HABIT donut (`Stage 22-HABIT`) cũng như phần kiểm tra sẵn sàng tích hợp robot (`Stage 21A Part B — BLOCKED`).
2. **Bắt buộc giải quyết trùng tên `Stage 22`:**
   - Tuyệt đối không dùng chung nhãn "Stage 22" cho hai thí nghiệm khác nhau trong bản đồ án. Đề xuất đặt tên rõ ràng theo chức năng:
     - `Stage 21A / Stage 22-Goal (own_libero_goal)`: Thực nghiệm nhận diện 10 mục tiêu cùng cảnh theo góc nhìn (`tren`, `ego`, `tren+ego`) và bộ mã hóa (`SigLIP` vs `VideoMAE`).
     - `Stage 22-HABIT (S7414 donut)`: Thực nghiệm nhận diện cử chỉ chỉ tay chọn mục tiêu đồng nhất trên bộ dữ liệu HABIT.

---

## 2. Phân loại kết quả: Chính văn vs. Phụ lục

### 2.1. Kết quả nên dùng làm **Kết quả chính** (trong thân đồ án)
- **Đường cong nhận diện sớm trước hoàn tất:** Dùng **Stage 21A** (`S`, `Pre`, `On+0.5/1/2 s`, `p25/p50/p75/p100` của `[t_on, t_end]`) làm kết quả chính cho nhận diện sớm, vì cửa sổ neo đúng theo `t_on_s` và `t_end_s` và có đủ đối chứng `S` (`8.3%–15.0%`) và `label-shuffle` (`10.33%`).
- **Phân tích so sánh góc nhìn (`tren` vs `ego` vs `tren+ego`) và bộ mã hóa (`VideoMAE` vs `SigLIP`) của Stage 22-Goal:** Trình bày như **phân tích mở rộng về vai trò góc nhìn và đặc trưng không-thời gian trên cùng 120 video**, với **chú thích công khai ngay dưới tiêu đề bảng** rằng `p25/p50/p75/p100` của Stage 22-Goal tính theo `% tổng thời lượng clip thô` (do đó `p75` là mốc hậu hoàn tất ở 98.33% clip, `p50` có 31.67% clip đã hoàn tất).
- **Bảng chính nên giữ (tối đa 2 bảng gọn):**
  1. **Bảng 1 (Tổng hợp `Method × View × Window`):** Gồm `Acc`, `Macro-F1`, `s1 / s2 / s3`, và chú thích tỷ lệ clip `>= t_end_s` ở từng mốc (`p25: 0%`, `p50: 31.7%`, `p75: 98.3%`, `p100: 100%`). Nên làm nổi bật `VideoMAE ego` (`p50: 85.83%`, `p75: 95.83%`, `SD session = 1.4 pp`) thay vì nhấn mạnh con số `97.50%` của `tren+ego` (vốn không khác biệt có ý nghĩa thống kê với `ego`).
  2. **Bảng 2 (So sánh cặp có hiệu chính xác, 95% CI, McNemar `p_Holm`, và Cohen's `h`):** Tóm tắt 2 khối so sánh trọng tâm: (a) `VideoMAE − SigLIP` (đổi dấu dương cho dễ đọc hoặc giữ `SigLIP − VideoMAE` nhưng **phải dùng hiệu chính xác `acc_a − acc_b`**, không dùng `bootstrap mean`); (b) `ego − tren` và `tren+ego − ego` cho `VideoMAE`.

### 2.2. Kết quả nên chuyển xuống **Phụ lục**
- Toàn bộ bảng `per_session.csv` (72 dòng) và bảng chi tiết `c_choices.json` (lựa chọn siêu tham số `C` từng fold).
- Bảng `per_goal.csv` đầy đủ (240 dòng) và 24 ma trận nhầm lẫn chi tiết (`confusion_matrix_*.csv`).
- Bảng so sánh góc nhìn chi tiết của `SigLIP` (vốn phần lớn không có ý nghĩa thống kê) và phân tích nhạy cảm `EXPLORATORY` (`Sess t-CI df=2`, `NLL`/`Brier`, phân tầng theo `t_on`/`t_end`).
- Chi tiết quy tắc xoay khung hình từng clip (`s2_20_G02`, `s3_26_G03`) và bảng độ trễ đồng bộ `tren–ego`.

### 2.3. Biểu đồ thực sự cần thiết (khuyến nghị 2–3 hình)
1. **Hình 1 — Đường cong độ chính xác theo mốc quan sát của `VideoMAE` và `SigLIP` trên 3 góc nhìn (`tren`, `ego`, `tren+ego`), kèm thanh sai số 95% CI và đường chuẩn ngẫu nhiên `10%`:** Nên đặt **song song 2 khung (panel)**: Panel (a) theo tiến độ hành động thật `[t_on, t_end]` (Stage 21A — tăng đơn điệu) và Panel (b) theo `% thời lượng video thô` (Stage 22-Goal — đỉnh tại `p75` rồi giảm nhẹ ở `p100`, kèm chú thích trực quan mốc trung vị `t_end_s ≈ 53% duration`). Cách ghép 2 panel này giải thích trực quan ngay lập tức vì sao `p75` ở Stage 22-Goal vượt `p100` và chứng minh năng lực phản biện khoa học rất cao trước hội đồng!
2. **Hình 2 — Biểu đồ phân tích lỗi / ma trận nhầm lẫn gọn của `VideoMAE` tại `p50` và `p75` (`ego` vs `tren`):** Làm nổi bật cặp nhầm lẫn `G07 ↔ G08` (chai rượu lên giá vs. nóc tủ) và mức cải thiện khi chuyển từ `tren` sang `ego`.
3. *(Tùy chọn, rất thuyết phục)* **Hình 3 — Độ ổn định theo 3 phiên ghi hình (`s1, s2, s3`) giữa `ego` và `tren`:** Minh họa trực quan `ego` giữ `SD = 1.4 pp` trong khi `tren` dao động tới `32.5 pp` ở `p100`.

---

## 3. Đoạn văn khoa học mẫu có thể sử dụng trực tiếp trong đồ án

> **Đoạn mẫu 1 — Trình bày kết quả so sánh bộ mã hóa và góc nhìn (Stage 22-Goal):**
> Trên cùng tập 120 video quay một người thực hiện 10 tác vụ LIBERO-Goal trong ba phiên ghi hình độc lập (`s1`, `s2`, `s3`, đánh giá theo giao thức leave-one-session-out, mức ngẫu nhiên `10.0%`), thực nghiệm mở rộng so sánh bộ mã hóa không-thời gian đóng băng `VideoMAE-SSv2` với bộ mã hóa ảnh tĩnh `SigLIP` (gộp trung bình hiệu đặc trưng khung hình) trên ba cấu hình góc nhìn `tren`, `ego` và `tren+ego` tại các mốc phần trăm tổng thời lượng video (`p25`, `p50`, `p75`, `p100`). Trong toàn bộ cấu hình từ `p50` đến `p100`, `VideoMAE` vượt trội `SigLIP` từ `+39.17` đến `+60.83` điểm phần trăm (kiểm định cặp McNemar chính xác, `p_Holm <= 1.5×10^-7`, cỡ hiệu ứng Cohen's `|h| = 0.82–1.52`). Với `VideoMAE`, góc nhìn đeo ngực (`ego`) vượt góc nhìn trên cao (`tren`) ở cả bốn mốc quan sát từ `+13.33` đến `+23.33` điểm phần trăm (`p_Holm <= 0.0072` tại `p25–p75`; `p = 0.0052`, `p_Holm = 0.089` tại `p100`), đồng thời đạt độ ổn định xuyên phiên cao hơn rõ rệt (`SD = 1.4` điểm phần trăm ở cả bốn mốc so với `5.0–16.4` điểm phần trăm ở `tren`). Ngược lại, nối đặc trưng hai camera (`tren+ego`) không mang lại cải thiện có ý nghĩa thống kê so với `ego` đơn lẻ (`p50`: `87.50%` so với `85.83%`, chênh `+1.67` điểm phần trăm, 95% CI `[-3.33%, +6.67%]`, `p = 0.754`; `p75`: `97.50%` so với `95.83%`, chênh `+1.67` điểm phần trăm, 95% CI `[-2.50%, +5.83%]`, `p = 0.688`) và làm giảm chất lượng hiệu chỉnh xác suất (`NLL` tăng từ `0.211` lên `0.327` tại `p75`).

> **Đoạn mẫu 2 — Diễn giải thận trọng về mốc thời gian và giới hạn (bắt buộc đi kèm):**
> Cần lưu ý sự khác biệt quan trọng về định nghĩa mốc thời gian giữa hai giao thức đánh giá trên cùng bộ dữ liệu. Do Stage 22-Goal cắt cửa sổ theo phần trăm tổng thời lượng video thô (`6.97–17.22 s`, trung vị `11.01 s`) trong khi hành động hoàn tất ở trung vị `t_end = 6.0 s`, mốc `p75` thực tế nằm sau thời điểm hoàn tất ở `118/120` clip (`98.33%`) và mốc `p50` đã qua hoàn tất ở `38/120` clip (`31.67%`). Hiện tượng độ chính xác đạt đỉnh tại `p75` rồi giảm nhẹ tại `p100` (`-4.17` đến `-5.00` điểm phần trăm, không có ý nghĩa thống kê, `p = 0.146–0.377`) là hệ quả kỹ thuật của phần video rảnh sau hoàn tất làm giảm mật độ lấy mẫu 16 khung hình của `VideoMAE` trong pha thao tác, chứ không phải bằng chứng về "thời điểm dự đoán sớm tối ưu"; khi neo đúng vào khoảng hành động `[t_on, t_end]` ở Stage 21A, độ chính xác `VideoMAE ego` tăng đơn điệu từ `8.3%` (`S`) lên `65.8%` (`p50`), `79.2%` (`p75`) và `89.2%` (`p100`). Do đó, các bằng chứng về nhận diện ý định trước khi hoàn tất trong đồ án này được trích dẫn chủ yếu từ Stage 21A (và tập con trước `t_end` của Stage 22-Goal), còn kết quả Stage 22-Goal đóng vai trò định lượng tác động của góc nhìn và bộ mã hóa không-thời gian.

---

## 4. Các hạn chế bắt buộc công khai trong đồ án

1. **Quy mô và phạm vi khái quát hóa hẹp:** Chỉ gồm 120 clip của **1 người thực duy nhất**, **3 phiên ghi hình**, **10 mục tiêu đóng** trên **1 bố cục bàn cố định**. Kết quả không chứng minh khả năng tổng quát hóa sang người mới, cảnh mới, mục tiêu mới hay hệ thống robot thực.
2. **Hạn chế định nghĩa cửa sổ `% duration`:** Đòi hỏi biết trước tổng độ dài clip (phụ thuộc nhãn mục tiêu với `eta^2 = 0.534`), không phù hợp triển khai trực tuyến, và khiến `p75` (98.33%) cùng một phần `p50` (31.67%) bao hàm giai đoạn hậu hoàn tất.
3. **Thiên lệch lấy mẫu ở baseline SigLIP:** Tập khung hình `sig_indices` gộp thêm `vm_indices` làm phân bố khung hình dồn về phần tư đầu (`Q1 = 32.3%` so với `Q4 = 18.8%`); dù khó làm đảo ngược khoảng cách `43–61 pp`, cần công khai khi so sánh `VideoMAE` vs `SigLIP`.
4. **Giới hạn ước lượng khoảng tin cậy với `n = 3` session và ngoại lệ ghi hình:** Clip-level bootstrap phản ánh bất định có điều kiện trên 3 phiên cố định chứ không thay thế ước lượng phương sai giữa nhiều phiên mới; một clip quay bù (`s2_20_G02`) được ghi ngay sau phiên `s3` (cùng góc máy `s3`), độ phân giải `ego` khác nhau giữa `s1` (`608×1080`) và `s2/s3` (`1920×1080`), và tồn tại độ trễ đồng bộ `tren–ego` trung vị `0.4 s` (4 clip `>1 s` đều thuộc cặp `G07/G08`).
5. **Tách biệt với điều khiển robot:** Toàn bộ Stage 22-Goal là phân loại video offline; không có thí nghiệm rollout robot vòng kín (Stage 21A Part B vẫn đang ở trạng thái `BLOCKED`), nên tuyệt đối không diễn giải độ chính xác nhận diện video là tỷ lệ thành công tác vụ của robot.
