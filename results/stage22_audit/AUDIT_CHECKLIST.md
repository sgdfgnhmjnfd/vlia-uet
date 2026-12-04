# STAGE 22 — BẢNG KIỂM TOÁN CHI TIẾT (AUDIT CHECKLIST)

**Quy ước trạng thái:**
- `PASS`: Đã kiểm chứng trực tiếp bằng dữ liệu/mã nguồn và đạt yêu cầu.
- `PASS (WITH CAVEAT)`: Đạt về mặt kỹ thuật cốt lõi nhưng có ngoại lệ hoặc điều kiện bắt buộc phải công khai.
- `FAIL`: Phát hiện sai sót, thiếu sót hoặc vi phạm tiêu chuẩn khoa học/tái lập.
- `NOT VERIFIED`: Không đủ bằng chứng hoặc không thể kiểm chứng trực tiếp trong giới hạn quy tắc audit chỉ đọc.

---

## A. Dữ liệu, tính cân bằng và toàn vẹn file

| # | Hạng mục kiểm toán | Trạng thái | Bằng chứng cụ thể |
|---|---|---|---|
| A1 | Đúng 120 clip duy nhất, 10 goal (`G01–G10`), 3 session (`s1/s2/s3`) | `PASS` | Đọc trực tiếp `labels_all.csv`: `120` dòng, `120` `clip_id` duy nhất, `10` goal, `3` session, `120/120` có `valid=1`. |
| A2 | SHA-256 của `labels_all.csv` khớp báo cáo & cấu hình | `PASS` | SHA-256 đo trực tiếp = `64f923cb4b95f508bb318af29ab2cb2e4675584abdf43a8b76792ad96beb8747`, khớp `config.json` và `PROTOCOL.md`. |
| A3 | Cân bằng tuyệt đối giữa các session và goal | `PASS` | 40 clip/session, 12 clip/goal, `4/4` clip cho toàn bộ `30` ô `(session, goal)`. |
| A4 | Toàn vẹn 240 file feature cache `.npz` (120 `tren` + 120 `ego`) | `PASS` | Kiểm tra trực tiếp 240 `.npz`: `0` lỗi `NaN`/`Inf`, L2 norm `sig_z` và `vm_p*` sai lệch `< 1e-6` so với `1.0`, chỉ số khung hình đơn điệu không giảm. |
| A5 | Xác minh trực quan bằng mắt 100% khung hình MP4 sau khi xoay | `NOT VERIFIED` | Bảng xoay trong `scripts/stage22_goal_recognition.py:67-77` khớp `results/stage21a_goal_recog/geometry.csv`, nhưng audit chỉ đọc không giải mã/hiển thị trực quan toàn bộ 240 MP4. |
| A6 | Độc lập hoàn toàn về thời gian quay giữa 3 session | `FAIL` | Ghi chú trong `labels_all.csv` cho thấy `s2_20_G02` được quay bù lúc `18:45 ngày 1/12` ngay sau buổi `s3` cùng góc máy `IMG_7012` (`1080×1920`), dù mang nhãn `s2` (1/120 clip = `0.83%`). |

---

## B. Giao thức, phân tách tập và kiểm tra rò rỉ (Leakage)

| # | Hạng mục kiểm toán | Trạng thái | Bằng chứng cụ thể |
|---|---|---|---|
| B1 | Outer LOSO giữ trọn 1 session (40 clip) làm test ở mỗi fold | `PASS` | `scripts/stage22_goal_recognition.py:302-314` tách `te = (sessions == session)`, `tr = ~te`; `0` clip dùng chung giữa train và test. |
| B2 | Trích xuất đặc trưng độc lập từng clip, không rò rỉ xuyên video | `PASS` | `Encoders` dùng trọng số đóng băng cục bộ (`eval()`, `inference_mode()`), kiến trúc ViT dùng LayerNorm, giải mã và lưu từng `clip_id` độc lập. |
| B3 | Chuẩn hóa `(mu, sd)` và chọn `C` không dùng thông tin test fold | `PASS` | `fit_predict()` (`dòng 264-271`) tính `mu, sd` chỉ trên `Xtr`; `choose_c()` (`dòng 274-299`) chỉ chạy inner CV trên `X[tr], y[tr]`. |
| B4 | Không có rò rỉ tĩnh từ cảnh nền (`scene leakage`) | `PASS (WITH CAVEAT)` | Stage 22 không tự chạy kiểm chứng `S` và `label-shuffle`, nhưng trên cùng 120 video ở Stage 21A: `S` đạt `8.3%–15.0%` (`R0 PASS`) và `label-shuffle` trung bình `10.33%`. Tuy nhiên cả 3 session dùng cùng 1 bố cục bàn cố định. |
| B5 | Không sử dụng thông tin tương lai ở các mốc được gọi là sớm (`p25/p50/p75`) | `FAIL` | (1) Điểm cắt `duration * p%` yêu cầu biết trước tổng độ dài clip tương lai (`duration_s` có ANOVA `F(9,110) = 13.98, eta^2 = 0.534` theo goal), làm lệch recall `p25` (vd. `G02` dài nhất đạt `83.3%` ego); (2) **`p75 > t_end_s` ở 118/120 clip (98.33%)** và **`p50 >= t_end_s` ở 38/120 clip (31.67%)**. |
| B6 | Lấy mẫu khung hình SigLIP đúng như khai báo (`4 fps` đều) | `FAIL` | `decode_video()` (`dòng 116-128`) hợp thêm `vm_indices[25,50,75,100]` vào `sig_indices`, tạo phân bố khung hình dồn đầu video `[Q1..Q4] = [32.3%, 25.6%, 23.3%, 18.8%]`, mâu thuẫn `config.json` (`sampling_fps: 4`). |
| B7 | Mở rộng biên siêu tham số `C` hội tụ không chạm biên | `PASS (WITH CAVEAT)` | `choose_c()` chỉ mở rộng 1 bước (`0.001` hoặc `1000.0`); 5/72 outer fold dừng ngay tại biên mở rộng và 5/72 fold có lưới inner-CV phẳng hoàn toàn. |

---

## C. Tái lập và đối chiếu số học (Reproducibility & Numerical Reconciliation)

| # | Hạng mục kiểm toán | Trạng thái | Bằng chứng cụ thể |
|---|---|---|---|
| C1 | Toàn vẹn 2,880 dòng dự đoán (`predictions_siglip.csv`, `predictions_videomae.csv`) | `PASS` | `0` lỗi khớp nhãn/session, `0` lỗi tổng xác suất `!= 1`, `0` lỗi `argmax`, `0` lỗi cột `correct`. |
| C2 | Khớp số học 100% giữa `predictions_*.csv` và toàn bộ CSV tổng hợp | `PASS` | `0` sai khác (`<= 1e-12`) trên `summary_by_view.csv` (24 dòng), `per_session.csv` (72 dòng), `per_goal.csv` (240 dòng), và 24 `confusion_matrix_*.csv`. |
| C3 | Khớp cổng tái lập `tren` với `results/stage22_goal_recognition/` | `PASS` | `0` sai khác (`<= 1e-12`) trên toàn bộ 8 dòng `summary.csv` và 4 dòng `paired_comparison.csv` của bản Stage 22 gốc. |
| C4 | Tái tạo đúng 100% khoảng tin cậy bootstrap (`B = 10,000, seed = 0`) | `PASS` | Tính lại `bootstrap_compare()` từ `predictions_*.csv` khớp `<= 1e-12` ở cả 12 dòng `paired_comparison_methods.csv` và 24 dòng `paired_comparison_views.csv`. |
| C5 | Điểm ước lượng chênh lệch trong `paired_comparison_*.csv` và `REPORT.md` khớp `acc_a - acc_b` | `FAIL` | Mã nguồn ghi `da.mean()` (trung bình mẫu bootstrap) thay vì `acc_a - acc_b`, gây sai lệch `0.005–0.12 pp` ở mọi phép so sánh (vd. `SigLIP ego - tren p25`: `+0.00%` bị ghi `-0.12%`). |
| C6 | Tái chạy trực tiếp huấn luyện LBFGS từ `.npz` để kiểm tra bit-level | `NOT VERIFIED` | Không thực hiện theo Quy tắc Mục 2 (*"KHÔNG huấn luyện lại mô hình"*); chỉ kiểm chứng logic mã nguồn float64 xác định và cổng `tren` đã ghi nhận trong `STATE.md`. |
| C7 | Lưu đầy đủ phiên bản thư viện, CUDA, git commit và đường dẫn dữ liệu bền vững | `FAIL` | `config.json` thiếu phiên bản Python/PyTorch/Transformers/OpenCV/NumPy, thiếu commit hash, và trỏ dữ liệu gốc tới thư mục tải tạm `/home/dhqg/Downloads/...`; ZIP gốc từng lệch SHA-256 so với kỳ vọng (`Stage 21A PREREG`). |

---

## D. Kiểm toán thống kê và kết luận khoa học

| # | Hạng mục kiểm toán | Trạng thái | Bằng chứng cụ thể |
|---|---|---|---|
| D1 | Báo cáo đầy đủ p-value, effect size, CI đơn lẻ và hiệu chỉnh đa kiểm định | `FAIL` | `REPORT.md` chỉ có clip-level bootstrap 95% CI chưa hiệu chỉnh cho 36 phép so sánh; thiếu p-value (McNemar), thiếu Holm-Bonferroni, thiếu Cohen's `h`/`g`, thiếu CI từng mô hình, và thiếu kiểm định `p75 vs p100`. (Đã bổ sung đầy đủ trong `STATISTICAL_AUDIT.md`.) |
| D2 | Đơn vị bootstrap phù hợp với cấu trúc phân cụm 3 session | `PASS (WITH CAVEAT)` | Session-stratified clip bootstrap khớp sát unstratified clip CI (`<= 0.83 pp`), nhưng clip bootstrap không phản ánh bất định giữa các phiên ghi hình mới khi `n_sessions = 3` (`Sess t-CI df=2` giãn rộng mạnh ở `tren p100` và `p25`). Phải diễn giải có điều kiện trên 3 session cố định. |
| D3 | Phát biểu A (`VideoMAE > SigLIP` về biểu diễn chuyển động) | `PASS (WITH CAVEAT)` | Đánh giá `PARTIALLY SUPPORTED`: thắng áp đảo về hiệu năng (`p_Holm12 <= 1.4e-4` ở 11/12 ô), nhưng bị nhiễu bởi lỗi lấy mẫu dồn đầu video của SigLIP và khác biệt tiền huấn luyện. |
| D4 | Phát biểu B (`ego > tren`) | `PASS (WITH CAVEAT)` | Đánh giá `PARTIALLY SUPPORTED`: đúng mạnh cho `VideoMAE` (`+13.3` đến `+23.3 pp`, `3/4` đạt `p_Holm24 < 0.01`, `SD = 1.4 pp`), nhưng không đúng nhất quán cho `SigLIP` (`0/4` đạt `p_Holm24 < 0.05`). |
| D5 | Phát biểu C (`tren+ego > ego`) | `FAIL` | Đánh giá `NOT SUPPORTED`: mọi 95% CI cắt 0 (`p >= 0.265` ở VideoMAE, `p >= 0.152` ở SigLIP), hiệu chỉnh xác suất `NLL`/`Brier` xấu hơn `ego`. |
| D6 | Phát biểu D (`p75` là mốc phù hợp) | `FAIL` | Đánh giá `NOT SUPPORTED`: `98.33%` clip đã hoàn tất trước `p75`, `p75 > p100` không có ý nghĩa (`p = 0.146–0.377`) và chỉ là tạo tác của đoạn video thừa sau `t_end_s`. |
| D7 | Phát biểu E (Nhận diện ý định trước hoàn tất) | `PASS (WITH CAVEAT)` | Đánh giá `PARTIALLY SUPPORTED`: không chứng minh được bằng `p75/p100` Stage 22, nhưng được hỗ trợ ở mức nhận diện đang hành động trên 1 người bởi tập con `p50 < t_end_s` (`82.9%` ego) và bằng chứng đăng ký trước của Stage 21A (`47.5%` tại `On+0.5 s`, `65.8%` tại `p50 [t_on, t_end]`, `79.2%` tại `p75 [t_on, t_end]`). |
| D8 | Phân định rõ danh pháp `Stage 22` và không đồng nhất với thành công robot | `FAIL` | Repo có hai nhánh cùng đặt tên "Stage 22" (`stage22_goal_recognition*` vs `stage22_habit_supervisor`); `REPORT.md` chưa nhắc giới hạn 1 người duy nhất. (Tuy nhiên `config.json` đã ghi đúng `part_b_authorized: false` và `PROTOCOL.md` giới hạn đúng phạm vi offline video.) |

---

## E. Tuân thủ quy tắc kiểm toán (Audit Integrity)

| # | Quy tắc bắt buộc | Trạng thái | Bằng chứng |
|---|---|---|---|
| E1 | Không huấn luyện lại, không chạy rollout/Part B, không sửa checkpoint/dữ liệu/kết quả Stage 22 | `PASS` | Toàn bộ kiểm toán chạy chỉ đọc; không có file nào trong `results/stage22_goal_recognition*`, dữ liệu gốc hay checkpoint bị chỉnh sửa. |
| E2 | Không commit hoặc push khi chưa có phép | `PASS` | Chưa thực hiện `git commit` hay `git push`; nhánh `main` của `~/vlia-uet` không bị chuyển đổi. |
| E3 | Tạo đầy đủ 6 file báo cáo trong `results/stage22_audit/` | `PASS` | Đã tạo đủ `AUDIT_REPORT.md`, `REPRODUCIBILITY_CHECK.md`, `STATISTICAL_AUDIT.md`, `SCIENTIFIC_CLAIMS.md`, `THESIS_INTEGRATION.md`, `AUDIT_CHECKLIST.md`. |
