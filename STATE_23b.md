# STATE Stage 23b SigLIP
- 29/11 02:40 | Phần 0.1-0.4, 0.7 | Prompt nằm ở breakfast/prompt_2026-11-29_stage23b_siglip_breakfast.md (không có PROMPT_23b.md). Stage 23 nguyên vẹn (prereg hash khớp, 1712 cache). Chưa có video. SigLIP so400m đã có đủ (~/.cache/huggingface, model.safetensors 3.511.950.624 byte, KHÔNG ở /data/hf_cache). Nguồn: (a) Google Drive chính thức 3.930.212.562 byte (bị chặn hạn mức 11/10/2026 theo README Serrelab); (b) HF CVML-TueAI/Breakfast-Actions: 1989 avi 4,06 GB, đủ 1712 video Stage 23; bộ onecam 503 video = 0,975 GB, thiếu 0. Stereo trên HF là _ch0/_ch1. README CVML không ghi giấy phép (chưa kiểm). STOP A: chờ Trang chọn nguồn, chưa tải.
- 29/11 02:37 | Phần 0 | Trang ok nguồn (b). Tải 503 video onecam (+ch0/ch1 cho 4 stereo, 507 file) -> /data/breakfast_video (log logs/stage23b_download.log)
- 29/11 02:48 | Phần 0 | tải xong 507 file (940 MB) /data/breakfast_video. Trang nhắn "tự động chạy nhé" -> chị đi qua STOP B theo luật cố định, không chờ.
- 29/11 02:50 | Phần 0.5-0.6, 0.10 | inventory: dùng 492/503 (loại 11 lệch >15 khung), 52 người, fps 15 hết; 5 video 320x180. A* còn 3 (pour_milk K4, crack_egg K3, take_plate K3: friedegg/pancake/scrambledegg); bỏ butter_pan, take_cup, pour_oil. Gate D0 PASS. results/stage23b_siglip/{inventory.md,videos_used.csv,astar_23b.json}
- 29/11 02:52 | Phần 0.9 | speed lần 1 (Stage 23 explore chạy song song): 5,886 s/khung -> mức 1 121,8 h, mức 2 32,5 h -> cả hai >14 h. Đo lại khi explore xong (~04:30).
29/11 04:05 | Phần 0.9 | speed lần 2 (máy rảnh): 3,521 s/khung -> mức 1 72,8 h, mức 2 19,5 h -> cả hai >14 h -> level 0, DỪNG hỏi Trang. Explore Stage 23 xong, commit cục bộ 707512d (chưa push).
29/11 04:11 | Phần 1 | Trang chọn (b): mức 2, 32 khung, 6 luồng. prereg.md sha256 ea8b0214d72ec61010771482d6ff00d34f913d8794c0d57f5bf622bd6e753cb6. level.json=2 (bản tự động lưu level_auto.json). Đo 20 video bằng extract thật (S23B_ONLY).
29/11 04:15 | Phần 2 | chạy run23b_pipeline.sh (log logs/stage23b_run.log): extract 20 video -> speed_6threads.md -> extract all -> selftest -> partA -> partB -> table. DEVIATIONS.md mục 1-7.
29/11 04:58 | 6 luồng: 3,389 s/khung -> 18,7 h > 14 -> chạy (a) 6 luồng, extract all bắt đầu 04:58.
29/11 06:49 | TẠM DỪNG theo Trang: SIGSTOP python 37371 + systemd-inhibit 37368. Tiếp tục: kill -CONT 37368 37371

## CÁCH CHẠY TIẾP (khi Trang báo)
- Nếu máy CHƯA tắt (pid 37371 còn, `ps -o stat -p 37371` = T): `kill -CONT 37368 37371` -> pipeline tự đi tiếp extract -> selftest -> partA -> partB -> table (log ~/vlia-nha/logs/stage23b_run.log).
- Nếu máy ĐÃ tắt/khởi động lại: KHÔNG chạy lại run23b_pipeline.sh (sẽ ghi đè speed_6threads.md). Chạy:
  `cd ~/vlia-nha && nohup bash -c 'export S23B_THREADS=4; for c in extract selftest partA partB table; do breakfast/scripts/run23b.sh $c || { echo "EXIT 1 ($c)"; exit 1; }; done; echo EXIT 0' >> logs/stage23b_run.log 2>&1 &`
  (extract bỏ qua video đã có trong /data/breakfast_siglip_cache).
- Xong: STOP C, báo ngắn, hỏi "Ok commit cục bộ không?". Chưa commit file 23b nào.
29/11 16:14 | CHẠY TIẾP sau reboot (vòng extract->table, 6 luồng), từ 67/492.
29/11 19:18 | CHẠY TIẾP sau reboot lần 2, từ 130/492.
29/11 22:08 | CHẠY TIẾP sau tắt máy lần 3 (19:41 poweroff sạch), từ 138/492. Thêm inhibit lid/shutdown.
30/11 00:14 | máy tắt đột ngột ~00:08 (journal cụt, không có shutdown) -> CHẠY TIẾP từ 192/492; log nhiệt/RAM logs/stage23b_health.log.
30/11 00:40 | Trang: hạ 4 luồng. Restart từ 203/492 (S23B_THREADS=4). DEVIATIONS mục 8. Nếu reboot: dùng lệnh resume với S23B_THREADS=4.
30/11 09:20 | TẠM DỪNG (SIGSTOP 4609
4611). Tiếp: kill -CONT 4609
4611 (nếu chưa reboot).
30/11 11:54 | CHẠY TIẾP sau reboot, 4 luồng, từ 480/492.
30/11 12:16 | selftest lỗi: 1 cặp npz hỏng do sập máy (P21 salat) -> chuyển corrupt/, trích lại, chạy lại.
30/11 12:25 | STOP C: pipeline EXIT 0, prereg hash OK, config.json. Kết luận câu 1. Chờ Trang ok commit.
30/11 12:25 | STOP C: pipeline EXIT 0, prereg hash OK, config.json. Kết luận câu 1. Chờ Trang ok commit.
