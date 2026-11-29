# Prompt cho Claude trên laptop Ubuntu (judy): Stage 23b, chạy SigLIP của em trên video Breakfast gốc

Viết 29/11/2026. Lưu file này về laptop thành `~/vlia-nha/breakfast/PROMPT_23b.md`, rồi dán lệnh ngắn ở cuối file vào phiên Claude Code (Remote Control) mở trong `~/vlia-nha`.

Mục đích, nói gọn: Stage 23 dùng đặc trưng I3D có sẵn (của người khác), không phải bộ trích đặc trưng của VLIA. Stage 23b chạy **SigLIP so400m-patch14-384 của em** trên **video Breakfast gốc**, rồi chạy lại đúng các hàng của Stage 23 (S, M-Δ, S+M, T, H-pred/HIST-pred nếu kịp) trên **cùng video, cùng 4 split, cùng cách đo**. Bảng cuối chỉ khác nhau ở đặc trưng: SigLIP so với I3D. Kết quả dùng cho **paper IJCNN**, không đưa vào quyển nộp trước 06/12.

Nguồn video chị đã kiểm (29/11, đọc trang, chưa tải):
- Trang chính thức của nhóm tác giả: https://serre.lab.brown.edu/breakfast-actions-dataset.html. Trang này trỏ sang Hugging Face `Serrelab/breakfast-actions` (CC BY 4.0). Repo đó **chỉ có** đặc trưng Fisher, nhãn coarse/fine (~1 MB) và demo, **không có video**. Thẻ dataset ghi bản video gốc 320×240, 15 fps, nằm trên Google Drive (3.930.212.562 byte, khoảng 3,9 GB), nhưng ngày 11/10/2026 Google Drive chặn tải vì vượt hạn mức.
- Bản sao khác: Hugging Face `CVML-TueAI/Breakfast-Actions`. README ghi là có "Raw AVI videos" theo dạng `P03/cam01/*.avi`, tổng repo hiện 8,12 GB. Chị **chưa xác nhận được** thư mục video có đủ file (máy chị không vào được Hugging Face), nên Phần 0 bắt máy laptop tự liệt kê trước khi tải.

---

# Việc của Claude trên laptop: Stage 23b, SigLIP trên video Breakfast gốc

## Luật (Trang, bắt buộc)

- **Chỉ CPU.** Mọi lệnh Python:
  ```
  export CUDA_VISIBLE_DEVICES="" OMP_NUM_THREADS=3 MKL_NUM_THREADS=3 OPENBLAS_NUM_THREADS=3
  export HF_HOME=/data/hf_cache
  nice -n 10 <lệnh>
  ```
  RAM 7,8 GB: không nạp cả bộ đặc trưng hay cả video vào RAM; giải mã video tuần tự, chỉ giữ khung cần, ghi cache từng video. Nếu `free -h` còn < 1 GB thì giảm batch và ghi `DEVIATIONS.md`.
- **Không đụng:** `~/vlia-nha/code`, `~/vlia-nha/d3`, `~/vlia-nha/.venv` (chỉ được cài **thêm** gói, ghi phiên bản), và **mọi thứ của Stage 23**: `~/vlia-nha/breakfast/scripts/stage23_*.py`, `~/vlia-nha/breakfast/results/stage23_breakfast/`, `/data/breakfast_raw/`, `/data/breakfast_cache/`. Chỉ đọc. Muốn dùng hàm của Stage 23 thì `import` (đọc), không sửa file; cần khác thì chép sang file mới và ghi nguồn.
- Chỗ của stage này:
  - code: `~/vlia-nha/breakfast/scripts/stage23b_siglip.py`
  - kết quả nhỏ: `~/vlia-nha/breakfast/results/stage23b_siglip/`
  - video tải về (chỉ đọc sau khi tải): `/data/breakfast_video/`
  - cache SigLIP: `/data/breakfast_siglip_cache/`
  - log: `~/vlia-nha/logs/stage23b_*.log`
- **Không tải gì khi Trang chưa ok** (video, mô hình). Không đoán URL; chỉ dùng URL đọc được từ trang chính thức / API Hugging Face và in ra cho Trang xem.
- **Không push. Không commit** trừ khi Trang nói ok trong chat (khi đó commit cục bộ trong repo git của `~/vlia-nha/breakfast` nếu đã có, hoặc `git init` cục bộ; không remote; không commit video, khung hình, cache).
- **Không xóa** file tải về, cache, kết quả cũ.
- **Không bịa trích dẫn hay con số.** Chỉ ghi điều đã đọc được từ nguồn; không chắc thì ghi "chưa kiểm".
- Báo Trang bằng **tiếng Việt, ngắn, dễ hiểu** (Trang xưng em, gọi Claude là chị), có số và khoảng tin cậy; nói rõ mọi chỗ làm khác prompt.

## Chạy nền, mất điện, chạy lại

- Việc dài chạy trong `tmux new -s s23b`, bọc bằng `systemd-inhibit --what=sleep:idle`, log ra file. Nhắc Trang cắm sạc.
- `~/vlia-nha/breakfast/STATE_23b.md` (file riêng, **không** ghi vào `STATE.md` của Stage 23). Đầu mỗi phiên đọc nó, bỏ qua bước đã xong, không vượt STOP mà Trang chưa trả lời. Mỗi bước xong ghi một dòng: giờ VN, bước, kết quả, đường dẫn.
- Cache từng video (`*.tmp` rồi đổi tên), kết quả từng fold ra file riêng; chạy lại thì bỏ qua cái đã xong.

---

## Phần 0. Kiểm, đếm, đo tốc độ (không tính độ chính xác nào)

1. **Máy:** `uptime; free -h; df -h / /data; nproc`.
2. **Stage 23 còn nguyên không:** có `~/vlia-nha/breakfast/scripts/stage23_core.py`, `stage23_breakfast.py`, `results/stage23_breakfast/prereg.md` (in sha256, so với `prereg_hash.txt`), `/data/breakfast_raw/meta/data/breakfast/{groundTruth,splits,mapping.txt}`, `/data/breakfast_cache/*.npz` (đếm, phải 1712). Thiếu cache I3D thì ghi lại; có thể dựng lại bằng `stage23_breakfast.py cache` **chỉ khi** Trang ok (Stage 23 mất ~6 phút).
3. **Video gốc đã có trên máy chưa:**
   ```
   find /data ~ -xdev -maxdepth 6 \( -iname '*.avi' -o -iname '*.mp4' -o -iname '*breakfast*' -o -iname '*BreakfastII*' \) 2>/dev/null | head -50
   find /data ~ -xdev -maxdepth 6 -iname '*.avi' 2>/dev/null | wc -l
   ```
   - Có video: in cấu trúc thư mục, đếm theo người/máy quay, đi tiếp bước 5.
   - Không có: bước 4.
4. **Chưa có video ⇒ chỉ liệt kê nguồn, KHÔNG tải, rồi STOP A.**
   - Đọc README của hai repo (không tải dữ liệu):
     `curl -sL https://huggingface.co/datasets/Serrelab/breakfast-actions/raw/main/README.md | head -120`
     `curl -sL https://huggingface.co/datasets/CVML-TueAI/Breakfast-Actions/raw/main/README.md | head -120`
   - Liệt kê file video thật của bản `CVML-TueAI` bằng API (chỉ metadata):
     ```
     python -I -c "from huggingface_hub import HfApi; fs=[f for f in HfApi().list_repo_tree('CVML-TueAI/Breakfast-Actions',repo_type='dataset',recursive=True) if hasattr(f,'size')]; import collections; v=[f for f in fs if f.path.lower().endswith(('.avi','.mp4'))]; print(len(fs),'files', sum(f.size for f in fs)/1e9,'GB'); print(len(v),'videos', sum(f.size for f in v)/1e9,'GB'); c=collections.Counter(f.path.split('/')[-2] for f in v); print(c); [print(f.path,f.size) for f in v[:10]]"
     ```
     (cài `huggingface_hub` vào venv nếu thiếu.) Báo: số video, tổng GB, các máy quay, tên file mẫu, có khớp tên video của Stage 23 không (`P03_cam01_P03_cereals` ↔ `P03/cam01/P03_cereals.avi`; `stereo01` có thể là `stereo/..._ch0.avi`/`_ch1.avi`, kiểm thật), giấy phép ghi trong README.
   - Tính dung lượng **chỉ cho bộ một máy quay mỗi lần làm món** (xem bước 6), vì đó là bộ chạy chính.
   - Báo Trang hai phương án, kèm kích thước thật vừa đọc được:
     - (a) bản Google Drive chính thức (~3,9 GB theo thẻ dataset của Serre Lab, có thể bị chặn hạn mức; Trang tự tải bằng trình duyệt rồi để vào `/data/breakfast_video/`);
     - (b) bản Hugging Face `CVML-TueAI` (chỉ tải các file của máy quay đã chọn, bằng `hf download ... --include` hoặc `snapshot_download(allow_patterns=...)`, đích `/data/breakfast_video/`).
   - Nói rõ: (b) là bản sao của bên thứ ba, phải kiểm số khung từng video khớp với `groundTruth` (bước 5) trước khi dùng.
   - **STOP A.** Chờ Trang chọn và nói ok. Không tải.
5. **Kiểm video khớp nhãn** (sau khi có video): với mỗi video cần dùng, `cv2.VideoCapture` đọc fps, số khung, kích thước. So số khung với số dòng `groundTruth/<vid>.txt` (15 fps theo Stage 23). Ghi phân bố chênh lệch. Luật cố định:
   - chênh ≤ 15 khung (≤ 1 s): dùng, cắt về độ dài ngắn hơn;
   - chênh > 15 khung, hoặc fps ≠ 15: **loại** video đó, liệt kê; nếu loại > 5% số video thì dừng hỏi Trang.
   - Mở thử 5 video, lưu một contact sheet khung đầu vào `/data/breakfast_siglip_cache/_check/` (không vào git) để chắc giải mã đúng.
6. **Bộ video chính (cố định trước khi tính gì):** **một máy quay cho mỗi lần làm món** (người + món), chọn theo đúng thứ tự Stage 23 đã dùng cho hàng "onecam": `cam01 > webcam01 > webcam02 > stereo01 > cam02` (máy đầu tiên có trong danh sách 1712 video của Stage 23 **và** có video gốc hợp lệ). Kỳ vọng 503 video, 52 người. Ghi danh sách vào `results/stage23b_siglip/videos_used.csv` (vid, person, cam, dish, số khung, lý do chọn). Nếu tập này khác tập onecam của Stage 23 (do loại video ở bước 5) thì ghi khác bao nhiêu video.
   Lý do: SigLIP trên CPU rất chậm; 1712 video mọi máy quay không chạy kịp. Hai đặc trưng được so trên **đúng 503 video này**.
7. **Mô hình SigLIP:** tìm bản đã có, không tải:
   ```
   find /data ~ -xdev -maxdepth 7 -type d -name 'models--google--siglip-so400m-patch14-384' 2>/dev/null
   ```
   Có ⇒ dùng `HF_HUB_OFFLINE=1`. Không có ⇒ báo kích thước (~3,5 GB, đọc từ API trước khi nói) và gộp vào câu hỏi ở STOP A/B, không tự tải.
8. **Cách trích SigLIP phải giống VLIA:** tìm hàm trích ảnh trong code Stage 16 (chỉ đọc): `grep -rn -i "siglip\|get_image_features\|normalize" ~/vlia-nha/code --include=*.py | head -30`. Dùng **đúng** cách đó (processor của SigLIP, `get_image_features`, chuẩn hóa L2, fp32, ảnh RGB). Ghi file + dòng đã chép vào `config.json`. Không tìm thấy thì dùng: `AutoProcessor` + `AutoModel.get_image_features`, ảnh BGR→RGB, chuẩn hóa L2, và ghi rõ đây là cách thay thế.
9. **Đo tốc độ:** 64 khung thật, batch 8, `torch.inference_mode()`, 3 luồng. In giây/khung. Tính số khung cần cho phương án ở Phần 2 (lưới 1 khung/giây trên 503 video = tổng số giây của 503 video; cộng khung riêng của Phần B). Ước lượng giờ cho **mức 1** và **mức 2** (Phần 2.1).
10. **Gate D0 (dừng nếu trượt):** video khớp nhãn (≤ 5% bị loại), split không lẫn người, A\* của Stage 23 (6 hành động trong `astar.json`) vẫn có ≥ 3 hành động đủ luật trong 503 video (mỗi món giữ lại ≥ 20 đoạn từ ≥ 8 người; hành động nào rớt luật thì bỏ khỏi Phần B của 23b, ghi lại; **không** chọn lại A\*).

### STOP B: báo Trang (≤ 12 dòng) rồi chờ ok

1. Video ở đâu, bao nhiêu video hợp lệ, bao nhiêu bị loại, tập chính có bao nhiêu video / người.
2. Tốc độ SigLIP (giây/khung) và ước lượng giờ cho mức 1 và mức 2.
3. Đề xuất mức (luật ở Phần 2.1) và giờ dự kiến xong (giờ VN).
4. Nếu cần tải mô hình SigLIP: kích thước và lệnh.

Chờ Trang ok mới sang Phần 1.

---

## Phần 1. Pre-registration (viết và hash TRƯỚC khi tính bất kỳ độ chính xác nào)

Viết `results/stage23b_siglip/prereg.md` (tiếng Anh được), ghi `sha256sum` vào `STATE_23b.md` và `prereg_hash.txt`. Cuối stage kiểm hash không đổi. Mọi thay đổi sau khi nhìn kết quả ghi `DEVIATIONS.md`, số từ đó gọi là "khám phá".

Prereg **tham chiếu** `results/stage23_breakfast/prereg.md` (ghi hash của nó) và chỉ ghi những chỗ khác. Mọi thứ không nói ở đây giữ **nguyên** như Stage 23: chia 4 split chính thức, chọn C bằng GroupKFold theo người trên train, StandardScaler/PCA fit chỉ trên train, logistic `class_weight="balanced"`, độ chính xác cân bằng, bootstrap theo người 10.000 lần seed 0, luật T (Conv1D 2 lớp, 3 seed, dừng sớm theo người), luật bộ phân loại khung và làm mượt nhân quả 3 s, cross-fit 3 nhóm người, kiểm rò rỉ Phần B, kiểm đảo nhãn.

### Mức chạy (chọn ở STOP B từ tốc độ đo được, trước khi thấy kết quả)

- **Mức 1 (đầy đủ):** lưới **1 khung/giây**: khung ở giữa mỗi giây k (chỉ số khung 15k+7, nếu < T). Thêm khung riêng cho Phần B (dưới). Mọi hàng chạy được, gồm H-pred, HIST-pred, T. Chọn mức 1 nếu ước lượng ≤ 14 giờ.
- **Mức 2 (thưa):** Phần A dùng **32 khung đều theo thời gian** mỗi video (giữa 32 đoạn bằng nhau). Phần B dùng khung riêng (dưới). Bỏ H-pred, HIST-pred và S+M+H-pred (cần nhận hành động từng giây); T chạy trên chuỗi 32 khung. Chọn mức 2 nếu mức 1 > 14 giờ và mức 2 ≤ 14 giờ. Cả hai > 14 giờ ⇒ dừng hỏi.
- **Khung riêng Phần B (cả hai mức):** với mỗi đoạn [s, e) của hành động trong A\* (đoạn ≥ 1 s, trong 503 video): khung 4 fps trong đoạn, tối đa 8 khung, cách đều (giống Stage 16: 4 fps, tối đa 16 khung; Stage 18: 8 khung một bước); và khung ở 0,25 s trước s (chỉ số s−4, nếu ≥ 0) cho CTX-S.

### Đặc trưng SigLIP (z = embedding ảnh chuẩn hóa L2, 1152 chiều)

Giữ đúng tinh thần Stage 18 (S = khung đầu, M = trung bình z_t − z_1), với "khung đầu" khớp với cách Stage 23 lấy 1 s đầu:

- **S:** z của khung đầu tiên trên lưới (mức 1: giây 0; mức 2: khung 1/32). Không phụ thuộc p.
- **M-Δ:** trung bình (z_t − z_S) trên các khung lưới đã quan sát (timestamp < n theo định nghĩa prefix của Stage 23). Chỉ có 1 khung ⇒ M = 0 (ghi số mẫu như vậy ở mỗi p).
- **S+M:** [S, M-Δ].
- **T:** chuỗi z của khung lưới đã quan sát → StandardScaler → PCA-256 fit trên train → Conv1D như Stage 23.
- **H-pred / HIST-pred (chỉ mức 1):** bộ phân loại khung như Stage 23 nhưng đầu vào là z của từng giây (thay cho I3D trung bình 1 giây); nhãn từng giây = nhãn đa số của giây đó như Stage 23.
- **Phần B:** SEG = trung bình z trên khung riêng trong đoạn; CTX-S = z của khung 0,25 s trước đoạn (vector 0 nếu s = 0); PRE = trung bình z của khung lưới có timestamp < s; HIST-oracle = **giống hệt** Stage 23 (không phụ thuộc đặc trưng, chỉ chạy lại trên tập 503 video để cùng mẫu). Không có hàng SEG-half1/half2 (SigLIP không có hai nửa).

### Hàng I3D đối chiếu (cùng 503 video, cùng mẫu)

Không chạy lại cái gì của Stage 23 trong thư mục cũ. Tính trong `results/stage23b_siglip/` từ cache I3D có sẵn (`/data/breakfast_cache/`, chỉ đọc):

- **I3D-matched (đối chiếu chính):** đặc trưng I3D lấy **đúng ở các khung SigLIP đã dùng** (cùng chỉ số khung; với mức 1 có thể dùng thẳng `seq1s` 1 giây của Stage 23 — ghi rõ đó là trung bình 15 khung, không phải 1 khung; nếu cache không có x_t từng khung thì dùng `seq1s` cho lưới và ghi lại), cùng định nghĩa S/M-Δ/S+M/T/SEG/CTX-S/PRE như trên. Như vậy chỉ khác nhau ở đặc trưng.
- **I3D-Stage23 (tham khảo):** số Stage 23 gốc thu về 503 video (dùng dự đoán đã lưu trong `results/stage23_breakfast/folds/` nếu có dự đoán từng mẫu; không có thì chạy lại theo định nghĩa Stage 23 trên 503 video). Chỉ mô tả.

Hai đặc trưng cùng: cùng split, cùng mẫu, cùng lưới C, cùng seed. So sánh ghép cặp trên cùng mẫu bootstrap.

### Giả thuyết (cố định)

Phần A (đoán món, K = 10, may rủi 0,10, ở p25 trừ khi ghi khác):

- **HS-1 (cảnh có đủ không):** SigLIP S ≥ 0,80 ⇒ "cảnh đã đủ trên Breakfast với SigLIP, không thể nói hiểu hành động".
- **HS-2 (rò cảnh của SigLIP, chính):** SigLIP S − I3D-matched S: báo hiệu và CI. Đạt "SigLIP thấy cảnh nhiều hơn" nếu cận dưới CI > 0. Đây là kiểm việc em nghi: SigLIP từng khung mang nhiều cảnh/đồ vật (Stage 18b).
- **HS-3 (chính):** SigLIP M-Δ: cận dưới CI > 0,10.
- **HS-4 (chính):** SigLIP (S+M) − SigLIP S: cận dưới CI > 0.
- **HS-5 (so đặc trưng, mô tả có CI):** SigLIP S+M − I3D-matched S+M và SigLIP T − I3D-matched T, ở p10/25/50/100. Không đạt/trượt; chỉ báo dấu và CI.

Phần B (cùng hành động khác món, macro qua các hành động còn lại, may rủi = trung bình 1/K_a):

- **HS-6:** SigLIP SEG: cận dưới CI > may rủi macro.
- **HS-7 (chỉ mức 1):** SigLIP HIST-pred − SigLIP SEG: cận dưới CI > 0. Mức 2: thay bằng PRE − SEG, ghi là mô tả.
- **Mô tả:** SigLIP SEG − I3D-matched SEG; SigLIP CTX-S − I3D-matched CTX-S (SigLIP có lộ cảnh ngay trước lúc làm nhiều hơn không).

**Câu kết luận** (chọn theo luật):
1. HS-3 và HS-4 đạt: "Với đặc trưng SigLIP của VLIA, trên Breakfast phần thay đổi theo thời gian vẫn mang thông tin món, ngoài cảnh; kết quả Stage 23 không phụ thuộc riêng vào I3D."
2. HS-3 đạt, HS-4 trượt: "Với SigLIP, phần thay đổi theo thời gian có thông tin món nhưng không thêm được gì so với cảnh."
3. HS-3 trượt: "Với SigLIP, chưa thấy phần thay đổi theo thời gian mang thông tin món trên Breakfast; kết quả Stage 23 gắn với đặc trưng I3D (có chuyển động sẵn)."
Kèm một câu theo HS-2 (SigLIP có thấy cảnh nhiều hơn I3D không).

### Kiểm bắt buộc

- Đảo nhãn món trong train (giữ nhóm người), SigLIP S+M p25 ⇒ phải ≈ 0,10.
- `selftest` (dữ liệu giả) qua trước khi chạy thật: không người nào vừa train vừa test; scaler/PCA/C chỉ dùng train; M-Δ = 0 khi mọi khung giống nhau; S không đổi theo p; không khung nào có timestamp ≥ n vào prefix; CTX-S/PRE/HIST không dùng khung ≥ s; SEG chỉ dùng khung trong [s, e); I3D-matched và SigLIP dùng đúng cùng danh sách mẫu và chỉ số khung (assert).

---

## Phần 2. Chạy

1. `scripts/stage23b_siglip.py`, lệnh con: `inventory`, `speed`, `extract`, `selftest`, `partA`, `partB`, `table`.
2. **`extract`** (chạy nền, chạy lại được): mỗi video một lượt giải mã tuần tự bằng cv2, giữ đúng các khung cần (lưới + khung riêng Phần B), SigLIP batch 8, ghi `/data/breakfast_siglip_cache/<vid>.npz` (float16): `grid_idx`, `grid_z`, `segB_idx`, `segB_z`, `ctx_idx`, `ctx_z`. Log mỗi 20 video: xong/tổng, giây/khung, giờ dự kiến xong (giờ VN). Sau 20 video đầu, nếu giờ dự kiến lệch > 30% so với ước lượng ở STOP B thì báo Trang một dòng.
3. `selftest` → `partA` → `partB` → `table`.
4. Output `results/stage23b_siglip/`:
   - `inventory.md`, `videos_used.csv`, `speed.md`;
   - `accuracy_partA.csv`, `accuracy_partB.csv` (feature ∈ {siglip, i3d_matched, i3d_stage23}, row, p hoặc a, n, acc, bal_acc, macro_f1, ci_lo, ci_hi, chance, majority, seed);
   - `bang_so_sanh.md`: **bảng chính** hàng × p, mỗi ô "SigLIP | I3D-matched | hiệu [CI]"; bảng Phần B tương tự; cột kết luận theo luật;
   - `per_person.csv`, `confusion_siglip_p25.csv`, `curve_siglip_vs_i3d.png` (không có khung hình);
   - `config.json` (mức chạy, số khung, giây/khung, nguồn video + md5/sha của vài file, hàm trích SigLIP chép từ đâu, phiên bản gói, C chọn, thời gian chạy), `DEVIATIONS.md`, `prereg.md`, `prereg_hash.txt`.
5. **Không commit.**

### STOP C: báo Trang (tiếng Việt, ngắn)

1. Bảng Phần A ở p10/25/50/100: S, M-Δ, S+M, T (và H-pred nếu mức 1), mỗi ô SigLIP | I3D-matched, CI, may rủi.
2. HS-1…HS-5; Phần B HS-6, HS-7 và bảng macro; **câu kết luận** theo luật.
3. Một câu thường: "Với bộ trích đặc trưng của em (SigLIP), mô hình đoán món nhờ hành động hay nhờ cảnh, và có giống kết quả với I3D không?"
4. Giới hạn nói thẳng: chỉ một máy quay mỗi lần làm món (503 video, không phải 1712); video 320×240 bị phóng lên 384×384; SigLIP là đặc trưng từng khung, I3D đã nhìn nhiều khung; nếu mức 2 thì khung thưa hơn; nếu dùng bản sao Hugging Face thì ghi đó là bản sao của bên thứ ba đã kiểm khớp số khung.
5. Prereg hash không đổi; mọi chỗ khác prompt; tổng giờ chạy.
6. Hỏi: "Ok commit cục bộ không?" Không push. Không xóa video và cache.

---

## Lệnh ngắn để dán vào phiên Claude trên laptop

```
Đọc ~/vlia-nha/breakfast/PROMPT_23b.md và làm đúng phần dưới đường kẻ (Stage 23b: SigLIP trên video Breakfast gốc). Chỉ CPU, RAM 7,8 GB. Chưa có video thì chỉ liệt kê nguồn và dung lượng rồi dừng chờ em ok, không tự tải. Không động vào ~/vlia-nha/code, d3 và mọi file của Stage 23; không push, không commit nếu em chưa ok, không xóa gì. Có STATE_23b.md thì đọc và làm tiếp từ đó. Báo cáo tiếng Việt, ngắn gọn (em là Trang, xưng chị).
```
