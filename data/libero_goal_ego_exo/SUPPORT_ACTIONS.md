# Bảng support action (bản đề xuất, chờ thầy duyệt)

Cách hiểu: robot nhìn người làm mục tiêu G, rồi làm **bước tiếp theo để hỗ trợ**, không làm lại đúng việc người làm. Robot bắt đầu từ `support_tu_s` = `t_disamb_s`, tức lúc đã đoán chắc mục tiêu.

| Người làm | Robot hỗ trợ | Mã task LIBERO-Goal | Robot chạy được trong mô phỏng? | Ghi chú |
|---|---|---|---|---|
| G01 Mở ngăn giữa | Đặt bát vào ngăn kéo (`open the top drawer and put the bowl inside`) | G02 | Gần đúng | LIBERO chỉ có task bỏ bát vào ngăn TRÊN, người mở ngăn GIỮA |
| G02 Mở ngăn trên, bỏ bát vào | Đóng ngăn kéo trên (`close the top drawer`) | ngoai_bo | Không | không có task đóng ngăn trong LIBERO-Goal |
| G03 Bát lên đĩa | Bỏ hộp phô mai vào bát (`put the cream cheese in the bowl`) | G06 | Có |  |
| G04 Bát lên bếp | Bật bếp (`turn on the stove`) | G10 | Có |  |
| G05 Bát lên mặt tủ | Đặt chai lên mặt tủ (`put the wine bottle on top of the cabinet`) | G08 | Có | cùng dọn đồ lên mặt tủ |
| G06 Hộp vào bát | Đặt bát lên đĩa (`put the bowl on the plate`) | G03 | Có |  |
| G07 Chai lên giá | Đặt bát lên mặt tủ (`put the bowl on top of the cabinet`) | G05 | Có | cùng dọn bàn |
| G08 Chai lên mặt tủ | Đặt bát lên mặt tủ (`put the bowl on top of the cabinet`) | G05 | Có | cùng dọn đồ lên mặt tủ |
| G09 Đẩy đĩa tới trước bếp | Đặt bát lên đĩa (`put the bowl on the plate`) | G03 | Có | đĩa đã đẩy tới trước bếp, bát đặt lên đĩa |
| G10 Bật bếp | Đặt bát lên bếp (`put the bowl on the stove`) | G04 | Có |  |

Cột mới trong mọi file nhãn (thêm vào cuối, các cột cũ giữ nguyên):
- `support_goal`: mã task LIBERO-Goal robot sẽ chạy, `ngoai_bo` nếu không có task tương ứng.
- `support_action`: câu lệnh tiếng Anh theo kiểu LIBERO.
- `support_chay_duoc_libero`: `co` / `co_gan_dung` / `khong`.
- `support_tu_s`: lúc robot nên bắt đầu hỗ trợ, bằng `t_disamb_s`.

Nhãn support suy ra từ mục tiêu theo bảng này, không gán riêng từng clip. Nếu bảng được sửa thì cập nhật lại cả 160 dòng.
Cột `goal` vẫn là nhãn "robot làm giống người" như thiết kế ban đầu.

Lưu ý khi chạy robot: mỗi task LIBERO-Goal bắt đầu từ cảnh gốc, nên trong mô phỏng robot không "thấy" thay đổi người vừa làm (ví dụ bếp đã bật). Bảng này dùng tốt cho phần nhận diện; phần robot chỉ kiểm được là robot có chạy đúng task hỗ trợ hay không. G07 và G08 cùng ra G05, nên nhãn support chỉ có 8 lớp khác nhau (kể cả `ngoai_bo`).
