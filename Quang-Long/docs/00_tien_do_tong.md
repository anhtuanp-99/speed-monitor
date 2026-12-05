# Tiến độ tổng – Đo tốc độ phương tiện qua video

**Mục tiêu:** xác định tốc độ (km/h) từng phương tiện theo thời gian thực từ video/camera.
**Pipeline:** Object Detection → Multi-Object Tracking → hiệu chỉnh pixel→mét (homography) → tính tốc độ.
**Môi trường:** VS Code + extension Colab (GPU T4), dữ liệu qua Google Drive `MyDrive/Object-Detection-Vehicle-Trajectory`.

Cập nhật lần cuối: 2026-12-02

## Trạng thái các giai đoạn

Ký hiệu: ⬜ chưa bắt đầu · 🟨 đang làm · ✅ xong · ⛔ bị chặn

| # | Giai đoạn | Trạng thái | Tài liệu chi tiết | Ghi chú |
|---|---|---|---|---|
| 1 | Xử lý dữ liệu & chia tập | 🟨 | [01_xu_ly_du_lieu.md](01_xu_ly_du_lieu.md) | Đã chạy Colab đủ 17 video (2347 ảnh, 64 785 box tự động); chờ rà soát nhãn |
| 2 | Chọn & huấn luyện Object Detection | 🟨 | [02_object_detection.md](02_object_detection.md) | 2a xong: YOLO26x tốt nhất trên dữ liệu thật; train/val đã gán lại bằng yolo26x_sahi. 2b: chọn `yolo26s_1280` (F1 0.77, recall 0.67, xe nhỏ 0.60, 42.7 FPS T4). Đã thử train đủ 60 epoch và YOLO26m (chỉ +0.02, chậm 2.6 lần) → trần là chất lượng nhãn nháp |
| 3 | Chọn thuật toán Multi-Object Tracking | ✅ | [03_multi_object_tracking.md](03_multi_object_tracking.md) | BoT-SORT tắt GMC, `track_buffer` 60 + lọc box lồng nhau + ghép track (`botsort_khong_gmc_buf60_loc_ghep`): 33.8 ID mới giữa khung / phút (ByteTrack 125), track TB 4.1 s, ~32 FPS trên T4. Box ma còn lại chủ yếu trên vỉa hè, không làm sai tốc độ xe đang chạy → xử lý bằng ROI ở GĐ 4. Chưa có IDF1/HOTA (không có nhãn ID) |
| 4 | Hiệu chỉnh & ước lượng tốc độ | ⏸️ tạm dừng (người khác phụ trách thuật toán tốc độ) | [04_uoc_luong_toc_do.md](04_uoc_luong_toc_do.md) | Đã ghép với thuật toán của `references/speed-monitor`: notebook 05 (tracks CSV → km/h, góc cúi tự tính, vùng mặt đường) + app local (`src/chay_speed_monitor.py`). H = 6.8 m (cầu vượt 5.5 m + tay cầm). Đã có 9 lượt xe chạy 40 km/h (đồng hồ) trong dataset: cách tính hiện tại lệch −48% đến +36% (do góc cúi tự tính sai + HFOV/zoom chưa đúng) → cần hiệu chỉnh từng cảnh bằng khoảng cách đo thật trên mặt đường |
| 5 | Tối ưu thời gian thực & demo | 🟨 | [05_toi_uu_thoi_gian_thuc.md](05_toi_uu_thoi_gian_thuc.md) | App local GTX 1650: TensorRT FP16 736×1280 + detect ở luồng đọc trước → 16.6 → **35 FPS** (video 30 fps phát đúng tốc độ). Vùng mặt đường + xác nhận track + `new_track_thresh` 0.45: bản ghi rác < 5 km/h 41 → 18 / 27 → 0, xe chạy được đo không đổi. Train lại có lớp person (notebook 06): track ma chỉ −2% ở cấu hình app → không thay model. Video đêm chưa dùng để chỉnh: yếu (lỗi detector) → **chốt chỉ ban ngày**, giao cho người làm tốc độ qua [06_giao_dien_tracking.md](06_giao_dien_tracking.md). Demo 9 video ngày (`src/demo_tracking.py`): không lộ lỗi mới. Notebook 07 / 08 chạy tracking / tốc độ trên video bất kỳ. Còn: user xem video demo + 4 video có nhãn; camera thật |

## Mốc quan trọng

| Mốc | Điều kiện hoàn thành | Ngày dự kiến | Ngày xong |
|---|---|---|---|
| M1 – Dataset sẵn sàng | `dataset.yaml` + nhãn test đã rà soát 100% | | |
| M2 – Detector đạt yêu cầu | mAP50 trên test ≥ mục tiêu đặt ở GĐ 2 | | |
| M3 – Tracking ổn định | IDSW thấp, track không đứt trên video test | | |
| M4 – Tốc độ có sai số chấp nhận được | sai số so với tham chiếu ≤ mục tiêu GĐ 4 | | |
| M5 – Chạy thời gian thực | ≥ 25 FPS end-to-end (hoặc mục tiêu đã thống nhất) | | |

## Rủi ro / vấn đề đang mở

| Vấn đề | Ảnh hưởng | Hướng xử lý | Trạng thái |
|---|---|---|---|
| Hiệu chỉnh camera sai theo từng cảnh | 9 lượt tốc độ chuẩn (40 km/h đồng hồ) cho sai số −48% đến +36% với góc cúi tự tính + HFOV 65° | Đo khoảng cách thật trên mặt đường cho 3 cảnh → homography; kiểm tra lại bằng `data/metadata/toc_do_chuan.csv` | Mở |
| Chưa biết video nào camera đứng yên | Video camera rung không dùng homography cố định được | Bước 3 notebook 01 đo tự động + xem preview | Mở |
| Lớp `bicycle` (112 box) và `bus` (964 box, test chỉ 13) rất ít | Detector yếu ở lớp này, không đánh giá được trên test | Gộp lớp hoặc bổ sung dữ liệu ngoài | Mở |
| Nhóm A (quay đêm) không dùng được để đo tốc độ; nhóm B chỉ có 6.6 s trong test | Đánh giá tốc độ chỉ dựa vào nhóm B/C/D | Quay thêm video camera cố định, có cả cảnh đêm | Mở |
| Nhãn tự động sót xe máy nhỏ ở xa | mAP test bị sai lệch | Rà soát tay toàn bộ tập test | Mở |

## Cấu trúc thư mục

```
data/                 (chỉ còn trên Google Drive) video gốc + kết quả xử lý
notebook-colab/       notebook chạy trên Colab (01_data_preparation.ipynb, ...)
src/                  code python chạy local (.venv): tracking_xe.py (detect + lọc box + tracker), chay_speed_monitor.py (app tốc độ),
                      do_toc_do.py (đo FPS / xuất TensorRT), thu_tracker.py (dò tham số lọc), ve_vung_duong.py
model/                engine TensorRT local (không commit); trọng số .pt nằm trên Drive model/
docs/                 tài liệu theo dõi tiến độ (thư mục này)
references/           code tham khảo, không commit (speed-monitor: thuật toán tốc độ dùng ở GĐ 4)
```

Nhật ký thay đổi theo ngày: [nhat_ky.md](nhat_ky.md)
