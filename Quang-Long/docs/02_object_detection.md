# Giai đoạn 2 – Chọn & huấn luyện Object Detection

**Trạng thái:** 🟨 đang làm (2b – đã so sánh s / m, chọn YOLO26s @1280) · **Phụ thuộc:** GĐ 1 (nhãn test đã rà soát)
Cập nhật lần cuối: 2026-11-28

## Mục tiêu (chốt khi bắt đầu)
- mAP50 trên tập test ≥ … ; recall lớp `motorcycle` ≥ …
- Tốc độ suy luận đủ cho thời gian thực khi ghép với tracker (mục tiêu chung ≥ 25 FPS)

## 2a. So sánh model gán nhãn nháp (notebook [`02_so_sanh_model_gan_nhan.ipynb`](../notebook-colab/02_so_sanh_model_gan_nhan.ipynb))

Mục đích: chọn model gán nhãn nháp cho train/val dựa trên số liệu đo trên **30 ảnh test gán nhãn tay**, không dựa trên điểm COCO.

- [x] Viết notebook 02 + test local (chỉ số kiểm tra đúng trên các ca tự tạo, chạy đủ 4 loại model)
- [x] Chạy lần 1 trên Colab: chọn 30 ảnh (8 + 7 + 8 + 7 ảnh từ 4 video test) – 2026-11-26
- [x] Đổi cách gán nhãn gốc: thay vì vẽ từ đầu (~2–3 giờ), model chạy trước và dự đoán được **gộp kiểu bỏ phiếu** thành nhãn nháp (`benchmark_cvat_nhap.zip`) → chỉ cần sửa (~30–45 phút) – 2026-11-27
- [x] Sửa nhãn nháp trên CVAT → `benchmark/gt_yolo.zip` (1415 box nháp → 1254 box gốc; giữ nguyên 1080, sửa/xoá 335, vẽ mới/chỉnh 174) – 2026-11-27
- [x] Chạy notebook 02 trên Colab, điền bảng dưới – 2026-11-27
- [x] Chọn model, ghi lý do vào bảng Quyết định
- [x] Gán nhãn lại train/val bằng `yolo26x_sahi` conf 0.25 (train 31 phút, val 6 phút; nhãn cũ ở `labels_cu_20261127_1641`)
- [x] Chạy lại notebook 01 bước 7–8 (zip export + thống kê theo nhãn mới) – 2026-11-28

Ứng viên: YOLO11x, YOLO11x + SAHI, YOLO26x, YOLO26x + SAHI, RF-DETR Large. Điểm COCO mAP50-95 do tác giả công bố (chỉ để tham khảo): YOLO11x 54.7 · YOLO26x 57.5 · RF-DETR các bản lớn ~56–60+.

**Kết quả 2026-11-27** (30 ảnh, 1254 box gốc: car 383, motorcycle 815, bus 10, truck 45, bicycle 1; 530 xe nhỏ). mAP **không tính bicycle** (1 box). P/R/F1/Recall đo ở conf 0.35.

| Model | mAP50 | mAP50-95 | F1_max | conf tốt nhất | P | R | Recall xe nhỏ | Recall không xét lớp | ms/ảnh (T4) |
|---|---|---|---|---|---|---|---|---|---|
| yolo26x | **0.793** | **0.687** | **0.809** | 0.20 | 0.955 | 0.638 | 0.477 | 0.646 | 142 |
| yolo11x_sahi | 0.776 | 0.651 | 0.767 | 0.25 | 0.865 | 0.624 | 0.409 | 0.630 | 420 |
| yolo26x_sahi | 0.766 | 0.651 | 0.793 | 0.25 | 0.869 | **0.693** | **0.543** | **0.698** | 427 |
| rfdetr_large | 0.693 | 0.534 | 0.744 | 0.30 | 0.936 | 0.567 | 0.402 | 0.573 | **66** |
| yolo11x | 0.665 | 0.559 | 0.784 | 0.20 | 0.948 | 0.593 | 0.400 | 0.601 | 140 |

AP50 theo lớp (car / motorcycle / bus / truck): yolo26x 0.878 / 0.801 / 0.728 / 0.764 · yolo26x_sahi 0.801 / 0.775 / 0.822 / 0.665 · yolo11x 0.864 / 0.786 / 0.305 / 0.705.

**Nhận xét:**
- Bản chạy trên Colab xếp `yolo26x_sahi` đứng đầu (mAP50 0.813). Thứ hạng này **sai**: bicycle chỉ có 1 box nhưng vẫn được tính vào trung bình, và AP của nó (1.0 hoặc 0.0) làm mAP lệch tới 0.2. Đã sửa notebook: lớp có dưới 10 box không tính vào mAP. Đã tính lại trên đúng dữ liệu đó.
- `yolo26x` (không SAHI) xếp hạng box tốt nhất, F1 cao nhất, độ chính xác 0.955 và nhanh gấp 3 lần SAHI. `yolo26x_sahi` bắt được nhiều xe nhất, nhất là xe nhỏ (+7 điểm recall), đổi lại thêm box sai. Ở ngưỡng gán nhãn hai model ngang nhau về F1 (0.771 so với 0.765).
- Mô hình COCO tốt nhất cũng chỉ bắt ~65–70% số xe, và ~50% xe nhỏ → **bắt buộc fine-tune** trên dữ liệu của mình (GĐ 2b). Họ YOLO26 là điểm xuất phát hợp lý.
- RF-DETR Large nhanh nhất nhưng kém nhất ở dữ liệu này.

Nhãn nháp gộp: lấy box conf ≥ 0.3 của mọi model; box nào được ≥ 2 model cùng thấy (IoU ≥ 0.55) thì giữ. Toạ độ box là trung bình có trọng số theo conf, lớp chọn theo bỏ phiếu. Không dùng nháp của riêng một model, vì người sửa hay giữ nguyên box nháp và model đó sẽ được lợi. Cái giá: xe mà không model nào thấy dễ bị sót luôn, nên recall tuyệt đối có thể hơi cao; thứ hạng giữa các model vẫn so được.

Lưu ý khi đọc kết quả: 30 ảnh × ~28 xe ≈ 800 box. Đủ để so sánh `car` và `motorcycle`; `bus` và `bicycle` quá ít box nên không tin được AP của 2 lớp này.

## 2b. Checklist huấn luyện detector thời gian thực
Notebook: [`03_finetune_detector.ipynb`](../notebook-colab/03_finetune_detector.ipynb). Mặc định fine-tune YOLO26s @1280, 60 epoch, dừng sớm sau 15 epoch. Kết quả train lưu thẳng lên Drive `runs/<tên>`, Colab ngắt thì chạy lại để train tiếp. Model được chấm trên 30 ảnh nhãn chuẩn bằng đúng hàm chỉ số của notebook 02.

- [x] Viết notebook 03 + chạy thử local (YOLO26n, 1 epoch, CPU) – 2026-11-28
- [x] Chạy notebook 03 trên Colab (YOLO26s @1280) – 2026-11-28, dừng sớm ở epoch 29/60 (tốt nhất epoch 14), 65 phút
- [ ] Chốt mục tiêu chỉ số ở trên (sau khi có số đầu tiên)
- [x] Đánh giá baseline: model COCO chưa fine-tune trên 30 ảnh chuẩn (notebook 02 + notebook 03 BƯỚC 3)
- [x] So sánh imgsz 640 / 960 / 1280 cho YOLO26s (bảng dưới)
- [x] Train lại YOLO26s đủ 60 epoch (`yolo26s_1280_e60`, 133 phút) – 2026-11-28: **không tốt hơn** lần 1, xem nhận xét lần 2
- [x] So sánh s / m: `yolo26m_1280_e60` (dừng ở epoch 31, tốt nhất epoch 16, 133 phút) – 2026-11-29: hơn s không đáng kể, chậm 2.6 lần → giữ s
- [x] Fine-tune ứng viên tốt nhất → `model/yolo26s_1280.pt`
- [ ] Đánh giá trên test, phân tích lỗi theo lớp / kích thước xe / nhóm video
- [x] Lưu trọng số vào `model/` + ghi cấu hình train (`model/yolo26s_1280.pt` + `.json`, trên Drive)
- [ ] Đạt mốc **M2**

## So sánh ứng viên

Chấm trên 30 ảnh nhãn chuẩn (cùng hàm chỉ số với notebook 02, mAP không tính bicycle). P/R/F1/Recall đo ở conf 0.35. FPS: PyTorch trên T4, gồm cả tiền/hậu xử lý, đo trên video 848×480.

| Model | imgsz | mAP50 | mAP50-95 | F1_max | P | R | Recall xe nhỏ | Recall xe lớn | FPS (T4) |
|---|---|---|---|---|---|---|---|---|---|
| yolo26s COCO (chưa fine-tune) | 1280 | 0.575 | 0.421 | 0.698 | 0.946 | 0.457 | 0.258 | 0.721 | – |
| **yolo26s_1280 fine-tune** (lần 1) | 1280 | 0.721 | 0.487 | 0.771 | 0.907 | **0.668** | **0.596** | 0.662 | 42.7 |
| ↳ cùng model | 960 | 0.700 | – | 0.766 | – | – | 0.570 | – | 68.9 |
| ↳ cùng model | 640 | 0.621 | – | 0.703 | – | – | 0.464 | – | 83.1 |
| yolo26s_1280_e60 fine-tune (lần 2, đủ 60 epoch) | 1280 | 0.690 | 0.454 | 0.775 | 0.879 | 0.672 | 0.611 | 0.654 | 39.6 |
| ↳ cùng model | 960 | 0.687 | – | 0.765 | – | – | 0.591 | – | 64.8 |
| ↳ cùng model | 640 | 0.611 | – | 0.712 | – | – | 0.523 | – | 82.3 |
| yolo26m COCO (chưa fine-tune) | 1280 | 0.777 | 0.629 | 0.773 | 0.962 | 0.540 | 0.349 | 0.831 | – |
| yolo26m_1280_e60 fine-tune | 1280 | 0.761 | 0.487 | 0.788 | 0.910 | 0.688 | 0.615 | 0.676 | 16.1 |
| ↳ cùng model | 960 | 0.708 | – | 0.788 | – | – | 0.604 | – | 28.2 |
| ↳ cùng model | 640 | 0.609 | – | 0.734 | – | – | 0.521 | – | 58.1 |
| yolo26x COCO (nb02, tham chiếu) | 1280 | 0.793 | 0.687 | 0.809 | 0.955 | 0.638 | 0.477 | 0.875 | ~7 |
| yolo26x_sahi (nb02, model gán nhãn) | – | 0.766 | 0.651 | 0.793 | 0.869 | 0.693 | 0.543 | 0.846 | ~2 |

AP50 theo lớp (car / motorcycle / bus / truck): lần 1 0.848 / 0.771 / 0.682 / 0.584 · lần 2 0.848 / 0.746 / 0.571 / 0.595 · yolo26m fine-tune 0.840 / 0.778 / 0.813 / 0.612 · yolo26s COCO gốc 0.808 / 0.668 / 0.228 / 0.598.

Theo từng video test (fine-tune, so với COCO gốc). Mỗi video chỉ 7–8 ảnh nên số chỉ để tham khảo:

| Video | Số box | mAP50 | R | R xe nhỏ |
|---|---|---|---|---|
| `1794669881572_…` (nhóm A, ban đêm) | 162 | 0.418 (0.384) | 0.309 (0.241) | 0.216 (0.157) |
| `1K79VO8VT_6FAK6C` (nhóm B) | 239 | 0.889 (0.794) | 0.770 (0.561) | 0.688 (0.397) |
| `IMG_0170` (nhóm C) | 459 | 0.768 (0.664) | 0.623 (0.429) | 0.567 (0.158) |
| `IMG_9470` (nhóm D) | 394 | 0.912 (0.833) | 0.807 (0.515) | 0.772 (0.275) |

Trên val (nhãn nháp, lạc quan hơn thực tế): mAP50 0.746, mAP50-95 0.575; motorcycle 0.883, car 0.850, bus 0.760, truck 0.652, bicycle 0.586.

**Nhận xét lần 1 (2026-11-28):**
- Fine-tune có tác dụng rõ: recall 0.46 → 0.67, recall xe nhỏ 0.26 → 0.60, mAP50 +0.15. Ở ngưỡng conf 0.35, F1 = 0.770, bằng model gán nhãn `yolo26x_sahi` (0.771) và hơn `yolo26x` (0.765), nhưng nhanh hơn ~6 lần.
- Còn kém `yolo26x` ở **độ khít của box** (mAP50-95 0.487 so với 0.687) và **xe lớn** (recall 0.66, còn thấp hơn bản COCO 0.72; truck AP 0.58).
- Train bị **dừng sớm quá**: val mAP dao động ±0.01 giữa các epoch nên tiêu chí "15 epoch không tốt lên" kích hoạt ở epoch 29, khi learning rate còn ~55% ban đầu và chưa tới 10 epoch cuối tắt mosaic. Val loss vẫn đang giảm. Giai đoạn LR thấp + tắt mosaic thường giúp box khít hơn → train lại đủ 60 epoch (~2.1 giờ).
- Video ban đêm (nhóm A) vẫn rất yếu (recall 0.31), nhưng nhóm A không dùng đo tốc độ. 3 video ban ngày recall 0.62–0.81.
- Tốc độ: imgsz 1280 đạt 42.7 FPS, đủ cho mục tiêu 25 FPS và còn dư cho tracker. imgsz 960 nhanh hơn 60% mà chỉ mất 0.02 mAP50 → phương án dự phòng. 640 mất quá nhiều xe nhỏ.
- GPU dùng 10.8 GB ở batch 8 → YOLO26m @1280 trên T4 phải giảm `batchSize = 4`.

**Nhận xét lần 2 – train đủ 60 epoch (2026-11-28):**
- Giả thuyết "dừng sớm quá" **sai**. Val mAP50 đi ngang từ epoch ~14 (best 0.750 so với 0.746), val cls_loss tăng lại từ epoch ~40, mAP giảm sau khi tắt mosaic ở epoch 51 → model bắt đầu học thuộc nhãn nháp.
- Trên 30 ảnh chuẩn: F1/recall gần như bằng lần 1 (F1_max 0.775 so với 0.771, R 0.672 so với 0.668, xe nhỏ 0.611 so với 0.596), nhưng precision giảm (0.879 so với 0.907) và mAP50 thấp hơn 0.03. Phần lớn chênh mAP50 đến từ lớp bus (0.682 → 0.571, chỉ 10 box nên rất nhiễu); car bằng nhau, motorcycle −0.025.
- Kết luận: cái trần hiện tại là **chất lượng nhãn nháp** (model học sát dần theo `yolo26x_sahi`: P 0.87, R 0.69), không phải số epoch. Giữ `kienNhan = 15` cho các lần train sau.
- mAP50-95 so với model notebook 02 bị lệch: 1080/1254 box nhãn chuẩn giữ nguyên toạ độ từ nhãn nháp gộp của chính các model đó → chúng được lợi ở ngưỡng IoU cao. Chỉ nên so mAP50-95 giữa các lần fine-tune với nhau.
- Chọn **`yolo26s_1280` (lần 1)** làm detector hiện tại: F1/recall ngang lần 2, precision cao hơn (ít box ma → ít track rác ở GĐ 3).

**Nhận xét YOLO26m (2026-11-29):**
- So với `yolo26s_1280` ở 1280: F1 0.784 so với 0.770 (+0.014), F1_max +0.017, recall +0.020, xe nhỏ +0.019, P bằng nhau (0.910). mAP50 +0.04 nhưng gần hết đến từ lớp bus 10 box (0.682 → 0.813); car và motorcycle gần như bằng nhau. mAP50-95 bằng nhau (0.487).
- Tốc độ PyTorch trên T4: 16.1 FPS @1280, 28.2 FPS @960 (s: 42.7 / 68.9) → chậm ~2.6 lần. @960 chỉ vừa đủ 25 FPS cho riêng detector, không còn dư cho tracker. m@960 (F1 0.788, xe nhỏ 0.604) chỉ hơn s@1280 chút ít mà chậm hơn 1.5 lần.
- Không đạt ngưỡng đã đặt trước (F1 +0.02 hoặc xe nhỏ +0.03, và ≥25 FPS còn dư cho tracker) → **giữ YOLO26s @1280**. Giữ `model/yolo26m_1280_e60.pt` làm phương án chính xác hơn nếu sau này xuất TensorRT FP16 hoặc chạy offline.
- m fine-tune gần chạm model gán nhãn `yolo26x_sahi` (F1_max 0.788 so với 0.793, R 0.688 so với 0.693) → thêm bằng chứng trần là nhãn nháp.
- Điểm yếu chung của cả s và m sau fine-tune: **xe lớn** (recall 0.66–0.68, bản COCO 0.72–0.83); ảnh xem tận mắt cho thấy xe buýt lớn ở gần bị bỏ sót. Nghi nhãn nháp SAHI cắt/thiếu box xe lớn → kiểm tra khi rà soát nhãn.

## Quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-11-27 | Nhãn nháp train/val: `yolo26x_sahi`, conf 0.25 (đã chạy) | Recall cao nhất (0.69, xe nhỏ 0.54); F1 ở ngưỡng gán nhãn ngang `yolo26x`. Sót xe là lỗi khó sửa hơn box thừa khi rà soát |
| 2026-11-27 | mAP trong notebook 02 bỏ lớp có < 10 box gốc | bicycle 1 box làm sai thứ hạng; xếp lại thì `yolo26x` đứng đầu mAP50 |
| 2026-11-27 | Ứng viên detector thời gian thực ưu tiên họ YOLO26 | YOLO26x tốt nhất về mAP50/F1 trên dữ liệu thật, nhanh hơn SAHI 3 lần |
| 2026-11-28 | imgsz chạy thật: 1280 (dự phòng 960) | 1280: 42.7 FPS, recall xe nhỏ 0.60; 960: 69 FPS, mất 0.02 mAP50; 640 mất 0.13 recall xe nhỏ |
| 2026-11-28 | ~~Lần train sau tắt dừng sớm (`kienNhan = 0`)~~ → đã thử, giữ lại `kienNhan = 15` | Train đủ 60 epoch không tốt hơn: val đi ngang từ epoch ~14 rồi học thuộc nhãn nháp; precision trên ảnh chuẩn giảm 0.03 |
| 2026-11-28 | Detector hiện tại: `model/yolo26s_1280.pt` (lần 1) @1280 | F1 0.77, recall 0.67 (xe nhỏ 0.60), P 0.91, 42.7 FPS T4; đủ để bắt đầu GĐ 3 tracking |
| 2026-11-29 | Không dùng YOLO26m, giữ YOLO26s | m chỉ +0.017 F1, +0.02 recall nhưng chậm 2.6 lần (16 FPS @1280, 28 FPS @960 trên T4) |
