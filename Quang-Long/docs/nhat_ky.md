# Nhật ký triển khai

Ghi mới nhất lên trên. Mỗi mục: ngày · việc đã làm · kết quả / vấn đề · việc tiếp theo.

## 2026-12-01
- **Colab:** sáng 2026-11-30 không xin được GPU (T4 / A100 hết, G4 lỗi – phía Google, không phải máy / mạng). Sau đó lấy được **T4**.
- **Đã làm:** chạy notebook 04 lần 3 trên T4 (chỉ chạy lại tracker `_loc`, các tracker khác dùng kết quả lần 2), tự chọn `botsort_khong_gmc_buf60_loc_ghep` → `data/tracking/tracker_chon.yaml`.
- **Kết quả** (3 video đo tốc độ): ID mới giữa khung 94.7 → 43.0 (lọc box) → **33.8 / phút** (thêm ghép track); track TB 2.4 → 4.1 s; box trùng 4.1 → 0.009 / frame; số xe track được chỉ giảm 0.5%. Đo trên T4: ~32 FPS detect + tracker ở 1080p.
- **Kiểm tra điểm nối:** 251 lần nối, trung vị nhảy 0.47 chiều cao box; ~20 lần khe 1 frame nhảy ~0.5 box + đổi chiều cao 30–40% là đáng ngờ nhất (ghi id / frame trong `03_multi_object_tracking.md`).
- **Cắt ảnh 16 điểm nối đáng ngờ nhất:** 11 đúng (xe bị che rồi hiện lại, box đổi hình), 3 không rõ / vô hại, **4 nối nhầm ô tô ở xa → xe máy** (`IMG_9470`, khe 16–54 frame). Sửa `ghepTrack`: khác nhóm xe (2 bánh / 4 bánh) chỉ nối khi khe ≤ 3 frame. Thử trên CSV lần 3: bỏ đúng 4 lần nhầm, không ảnh hưởng 2 video kia.
- **Chạy lại notebook 04 trên Colab** với luật mới: `IMG_9470` 124 lần nối, video đêm 40; kiểm tra CSV: 4 lần nối nhầm đã tách riêng. Chỉ số không đổi đáng kể (33.8 ID mới / phút). Video so sánh chưa xuất lại vì file cũ đã có.
- **Xem video lần 3:** vẫn còn box ma. Cho tracks đi qua đúng điều kiện chốt tốc độ của `references/speed-monitor` (≥ 8 mẫu, ≥ 0.5 s trong vùng đo): bản `_loc_ghep` có 827 xe được chốt, trong đó trùng xe khác 13 (1.6%, ByteTrack 16%), đứng yên 52 (6%), conf thấp 21. Cắt ảnh 48 track nghi ngờ: ~80% trên vỉa hè (xe đỗ, người đi bộ bị nhận là xe máy, túi rác, nắp cống).
- **Kết luận:** box ma không làm sai tốc độ xe đang chạy, chỉ làm lệch thống kê dòng xe (~6%) → xử lý ở GĐ 4 bằng ROI mặt đường. **Chốt GĐ 3.** Ghi danh sách việc cần làm khi ghép speed-monitor vào `04_uoc_luong_toc_do.md` (lưu ý tên lớp `motorcycle` ≠ `motorbike`).
- **Ghép tracking với speed-monitor (GĐ 4)**, không sửa code speed-monitor:
  - app local `src/chay_speed_monitor.py` + `src/tracking_xe.py`: thay `Detector` bằng YOLO26s + lọc box + BoT-SORT. Chạy thử CPU trên `1K79VO8VT`: 18 xe đo được, video nhãn đúng;
  - notebook 05: tracks CSV đã ghép → `SpeedEstimator`. Góc cúi tự tính từ điểm hội tụ quỹ đạo, H = trung vị phiếu mọi xe, vùng mặt đường vẽ tay, xuất video nhãn tốc độ và bộ hệ số dạng preset;
  - chép `speed_monitor/` lên Drive `code/` cho Colab.
- **Kết quả chạy thử local:** xe máy trung vị 28.6 / 24.9 / 26.5 km/h (3 video). Cùng hệ số camera thì ByteTrack đếm thừa 14–30% xe nhưng trung vị tốc độ chỉ lệch ≤ 0.4 km/h. Bỏ vùng mặt đường thì số xe < 5 km/h tăng 3–10 lần. Phiếu H từng xe 3.1–8.7 m → cần tốc độ thật để chỉnh k.
- **Chạy notebook 05 trên Colab:** số giống hệt bản local. Kết quả lưu ở `data/toc_do/` (CSV, video nhãn tốc độ 30 s, bộ hệ số preset). Xem thử frame video: đường chân trời và vùng mặt đường đúng; xe máy p5–p95 khoảng 9–43 km/h.
- **Độ cao camera:** mặt cầu vượt ~5.5 m + điện thoại cầm tay ~1.3 m → H = 6.8 m. H tự tính (4.0–5.2 m) thấp hơn 23–41%. Chạy thử local notebook 05 với H = 6.8 m: xe máy trung vị 37 / 42 / 40 km/h, p95 57–63 km/h. Hơi cao cho nội thành → chờ video tốc độ biết trước để chỉnh k.
- **Chốt nguồn tốc độ thật:** quay xe chạy tốc độ biết trước + log GPS. Cách quay ghi trong `04_uoc_luong_toc_do.md`.
- **Notebook 05 trên Colab lần 2 (H = 6.8 m):** bảng kết quả giống hệt bản local. Đã xuất video nhãn `__H6.8.mp4` và ghi đè preset `data/toc_do/he_so/*.json` (H 6.8, không tự tính H).
- **Tiếp theo:** xem video nhãn `__H6.8`; quay video tốc độ biết trước.

## 2026-12-02

- **Tốc độ chuẩn có sẵn trong nhóm C:** bạn của user chạy 40 km/h (theo đồng hồ xe), xe tay ga trắng, mũ xanh, áo be.
  - `IMG_0170` #22: đo được 44.7 km/h → cao hơn đồng hồ xe 12%.
  - `IMG_0173` #12: đo được 51.3 km/h nhưng góc cúi chưa tin được (video 10.5 s, chỉ 5 quỹ đạo thẳng). Tốc độ lệch ~13% cho mỗi 1° góc cúi.
  - Chạy tracking local CPU cho `IMG_0173` / `IMG_0169` (0.42–0.5 s/khung, `IMG_0169` mất 38 phút). Xếp hạng màu 527 xe máy trong `IMG_0169` chưa thấy xe bạn user.
- **User chỉ thêm 7 lượt** (`IMG_0169`, `IMG_0171`, `IMG_0172`, 4 video nhóm B). Mình chạy tracking local CPU cho 6 video và tìm được xe ở cả 9 lượt. Danh sách lượt ở `data/metadata/toc_do_chuan.csv` trên Drive.
- **Kết quả với cách tính hiện tại:** 7 lượt dùng được lệch −48% đến +36%. Cầu 1 hướng A đo cao (+12, +16%); cầu 2 / cầu 1 hướng B đo thấp. Bỏ lượt dừng đèn đỏ (`1K79VO8I8`) và `IMG_0172` (camera rung, track nhảy).
- **Nguyên nhân chính là chân trời / độ zoom:** góc cúi tự tính từ giao điểm quỹ đạo sai, và HFOV 65° có vẻ sai (một lượt cần ~41°, giống iPhone zoom 2x). Không có bộ số chung cho mọi video → cần hiệu chỉnh riêng từng cảnh.
- **Thử tự hiệu chỉnh** (user chọn trước khi đo đạc), kiểm tra chéo bỏ-1 trên 7 lượt với HFOV chung:
  - Chân trời từ giao điểm quỹ đạo (hiện tại): sai số TB 55%.
  - Từ tốc độ mọi xe ổn định: 23%.
  - Từ chiều cao box: **19%** (lớn nhất 51%), HFOV khớp 48–50°.
  - Các cách lệch nhau 50–100 px chân trời → chưa đủ chính xác.
- **Tạm dừng giai đoạn 4:** thiết kế thuật toán đo tốc độ do người khác phụ trách. Phần việc của user là tối ưu detection và tracking. Để lại cho người phụ trách tốc độ:
  - kết quả trong `04_uoc_luong_toc_do.md`;
  - danh sách 9 lượt tốc độ chuẩn `data/metadata/toc_do_chuan.csv`;
  - notebook 05 (H 6.8 m, chưa sửa cách hiệu chỉnh).
- **Tiếp theo:** quay lại tối ưu detection (GĐ 2) và tracking (GĐ 3).

## 2026-11-30
- **Đã làm:** xem video so sánh lần 2, thấy 2 lỗi: (a) box ma / 2 box cho 1 xe, (b) xe bị che xong ra ID mới. Phân tích lại track lần 2 để tìm nguyên nhân rồi sửa notebook 04.
- **Nguyên nhân:**
  - (a) YOLO26 end-to-end không có NMS nên ra box lồng nhau, ~4–5 cặp / frame (~8% số box): xe máy có / không người lái, nửa ô tô đỗ, cabin trong xe tải.
  - (b) BoT-SORT ghép theo IoU với box Kalman dự đoán; xe nhỏ bị che 20–30 frame thì box dự đoán lệch khỏi xe → ID mới. Có ~100–130 cặp track / phút nối lại được theo vị trí dự đoán.
- **Sửa notebook 04:**
  - thêm `botsort_khong_gmc_buf60_loc`: lọc box lồng nhau / trùng khác lớp trước tracker;
  - thêm bước 2b `ghepTrack`: nối track đứt theo vị trí dự đoán (khe ≤ 60 frame, lệch < 0.6 chiều cao box), ra kết quả `<tracker>_ghep`;
  - thêm chỉ số `box_trung_moi_frame`; `box_moi_frame` không đếm box trùng nữa (so công bằng với bản có lọc);
  - `tracker_chon.yaml` ghi thêm cờ `loc_box_long_nhau` / `ghep_track` cho GĐ 4.
- **Chạy thử local** (model COCO, 640 px, 2 clip 4 s; chỉ kiểm tra code chạy, số không có ý nghĩa): notebook chạy hết. Bản `_ghep` giảm ID mới giữa khung 202 → 150 / phút, không có ID trùng trong cùng frame. Bản `_loc` hết box trùng nhưng ít hơn ~4% box (mất vài xe máy xa conf thấp) → cần xem trên Colab.
- **Tiếp theo:** chạy notebook 04 trên Colab (chỉ chạy thêm tracker `_loc`, các tracker cũ dùng lại kết quả), xem video so sánh 4 bản.

## 2026-11-29 (khuya)
- **Đã làm:** chạy lại notebook 04 với 2 biến thể BoT-SORT tắt GMC.
- **Kết quả** (3 video đo tốc độ): `botsort_khong_gmc_buf60` 94.7 ID mới / phút, botsort có GMC 96.3, botsort tắt GMC 98.2, ByteTrack 125; tắt GMC: tracker 27 → 7 ms/frame, FPS 21 → 39 (A100). Kiểm tra các lần nối lại sau khe > 1 s: đa số khớp vị trí dự đoán, `IMG_0170` có 5/37 lần đáng ngờ.
- **Quyết định:** tracker = BoT-SORT, `gmc_method: none`, `track_buffer: 60` (`data/tracking/tracker_chon.yaml`).
- **Tiếp theo:** xem video so sánh để xác nhận bằng mắt → GĐ 4: điền calibration + notebook 05 tính tốc độ.

## 2026-11-29 (tối)
- **Đã làm:** chạy notebook 04 trên Colab (runtime A100): 4 tracker × 4 video test, xuất video so sánh.
- **Kết quả** (3 video đo tốc độ): BoT-SORT 96 ID mới giữa khung / phút, OC-SORT 117, ByteTrack 125, FastTrack 127; BoT-SORT track dài nhất, ít mảnh vụn nhất nhưng chỉ 21 FPS (GMC ~20 ms/frame CPU ở 1080p). Notebook tự chọn ocsort là sai (tính cả video đêm, ocsort track ít xe nhất).
- **Đã sửa notebook 04:** chọn chỉ trên video đo tốc độ + loại tracker lười; thêm `botsort_khong_gmc`, `botsort_khong_gmc_buf60`; tên video so sánh theo bộ tracker. Chạy thử local OK.
- **Tiếp theo:** chạy lại notebook 04 (chỉ chạy 2 tracker mới) → chốt tracker.

## 2026-11-29 (chiều)
- **Đã làm:** viết notebook 04 tracking: detect 1 lần / frame bằng `yolo26s_1280`, đưa cùng box cho ByteTrack, BoT-SORT, OC-SORT, FastTrack; lưu track từng tracker ra `data/tracking/tracks/<tracker>/<video>.csv`; chấm bằng chỉ số gián tiếp (ID mới giữa khung, mất dấu, track vụn, rung điểm đáy, FPS) vì chưa có nhãn ID; vẽ quỹ đạo; xuất video so sánh lưới 2×2; lưu `tracker_chon.yaml`. Chạy thử local OK.
- **Tiếp theo:** chạy notebook 04 trên Colab → xem video so sánh → chốt tracker.

## 2026-11-29
- **Đã làm:** fine-tune YOLO26m @1280 (batch 4, dừng sớm ở epoch 31, tốt nhất epoch 16, 133 phút) → `model/yolo26m_1280_e60.pt`.
- **Kết quả:** so với YOLO26s: F1 0.784 (s 0.770), recall 0.688 (0.668), xe nhỏ 0.615 (0.596); mAP50 0.761 (0.721) nhưng phần tăng chủ yếu ở lớp bus 10 box. Tốc độ 16.1 FPS @1280, 28.2 FPS @960 (s 42.7 / 68.9).
- **Quyết định:** giữ YOLO26s @1280 (`model/yolo26s_1280.pt`); notebook 03 trả cấu hình về yolo26s. Điểm yếu còn lại: xe lớn bị sót (recall ~0.67).
- **Tiếp theo:** GĐ 3 – notebook 04 tracking (ByteTrack vs BoT-SORT) trên video test.

## 2026-11-28 (khuya)
- **Đã làm:** train lại YOLO26s @1280 đủ 60 epoch (`yolo26s_1280_e60`, 133 phút); notebook 03 thêm dòng so với lần fine-tune trước.
- **Kết quả:** không tốt hơn lần 1. F1 0.775 (lần 1 0.771), recall xe nhỏ 0.611 (0.596), nhưng P 0.879 (0.907), mAP50 0.690 (0.721, chủ yếu do lớp bus 10 box). Val đi ngang từ epoch ~14, cuối train học thuộc nhãn nháp → giả thuyết "dừng sớm quá" sai; trả `kienNhan` về 15.
- **Quyết định:** dùng `model/yolo26s_1280.pt` (lần 1) làm detector hiện tại.
- **Tiếp theo:** bắt đầu GĐ 3 tracking với detector này; muốn tăng thêm độ chính xác thì cải thiện nhãn (rà soát / gộp nhiều model) hoặc thử YOLO26m.

## 2026-11-28 (tối)
- **Đã làm:** chạy notebook 03 trên Colab T4: fine-tune YOLO26s @1280, dừng sớm ở epoch 29/60 (tốt nhất epoch 14), 65 phút. Lưu `model/yolo26s_1280.pt`.
- **Kết quả** (30 ảnh nhãn chuẩn): mAP50 0.575 → 0.721, recall 0.46 → 0.67, recall xe nhỏ 0.26 → 0.60; F1 ở conf 0.35 bằng `yolo26x_sahi`. Còn kém `yolo26x` ở độ khít box (mAP50-95 0.49 so với 0.69) và xe lớn. FPS T4: 42.7 @1280, 68.9 @960, 83.1 @640. Video đêm vẫn yếu (recall 0.31).
- **Vấn đề:** dừng sớm quá – val mAP dao động nên patience 15 cắt khi LR còn cao, chưa tới 10 epoch tắt mosaic.
- **Tiếp theo:** train lại YOLO26s đủ 60 epoch (`kienNhan = 0`) → thử YOLO26m @1280 (batch 4) → chốt detector.

## 2026-11-28 (chiều)
- **Đã làm:**
  - Chạy lại notebook 01 bước 7: zip export đã có nhãn mới. Bước 8 lỗi `NameError: ketQuaChia` khi chạy riêng (biến tạo ở bước 4) → sửa: tự đọc lại `split.json`. `stats.csv` vẫn là số cũ, cần chạy lại bước 8.
  - Viết notebook 03 fine-tune YOLO26s @1280: chép dataset xuống ổ local, train lưu lên Drive (tự train tiếp nếu Colab ngắt), chấm điểm trên 30 ảnh chuẩn so với COCO gốc và các model notebook 02, điểm theo từng video, FPS + độ chính xác ở imgsz 640/960/1280, lưu `model/<tên>.pt` + `.json`. Chạy thử local OK.
  - Lỗi bắt được khi test: ultralytics 8.4 gọi `resume` trên lần train đã xong **không báo lỗi** mà lặng lẽ train mới → kiểm tra `epoch == -1` trong `last.pt` trước khi resume.
  - Chạy lại notebook 01 bước 8 (bản đã sửa): định dạng OK; train 65 664 box (+36% so với nhãn YOLO11x), val 11 307, test 8 865.
- **Tiếp theo:** chạy notebook 03 trên Colab (~2–3 giờ) → ghi kết quả.

## 2026-11-28
- **Đã làm:**
  - Đọc kết quả notebook 02 (chạy ngày 27): sửa 1415 box nháp thành 1254 box gốc cho 30 ảnh; train/val đã được gán lại bằng `yolo26x_sahi`, conf 0.25.
  - Phát hiện lỗi chỉ số: mAP tính cả lớp bicycle chỉ có 1 box, làm `yolo26x_sahi` lên đầu bảng sai. Sửa notebook (lớp < 10 box không tính vào mAP), tính lại trên dữ liệu Drive: `yolo26x` 0.793 > `yolo11x_sahi` 0.776 > `yolo26x_sahi` 0.766 > `rfdetr_large` 0.693 > `yolo11x` 0.665. Tắt log SAHI in lặp lại.
  - Quyết định giữ nhãn `yolo26x_sahi` đã gán (recall cao nhất, F1 ngang `yolo26x`).
- **Tiếp theo:** chạy lại notebook 01 bước 7–8 → rà soát nhãn test còn lại (279 ảnh) → GĐ 2b fine-tune.

## 2026-11-27
- **Đã làm:**
  - Chạy lần 1 notebook 02 trên Colab: chọn 30 ảnh benchmark, dừng ở bước nhập nhãn gốc như dự kiến.
  - Gán tay 30 ảnh từ đầu mất 2–3 giờ, quá lâu. Đổi notebook 02: chạy 5 model **trước**, gộp dự đoán kiểu bỏ phiếu (≥ 2 model đồng ý) thành nhãn nháp `benchmark_cvat_nhap.zip`, người làm chỉ cần sửa. Bước nhập nhãn có in thống kê số box đã sửa / giữ nguyên. Đã test local.
- **Tiếp theo:** chạy lại notebook 02 (khoảng 10 phút) → sửa `benchmark_cvat_nhap.zip` trên CVAT → `gt_yolo.zip` → chạy lại để có bảng so sánh.

## 2026-11-26 (tối)
- **Đã làm:**
  - Chạy notebook 01 trên Colab T4 với đủ 17 video: không lỗi; 2347 ảnh (train 1721 / val 317 / test 309), 64 785 box tự động.
  - Kiểm tra kết quả: video chuẩn hoá đều đạt chuẩn (30 fps, yuv420p, bt709); 11/17 video đoán là camera đứng yên; nhãn tự động sót xe nhỏ ở xa và nhiều xe ban đêm.
  - Đối chiếu đủ 17 video trên Drive (trùng dung lượng), chuyển `data/` local vào Thùng rác.
  - Viết notebook 02 so sánh 5 model gán nhãn (YOLO11x, YOLO26x, mỗi loại có/không SAHI, RF-DETR Large) trên 30 ảnh test gán nhãn tay. Thêm chỉ số F1_max để so sánh công bằng giữa các model có conf khác kiểu. Đã test local.
- **Tiếp theo:** gán nhãn tay 30 ảnh benchmark trên CVAT → chạy notebook 02 → chọn model gán nhãn.

## 2026-11-26
- **Đã làm:**
  - Khảo sát 17 video trong `data/` (4 nhóm nguồn, ~22.7 phút; có video VFR, video iPhone HDR HLG 10-bit).
  - Viết notebook `notebook-colab/01_data_preparation.ipynb`: chuẩn hoá video, kiểm tra camera, chia tập theo video, tách ảnh, auto-label YOLO11x, xuất zip CVAT, thống kê, mẫu calibration.
  - Sửa `.gitignore` (lỗi `!*.inbpy`, mẫu `*` chặn thư mục con) → theo dõi code/notebook/metadata nhỏ, bỏ qua video/ảnh.
  - Viết lại notebook theo quy ước code của dự án: chỉ cell code, tên biến camelCase Việt–Anh, comment nêu chức năng + lưu ý.
  - Tạo bộ tài liệu theo dõi tiến độ trong `docs/`.
- **Kết quả:** chạy thử toàn bộ notebook local trên 6 video ngắn – tất cả bước OK; sửa 3 lỗi (mất 3 s cuối video test, nguồn full range, tham số `half` deprecated).
- **Tiếp theo:** upload lên Drive, chạy notebook trên Colab với đủ 17 video, rà soát nhãn tập test.
- **GĐ 5 – chạy mượt + bớt box ma trên video** (user chốt ưu tiên video, được train lại trên Colab):
  - Đo nền app local (GTX 1650): PyTorch FP32 @1280 chỉ 16.6 FPS → video 30 fps phát 55% tốc độ thật.
  - TensorRT FP16: engine vuông 1280×1280 chỉ 38 ms và khớp `.pt` 90.6%; xuất ảnh **chữ nhật 736×1280** → 26.8 ms, khớp 99.5%.
  - Đọc + detect ở luồng phụ, luồng chính track / tốc độ / vẽ → vòng lặp app **35.4 FPS**, kết quả giống hệt bản tuần tự.
  - App có vùng mặt đường (tự nạp từ preset notebook 05), xác nhận track 3 frame + conf TB 0.35, `new_track_thresh` 0.45, hiện box detect thật.
  - Đo: box Kalman chỉ lệch 0.9% chiều cao xe khi đọc đủ frame → "box trễ" trên video không do Kalman.
  - `src/thu_tracker.py` dò 18 cách trên box đã cache; kiểm tra bằng `evaluate.py`: bản ghi < 5 km/h 41 → 18 (`IMG_9470`), 27 → 0 (`IMG_0170`); không đủ mẫu 46 → 19, 44 → 12; xe chạy được đo 528 → 527, 207 → 206; trung vị tốc độ không đổi. Ghi `tracker_chon.yaml` (bản cũ `tracker_chon_truoc_gd5.yaml`).
  - Viết notebook 06 (thêm lớp person từ yolo26x COCO, bỏ nhãn xe 2 bánh trùng người đi bộ), chạy thử BƯỚC 2 local trên 20 ảnh OK.
  - Chạy notebook 06 trên Colab: lưới xem tận mắt toàn người đang lái xe máy. Đo lại trên dự đoán yolo26x đã lưu: nhãn bị bỏ gần như toàn xe máy thật chụp thẳng mặt (yolo26x thấy người, sót xe), và 27 830 box person gán cả người lái. Sửa BƯỚC 2: không bỏ nhãn xe; person chỉ thêm khi ngoài mọi box xe, cao/rộng ≥ 2.2 (người đứng) và dưới chân không có xe 2 bánh → 1412 box, xem mẫu ~95% người đứng / đi bộ. Đổi tên run thành `yolo26s_1280_nguoi_di_bo` (run `yolo26s_1280_person` train trên nhãn lỗi, bỏ).
  - User train xong `yolo26s_1280_nguoi_di_bo` (40 epoch). 30 ảnh chuẩn: R 0.668 → 0.697, F1 0.770 → 0.781 nhưng mAP50-95 0.487 → 0.457, box thừa / ảnh 2.73 → 3.53. Xuất engine (sửa `do_toc_do.py`: tên engine cũ chỉ lấy "yolo26s" → model mới sẽ ghi đè engine đang dùng). Track ma: −45% khi không lọc gì nhưng chỉ −2% ở cấu hình app (`moi45_c35`); `evaluate.py`: IMG_9470 xe chạy 527 → 522, không đủ mẫu 19 → 27, < 5 km/h 18 → 20. → **Không thay model**.
  - Kiểm tra trên video chưa dùng để chỉnh (`1794669881572_...`, ban đêm 848×480, camera có trong tập train): user vẽ vùng mặt đường 2 lòng đường; `thu_tracker.py` thêm `--video` + đọc vùng vẽ tay. Track ma `hien_tai` → `moi45_c35` chỉ 92.9 → 77.2 (−17%, ban ngày −60%), xe thật −5%, track dài TB 1.9 s, `evaluate.py` 41 / 182 xe không đủ mẫu. Xem video có nhãn: sót xe máy bật đèn pha, box lồng trên hàng ô tô chờ đèn. → Lỗi đêm nằm ở detector. Xuất video có nhãn cho 4 video.
  - User chốt **chỉ ban ngày**. Viết `docs/06_giao_dien_tracking.md` (đầu vào, đầu ra `capNhat`, bảo đảm, 9 giới hạn phía tốc độ cần xử lý), chạy thử đoạn ví dụ trong tài liệu trên 150 frame `IMG_0170`: OK.
  - Đỡ việc cho phía tốc độ: đo trên box cache thấy 5–7.5% ID đổi lớp, 11–17% ID là mảnh nối được, box rung nhỏ (1.1%). Thêm `lop_on_dinh` + `noi_track` (nối online lúc ID mới được xác nhận, không trễ) vào `tracking_xe.py`. Xem tận mắt cặp được nối: ngưỡng 0.5 gần như đúng hết, 1.0 nối nhầm xe bên cạnh. `evaluate.py` IMG_9470: nối 0.5 → không đủ mẫu 18 → 16, < 5 km/h 19 → 17, xe chạy 526 → 525; nối 1.0 mất 8 xe chạy. Bật 0.5 trong `tracker_chon.yaml`, sửa `docs/06`.
  - Demo trước bàn giao: user vẽ vùng mặt đường cho 9 video ngày (chưa dùng chỉnh tracker); `src/demo_tracking.py` xuất video có box / ID / vệt + bảng. 11.3 phút: 4264 ID, 3645 xe chạy, 15% track < 1 s, 15% đứng yên (xe đỗ / chờ đèn), 147 lần nối. Bỏ vùng chỉ thêm 0.8% ID (lớp xác nhận đã bỏ phần lớn box ma). Xem ảnh: box bám, vệt mượt; xe vừa vào mép dưới chưa có box, xe đỗ sát mép vùng có track đứng yên, van đôi khi ra `truck` → đều nằm trong giới hạn đã ghi ở `docs/06`.
  - Notebook 07 (detect + tracking video bất kỳ) + 08 (thêm tốc độ speed-monitor), code chung `src/chay_video.py`. Để đổi model không làm hỏng: `tracking_xe.py` nhận lớp xe + nhóm 2 / 4 bánh theo **tên lớp** (trước theo số thứ tự, model đổi thứ tự lớp là nối nhầm / track cả lớp lạ), cỡ ảnh đọc từ `train_args` của model; chọn model: chỉ định → mặc định → `.pt` mới nhất → COCO gốc, engine chỉ dùng khi mới hơn `.pt`. Kiểm tra lại `thu_tracker.py moi45_c35_noi05`: số y hệt (60 lần nối, 31.2 ID mới / phút). Chạy thử local: video thường, `.MOV` HDR 10-bit (tự chuẩn hoá), model có lớp person (bỏ person), yolo26m không có engine, tên model sai; 08: dùng lại tracks, bộ hệ số có sẵn (`IMG_0170`), tự tính hệ số (`IMG_9471`: góc cúi 11.9° từ 46 quỹ đạo, H 6.0 m, xe máy trung vị 30.7 km/h). Chép `tracking_xe.py` + `chay_video.py` lên Drive `code/` cho Colab.
- **Tiếp theo:** user xem video demo (`demo/gui/`) + 4 video có nhãn; gửi `docs/06` + video demo cho người làm thuật toán tốc độ; camera thật (nếu cần).
