# Giai đoạn 5 – Tối ưu thời gian thực & demo

**Trạng thái:** 🟨 đang làm: app chạy video **đủ 30 FPS** trên laptop GTX 1650, box ma giảm mạnh; model train lại có lớp person (notebook 06) **không đạt điều kiện thay**, giữ model cũ; còn xem app bằng mắt + camera thật · **Phụ thuộc:** GĐ 3 ✅, GĐ 4 🟨
**Code:** [`src/tracking_xe.py`](../src/tracking_xe.py), [`src/chay_speed_monitor.py`](../src/chay_speed_monitor.py), [`src/do_toc_do.py`](../src/do_toc_do.py), [`src/thu_tracker.py`](../src/thu_tracker.py), [`src/ve_vung_duong.py`](../src/ve_vung_duong.py) · **Notebook:** [`notebook-colab/06_train_lai_person.ipynb`](../notebook-colab/06_train_lai_person.ipynb)
Cập nhật lần cuối: 2026-12-02

## Mục tiêu (chốt khi bắt đầu)
- Ưu tiên **chạy mượt và đúng trên video file** (camera thật để sau): phát đúng tốc độ gốc (≥ FPS video, video test 30 fps) trên máy local
- Bớt **box ma** (vật trên vỉa hè, người đi bộ), **ID nhảy**, **box trễ / lệch khỏi xe** mà không làm mất xe đang chạy cần đo tốc độ

## Nguyên nhân (đo, 2026-12-02)

| Triệu chứng | Nguyên nhân đo được |
|---|---|
| Video giật / chậm | App dùng PyTorch FP32 @1280: **16.6 FPS** trên GTX 1650 (detect 49 ms) → video 30 fps phát bằng 55% tốc độ thật |
| Box ma | App không có vùng mặt đường (notebook 05 có), track hiện ngay từ frame thứ 2, tạo track từ box conf 0.25 → xe đỗ / người trên vỉa hè thành track, ghi 0 km/h |
| Box trễ | **Không phải do Kalman** khi đọc đủ frame: box Kalman lệch box detect trung bình 0.9% chiều cao xe, chỉ 0.2% box lệch > 10%. Trễ chỉ xảy ra khi bỏ frame (camera thật, máy chậm) → để phần camera |
| ID nhảy | Box ma / box conf thấp chen vào ghép cặp; mất ID khi xe bị che (app không có ghép track) |

## Đã làm

| Việc | Kết quả |
|---|---|
| Môi trường local `.venv` (Python 3.12, torch 2.14.1+cu126, ultralytics 8.4.224, TensorRT 11.5) | Lưu ý: cài ultralytics kéo torch về bản CPU, phải cài lại torch cu126 sau; `onnxruntime-gpu` phải cài lại `--force-reinstall --no-deps` |
| TensorRT FP16, ảnh **chữ nhật 736×1280** (`src/do_toc_do.py --xuat-engine yolo26s_1280.pt --kich-thuoc-anh 736x1280`) | Engine vuông 1280×1280 chỉ 38 ms (phí ~42% vào phần đệm đen) và chỉ 90.6% box khớp `.pt`. Bản chữ nhật: **26.8 ms**, **99.5%** box khớp (IoU ≥ 0.9, chênh conf trung vị 0.001) |
| Đọc + giải mã + **detect trước** ở luồng phụ (`VideoStreamBaoNguon`), luồng chính track / tính tốc độ / vẽ | Vòng lặp app 25.6 → 27.5 (chỉ đọc trước) → **35.4 FPS**. Kết quả giống hệt bản tuần tự (206 xe, cùng ID, cùng tốc độ) |
| Vùng mặt đường trong app: tự nạp `data/toc_do/he_so/<video>.json` (notebook 05) hoặc `data/toc_do/vung_duong/<video>.json` (`src/ve_vung_duong.py`), lọc **trước** tracker, nới 3% | Box trên vỉa hè không thành track |
| Xác nhận track: ≥ 3 frame **và** conf TB ≥ 0.35 mới hiện; tạo track mới từ conf ≥ 0.45 (cũ 0.25) | Xem bảng dò ngưỡng |
| Hiện box detect thật thay box Kalman | Không đổi kết quả khi đọc đủ frame (xem trên), giữ vì không tốn gì và đúng khi bỏ frame |
| `src/thu_tracker.py`: cache box detect (`data/tracking/det/yolo26s_736x1280/*.npz`), dò 18 cách lọc chỉ bằng CPU | Bảng dưới |
| Notebook 06 bản 1: thêm lớp **person** (mọi box person yolo26x, cả người lái), bỏ nhãn xe 2 bánh trùng người mà yolo26x không thấy xe | **Lỗi**, user thấy ở lưới xem tận mắt: 76/76 nhãn bị bỏ (ngưỡng 0.6/0.3) gần như toàn xe máy thật chụp thẳng mặt (box person yolo26x bao trọn xe, chiếc xe thì yolo26x bỏ sót → chỉnh IoU không tách được) + 27 830 box person gán cả người lái. Run `yolo26s_1280_person` bỏ |
| Notebook 06 bản 2: **không bỏ nhãn xe nào**; person chỉ thêm khi (1) không nằm trong box xe (nhãn gốc / xe 2 bánh yolo26x, phần chứa < 30%), (2) cao/rộng ≥ 2.2, (3) vùng chân (nửa dưới box kéo xuống 30%) không có xe 2 bánh → run `yolo26s_1280_nguoi_di_bo` | Đo trên dự đoán yolo26x đã lưu: (1) còn 6083 box, lẫn nhiều người lái (xe mà nhãn nháp + yolo26x đều sót); (2) cao/rộng < 1.9 gần như toàn người lái, ≥ 2.2 phần lớn người đứng → 1636 box nhưng vẫn ~15% người lái nhìn từ sau / ngang (nhãn chỉ bao phần xe); (3) bỏ thêm 224 (~3/4 là người lái) → **1412 box**, xem 40 mẫu ~95% người đứng / đi bộ. Chạy thử nguyên văn cell 5 local khớp số. Train trên Colab: 40 epoch (best epoch 25), 85 phút. **Không thay model**, xem mục "Model notebook 06" |

## Tốc độ (GTX 1650 4 GB, video `IMG_0170` 1920×1080, 200 frame)

| Model | Cỡ ảnh | Đọc (ms) | Detect (ms) | Tracker (ms) | FPS detect + track + đọc |
|---|---|---|---|---|---|
| yolo26s_1280.pt (PyTorch FP32, trước) | 1280 (736×1280) | 5.1 | 48.9 | 5.8 | 16.6 |
| yolo26s_1280.pt | 960 | 5.1 | 28.6 | 5.1 | 25.6 |
| TRT FP16 vuông | 1280×1280 | 4.8 | 38.0 | 5.2 | 20.7 |
| **TRT FP16** | **736×1280** | 4.6 | **26.8** | 5.8 | 26.6 |
| TRT FP16 | 544×960 | 4.6 | 15.6 | 4.8 | 39.5 |

Vòng lặp app (đọc → detect → track → tốc độ → vẽ, không tính giao diện Tk), engine 736×1280: **35.4 FPS** với đọc + detect ở luồng phụ. Lưu ý: PyTorch FP16 (`half=True`) trên GTX 1650 **chậm hơn** FP32 (152 ms) → chỉ dùng FP16 qua TensorRT.

## Dò ngưỡng lọc box ma (`src/thu_tracker.py`, 3 video đo tốc độ, 6.2 phút)

Chỉ số: **xe thật** = track ≥ 50% thời gian trong vùng mặt đường và đi được ≥ 1 lần chiều cao box; **track ma** = mọi track được hiện mà không phải xe thật. Không dùng conf để định nghĩa box ma (lần chạy đầu dùng conf → cách lọc theo conf tự thắng, đã bỏ).

| Cách | Xe thật (box / frame) | Track ma / phút | Ngoài đường / phút | Trong đường không đi / phút | ID mới giữa khung / phút | Mất giữa khung / phút | Track TB (s) |
|---|---|---|---|---|---|---|---|
| hien_tai (app trước GĐ 5) | 39.11 | 232.1 | 90.5 | 141.6 | 40.8 | 40.8 | 3.57 |
| box_that_xn3 (xác nhận 3 frame, conf TB 0.3) | 38.27 | 190.6 | 75.6 | 115.1 | 43.7 | 33.8 | 3.89 |
| + vùng đường (moi25_c30) | 38.27 | 162.0 | 46.9 | 115.1 | 33.5 | 26.1 | 3.96 |
| moi35_c30 | 38.13 | 129.4 | 38.9 | 90.5 | 33.5 | 23.3 | 4.35 |
| **moi45_c35 (chọn)** | 37.50 | **93.1** | 27.7 | 65.4 | 32.2 | 19.8 | 4.74 |
| moi55_c30 | 36.90 | 63.8 | 21.4 | 42.4 | 35.7 | 18.2 | 5.01 |

`moiXX` = `new_track_thresh` 0.XX, `cYY` = conf TB để hiện 0.YY; mọi cách `moi..` có xác nhận 3 frame + vùng đường. `track_high_thresh` 0.35 không khác 0.25. Xác nhận 5 frame làm "ID mới giữa khung" tăng giả (65 / phút, track hiện muộn nên điểm đầu đã vào giữa khung). "Xe thật" giảm 4% ở `moi45`: chưa xem là xe nào (đoán là xe nhỏ ở xa, conf < 0.45), nhưng số xe được đo tốc độ gần như không đổi (bảng dưới).

**Kiểm tra bằng đo tốc độ thật** (`evaluate.py` của speed-monitor qua app, cùng bộ hệ số notebook 05):

| Video | Cách | Bản ghi | < 5 km/h (box ma, vật đứng yên) | Xe chạy được đo | Không đủ mẫu | Trung vị xe máy / ô tô |
|---|---|---|---|---|---|---|
| IMG_9470 | cũ (PyTorch, không vùng) | 569 | 41 | 528 | 46 | 37.1 / 34.3 |
| | moi25_c30 | 551 | 22 | 529 | 25 | 36.9 / 34.2 |
| | moi35_c30 | 549 | 21 | 528 | 20 | 37.0 / 34.2 |
| | **moi45_c35** | 545 | **18** | **527** | **19** | 37.0 / 34.2 |
| | moi55_c30 | 539 | 15 | 524 | 13 | 37.0 / 34.2 |
| IMG_0170 | cũ | 234 | 27 | 207 | 44 | 42.4 / 31.2 |
| | moi25_c30 | 208 | 1 | 207 | 18 | 42.3 / 35.2 |
| | **moi45_c35** | 206 | **0** | **206** | **12** | 42.3 / 35.2 |
| | moi55_c30 | 207 | 1 | 206 | 9 | 42.3 / 35.3 |

**Nhận xét:**
- Xe đang chạy được đo gần như không đổi ở mọi mức (528 → 527), tốc độ trung vị không đổi → các lớp lọc chỉ bỏ rác.
- Bản ghi rác < 5 km/h giảm 41 → 18 và 27 → 0; xe "không đủ mẫu" (track đứt / ngắn) giảm 46 → 19 và 44 → 12.
- `moi55` bớt thêm box ma nhưng bắt đầu mất xe chạy (−4 trên `IMG_9470`) → chọn `moi45_c35`.
- Ô tô trung vị `IMG_0170` 31.2 → 35.2 km/h: bản cũ có ô tô đỗ ghi 0–5 km/h kéo trung vị xuống.
- Còn lại trên `IMG_9470`: 18 bản ghi < 5 km/h trong vùng mặt đường (xe dừng ở nút giao, xe đỗ sát lề) + box người đi bộ bị nhận là xe máy → notebook 06.

## Đỡ việc cho thuật toán tốc độ: lớp ổn định + nối track online (2026-12-02)

Đo trên box cache (2 video ngày, cấu hình `moi45_c35`): 5.4% / 7.5% số ID có lớp nhảy giữa các frame; 90 / 831 và 82 / 477 ID là mảnh có thể nối (mất giữa khung → ID mới ≤ 2 s, gần vị trí ngoại suy, cùng nhóm lớp); box rung nhỏ (điểm đáy lệch đường thẳng trung vị 1.1%, p90 2.8% chiều cao) → không làm mượt.

Thêm vào `src/tracking_xe.py` (khoá trong `tracker_chon.yaml`, đầu ra `capNhat` giữ nguyên dạng):
- `lop_on_dinh`: trả lớp nhiều nhất của ID tính đến frame đó.
- `noi_track`: lúc 1 ID mới vừa được xác nhận, tìm xe mất dấu 1–60 frame, cùng nhóm lớp (2 bánh / 4 bánh), chiều cao box 0.6–1.67 lần, điểm đáy cách vị trí ngoại suy (vận tốc 10 frame cuối) < `noi_sai_toi_da` × chiều cao box → trả ID cũ. Online, không trễ (khác `ghepTrack` notebook 04 phải đợi 2 s).

| `thu_tracker.py`, 3 video | ID mới giữa khung / phút | Mất giữa khung / phút | Track dài TB (s) | Xe thật box / frame | Track ma / phút | ID đổi lớp | Số lần nối |
|---|---|---|---|---|---|---|---|
| `moi45_c35` (trước) | 32.2 | 19.8 | 4.74 | 37.50 | 93.1 | 5.9% | 0 |
| + lớp ổn định | 32.2 | 19.8 | 4.74 | 37.50 | 93.1 | 0.9% | 0 |
| **+ nối 0.5 (chọn)** | 31.2 | 18.8 | 4.98 | 37.75 | 84.8 | 1.0% | 60 |
| + nối 0.7 | 30.9 | 17.5 | 5.07 | 37.76 | 78.1 | 1.0% | 109 |
| + nối 1.0 | 30.6 | 16.9 | 5.34 | 37.86 | 71.7 | 1.1% | 167 |
| + nối 1.5 | 30.6 | 16.3 | 5.63 | 37.97 | 65.0 | 0.9% | 247 |

Xem tận mắt 24 cặp được nối mỗi ngưỡng: 0.5 gần như đúng hết (xe khuất sau cột điện / cây cọ, xe sát mép, xe đỗ trên vỉa hè), 1–2 cặp không chắc ở chỗ 2 xe đi sát; 1.0 có 3–4 cặp nối nhầm xe bên cạnh khi đường đông (sai lệch > 0.6).

`evaluate.py` (số liệu tự dao động ±1 giữa các lần chạy do TensorRT + luồng đọc trước):

| Video | Cách | Bản ghi | < 5 km/h | Xe chạy được đo | Không đủ mẫu |
|---|---|---|---|---|---|
| IMG_9470 | tắt cả hai | 545 | 19 | 526 | 18 |
| | lớp ổn định | 545 | 19 | 526 | 18 |
| | **lớp + nối 0.5** | 542 | 17 | 525 | 16 |
| | lớp + nối 1.0 | 536 | 18 | **518** | 12 |
| IMG_0170 | tắt cả hai / lớp / lớp + nối 0.5 | 206 | 1 | 205 | 13 |
| | lớp + nối 1.0 | 206 | 1 | 205 | 11 |

→ Bật `lop_on_dinh` + `noi_track` ngưỡng 0.5 trong `tracker_chon.yaml`. Ngưỡng 1.0 mất 8 xe chạy (nối nhầm). Lợi ở mức vừa phải: bớt 2 xe không đủ mẫu + 3 bản ghi trùng trên `IMG_9470`, lớp không nhảy nữa (speed-monitor tra bề rộng xe theo lớp để tự tính độ cao camera).
`thu_tracker.py`: mọi cách cũ tự tắt 2 khoá này để bảng cũ vẫn so được (đã chạy lại `moi45_c35`: y hệt).

## Kiểm tra trên video chưa dùng để chỉnh ngưỡng (2026-12-02)

Video `1794669881572_..._8590852279057819076.mp4` (data/test): **ban đêm**, 848×480, 118 s, 2 lòng đường + nút giao phía xa, cây che góc trái. Camera này **có trong tập train** (2 video đêm cùng mã camera `8590852`, ~470 ảnh) nhưng clip này chưa dùng để chọn ngưỡng. Vùng mặt đường vẽ tay (`data/toc_do/vung_duong/<video>.json`, cả 2 lòng đường: 75% box conf ≥ 0.35 nằm trong).

| Chỉ số (`thu_tracker.py --video ...`) | 3 video ngày, `hien_tai` → `moi45_c35` | Video đêm, `hien_tai` → `moi45_c35` |
|---|---|---|
| Track ma / phút | 232 → 93 (**−60%**) | 92.9 → 77.2 (**−17%**) |
| Xe thật (box / frame) | 39.1 → 37.5 (−4%) | 6.69 → 6.36 (−5%) |
| ID mới giữa khung / phút | 41 → 32 | 54 → 51 |
| Mất giữa khung / phút | 41 → 20 | 42 → 41 |
| Track dài TB (s) | 3.6 → 4.7 | 1.9 → 1.9 |
| Không đủ mẫu (`evaluate.py`) | 19 / 527 và 12 / 206 xe | **41 / 182 xe** |

Xem tận mắt video có nhãn (`references/speed-monitor/logs/2026-12-02/speed_21-16-49.mp4`):
- **Sót xe máy bật đèn pha** đi về phía camera (lòng đường trái): đèn chói thành đốm trắng, không có box; vài đốm đèn bị nhận là `car`.
- **Box lồng / chồng** trên hàng ô tô đứng chờ đèn đỏ (lòng đường phải); xe đứng chờ ghi 0–7 km/h là đúng (xe dừng thật).
- Track ngắn (TB 1.9 s) → ID đổi liên tục, 18% xe không đủ mẫu để tính tốc độ (ban ngày 3.5–6%).

**Kết luận:** các lớp lọc GĐ 5 chỉnh trên video ngày **không khái quát tốt sang đêm** (track ma chỉ −17%); lỗi chính ban đêm nằm ở **detector** (sót xe đèn pha, box nhấp nháy), không ở tracker. Model `nguoi_di_bo` trên video đêm còn kém hơn (`moi45_c35`: track ma 87.8, ID mới 59 / phút). Muốn chạy đêm: sửa nhãn ảnh đêm (nhãn nháp yolo26x_sahi nhiều khả năng cũng sót xe đèn pha) rồi train lại; thêm ảnh đêm vào 30 ảnh chuẩn để đo được.

## Model notebook 06 (`yolo26s_1280_nguoi_di_bo`, 2026-12-02)

Engine `model/yolo26s_nguoi_di_bo_736x1280_fp16.engine` (local). Điều kiện thay: track ma / phút giảm ≥ 30% **và** recall / recall xe nhỏ không giảm quá 0.01.

**30 ảnh nhãn chuẩn** (5 lớp xe, conf 0.35):

| Model | mAP50 | mAP50-95 | P | R | F1 | R nhỏ | Box thừa / ảnh |
|---|---|---|---|---|---|---|---|
| `yolo26s_1280` (đang dùng) | **0.721** | **0.487** | **0.907** | 0.668 | 0.770 | 0.596 | **2.73** |
| `yolo26s_1280_nguoi_di_bo` | 0.705 | 0.457 | 0.887 | **0.697** | **0.781** | **0.621** | 3.53 |

**Track ma trên 3 video đo tốc độ** (`src/thu_tracker.py`, track ma / phút | xe thật box / frame):

| Cách lọc | Model cũ | Model mới | Đổi |
|---|---|---|---|
| `hien_tai` (không xác nhận, không vùng đường) | 232.1 \| 39.11 | 127.2 \| 37.88 | **−45%** |
| `box_that_xn3` (xác nhận 3 frame, không vùng) | 190.7 \| 38.27 | 116.7 \| 37.41 | −39% |
| **`moi45_c35` (đang dùng: vùng + xác nhận + `new_track_thresh` 0.45)** | 93.1 \| 37.50 | 90.9 \| 37.36 | **−2%** |
| `moi55_c30` | 63.8 \| 36.90 | 68.5 \| 37.02 | +7% |

**Đo tốc độ thật** (`evaluate.py`, `moi45_c35`):

| Video | Model | Bản ghi | < 5 km/h | Xe chạy được đo | Không đủ mẫu | Trung vị xe máy / ô tô |
|---|---|---|---|---|---|---|
| IMG_9470 | cũ | 545 | **18** | **527** | **19** | 37.0 / 34.2 |
| | mới | 542 | 20 | 522 | 27 | 36.9 / 34.3 |
| IMG_0170 | cũ | 206 | 0 | **206** | 12 | 42.3 / 35.2 |
| | mới | 203 | 0 | 203 | 12 | 42.3 / 32.5 |

**Kết luận: không thay model.**
- Model mới tự nó ra ít box ma hơn hẳn (−45% khi không lọc gì), nhưng các lớp lọc GĐ 5 (vùng mặt đường, xác nhận 3 frame, `new_track_thresh` 0.45) đã bỏ đúng phần đó → ở cấu hình đang dùng chỉ còn −2%, xa mức −30%.
- Đo tốc độ thật còn kém hơn một chút: mất 5 + 3 xe chạy, thêm 8 xe không đủ mẫu, thêm 2 bản ghi < 5 km/h. Box thừa / ảnh trên 30 ảnh chuẩn cũng tăng 2.73 → 3.53, P giảm 0.02.
- Recall tăng (R +0.03, R nhỏ +0.025) nhưng không bù được, vì app cần xe chạy được đo trọn, không cần thêm box.
- Bản ghi < 5 km/h còn lại trên `IMG_9470` chủ yếu là xe thật dừng ở nút giao / đỗ sát lề, không phải người đi bộ → lớp person không có gì để sửa ở đây.
- Còn giá trị khi **chưa có vùng mặt đường** (camera mới chưa vẽ vùng): track ma −39%. Giữ file `.pt` + engine để thử lại khi làm camera thật.

## Demo trên 9 video ngày trước khi bàn giao (2026-12-02)

`src/demo_tracking.py`: chạy đúng cấu hình bàn giao (engine 736×1280 + `tracker_chon.yaml` có lớp ổn định + nối 0.5) trên 9 video ngày **chưa dùng để chỉnh tracker** (nhưng có trong train / val của detector → không phải video lạ hoàn toàn). User vẽ vùng mặt đường cho từng video (`data/toc_do/vung_duong/<video>.json`). Ra: video có box + "ID lớp" + vệt 1.5 s + vùng (`demo/<video>.mp4`, 4.5 GB; bản nén để gửi ở `demo/gui/`, 161 MB, `ffmpeg -i <vào> -c:v libx264 -crf 28 -preset veryfast <ra>`), ảnh giữa video (`demo/anh/`), bảng `demo/tong_ket.csv`. Chạy thêm `--khong-vung` để so.

| Video | Dài (s) | Ảnh | FPS* | ID | Xe chạy | Xe chạy / phút | Track < 1 s | Đứng yên | Track xe chạy trung vị (s) | Nối |
|---|---|---|---|---|---|---|---|---|---|---|
| IMG_0169 | 181.1 | 1080p | 20.9 | 966 | 860 | 285 | 187 | 106 | 5.0 | 46 |
| IMG_0172 | 18.2 | 1080p | 20.4 | 151 | 123 | 405 | 19 | 28 | 4.1 | 3 |
| IMG_0173 | 10.5 | 1080p | 21.3 | 88 | 58 | 331 | 14 | 30 | 5.2 | 0 |
| IMG_9468 | 122.2 | 1080p | 27.9 | 784 | 697 | 342 | 65 | 87 | 6.1 | 18 |
| IMG_9471 | 120.2 | 1080p | 29.9 | 857 | 723 | 361 | 143 | 134 | 3.9 | 28 |
| IMG_9472 | 153.1 | 1080p | 28.9 | 958 | 828 | 325 | 121 | 130 | 5.5 | 38 |
| 1K79VO8I8 | 42.6 | 720p | 35.6 | 224 | 170 | 240 | 41 | 54 | 3.1 | 9 |
| 1K79VO8LS | 14.4 | 720p | 34.8 | 120 | 94 | 393 | 18 | 26 | 2.5 | 4 |
| 1K79VO8PD | 14.8 | 720p | 34.8 | 116 | 92 | 373 | 21 | 24 | 4.0 | 1 |
| **Tổng 11.3 phút** | | | | **4264** | **3645** | | **629 (15%)** | **619 (15%)** | | **147** |

\* FPS = detect + track **tuần tự** (không có luồng đọc trước như app; app đạt 35 FPS ở 1080p). Cùng code, lần chạy `--khong-vung` ra 27–30 FPS cho các video 1080p → con số dao động theo máy (GPU / đọc file Drive), không phải do vùng.
"Xe chạy" = ID đi được ≥ 1 chiều cao box; "đứng yên" = phần còn lại (xe đỗ, xe chờ đèn, box ma đứng yên).

**Có vùng so với không vùng:** ID 4297 → 4264 (−0.8%), đứng yên 637 → 619, xe chạy 3660 → 3645. Vùng gần như không đổi kết quả trên 9 video này vì (1) lớp xác nhận 3 frame + conf ≥ 0.35 + `new_track_thresh` 0.45 đã bỏ phần lớn box ma, (2) vùng vẽ rộng sát vỉa hè và còn nới thêm 3% chiều rộng ảnh. Vẫn giữ vùng: rẻ, và có ích hơn khi camera nhìn nhiều vỉa hè.

**Xem ảnh chụp giữa video:**
- Box bám xe, vệt đường đi mượt, màu theo ID không đổi trên đoạn xe chạy qua → không thấy ID nhảy giữa chừng ở xe gần / tầm trung.
- **Xe vừa vào từ mép dưới chưa có box** (bị cắt nửa + cần 3 frame để xác nhận) → điểm đầu của track ở mép dưới không có; phía tốc độ chỉ đo khi xe đã vào hẳn khung.
- **Xe đỗ trên vỉa hè sát mép vùng** vẫn có track (`IMG_0173` góc trái dưới, `1K79VO8I8` vỉa hè trái do vùng vẽ phủ vỉa hè) → thuộc nhóm "đứng yên", đúng giới hạn 1 của [06](06_giao_dien_tracking.md).
- Xe xa (cuối đường) box dày, chồng nhau, ID đổi nhiều → phần lớn trong 15% track < 1 s; đúng giới hạn 5.
- Lớp: ô tô van đôi khi ra `truck` (lớp ổn định giữ nguyên `truck` suốt ID) → nhầm car / truck là của detector, không phải nhảy lớp.

**Kết luận:** chạy ổn trên 9 video ngày khác góc quay, không lộ lỗi mới ngoài các giới hạn đã ghi ở [06](06_giao_dien_tracking.md) → đủ để bàn giao.

## Checklist
- [x] Đo nền FPS app local (16.6 FPS) – 2026-12-02
- [x] TensorRT FP16 736×1280 + kiểm tra giống `.pt` (99.5%) – 2026-12-02
- [x] Đọc + detect trước ở luồng phụ: 35.4 FPS, kết quả giống hệt – 2026-12-02
- [x] Vùng mặt đường, xác nhận track, box detect thật trong app – 2026-12-02
- [x] Dò ngưỡng + kiểm tra bằng đo tốc độ → `tracker_chon.yaml` (bản cũ: `tracker_chon_truoc_gd5.yaml`) – 2026-12-02
- [x] Viết notebook 06 + chạy thử BƯỚC 2 local – 2026-12-02
- [x] Sửa BƯỚC 2 notebook 06: không bỏ nhãn xe, person chỉ cho người đi bộ / đứng – 2026-12-02
- [x] Chạy notebook 06 trên Colab → `model/yolo26s_1280_nguoi_di_bo.pt` (40 epoch, 85 phút) – 2026-12-02
- [x] Local: xuất engine, `thu_tracker.py`, `evaluate.py` → track ma chỉ −2% ở cấu hình đang dùng → **không thay model** – 2026-12-02
- [x] Kiểm tra trên video chưa dùng để chỉnh (đêm): track ma chỉ −17%, 18% xe không đủ mẫu, sót xe đèn pha – 2026-12-02
- [x] Xuất video có nhãn 4 video (`references/speed-monitor/logs/2026-12-02/speed_21-*.mp4`) – 2026-12-02
- [ ] User xem 4 video có nhãn bằng mắt, ghi lỗi còn thấy
- [x] Chốt phạm vi chỉ ban ngày (không làm nhãn ảnh đêm) – 2026-12-02
- [x] Viết giao diện cho người làm thuật toán tốc độ: [06_giao_dien_tracking.md](06_giao_dien_tracking.md), chạy thử ví dụ OK – 2026-12-02
- [x] Lớp ổn định theo ID + nối track online ngưỡng 0.5 → bật trong `tracker_chon.yaml` – 2026-12-02
- [x] Demo 9 video ngày có vùng mặt đường do user vẽ (`src/demo_tracking.py`): không lộ lỗi mới → đủ bàn giao – 2026-12-02
- [x] Notebook 07 (detect + tracking video bất kỳ) + 08 (thêm tốc độ), chịu được model đổi: lớp xe theo tên, cỡ ảnh từ model, tự chuẩn hoá video HDR – 2026-12-02
- [ ] Camera thật: nguồn đọc luồng riêng lấy frame mới nhất + tracker hiểu thời gian khi bỏ frame (`--buoc 2/3` của `thu_tracker.py` để đo)
- [ ] Đạt mốc **M5**

## Cách chạy trên máy mới
1. `py -3.12 -m venv .venv` → `pip install ultralytics lap tabulate customtkinter` → cài lại `torch==2.14.1 torchvision --index-url https://download.pytorch.org/whl/cu126 --force-reinstall --no-deps` → `pip install tensorrt-cu12` (xuất engine tự cài thêm `nvidia-modelopt`, `onnxruntime-gpu`).
2. `.venv/Scripts/python src/do_toc_do.py --xuat-engine yolo26s_1280.pt --kich-thuoc-anh 736x1280` (~6 phút). Engine chỉ chạy trên đúng GPU + bản TensorRT đã xuất, không commit.
3. `.venv/Scripts/python src/chay_speed_monitor.py` (giao diện) hoặc thêm `--source <video> --true-speed <km/h> --preset <tên>`. Video mới chưa có vùng mặt đường: `src/ve_vung_duong.py <video>`.

## Quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-12-02 | Ưu tiên video file, camera thật để sau | User chốt |
| 2026-12-02 | TensorRT FP16 ảnh 736×1280, giữ YOLO26s | Ảnh vuông phí 42% GPU vào phần đệm và lệch kết quả `.pt`; 736×1280 nhanh 1.8 lần FP32, giống `.pt` 99.5% |
| 2026-12-02 | Detect ở luồng đọc trước (chỉ video file) | GPU detect frame sau trong lúc CPU xử lý frame trước → 35 FPS ≥ 30 fps video, không phải hạ xuống 960 |
| 2026-12-02 | `new_track_thresh` 0.45, xác nhận 3 frame, conf TB ≥ 0.35, vùng mặt đường trước tracker | Track ma −60%, xe chạy được đo −0.2 / −0.5%, tốc độ trung vị không đổi; 0.55 bắt đầu mất xe chạy |
| 2026-12-02 | Không tìm cách sửa "box trễ" thêm cho video | Đo được box Kalman chỉ lệch 0.9% chiều cao xe khi đọc đủ frame |
| 2026-12-02 | Thêm lớp person thay vì CVAT ảnh âm | Người đi bộ là loại box ma trong đường khó lọc nhất; nhãn person lấy tự động từ yolo26x, không tốn công gán tay |
| 2026-12-02 | Bật `lop_on_dinh` + `noi_track` (ngưỡng 0.5) | ID đổi lớp 5.9% → 0.9%, nối 60 mảnh gần như đúng hết, xe chạy được đo không giảm; ngưỡng 1.0 nối nhầm, mất 8 xe chạy |
| 2026-12-02 | Phạm vi: chỉ video ban ngày; giao detection + tracking cho người làm thuật toán tốc độ ([06_giao_dien_tracking.md](06_giao_dien_tracking.md)) | User chốt sau khi thấy video đêm yếu (lỗi ở detector, phải sửa nhãn ảnh đêm mới cải thiện được) |
| 2026-12-02 | Không thay model bằng `yolo26s_1280_nguoi_di_bo` | Ở cấu hình app đang dùng track ma chỉ −2% (cần −30%), đo tốc độ mất 8 xe chạy + thêm 8 xe không đủ mẫu; lợi chỉ rõ khi không có vùng mặt đường (−39%) |
| 2026-12-02 | Person = chỉ người đi bộ / đứng (ngoài box xe, cao/rộng ≥ 2.2, dưới chân không có xe 2 bánh); không bỏ nhãn xe nào | yolo26x hay sót xe máy chụp thẳng mặt → luật "thấy người, không thấy xe" xoá nhầm xe thật; người lái mang nhãn person chỉ trùng lên xe máy, không giúp tách người đi bộ |
