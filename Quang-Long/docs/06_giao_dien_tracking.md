# Giao diện Detection + Tracking cho thuật toán tính tốc độ

**Dành cho:** người phụ trách thuật toán tính tốc độ (GĐ 4). Phần này mô tả cái mình giao: đầu vào, đầu ra, những gì được bảo đảm và những giới hạn phía tốc độ phải tự xử lý.
**Phạm vi đã chốt (2026-12-02):** video **ban ngày**, **video file** (đọc đủ mọi frame). Ban đêm và camera thật chưa hỗ trợ (xem Giới hạn).
**Code:** [`src/tracking_xe.py`](../src/tracking_xe.py) (lớp `BoTrackXe`) · Ví dụ ghép thật: [`src/chay_speed_monitor.py`](../src/chay_speed_monitor.py) (app `references/speed-monitor`)
Cập nhật lần cuối: 2026-12-02

## Cần có

| Thứ | Ở đâu | Ghi chú |
|---|---|---|
| Python 3.12 + ultralytics, torch CUDA, tensorrt | `.venv` theo [05 – Cách chạy trên máy mới](05_toi_uu_thoi_gian_thuc.md) | |
| Model | `model/yolo26s_736x1280_fp16.engine` (local) hoặc Drive `model/yolo26s_1280.pt` | Engine chỉ chạy trên GPU + bản TensorRT đã xuất ra nó; máy khác: `src/do_toc_do.py --xuat-engine yolo26s_1280.pt --kich-thuoc-anh 736x1280`. `.pt` chạy mọi máy nhưng chậm hơn (16.6 FPS so với 35 FPS trên GTX 1650) |
| Cài đặt tracker | Drive `data/tracking/tracker_chon.yaml` | BoT-SORT + các lớp lọc GĐ 5; không cần sửa |
| Vùng mặt đường của góc quay | Drive `data/toc_do/vung_duong/<video>.json` (vẽ bằng `src/ve_vung_duong.py`) hoặc `data/toc_do/he_so/<video>.json` (notebook 05) | Đa giác theo % ảnh → dùng cho mọi độ phân giải của cùng góc quay. Không có → chạy cả khung, box ma trên vỉa hè sẽ thành track |

## Cách dùng

```python
import sys, cv2
sys.path.insert(0, "src")
from tracking_xe import BoTrackXe, docVungDuong

duAn = "G:/My Drive/Object-Detection-Vehicle-Trajectory"
boTrack = BoTrackXe("model/yolo26s_736x1280_fp16.engine", duAn + "/data/tracking/tracker_chon.yaml",
                    vungDuong=docVungDuong(duAn + "/data/toc_do/he_so/IMG_0170.json"))
video = cv2.VideoCapture(duAn + "/data/test/videos/IMG_0170.mp4")
fps = video.get(cv2.CAP_PROP_FPS)
soFrame = 0
while True:
    docDuoc, frame = video.read()
    if not docDuoc:
        break
    thoiDiem = soFrame / fps                          # giây, tính theo số frame (không theo đồng hồ máy)
    for x1, y1, x2, y2, idXe, conf, tenLop in boTrack.capNhat(frame):
        xDay, yDay = (x1 + x2) / 2, y2                # điểm bánh xe chạm đường -> đưa vào tính tốc độ
        ...
    soFrame += 1
# đổi sang video khác: boTrack.datVungDuong(vungMoi) ; boTrack.reset()  (ID đếm lại từ 1)
```

**Không muốn viết code:** 2 notebook chạy trên Colab hoặc máy local, điền tên video rồi chạy từ trên xuống:
- [`notebook-colab/07_chay_tracking_video.ipynb`](../notebook-colab/07_chay_tracking_video.ipynb): detect + tracking → `data/chay_video/<video>__<model>/` gồm `tracks.csv` (frame, id, x1, y1, x2, y2, conf, lop, ten_lop), video có box / ID / vệt, thống kê.
- [`notebook-colab/08_chay_tracking_toc_do.ipynb`](../notebook-colab/08_chay_tracking_toc_do.ipynb): như trên + tốc độ bằng thuật toán speed-monitor (dùng lại `tracks.csv` của 07 nếu cùng model / tracker / vùng) → `toc_do.csv`, video nhãn tốc độ, biểu đồ, `he_so.json`.
- Model đổi không phải sửa notebook: lớp xe nhận theo **tên lớp** (thêm lớp person, đổi thứ tự lớp, model COCO 80 lớp vẫn chỉ track xe), cỡ ảnh đọc từ model, tên model sai thì dùng model mặc định (`modelMacDinh` trong [`src/chay_video.py`](../src/chay_video.py)); video iPhone HDR / 10-bit tự chuẩn hoá như notebook 01. Colab đọc `tracking_xe.py` + `chay_video.py` ở Drive `code/` → sửa `src/` thì chép lại.

- `capNhat(frame)` nhận 1 frame BGR (như `cv2.VideoCapture.read()`), mọi độ phân giải, trả **list các xe đang được theo dõi ở frame đó**: `(x1, y1, x2, y2, id, conf, tên lớp)`.
- Toạ độ: **pixel của frame gốc** (không phải ảnh thu nhỏ), `(x1, y1)` góc trên trái, `(x2, y2)` góc dưới phải.
- Tên lớp: `bicycle`, `car`, `motorcycle`, `bus`, `truck` (tên của model). Chỉ lớp có tên xe (`tenXe2Banh` / `tenXe4Banh` trong `tracking_xe.py`) được track; `person` và lớp khác bị bỏ trước tracker.
- `id`: số nguyên, giữ nguyên cho 1 xe suốt lúc còn theo dõi được. Xe mất dấu ≤ 2 s (bị cột / cây / xe khác che) rồi hiện lại: nếu khớp hướng chạy thì **vẫn trả ID cũ** (`noi_track`); mất > 2 s thì ID đó không dùng lại. ID không liên tục (có thể nhảy cóc, có thể ≥ 1 000 000 trong trường hợp hiếm).
- Lớp: là **lớp xuất hiện nhiều nhất của ID tính đến frame đó** (`lop_on_dinh`), không nhảy car ↔ truck giữa các frame.
- Muốn tách detect sang luồng khác cho nhanh (cách app làm để đạt 35 FPS): `detTho = boTrack.detectTho(frame)` ở luồng phụ, rồi `boTrack.capNhat(frame, detTho)` ở luồng chính.

## Bảo đảm (đo trên 3 video ban ngày, 2026-12-02)

| Mục | Giá trị | Nguồn |
|---|---|---|
| Tốc độ | 35 FPS cả đọc + detect + track trên GTX 1650 (engine, detect ở luồng phụ); tracker ~6 ms / frame | [05](05_toi_uu_thoi_gian_thuc.md) |
| Box | Là **box detect của chính frame đó**, không phải box dự đoán Kalman → không đi chậm sau xe | `box_detect_that: True` |
| Chỉ hiện xe đã xác nhận | Track phải khớp ≥ 3 frame **và** conf trung bình ≥ 0.35; chỉ tạo track mới từ box conf ≥ 0.45; box ngoài vùng mặt đường bị bỏ trước tracker | `tracker_chon.yaml` |
| Xe đang chạy được đo trọn | 525 / 541 và 205 / 218 xe (97% và 94%), phần còn lại "không đủ mẫu" | `evaluate.py`, [05](05_toi_uu_thoi_gian_thuc.md) |
| Rác < 5 km/h | 17 / 542 và 1 / 206 bản ghi (chủ yếu xe dừng thật) | như trên |
| ID đứt / đổi | ~31 ID mới giữa khung / phút, track dài TB 5.0 s; ID đổi lớp 0.9% | `thu_tracker.py`, `moi45_c35_noi05` |
| Box rung | Điểm đáy lệch khỏi đường thẳng (cửa sổ 0.5 s): trung vị 1.1%, p90 2.8% chiều cao box | đo 2026-12-02 |

**Demo trên 9 video ngày khác** (chưa dùng để chỉnh tracker, 11.3 phút, có vùng mặt đường): 4264 ID, 3645 xe chạy, 15% track < 1 s, 15% ID đứng yên, 147 lần nối; không lộ lỗi mới ngoài các giới hạn dưới đây. Chi tiết + cách xem lại: [05 – Demo](05_toi_uu_thoi_gian_thuc.md), chạy `src/demo_tracking.py`.

## Giới hạn – phía tính tốc độ cần xử lý

1. **Xe dừng thật vẫn có track** (chờ đèn đỏ, đỗ sát lề trong vùng mặt đường) → tốc độ ≈ 0. Không phải lỗi detect; cần luật riêng (bỏ bản ghi đi được < 1 chiều dài xe, hoặc ghi nhận là xe dừng).
2. **Track vẫn có thể đứt: 1 xe ra 2 ID nối tiếp** (3–6% xe không đủ mẫu ở ban ngày). Phía tracking đã nối online các mảnh chắc chắn (ngưỡng chặt 0.5 để không nối nhầm xe bên cạnh); phần còn lại là chỗ không chắc → phía tốc độ không cần nối thêm, chỉ cần bỏ track quá ngắn.
3. **Box rung rất nhẹ** (trung vị 1.1% chiều cao box, không làm mượt để không trễ) → khớp đường (vd Theil-Sen như speed-monitor) trên nhiều điểm là đủ, không lấy hiệu 2 frame liền nhau.
4. **Lớp đã ổn định theo ID**, nhưng vài frame đầu của 1 ID lớp còn có thể đổi 1 lần (lúc chưa đủ số đếm) → nếu cần lớp chắc chắn thì lấy lớp ở frame cuối của ID.
5. **Xe nhỏ ở xa hay bị sót / nhấp nháy** (recall xe nhỏ 0.60 trên 30 ảnh chuẩn) → chỉ đo trong vùng gần camera.
6. **Thời gian = số frame / FPS, phải đưa đủ mọi frame.** Tracker không biết thời gian thật; bỏ frame thì xe "nhảy" xa hơn dự đoán → ID đứt nhiều hơn (chưa đo kỹ).
7. **Mỗi góc quay mới cần vùng mặt đường** (`src/ve_vung_duong.py`, vẽ cả các lòng đường cần đo). Thiếu vùng → box ma trên vỉa hè thành track.
8. **Không dùng cho ban đêm:** video đêm chưa dùng để chỉnh ngưỡng: track ma chỉ −17% (ngày −60%), 18% xe không đủ mẫu, sót xe máy bật đèn pha ([05](05_toi_uu_thoi_gian_thuc.md)).
9. **Chưa hỗ trợ camera thật (RTSP / webcam):** đọc frame mới nhất sẽ bỏ frame khi máy chậm (xem mục 6).

## Liên hệ thay đổi
Đổi model hoặc `tracker_chon.yaml` thì đo lại bằng `src/thu_tracker.py` (track ma / xe thật) và `evaluate.py` (xe được đo, không đủ mẫu) trước khi giao bản mới; ghi kết quả vào [05](05_toi_uu_thoi_gian_thuc.md).
