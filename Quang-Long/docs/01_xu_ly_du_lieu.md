# Giai đoạn 1 – Xử lý dữ liệu & chia tập train / val / test

**Trạng thái:** 🟨 đang làm (đã chạy Colab, chờ rà soát nhãn) · **Notebook:** [`notebook-colab/01_data_preparation.ipynb`](../notebook-colab/01_data_preparation.ipynb)
**Dữ liệu:** chỉ còn trên Google Drive `MyDrive/Object-Detection-Vehicle-Trajectory/data` (bản local đã xoá)
Cập nhật lần cuối: 2026-11-26

## Checklist

### Viết code
- [x] Đọc thông tin video (ffprobe) → `metadata/videos.csv`
- [x] Chuẩn hoá video: 30fps cố định, HDR→SDR, full range→TV range, H.264
- [x] Đo camera đứng yên / rung (ORB + affine RANSAC) + ảnh preview
- [x] Chia tập theo video, phân tầng theo nhóm nguồn, giữ cố định bằng `split.json`
- [x] Tách ảnh 2 fps (train/val), 1 fps (test) + bỏ ảnh trùng
- [x] Gán nhãn tự động YOLO11x (5 lớp xe)
- [x] Xuất zip YOLO 1.1 cho CVAT + hàm nhập lại nhãn đã sửa
- [x] Kiểm tra định dạng nhãn, thống kê, `dataset.yaml`
- [x] File mẫu hiệu chỉnh pixel→mét
- [x] Chạy thử toàn bộ notebook local trên 6 video ngắn (2.9 phút) – OK

### Chạy thật & rà soát (người làm: …)
- [x] Upload video lên Google Drive (`MyDrive/Object-Detection-Vehicle-Trajectory/data`) – 2026-11-26
- [x] Chạy notebook trên Colab (T4) với đủ 17 video – 2026-11-26, không lỗi
- [x] Xoá `data/` ở máy local (đã đối chiếu đủ 17 video trên Drive, chuyển vào Thùng rác)
- [ ] Xem preview, xác nhận cột `usable_for_speed` trong `metadata/scenes.csv` (đặc biệt `IMG_0171`, `IMG_0172`, nhóm A)
- [x] Sửa nhãn nháp 30 ảnh benchmark + chạy notebook 02 để chọn model gán nhãn (xem [02_object_detection.md](02_object_detection.md)) – 2026-11-27; 30 ảnh test đã có nhãn gốc, train/val gán lại bằng `yolo26x_sahi`
- [x] Chạy lại bước 7 (zip export theo nhãn mới) – 2026-11-28
- [x] Chạy lại bước 8 (thống kê) – 2026-11-28, định dạng OK (bảng "Nhãn hiện tại" bên dưới)
- [ ] Rà soát nhãn tập **test** (279 ảnh còn lại) trên CVAT → `nhapNhanDaSua(...)`
- [ ] Rà soát nhãn train/val (ít nhất lấy mẫu ~20%, sửa lỗi hệ thống)
- [ ] Chạy lại bước 8, ghi số liệu thống kê vào bảng dưới
- [ ] Điền `metadata/calibration/*.json` cho video dùng đo tốc độ
- [ ] Đạt mốc **M1 – Dataset sẵn sàng**

## Dữ liệu đầu vào (17 video, ~22.7 phút)

| Nhóm | Video | Độ phân giải | Thời lượng | Đặc điểm |
|---|---|---|---|---|
| A_480p | `1794652158869_…`, `1794669579644_…`, `1794669881572_…`, `1794670618220_…` | 848×480 H.264 | 4 × ~2 phút (491 s) | Một số file fps không đều (VFR) |
| B_720p | `1K79VO8I8`, `1K79VO8LS`, `1K79VO8PD`, `1K79VO8VT` | 1280×720 H.264 | 43 + 14 + 15 + 7 s (78 s) | Full range `yuvj420p` |
| C_iphone_01xx | `IMG_0169` … `IMG_0173` | 1920×1080 HEVC | 181 + 61 + 5 + 18 + 11 s (276 s) | HDR HLG 10-bit, quay từ cầu vượt |
| D_iphone_94xx | `IMG_9468`, `IMG_9470`, `IMG_9471`, `IMG_9472` | 1920×1080 HEVC | 4 × ~2–2.5 phút (517 s) | HDR HLG 10-bit, 29.97 fps |

## Quyết định đã chốt

| Quyết định | Lý do |
|---|---|
| Chuẩn hoá mọi video về **30 fps cố định** | Tốc độ = quãng đường / (Δframe / fps); video VFR làm sai thời gian |
| Tonemap HDR → SDR bt709 | Không chuyển thì ảnh bạc màu, OpenCV đọc HEVC 10-bit hay lỗi |
| Chia tập **theo video**, không theo frame | Frame liền nhau gần giống hệt → rò rỉ dữ liệu, điểm ảo |
| Test ≈ 20% thời lượng mỗi nhóm, ưu tiên video camera đứng yên | Test vừa đại diện mọi nguồn vừa dùng được để đánh giá tốc độ |
| Val = 15% cuối mỗi video train, bỏ 3 s ranh giới | Khác thời điểm → khác xe, không trùng train |
| Auto-label YOLO11x COCO + rà soát tay | Nhanh hơn gán nhãn từ đầu; COCO đã có đủ lớp xe |
| 5 lớp: bicycle, car, motorcycle, bus, truck | Theo lớp COCO có sẵn; xem lại sau khi có thống kê |
| Chạy trên Colab qua VS Code, dữ liệu qua Drive | Máy local chỉ có GTX 1650 4GB |

## Nhãn hiện tại (2026-11-28): train/val nhãn nháp `yolo26x_sahi` conf 0.25; test = YOLO11x + 30 ảnh nhãn chuẩn

| Tập | Số ảnh | Ảnh rỗng | Số box | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|---|---|
| train | 1721 | 0 | 65 664 | 188 | 25 164 | 35 253 | 1 291 | 3 768 |
| val | 317 | 0 | 11 307 | 77 | 4 088 | 6 097 | 285 | 760 |
| test | 309 | 0 | 8 865 | 18 | 3 213 | 5 323 | 18 | 293 |

So với nhãn YOLO11x cũ, train có thêm **+36% box** (48 343 → 65 664), phần lớn là xe nhỏ ở xa. bicycle tăng từ 65 lên 188, bus từ 787 lên 1 291. Test vẫn là nhãn YOLO11x cũ, trừ 30 ảnh benchmark.

## Kết quả chạy Colab lần 1 (2026-11-26, nhãn tự động YOLO11x – CHƯA rà soát)

| Tập | Số video | Số ảnh | Ảnh rỗng | Số box | bicycle | car | motorcycle | bus | truck |
|---|---|---|---|---|---|---|---|---|---|
| train | 13 | 1721 | 0 | 48 343 | 65 | 18 874 | 26 969 | 787 | 1 648 |
| val | (15% cuối của 13 video train) | 317 | 0 | 8 029 | 30 | 2 995 | 4 530 | 164 | 310 |
| test | 4 | 309 | 0 | 8 413 | 17 | 3 104 | 4 991 | 13 | 288 |

Trung bình ~28 xe/ảnh. Bước lọc ảnh trùng chỉ bỏ 1 ảnh, vì đường luôn đông xe.

**Video test** (`metadata/split.json`) – tỉ lệ thời lượng test theo nhóm:

| Nhóm | Video test | Test % | Dùng đo tốc độ |
|---|---|---|---|
| A_480p | `1794669881572_…` (ban đêm) | 24.1% | Không |
| B_720p | `1K79VO8VT_6FAK6C` (6.6 s, 7 ảnh) | 8.5% | Có |
| C_iphone_01xx | `IMG_0170` | 21.9% | Có |
| D_iphone_94xx | `IMG_9470` | 23.4% | Có |

**Video dùng được để đo tốc độ** (tự động, chờ xác nhận): 11/17 – cả nhóm B (4), cả nhóm D (4), `IMG_0169`, `IMG_0170`, `IMG_0173`. Không dùng được: cả nhóm A (2.0–3.3 px/s, quay đêm, có video đổi góc quay), `IMG_0171` (2.37 px/s, thấy rõ camera lia), `IMG_0172` (1.57 px/s, sát ngưỡng → cần xem lại). Đã có 12 file mẫu calibration.

**Thời gian chạy trên T4:** chuẩn hoá video ~22 phút (video HDR 1080p chậm hơn thời gian thực ~1.4 lần), tách ảnh ~3 phút, gán nhãn YOLO11x ~8.4 phút (~0.2 s/ảnh).

**Nhận xét khi xem ảnh nhãn tự động:** sót nhiều xe máy nhỏ ở xa và nhiều xe trong cảnh ban đêm (đèn pha chói); có box gán `bicycle` cho xe máy → cần so sánh model (notebook 02) và rà soát.

## Lỗi đã gặp & cách sửa

| Ngày | Lỗi | Cách sửa |
|---|---|---|
| 2026-11-26 | Video test bị mất 3 s cuối (khoảng bỏ train/val áp cả cho test) | Chỉ áp khoảng bỏ cho video train |
| 2026-11-26 | Nguồn 720p `yuvj420p` vẫn giữ full range sau chuẩn hoá | Thêm `scale=out_range=tv` + `-color_range tv` |
| 2026-11-26 | Tham số `half` của Ultralytics bị deprecated | Bỏ tham số |
| 2026-11-28 | Bước 8 lỗi `NameError: ketQuaChia` khi chỉ chạy bước 7–8 | Bước 8 tự đọc `split.json` nếu chưa có biến |

## Lưu ý khi chạy
- Chuẩn hoá video HDR 1080p mất vài phút mỗi video; bị ngắt thì chạy lại từ đầu, bước đã xong tự bỏ qua.
- Muốn chia lại tập: `chiaLaiTap = True` **và** xoá ảnh/nhãn cũ trong `train/ val/ test/`.
- Nhãn đã có không bị ghi đè (`ghiDeNhan = False`) → an toàn khi chạy lại sau khi đã sửa nhãn.
- Ngưỡng camera đứng yên (1.5 px/s) chỉ là ước lượng: 2 video cầu vượt khi test cho 1.3 và 2.3 px/s → phải xem preview.
