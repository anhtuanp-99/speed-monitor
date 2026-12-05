# Giai đoạn 3 – Chọn thuật toán Multi-Object Tracking

**Trạng thái:** ✅ xong (2026-12-01): **BoT-SORT tắt GMC, `track_buffer: 60` + lọc box lồng nhau + ghép track** (`data/tracking/tracker_chon.yaml`); chưa có số tuyệt đối IDF1/HOTA · **Phụ thuộc:** GĐ 2 (detector `model/yolo26s_1280.pt` @1280)
**Notebook:** [`notebook-colab/04_tracking.ipynb`](../notebook-colab/04_tracking.ipynb)
Cập nhật lần cuối: 2026-12-01

## Mục tiêu (chốt khi bắt đầu)
- Track không đứt khi xe đi qua vùng đo tốc độ; số lần đổi ID (IDSW) thấp
- Không làm giảm FPS tổng dưới mục tiêu thời gian thực (≥ 25 FPS detect + tracker trên T4)

## Cách đánh giá
Chưa có nhãn ID thật nên **không tính được IDF1 / MOTA / HOTA**. Notebook 04 dùng chỉ số gián tiếp, chỉ để xếp hạng tracker (cùng detector, cùng box detect cho mọi tracker):

| Chỉ số | Ý nghĩa | Tốt khi |
|---|---|---|
| `id_moi_giua_khung_phut` | xe đã to rõ (cao ≥ 5% ảnh, cách mép > 3%) mà có ID mới → track cũ đứt / đổi ID | thấp |
| `mat_giua_khung_phut` | track biến mất giữa khung dù xe còn to rõ → mất dấu | thấp |
| `tl_track_vun` | tỉ lệ ID sống < 0.5 s (mảnh vụn, box ma) | thấp |
| `box_moi_frame` | số xe được track mỗi frame, không đếm box trùng (chống tracker "lười") | cao |
| `box_trung_moi_frame` | box thừa mỗi frame (box nằm gọn trong box lớn cùng lớp, đáy gần trùng; hoặc IoU ≥ 0.7 với box khác lớp) | thấp |
| `rung_phan_tram` | sai phân bậc 2 của điểm đáy giữa box, % chiều cao box → nhiễu đưa thẳng vào tốc độ | thấp |
| `fps_tong` | 1000 / (ms detect + ms tracker), không tính đọc video | ≥ 25 |

Kèm theo: ảnh quỹ đạo các ID (bước 4) và video so sánh lưới 2×2 trong `data/tracking/video_so_sanh/` (bước 5) để xem tận mắt.

## Checklist
- [x] Chốt mục tiêu + cách đánh giá không cần nhãn ID – 2026-11-29
- [x] Viết notebook 04 + chạy thử local (YOLO26n, 2 clip 4 s, CPU) – 2026-11-29
- [x] Chạy notebook 04 trên Colab (ByteTrack, BoT-SORT, OC-SORT, FastTrack trên 4 video test) – 2026-11-29, runtime A100
- [x] Sửa cách tự chọn: chỉ tính video đo tốc độ + loại tracker "lười"; thêm `botsort_khong_gmc`, `botsort_khong_gmc_buf60` – 2026-11-29
- [x] Chạy lại notebook 04 (2 tracker mới + video so sánh 4 bản BoT-SORT/ByteTrack) – 2026-11-29
- [x] Chốt tracker theo chỉ số: `botsort_khong_gmc_buf60` → `data/tracking/tracker_chon.yaml` – 2026-11-29
- [x] Xem video so sánh lần 2 bằng mắt – 2026-11-30: không thấy ID nhảy sang xe khác, nhưng có **box ma / 2 box cho 1 xe** và **xe bị che xong ra ID mới**
- [x] Sửa notebook 04: lọc box lồng nhau (`botsort_khong_gmc_buf60_loc`), bước 2b ghép track đứt (`<tracker>_ghep`), chỉ số `box_trung_moi_frame` – 2026-11-30, chạy thử local OK
- [x] Chạy lại notebook 04 lần 3 trên Colab (T4) – 2026-12-01: tự chọn `botsort_khong_gmc_buf60_loc_ghep`
- [x] Cắt ảnh 16 điểm nối đáng ngờ – 2026-12-01: 4 lần nối nhầm ô tô → xe máy → `ghepTrack` chặn nối khác nhóm xe khi khe > 3 frame
- [x] Chạy lại notebook 04 trên Colab với luật nhóm xe – 2026-12-01: 4 lần nối nhầm đã tách riêng; chỉ số gần như không đổi (33.8 ID mới / phút, 1653 ID). Video so sánh **chưa xuất lại** (bước 5 bỏ qua vì file đã có) → khung `_loc_ghep` của `IMG_9470` và video đêm vẫn là bản trước khi sửa
- [x] Xem video so sánh lần 3 bằng mắt – 2026-12-01: vẫn còn box ma → đo ảnh hưởng lên bài toán tốc độ (mục "Box ma còn lại" bên dưới): nhỏ, xử lý ở GĐ 4 bằng ROI mặt đường
- [x] Tinh chỉnh tham số: tắt GMC, `track_buffer` 30 → 60
- [ ] (Nếu cần số tuyệt đối) gán nhãn ID cho 10–20 s video test trên CVAT để đo IDF1 / HOTA
- [ ] Đạt mốc **M3**

## So sánh tracker

**Lần 1 (2026-11-29)**, runtime **A100** (không phải T4: detect 21 ms/frame, tracker chạy CPU nên FPS phụ thuộc cả CPU của runtime). Chỉ số gộp trên 3 video đo tốc độ (`1K79VO8VT`, `IMG_0170`, `IMG_9470`, tổng 3.1 phút), trọng số theo thời lượng:

| Tracker | ID mới giữa khung / phút | Mất dấu / phút | Track vụn | Box / frame | Rung % | ms tracker | FPS tổng | Ghi chú |
|---|---|---|---|---|---|---|---|---|
| **botsort** | **96.3** | 104.6 | **0.25** | 56.7 | 1.09 | 27.1 | 21.2 | ít đứt ID nhất, track dài nhất; GMC tốn CPU ở 1080p |
| ocsort | 117.3 | 119.6 | 0.34 | 52.8 | 1.01 | 12.6 | 30.5 | track **ít xe nhất** (box/frame thấp) |
| bytetrack | 125.0 | 105.2 | 0.31 | 56.5 | 1.01 | 7.5 | 36.1 | |
| fasttrack | 126.9 | 98.2 | 0.28 | 57.5 | 1.03 | 8.9 | 34.3 | |

Riêng `IMG_9470` (2 phút, camera đứng yên 0.74 px/s): botsort 67.9 ID mới / phút, các tracker khác 92.7–111.0 (ít hơn 27–39%); track trung bình 2.7 s so với 2.0–2.4 s. Ảnh quỹ đạo 20 s đầu: botsort chỉ ~3 điểm đứt, bytetrack / fasttrack ~15.

Video đêm (nhóm A): mọi tracker gần như nhau (78–89 ID mới / phút), track ngắn (1.1–1.4 s) vì detector bắt kém ban đêm.

**Nhận xét lần 1:**
- Notebook tự chọn **ocsort** – **sai**: tính cả video đêm (không dùng đo tốc độ) và chênh giữa ocsort / fasttrack / bytetrack chỉ 2–3%, trong khi ocsort được lợi vì track ít xe nhất. Đã sửa: chỉ chọn trên video đo tốc độ + loại tracker có box/frame < 97% tracker nhiều nhất. `data/tracking/tracker_chon.yaml` đang ghi ocsort, sẽ ghi lại khi chạy lần 2.
- BoT-SORT giữ ID tốt nhất rõ rệt, nhưng chỉ 21 FPS vì GMC (bù rung camera, sparseOptFlow trên CPU) tốn ~20 ms/frame ở 1080p. Camera 3 video đo tốc độ gần như đứng yên (0.2–0.7 px/s) → nghi phần lợi đến từ bộ lọc Kalman XYWH của BoT-SORT chứ không phải GMC → lần 2 thử `gmc_method: none`.
- "Mất dấu giữa khung" ~100 / phút ở mọi tracker → chủ yếu do detector bỏ sót vài frame (xe bị che, xe nhỏ), không phải do tracker → thử `track_buffer: 60`.
- Độ rung điểm đáy ~1% chiều cao box / frame, các tracker như nhau → giai đoạn 4 vẫn cần làm mượt quỹ đạo trước khi tính tốc độ.

**Lần 2 (2026-11-29)**, cùng runtime A100, thêm 2 biến thể BoT-SORT. Gộp trên 3 video đo tốc độ:

| Tracker | ID mới giữa khung / phút | Mất dấu / phút | Track vụn | Track TB (s) | Box / frame | Rung % | ms tracker | FPS tổng |
|---|---|---|---|---|---|---|---|---|
| **botsort_khong_gmc_buf60** | **94.7** | 101.1 | **0.24** | **2.37** | 56.9 | 1.02 | 7.0 | **38.8** |
| botsort (có GMC) | 96.3 | 104.6 | 0.25 | 2.20 | 56.7 | 1.08 | 27.1 | 21.1 |
| botsort_khong_gmc | 98.2 | 105.2 | 0.25 | 2.20 | 56.8 | 1.02 | 7.1 | 38.6 |
| ocsort | 117.3 | 119.6 | 0.34 | 1.77 | 52.8 | 1.01 | 12.6 | 30.4 |
| bytetrack | 125.0 | 105.2 | 0.31 | 1.77 | 56.5 | 1.01 | 7.5 | 36.0 |
| fasttrack | 126.9 | 98.2 | 0.29 | 1.97 | 57.5 | 1.03 | 8.9 | 34.2 |

**Nhận xét lần 2:**
- Giả thuyết đúng: tắt GMC gần như không mất gì (98.2 so với 96.3 ID mới / phút), tracker từ 27 ms còn 7 ms / frame → FPS 21 → 39. BoT-SORT tốt hơn ByteTrack là nhờ bộ lọc Kalman XYWH (ước lượng thẳng chiều rộng–cao box), không phải nhờ bù rung camera.
- `track_buffer: 60` thêm một chút: ít ID mới nhất, track dài nhất (2.37 s), không tốn thêm thời gian.
- Rủi ro của buffer dài là nối nhầm sang xe khác sau khi mất dấu. Đã kiểm tra các lần nối lại sau khe > 30 frame: `IMG_9470` 49 lần, lệch so với vị trí dự đoán theo vận tốc cũ trung vị 0.28 chiều cao box, không lần nào > 1 box; `IMG_0170` 37 lần, trung vị 0.46, 5 lần > 1 box (đáng ngờ). → GĐ 4 nên cắt track ở chỗ nhảy vị trí bất thường trước khi tính tốc độ.
- Kiểm tra bằng mắt 5 lần nối đáng ngờ của `IMG_0170` (cắt ảnh trước / sau khe, 2026-11-30): **không thấy nối nhầm rõ ràng**. 2 lần (id 24) là ô tô đỏ bị cây che một phần nên box đổi hình dạng; 3 lần là xe ở rất xa đang rẽ ở nút giao phía sau (ngoài vùng đo tốc độ) nên vị trí lệch dự đoán đường thẳng. Các lần nối ở `IMG_9470` là xe máy đỗ trên vỉa hè.
- Tracker track cả **xe đỗ trên vỉa hè** và **xe ở nút giao xa** → GĐ 4 phải giới hạn vùng đo (ROI mặt đường) và bỏ xe gần như đứng yên.
- So với ByteTrack mặc định: ít hơn 24% ID mới giữa khung, track dài hơn 34%, nhanh tương đương.
- FPS đo trên A100 (detect 20 ms/frame ở 1080p, phần lớn là xử lý ảnh trên CPU). Trên T4 cần đo lại ở GĐ 5; ước tính vẫn > 25 FPS vì tracker chỉ 7 ms.

**Lần 3 (kế hoạch, 2026-11-30)** – sửa 2 lỗi thấy khi xem video lần 2:

| Lỗi | Nguyên nhân (đo trên track lần 2) | Cách sửa trong notebook 04 |
|---|---|---|
| Box ma / 2 box cho 1 xe | YOLO26 end-to-end **không có NMS** → box lồng nhau ~4–5 cặp / frame (~8% số box): xe máy có / không người lái, nửa ô tô đỗ sát camera, cabin trong xe tải, nhóm xe máy đỗ; vài cặp khác lớp IoU > 0.7 | `locBoxLongNhau` trước tracker: bỏ box nằm ≥ 85% trong box lớn hơn cùng lớp **và** đáy lệch < 25% chiều cao box lớn (để không xoá xe ở xa trông như nằm "trong" box xe gần); bỏ box điểm thấp hơn của cặp khác lớp IoU ≥ 0.7. Box giữ lại lấy conf cao nhất của cặp |
| Xe bị che xong ra ID mới | BoT-SORT ghép theo IoU với box Kalman dự đoán; bị che 20–30 frame (trung vị) thì box dự đoán của xe nhỏ lệch khỏi xe → IoU = 0 → ID mới dù track cũ còn trong buffer. ~100–130 cặp track / phút nối lại được theo vị trí dự đoán | Bước 2b `ghepTrack` (sau tracker): nối A → B nếu B bắt đầu ≤ 60 frame sau khi A mất, đầu B lệch vị trí dự đoán (vận tốc 10 frame cuối của A) < 0.6 chiều cao box A, tỉ lệ chiều cao 0.6–1.6; cặp lệch ít nhất ghép trước, mỗi track nối tối đa 1 lần ở đầu / 1 lần ở cuối. Chạy thời gian thực được nếu chấp nhận trễ 2 s |

Chạy thử local (model COCO 640 px, 2 clip 4 s – chỉ để kiểm tra code): `_ghep` giảm ID mới giữa khung 202 → 150 / phút, không có ID trùng trong cùng frame; `_loc` hết box trùng nhưng ít hơn ~4% box (mất vài xe máy xa conf 0.13–0.27, do trạng thái track thay đổi) → **cần xem trên Colab**: nếu `_loc` bị luật chống "lười" (box/frame < 97% max) loại thì xem video trước khi kết luận.

**Lần 3 (kết quả, 2026-12-01)**, runtime **T4** – chỉ chạy lại tracker `_loc` (bản CPU cũ trên Drive đã bị thay); các tracker khác dùng lại kết quả lần 2. Gộp trên 3 video đo tốc độ. Từ lần này "Box / frame" **không đếm box trùng** (box trùng tách riêng sang cột "Box trùng"):

| Tracker | ID mới giữa khung / phút | Mất dấu / phút | Track vụn | Track TB (s) | Box / frame | Box trùng / frame | ms tracker | FPS tổng |
|---|---|---|---|---|---|---|---|---|
| **botsort_khong_gmc_buf60_loc_ghep** | **33.8** | **31.6** | **0.18** | **4.10** | 52.50 | **0.009** | 7.0 | 31.9 |
| botsort_khong_gmc_buf60_loc | 43.0 | 42.1 | 0.20 | 3.40 | 52.50 | 0.009 | 6.9 | 32.0 |
| botsort_khong_gmc_buf60_ghep | 81.3 | 85.1 | 0.22 | 2.97 | 52.77 | 4.14 | 7.6 | 37.9 |
| botsort_khong_gmc_buf60 (lần 2) | 94.7 | 101.1 | 0.24 | 2.37 | 52.77 | 4.14 | 7.0 | 38.8 |
| bytetrack | 125.0 | 105.2 | 0.31 | 1.77 | 52.55 | 3.90 | 7.5 | 36.0 |

Riêng `IMG_9470`: 23.8 ID mới / phút (lần 2: 65.4, ByteTrack 108.5), track trung bình 5.0 s (lần 2: 2.9 s). Ảnh quỹ đạo 20 s đầu: 203 ID (≥ 10 frame) so với 246 của buf60 / 248 của ByteTrack, gần như không còn dấu đứt giữa khung.

**Nhận xét lần 3:**
- **Lọc box lồng nhau là thay đổi lớn nhất:** ID mới giữa khung giảm 55% (94.7 → 43.0). Mỗi box trùng sinh ra 1 track ngắn và làm tracker ghép lẫn giữa box ngoài / box trong, nên trước đây phần lớn "ID mới" là do box trùng chứ không phải do tracker. Box trùng còn 0.009 / frame (từ 4.1). Số xe thật được track chỉ giảm 0.5% (52.77 → 52.50) → không bị luật chống "lười" loại.
- **Ghép track** giảm thêm 21% (43.0 → 33.8), nối 4 + 76 + 126 cặp trên 3 video đo tốc độ; chỉ tốn 0.1 ms / frame.
- Kiểm tra các điểm nối của bản `_loc_ghep` (script so CSV `_loc` với `_ghep`): 251 lần nối, khe trung bình 15–25 frame, quãng nhảy trung vị 0.47 chiều cao box. 17 lần (7%) đổi lớp ở chỗ nối – tương đương tỉ lệ track bình thường có > 1 lớp (5–10%, detector nhấp nháy lớp xe máy / ô tô) nên chưa phải dấu hiệu nối nhầm. ~20 lần nối khe 1 frame nhưng nhảy ~0.5 chiều cao box và chiều cao đổi 30–40% (vd. `IMG_0170` id 1609 frame 1377, id 1443 frame 1108; `IMG_9470` id 2891 frame 2144) → nghi ngờ nhất, cần xem trong video.
- **FPS so giữa các lần không công bằng:** bản `_loc` đo trên **T4** (detect 22–26 ms / frame), các bản khác đo trên A100 lần 2 (detect 15–19 ms). Phần lọc box chỉ tốn ~0.1 ms. Đây là số đo T4 đầu tiên: **~32 FPS detect + tracker ở 1080p** → vẫn > 25 FPS.
- Track dài gấp ~1.7 lần (2.37 → 4.10 s) → GĐ 4 có nhiều điểm hơn để làm mượt / tính tốc độ mỗi xe.

**Cắt ảnh kiểm tra 16 điểm nối đáng ngờ nhất (2026-12-01)** – xếp theo nhảy nhanh + đổi chiều cao + đổi lớp, ảnh frame cuối của A / frame đầu của B:
- **11 lần đúng (cùng 1 xe):** xe máy bị ô tô / xe rác che rồi hiện lại; xe sau cây cọ; box ô tô đỗ lúc đầu chỉ bắt được một phần (lớp xe máy) rồi ra đủ box (lớp ô tô) – khe 1 frame; 2 xe máy đi sát nhau lúc đầu chung 1 box rồi tách.
- **2 lần không rõ, vô hại:** nhóm xe máy đỗ trên vỉa hè (ngoài vùng đo).
- **1 lần hợp lý:** xe máy chạy khuất sau cây cọ 57 frame, nhảy 7.2 chiều cao box nhưng đúng hướng đi.
- **4 lần nối nhầm**, đều ở `IMG_9470`: **ô tô ở xa → xe máy** (A lớp car h 28–38 px, B lớp motorcycle h 17–26 px, khe 16–54 frame, B bắt đầu đúng chỗ dự đoán của A vì đường đông xe). Tỉ lệ chiều cao 0.60–0.72 vẫn lọt ngưỡng 0.6.
- **Đã sửa `ghepTrack`:** chia lớp thành nhóm 2 bánh (bicycle, motorcycle) / 4 bánh (car, bus, truck); khác nhóm chỉ nối khi khe ≤ 3 frame (`kheKhacNhomToiDa`). Thử lại trên CSV lần 3: bỏ đúng 4 lần nối nhầm, thêm 2 lần nối cùng lớp (xe máy → xe máy, ô tô → ô tô); `IMG_9470` 126 → 124 lần nối, 2 video kia không đổi. `tracker_chon.yaml` ghi thêm `nhom_lop`, `khe_khac_nhom_toi_da`.

### Box ma còn lại – ảnh hưởng đến đo tốc độ (2026-12-01)

Cho tracks lần 3 đi qua đúng điều kiện chốt tốc độ của `references/speed-monitor` (vùng đo mặc định 8–40% chiều cao từ mép dưới, ≥ 8 mẫu và ≥ 0.5 s trong vùng đo), cộng 3 video đo tốc độ:

| Tracker | Track vào vùng đo | Không đủ mẫu (tự bị bỏ) | **Được chốt tốc độ** | Chốt nhưng đứng yên (→ 0 km/h) | Chốt, conf TB < 0.35 | Chốt, trùng xe khác (≥ 50% thời gian nằm ≥ 70% trong box khác) |
|---|---|---|---|---|---|---|
| bytetrack | 1282 | 267 | 1015 | 100 | 96 | **160 (16%)** |
| botsort_khong_gmc_buf60 | 1215 | 198 | 1017 | 94 | 99 | 164 (16%) |
| **buf60_loc_ghep** | 911 | 84 | **827** | 52 (6%) | 21 (2.5%) | **13 (1.6%)** |

Cắt ảnh 48 track nghi box ma của bản `_loc_ghep` (21 conf thấp + 13 trùng + 14 đứng yên lấy ngẫu nhiên; ảnh tạm, không lưu):
- **~80% nằm trên vỉa hè:** xe máy đỗ thành hàng, người đi bộ / bộ đội bị nhận là xe máy, túi rác, nắp cống tối màu, đồ trên biển báo xe buýt. Đứng yên hoặc đi bộ (< 5 km/h).
- **Trên mặt đường chỉ vài trường hợp:** box riêng thùng hàng của xe tải nhỏ (2 track: `IMG_0170` id 896, 1191), xe ba gác / xe kéo thùng, và xe máy đi sát ô tô (box đúng, chỉ bị đếm là "trùng" vì chồng lên box ô tô).

**Kết luận: box ma gần như không ảnh hưởng tốc độ của từng xe đang chạy**, vì:
1. box ma chủ yếu ngắn (< 0.5 s) → speed-monitor tự bỏ (cột "không đủ mẫu");
2. track xe thật không bị box ma "cướp" ID nữa (box trùng 0.009 / frame, ID mới giữa khung 33.8 / phút);
3. Theil-Sen chịu được vài frame box nhảy.

Ảnh hưởng còn lại nằm ở **thống kê chung**: ~6–8% bản ghi là vật đứng yên / người đi bộ trên vỉa hè → ghi 0–5 km/h, kéo tốc độ trung bình dòng xe xuống (~6% nếu dòng xe ~30 km/h) và đếm thừa xe. Cách xử lý ở GĐ 4, **không cần sửa tracking thêm**: vùng đo là **đa giác mặt đường** (thay băng ngang của speed-monitor) + không đưa bản ghi "dừng" vào thống kê dòng xe. → **Chốt xong GĐ 3.**

## Quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-11-29 | **Chọn BoT-SORT, `gmc_method: none`, `track_buffer: 60`** | Ít đứt ID nhất (94.7 / phút so với ByteTrack 125), track dài nhất, 7 ms / frame; GMC không giúp vì camera đứng yên mà tốn 20 ms / frame |
| 2026-12-01 | **Dừng sửa tracking, chốt GĐ 3** | Box ma còn lại ~80% trên vỉa hè, đứng yên / chậm; không làm sai tốc độ xe đang chạy, chỉ làm lệch thống kê → xử lý bằng ROI mặt đường ở GĐ 4 rẻ hơn sửa detector / tracker |
| 2026-12-01 | **Thêm lọc box lồng nhau trước tracker + ghép track sau tracker** (`botsort_khong_gmc_buf60_loc_ghep`) | ID mới giữa khung 94.7 → 33.8 / phút, track TB 2.4 → 4.1 s, mất 0.5% box; GĐ 4 phải làm lại đúng 2 bước này theo cờ trong `tracker_chon.yaml` |
| 2026-11-29 | Không bật ReID | YOLO26 end-to-end → ultralytics phải tải thêm model phân loại để lấy đặc trưng, chậm; xe máy nhìn từ trên cao rất giống nhau |
| 2026-11-29 | Chọn tracker chỉ trên video đo tốc độ, loại tracker "lười" | Lần 1 tự chọn ocsort do tính cả video đêm + ocsort track ít xe nhất |
| 2026-11-29 | Detect 1 lần / frame, mọi tracker dùng chung kết quả | So công bằng (khác nhau chỉ do tracker) và chỉ tốn 1 lượt detect thay vì 4 lượt nếu gọi `model.track` riêng từng tracker |
