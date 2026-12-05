# Giai đoạn 4 – Hiệu chỉnh pixel→mét & ước lượng tốc độ

**Trạng thái:** 🟨 đang làm: đã ghép tracking với thuật toán tốc độ của speed-monitor (notebook 05 + app local); **chưa có tốc độ thật để chỉnh hệ số k** · **Phụ thuộc:** GĐ 3 ✅
**Notebook:** [`notebook-colab/05_uoc_luong_toc_do.ipynb`](../notebook-colab/05_uoc_luong_toc_do.ipynb) · **App local:** [`src/chay_speed_monitor.py`](../src/chay_speed_monitor.py) + [`src/tracking_xe.py`](../src/tracking_xe.py)
Cập nhật lần cuối: 2026-12-01

## Mục tiêu (chốt khi bắt đầu)
- Sai số tốc độ trung bình ≤ … km/h so với tham chiếu
- Chỉ áp dụng cho video `usable_for_speed = True` (camera đứng yên)

## Cách tính tốc độ (thuật toán của speed-monitor, không đổi)

`references/speed-monitor` (repo `anhtuanp-99/speed-monitor`, không commit vào dự án này): camera lỗ kim ở độ cao H, cúi góc `pitch`, góc nhìn ngang HFOV → mỗi điểm đáy giữa box đổi sang vị trí (X, Z) trên mặt đường; tốc độ = độ dốc Theil-Sen của (X, Z) theo thời gian × H × k. Chỉ đo trong vùng đo (băng 8–40% chiều cao từ mép dưới), cần ≥ 8 mẫu và ≥ 0.5 s; < 2 km/h ghi 0, > 120 km/h bị loại. H tự tính từ bề rộng khung xe (xe máy 0.71 m, ô tô 1.74 m). Không cần đo điểm ngoài đường → **bỏ hướng homography 4 điểm** (`data/metadata/calibration/*.json` không dùng nữa).

## Checklist
- [x] Ghép: app speed-monitor chạy với detector + tracker của dự án (`src/chay_speed_monitor.py`, thay lớp `Detector`, không sửa code speed-monitor) – 2026-12-01, chạy thử CPU 198 frame OK
- [x] Ghép: notebook 05 đọc tracks CSV đã lọc box + ghép track, chạy `SpeedEstimator` của speed-monitor – 2026-12-01, chạy thử local CPU đủ 3 video
- [x] Đổi tên lớp `motorcycle` → `motorbike`, thêm bề rộng `bicycle` 0.6 m
- [x] Góc cúi tự tính từ điểm hội tụ quỹ đạo xe (thay kéo thanh trượt bằng mắt)
- [x] Vùng mặt đường (đa giác) cho 3 video đo tốc độ → bỏ box ma trên vỉa hè
- [x] Không tính xe < 5 km/h vào tốc độ dòng xe
- [x] Chạy notebook 05 trên Colab – 2026-12-01: số giống hệt bản chạy local; ra `data/toc_do/` (CSV tốc độ 3 cách chạy, `ket_qua_toc_do.csv`, 3 video nhãn tốc độ 30 s, 3 bộ hệ số preset)
- [x] Xem thử frame video nhãn tốc độ: đường chân trời tự tính đi qua chỗ mép đường hội tụ, viền vùng mặt đường bỏ đúng vỉa hè, xe đỗ sát lề ra 0 km/h (đã bị loại khỏi tốc độ dòng xe). Tốc độ xe máy p5–p95: `IMG_0170` 8.6–36.5 km/h (max 46.9), `IMG_9470` 9.7–43.3 km/h (max 53.9)
- [x] Độ cao camera: mặt cầu vượt ~5.5 m + điện thoại cầm tay ~1.3 m → **H = 6.8 m** cho cả 3 video (notebook 05 `doCaoMatCau`, `doCaoTayCam`) – 2026-12-01, chạy thử local; H tự tính vẫn in ra để so
- [x] Chạy lại notebook 05 trên Colab với H = 6.8 m – 2026-12-01, kết quả giống hệt local; video nhãn `data/toc_do/video/<video>__botsort_khong_gmc_buf60_loc_ghep__H6.8.mp4`, preset `data/toc_do/he_so/*.json` đã ghi H 6.8
- [ ] Xem hết video nhãn tốc độ bằng mắt (xe nào tốc độ vô lý?)
- [x] Chọn nguồn tốc độ thật: **quay xe chạy tốc độ biết trước** (cách quay ở mục dưới) – 2026-12-01
- [x] Dùng 9 lượt tốc độ chuẩn có sẵn trong dataset để đo sai số cách tính hiện tại – 2026-12-02: lệch −48% đến +36% (mục "Tốc độ chuẩn có sẵn")
- [ ] Hiệu chỉnh từng cảnh bằng khoảng cách đo thật trên mặt đường (homography) → kiểm tra lại bằng 7 lượt
- [ ] (Không còn bắt buộc) quay thêm video tốc độ biết trước + GPS
- [ ] Đạt mốc **M4**

## Ghép tracking với speed-monitor (2026-12-01)

| Việc | Làm thế nào |
|---|---|
| Detector + tracker | App: `DetectorXe` (src/chay_speed_monitor.py) gọi `BoTrackXe` (src/tracking_xe.py) = YOLO26s @1280 conf 0.1 → `locBoxLongNhau` → BoT-SORT theo `tracker_chon.yaml`; thay `speed_monitor.processor.Detector` lúc chạy. Notebook 05: "detector giả" đọc tracks CSV |
| Ghép track | Chỉ notebook 05 (đọc `<tracker>_ghep` CSV). App thời gian thực không có (cần đợi 2 s) |
| Ảnh 1080p | App không thu nhỏ về 960 như speed-monitor (`PROCESS_WIDTH`), vì detector train @1280 |
| Tên lớp | `motorcycle` → `motorbike`; thêm `bicycle` 0.6 m |
| Box ma trên vỉa hè | Notebook 05: chỉ lấy điểm đáy nằm trong đa giác mặt đường (`heSoVideo[...]["vung_duong"]`). App: chưa có |
| Góc cúi | Notebook 05: tự tính. Quỹ đạo xe chạy thẳng song song hội tụ ở 1 điểm trên đường chân trời → trung vị hàng giao điểm từng cặp quỹ đạo → `pitch = atan((cy − v0) / f)` |
| Độ cao H | Notebook 05: **6.8 m** = mặt cầu 5.5 m + tay cầm 1.3 m. H tự tính (trung vị phiếu của **mọi** xe trong video) chỉ để so; app chỉ giữ 60 xe gần nhất nên trên `IMG_9470` H trôi 4.5 → 6.9 m theo thời gian |
| Dùng lại hệ số trong app | Notebook 05 lưu `data/toc_do/he_so/<video>.json` đúng định dạng preset → chép vào `references/speed-monitor/presets/` |
| Code speed-monitor trên Colab | Chép thư mục `speed_monitor/` lên Drive `code/speed_monitor` (ghi nguồn + commit trong `code/NGUON_speed_monitor.txt`) |

## Kết quả với H = 6.8 m (notebook 05 trên Colab lần 2, 2026-12-01 – giống hệt bản chạy thử local CPU)

Cùng góc cúi tự tính, tracker đã chọn + vùng mặt đường. Tốc độ tỉ lệ thuận với H nên chỉ đổi theo tỉ lệ 6.8 / H tự tính.

| Video | H tự tính (m) | Tỉ lệ 6.8 / H tự tính | TB xe chạy | Xe máy: p5 / trung vị / p95 | Trung vị ô tô | Xe > 60 km/h |
|---|---|---|---|---|---|---|
| IMG_9470 | 5.21 | 1.31 | 36.1 | 13.5 / **37.0** / 56.5 | 34.3 | 11 / 541 |
| IMG_0170 | 4.00 | 1.70 | 40.3 | 15.9 / **42.4** / 62.9 | 35.2 | 19 / 210 |
| 1K79VO8VT | 4.50 | 1.51 | 39.9 | – / **40.0** / – | 36.6 | 0 / 19 |

**Nhận xét:**
- H tự tính từ bề rộng khung xe thấp hơn độ cao thật 23–41%. Lý do: khung xe máy gồm cả người lái và gương nên rộng hơn 0.71 m. Ba video lệch khác nhau nên **không dùng H tự tính được**.
- Với H = 6.8 m, xe máy trung vị 37–42 km/h, 5% nhanh nhất từ 57–63 km/h trở lên, nhanh nhất 80 km/h. Hơi cao cho đường nội thành (giới hạn xe máy thường 40–50 km/h). Có thể H = 6.8 m còn hơi cao, hoặc HFOV 65° / góc cúi lệch → **video tốc độ biết trước sẽ quyết định k**.

> **Tạm dừng 2026-12-02:** thuật toán đo tốc độ do người khác phụ trách. Phần dưới là kết quả bàn giao, notebook 05 chưa sửa cách hiệu chỉnh.

## Tốc độ chuẩn có sẵn trong nhóm C (2026-12-02)

Bạn của user chạy xe tay ga trắng, mũ xanh dương, áo be, balo trắng, **40 km/h theo đồng hồ xe**, đi thẳng ổn định. User chỉ ra 9 lượt (danh sách ở `data/metadata/toc_do_chuan.csv` trên Drive).

- **Tracks:** các video ngoài tập test được chạy tracking local trên CPU (`src/tracking_xe.py`, không có `ghepTrack`, 0.4–0.5 s/khung). `IMG_0170` dùng tracks của notebook 04.
- **Tìm xe:** cắt ảnh mọi xe máy trong khoảng giây user đưa rồi chọn bằng mắt.
- **Cách tính:** "Hiện tại" là cách notebook 05 đang làm: H 6.8 m, HFOV 65°, góc cúi từ giao điểm quỹ đạo (không tự tính được thì dùng 7°). Tốc độ được tính bằng `SpeedEstimator` của speed-monitor.

**Cảnh quay** (xác định bằng mắt):

| Cảnh | Video |
|---|---|
| Cầu 1, hướng A | `IMG_0170`, `IMG_0173`, `1K79VO8VT` |
| Cầu 1, hướng B | `1K79VO8PD`, `1K79VO8I8` |
| Cầu 2 | `IMG_0169`, `1K79VO8LS` |

Các video quay cầm tay nên khung hình mỗi video lệch nhau một chút.

| Video | Track | Chiều | Cảnh | Hiện tại (km/h) | Hiện tại / 40 | Tốc độ dọc track* | Ghi chú |
|---|---|---|---|---|---|---|---|
| IMG_0170 | #22 | lại gần | cầu 1 A | **44.7** | 1.12 | ổn định (CV 0.09) | góc cúi tự tính từ 47 quỹ đạo |
| 1K79VO8VT | #38 | lại gần | cầu 1 A | **46.2** | 1.16 | ổn định (CV 0.03) | |
| IMG_0173 | #12 | lại gần | cầu 1 A | 51.3 | 1.28 | giảm dần (CV 0.20) | góc cúi mặc định 7° (5 quỹ đạo) |
| IMG_0171 | #14 | lại gần | ? | 54.2 | 1.36 | ổn định (CV 0.07) | camera rung, góc cúi mặc định |
| 1K79VO8LS | #18 | ra xa | cầu 2 | 27.9 | 0.70 | ổn định (CV 0.03) | |
| IMG_0169 | #449 | ra xa | cầu 2 | 20.7 | 0.52 | **tăng dần** 16 → 30 (CV 0.17) | |
| 1K79VO8PD | #130 | ra xa | cầu 1 B | 20.9 | 0.52 | **tăng dần** 19 → 32 (CV 0.22) | |
| IMG_0172 | #36 | ra xa | ? | – | – | nhảy loạn (CV 0.73) | camera rung → bỏ |
| 1K79VO8I8 | #99 | ra xa | cầu 1 B | 10.7 | – | giảm về ~5 rồi tăng lại | **lượt dừng đèn đỏ** → bỏ |

\* Tính tốc độ theo từng đoạn 10 khung, với chân trời lấy sao cho tốc độ mọi xe trong video ổn định nhất. Một xe chạy đều phải cho số gần không đổi. CV = độ lệch chuẩn / trung bình.

**Nhận xét:**
- **Sai số hiện tại rất lớn:** 7 lượt dùng được lệch từ −48% đến +36%, trung bình |lệch| ~31%. Cầu 1 hướng A đo cao (+12 đến +16% ở 2 lượt góc cúi tin được). Cầu 2 và cầu 1 hướng B đo thấp (−30 đến −48%).
- **Không phải do chiều đi:** code speed-monitor xử lý 2 chiều như nhau, nên chênh lệch theo **cảnh** (độ cao, góc cúi, độ zoom khác nhau), không phải theo chiều.
- **Hai lượt có thể chưa chạy đều 40:** lượt `IMG_0169` và `1K79VO8PD` có tốc độ tăng dần dọc track. Có thể xe vừa tăng tốc, hoặc chân trời sai (chân trời sai cũng làm tốc độ đổi dần theo vị trí trên ảnh).
- **Góc cúi tự tính không đáng tin:**
  - Với `IMG_0170` #22, chân trời từ giao điểm quỹ đạo là hàng 367. Khi đó tốc độ dọc track đổi từ 250 km/h (xa) xuống 40 km/h (gần), trong khi xe chạy đều.
  - Chân trời làm tốc độ #22 ổn định nhất là hàng ~217. Lấy chân trời cho mọi xe trong video ổn định nhất thì ra hàng ~253.
- **Không tách được góc cúi và HFOV:** điều kiện "tốc độ không đổi" chỉ cho biết hàng chân trời. Mức tốc độ phụ thuộc H / tiêu cự.
  - Với H 6.8 m, `IMG_0170` #22 cần HFOV ≈ 41° để ra 40 km/h. Con số này hợp với iPhone quay zoom 2x (~48 mm), còn 65° là ống 1x.
  - Lấy HFOV chung cho mọi video thì tốt nhất 46–48°, nhưng các lượt vẫn lệch ×0.71 đến ×1.53 → **không có bộ số chung cho mọi video**.
- **Tốc độ rất nhạy với góc cúi:** lệch 1° thì tốc độ lệch ~13% (#22: 55.4 / 48.0 / 44.7 / 42.1 / 37.2 km/h ở 5 / 6 / 6.53 / 7 / 8°).
- Thử tìm chân trời từ vạch kẻ đường (Hough trên ảnh nền) → bắt nhầm lan can, bỏ.
- **Thử tự hiệu chỉnh** (2026-12-02):
  - Mỗi video lấy chân trời theo 1 cách tự động. HFOV là 1 số chung cho mọi video, khớp trên 6 lượt rồi dự đoán lượt thứ 7 (lần lượt bỏ ra từng lượt). H = 6.8 m. Dùng 7 lượt, bỏ đèn đỏ và `IMG_0172`.
  - Kết quả:

    | Cách tìm chân trời | Sai số TB | Lớn nhất | HFOV khớp |
    |---|---|---|---|
    | Giao điểm quỹ đạo (notebook 05 hiện tại) | 55% | 70% | 46–70° |
    | Hồi quy bề rộng box xe máy theo hàng đáy | 35% | 88% | 44–52° |
    | Tốc độ dọc track của mọi xe ổn định nhất | 23% | 53% | 46–48° |
    | Hồi quy chiều cao box xe máy theo hàng đáy | **19%** | 51% | 48–50° |
    | Từ chính lượt chuẩn (tham khảo, cần tốc độ chuẩn) | 26% | 59% | 42–46° |

  - Chân trời (hàng pixel) của các cách lệch nhau 50–100 px trên cùng 1 video. Mà 1° góc cúi ≈ 26 px ≈ 13% tốc độ, nên **không cách tự động nào đủ chính xác**.
  - Ngay trong cảnh cầu 1 hướng A (cùng HFOV 48°): `IMG_0170` ra 42, `IMG_0173` ra 60, `1K79VO8VT` ra 54 km/h → mỗi video vẫn lệch riêng ±20%.
  - HFOV khớp được ~46–50° chứ không phải 65° → các video có vẻ quay ở zoom > 1x.
- **Hướng tiếp theo:** hiệu chỉnh riêng từng cảnh bằng khoảng cách đo thật trên mặt đường (4 điểm → homography, khung có sẵn ở `data/metadata/calibration/*.json`). Ví dụ đo chiều dài vạch đứt + khoảng hở, bề rộng làn, hoặc khoảng cách 2 cột đèn trên Google Maps. Sau đó dùng 7 lượt ở trên để kiểm tra sai số.

## Cách quay video tốc độ biết trước

Mục đích: có tốc độ thật của từng lượt xe đi qua để chỉnh k và đo sai số.

- **Vị trí và máy:**
  - Đứng cùng cầu vượt, cùng góc máy với `IMG_0170` hoặc `IMG_9470`. Khi đó dùng lại được vùng mặt đường; góc cúi vẫn tự tính lại.
  - Điện thoại kê cố định lên lan can hoặc chân máy, quay ngang, không zoom, 1080p 30 fps.
  - Đo bằng thước độ cao điện thoại so với mặt cầu (thay số 1.3 m ước lượng).
- **Xe thử:**
  - 1 xe máy (thêm 1 ô tô nếu được). Người lái mặc áo hoặc đội mũ màu nổi để dễ tìm trong video.
  - Chạy **đều ga** qua nửa dưới khung hình (vùng đo) ở 20, 30, 40 km/h, thêm 50 km/h nếu an toàn.
  - Mỗi mức ≥ 3 lượt mỗi chiều (ra xa và lại gần camera). Giữ tốc độ ổn định từ ~50 m trước khi vào khung.
- **Tốc độ thật:**
  - Bật app ghi log GPS trên xe (ghi tốc độ theo giây). Đồng hồ xe máy thường báo cao hơn thật 5–10%, nên ưu tiên GPS.
  - Ghi thêm số trên đồng hồ xe để đối chiếu.
- **Khớp lượt với video:**
  - Đầu video quay màn hình giờ của app GPS để đồng bộ giờ.
  - Mỗi lượt đọc vào mic "lượt 3, 30 km/h, ra xa", hoặc ghi giờ bắt đầu từng lượt.
- **Gửi kèm:** bảng `lượt | giờ | chiều | tốc độ GPS khi qua cầu`.
- **Xử lý:**
  - Chép video vào `data/test/videos`, chạy notebook 04 (tracks).
  - Sau đó chạy notebook 05. Cần thêm 1 bước khớp lượt với ID track rồi tính sai số / k (viết khi có video).

## Kết quả với H tự tính (notebook 05 trên Colab lần 1, 2026-12-01 – giống hệt bản chạy thử local CPU)

HFOV 65°, k = 1 (chưa chỉnh), góc cúi và H tự tính, cùng hệ số cho cả 3 cách chạy của mỗi video. "Xe chạy" = bỏ xe < 5 km/h.

| Video | Cách chạy | Số xe đo | Không đo được | < 5 km/h | TB mọi xe | TB xe chạy | Trung vị xe máy | Trung vị ô tô | Góc cúi | H (m) |
|---|---|---|---|---|---|---|---|---|---|---|
| IMG_9470 | **buf60_loc_ghep + vùng đường** | 541 | 21 | 15 | 27.3 | **28.0** | 28.6 (478) | 26.9 (45) | 7.9° | 5.21 |
| | buf60_loc_ghep, cả khung | 570 | 39 | 43 | 25.9 | 28.0 | 28.5 | 26.9 | | |
| | bytetrack + vùng đường | 615 | 110 | 17 | 27.7 | 28.4 | 28.9 | 27.3 | | |
| IMG_0170 | **buf60_loc_ghep + vùng đường** | 210 | 22 | 2 | 23.5 | **23.7** | 24.9 (164) | 20.7 (37) | 6.5° | 4.00 |
| | buf60_loc_ghep, cả khung | 231 | 48 | 23 | 21.2 | 23.5 | 24.9 | 18.3 | | |
| | bytetrack + vùng đường | 272 | 85 | 3 | 23.9 | 24.2 | 24.9 | 19.0 | | |
| 1K79VO8VT | **buf60_loc_ghep + vùng đường** | 19 | 2 | 1 | 25.0 | **26.4** | 26.5 (14) | 24.2 (3) | 9.0° | 4.50 |

**Nhận xét:**
- Phân bố tốc độ xe máy 10–45 km/h, đỉnh 25–30 km/h: **hợp lý cho đường nội thành**. Chưa biết sai số tuyệt đối vì chưa có tốc độ thật.
- **Box ma ảnh hưởng đến đếm xe, gần như không ảnh hưởng đến tốc độ:**
  - ByteTrack đếm thừa 14–30% xe (615 so với 541, 272 so với 210) vì 1 xe bị cắt thành nhiều ID hoặc có box trùng; "không đo được" gấp 4–5 lần.
  - Trung vị tốc độ theo loại xe chỉ lệch ≤ 0.4 km/h.
  - Không dùng vùng mặt đường: số xe < 5 km/h tăng 3–10 lần (xe đỗ, người trên vỉa hè), kéo TB mọi xe xuống 1.4–2.3 km/h. Bỏ xe < 5 km/h thì TB xe chạy gần như không đổi.
- **Độ cao H là nguồn sai số lớn nhất:**
  - Phiếu H từng xe trải rộng 3.1–8.7 m (p10–p90).
  - `IMG_0170` và `1K79VO8VT` quay cùng cầu vượt nhưng H tự tính 4.0 / 4.5 m (khác góc máy).
  - Tốc độ tỉ lệ thuận với H → cần đo độ cao cầu vượt thật, hoặc chỉnh k bằng xe có tốc độ biết trước.
- `1K79VO8VT` chỉ 6.6 s, 7 quỹ đạo thẳng → góc cúi tự tính kém tin cậy hơn 2 video kia.
- App thời gian thực (`src/chay_speed_monitor.py`, chạy thử CPU, video `1K79VO8VT`) đo được 18 xe. Video nhãn tốc độ đúng như app gốc. Hệ số lúc đó là `calibration.json` của speed-monitor (H 7 m nhập tay) nên xe máy 43 km/h → **phải nạp bộ hệ số notebook 05 lưu** trước khi đo.

## Quyết định

| Ngày | Quyết định | Lý do |
|---|---|---|
| 2026-12-01 | Dùng thuật toán tốc độ của speed-monitor, không làm homography 4 điểm | Đã có sẵn, không cần đo ngoài đường; chỉ cần góc cúi / HFOV / k |
| 2026-12-01 | Không sửa code speed-monitor: app thay lớp `Detector` lúc chạy, notebook 05 dùng "detector giả" đọc tracks CSV | Repo của người khác; cập nhật speed-monitor không phải ghép lại |
| 2026-12-01 | Góc cúi tự tính từ điểm hội tụ quỹ đạo xe | Kéo thanh trượt bằng mắt mất thời gian và không lặp lại được; lệch 1° → tốc độ lệch 5–6% |
| 2026-12-01 | H cố định = trung vị phiếu của mọi xe trong video (notebook 05) | H của 60 xe gần nhất trôi 4.5–6.9 m trong 1 video → tốc độ cùng 1 xe phụ thuộc lúc nó đi qua |
| 2026-12-01 | **H = 6.8 m** (mặt cầu 5.5 m + tay cầm 1.3 m) thay H tự tính | H tự tính thấp hơn 23–41% và lệch khác nhau giữa các video; độ cao cầu do người quay cung cấp |
| 2026-12-01 | Nguồn tốc độ thật: quay xe chạy tốc độ biết trước + log GPS | Đo thẳng sai số và k; độ cao cầu chỉ sửa được H |
| 2026-12-01 | Vùng mặt đường + bỏ xe < 5 km/h khỏi thống kê dòng xe | Box ma còn lại chủ yếu trên vỉa hè (GĐ 3) |
