# Hướng dẫn hệ số: hiểu từ chỗ "nếu thiếu nó thì sao"

Tài liệu này giải thích các hệ số và thành phần cốt lõi trong hệ thống ước lượng vận tốc xe từ camera đơn (nhận diện xe + bám vết ByteTrack + mô hình mặt đường + ước lượng quỹ đạo Theil-Sen). Thay vì bắt đầu bằng công thức khô khan, mỗi mục đều đi theo trình tự:

1. **Thành phần đó là gì / nhìn thấy ra sao trên giao diện**
2. **Vướng mắc nếu không có (hoặc bỏ qua) nó**
3. **Các kịch bản gây sai lệch và mức độ lệch**
4. **Cách đặt, kiểm tra chéo và nguyên tắc sử dụng**

> **Lưu ý về số liệu:** Các số liệu độ nhạy trong tài liệu này lấy từ bộ mô phỏng camera (`camera cao 7 m, cúi 10°, HFOV 65°, ảnh xử lý rộng 960 px, 30 FPS, 20 xe có nhiễu`), chỉ mang ý nghĩa cho biết **bậc độ lớn** và chiều hướng sai lệch. Khi chạy thực tế, sai số phụ thuộc thêm vào chất lượng nhận diện/bám vết, địa hình đường và độ chính xác của tốc độ chuẩn.

---

## 0. Bản đồ nhanh các hệ số và thành phần

| Thành phần / Hệ số | Trả lời câu hỏi / Làm nhiệm vụ gì | Nếu thiếu hoặc đặt sai | Mức ảnh hưởng (mô phỏng) |
|---|---|---|---|
| **HFOV** (góc nhìn ngang) | Camera "mở góc rộng hay zoom hẹp"? 1 pixel ngang ứng với bao nhiêu độ / mét? | Khoảng cách và vận tốc lệch gần theo tỉ lệ tiêu cự | Sai 10% → lệch khoảng **−11% đến +13%** |
| **Góc cúi** (`pitch`) | Camera chúi xuống bao nhiêu độ? Hàng ảnh nào ứng với khoảng cách nào? | Cùng một vị trí trên ảnh bị hiểu thành khoảng cách khác hẳn | Lệch **1°** → vận tốc lệch khoảng **5 – 6%** |
| **2 vạch vàng (Vùng đo)** | Chỉ đo xe trong khoảng đường nào cho đáng tin? | Đo xe quá xa gây nhiễu lớn; vùng quá ngắn thì không đủ mẫu chốt | Đổi vị trí ít đổi trung bình, đổi mạnh **độ nhiễu / mất mẫu** |
| **Bề rộng xe ("cây thước")** | Làm sao suy ra tỉ lệ mét/pixel mà không cần đo ngoài đường? | Mất "thước đo" đối chiếu kích thước thật của xe | Sai 10% → lệch khoảng **10%** (khung rộng hơn 8% → lệch ≈ **−7%**) |
| **Độ cao camera H** | Cả cảnh quy đổi ra bao nhiêu mét? | Mọi khoảng cách và vận tốc co giãn theo H | Sai 10% → lệch khoảng **+11%**; tự tính H bắt lỗi góc cúi & kích thước xe |
| **Hệ số bù k** | Phần sai lệch hệ thống còn lại sau khi chỉnh hình học là bao nhiêu? | Không có chỗ bù phần dư có hệ thống (như khung xe rộng hơn thân xe) | Đổi 10% → vận tốc đổi đúng **10%** (dễ bị lạm dụng để che lỗi) |
| **Điểm bám & bám vết** | Xe chạm mặt đường ở đâu và giữ cùng 1 ID xuyên suốt không? | Chạm sai điểm → sai vị trí đường; mất/đổi ID → mất mẫu hoặc không đo được | Gây thiếu mẫu (`_lost.csv`) hoặc lệch quỹ đạo |
| **Mốc thời gian & "Chạy mượt"** | Khoảng thời gian giữa hai frame tính thế nào khi máy xử lý chậm? | Lẫn lộn thời gian hoặc bỏ frame quá nhiều khiến xe nhanh thiếu mẫu | Không làm sai công thức tốc độ, nhưng ảnh hưởng số mẫu & độ trễ mạng |

---

## 1. Bài toán gốc: từ pixel ra mét

Camera chỉ cung cấp cho hệ thống dữ liệu trên mặt phẳng ảnh 2D:
- Xe nằm ở vị trí nào trên ảnh (tọa độ pixel `u, v`),
- Khung xe rộng bao nhiêu pixel (`w`),
- Xe xuất hiện ở thời điểm nào (`t`).

Muốn tính vận tốc (`km/h`), hệ thống phải quy đổi chuyển động trên ảnh thành quãng đường trên mặt đường (`X, Z` tính bằng mét). Khó khăn lớn nhất là **phép quy đổi này không tuyến tính đều khắp khung hình**: cùng một độ dời vài pixel ở gần camera có thể chỉ là vài centimet, nhưng ở xa camera có thể là hàng chục centimet.

Để giải bài toán này mà không cần ra đường căng dây đo khoảng cách từng đoạn, hệ thống cần giải quyết đồng thời:
1. **Độ mở góc nhìn của camera (`HFOV`)** để biết tiêu cự pixel (`f`).
2. **Độ chúi của camera (`Góc cúi`)** để biết mặt đường nằm ở đâu so với đường chân trời trên ảnh.
3. **Thước đo kích thước (`Bề rộng xe` → `Độ cao H`)** để biết quy mô mét của mặt đường.
4. **Phạm vi đo đáng tin (`2 vạch vàng – Vùng đo`)** để loại bỏ vùng quá xa dễ nhiễu hoặc quá ngắn thiếu dữ liệu.
5. **Hệ số bù cuối cùng (`k`)** cho phần lệch hệ thống còn lại.

---

## 2. HFOV: góc nhìn ngang

### 2.1 HFOV là gì?

**HFOV** (Horizontal Field of View) là **góc nhìn ngang** của camera — hiểu nôm na là **độ mở góc / mức zoom ngang** của ống kính:
- **HFOV lớn (ví dụ 90° – 120°):** góc siêu rộng/rộng, nhìn bao quát nhiều cảnh nhưng mọi vật trông nhỏ hơn.
- **HFOV nhỏ (ví dụ 25° – 45°):** góc hẹp/zoom xa như ống nhòm, nhìn ít cảnh ngang hơn nhưng vật thể trông lớn hơn.

Trên cùng một khung hình đã thu nhỏ về chiều rộng xử lý (mặc định `960 px`), `960 px` đó trải trên `25°` hay `105°` quyết định trực tiếp tiêu cự `f` (tính theo pixel) và mối liên hệ giữa kích thước khung xe trên ảnh với khoảng cách tới camera.

### 2.2 Vướng mắc nếu không có HFOV

Giả sử hệ thống nhận diện một chiếc ô tô (bề rộng thật `1,74 m`) có khung rộng **65 px** trên ảnh. Hỏi chiếc xe này cách camera bao xa? Nếu không có HFOV, **không có câu trả lời duy nhất**, vì cùng một kích thước `65 px` có thể ứng với các khoảng cách rất khác nhau tùy camera:

| HFOV của camera | Ô tô cách 20 m có bề rộng ước lượng | Ô tô rộng 65 px ứng với khoảng cách |
|---|---|---|
| `105°` (góc siêu rộng) | ≈ `32 px` | ≈ `9,9 m` |
| `90°` | ≈ `42 px` | ≈ `12,8 m` |
| **`65°` (mặc định)** | **≈ `66 px`** | **≈ `20,2 m`** |
| `40°` (zoom) | ≈ `115 px` | ≈ `35,3 m` |
| `25°` (zoom mạnh) | ≈ `188 px` | ≈ `58,0 m` |

**Vướng mắc cốt lõi:** Nếu thiếu HFOV, hệ thống không quy đổi được bề rộng pixel sang khoảng cách thật, kéo theo quãng đường di chuyển và vận tốc đều không xác định được.

### 2.3 Các kịch bản gây sai lệch HFOV

- **Kịch bản A — Nhập sai HFOV so với camera thật:** Giả sử camera thật có `HFOV = 65°`, nhưng bạn nhập sai (sau khi đã căn lại đường chân trời):
  - Nhập `58,5°` (thấp hơn 10%): vận tốc lệch khoảng **`+13%`** (cao hơn thực tế).
  - Nhập `71,5°` (cao hơn 10%): vận tốc lệch khoảng **`−11%`** (thấp hơn thực tế).
  - Nhập `80°`: vận tốc lệch khoảng **`−23%`**.
  - Nhập `40°`: vận tốc lệch khoảng **`+73%`**.
  - *Quy luật dễ nhớ:* HFOV nhập **nhỏ hơn thật** → vận tốc ra **cao hơn thật**; HFOV nhập **lớn hơn thật** → vận tốc ra **thấp hơn thật** (vì tiêu cự `f` tăng khi `HFOV` giảm).
- **Kịch bản B — Đổi mức zoom giữa các video nhưng dùng lại bộ hệ số cũ:** Ví dụ quay video 1 ở mức `1x` (khoảng `67°`) rồi quay video 2 ở mức `2x` (khoảng `37°`) nhưng vẫn dùng chung bộ thông số cũ → tiêu cự thật thay đổi mạnh, làm vận tốc đầu ra sai lệch nghiêm trọng. Mỗi mức zoom / cách đặt camera cần một bộ hệ số riêng.
- **Kịch bản C — Video lấy từ YouTube, mạng xã hội hoặc quay lại màn hình:** HFOV cần dùng là của **camera đã quay video gốc**, không phải của điện thoại bạn đang xem/quay lại. Nếu video còn viền đen hai bên hoặc bị cắt/crop/quay màn hình, hệ thống vẫn xem toàn bộ chiều rộng khung hình là của camera, khiến ước lượng góc/tiêu cự bị sai. Các video không rõ nguồn gốc chỉ nên dùng để minh họa/demo, không dùng để kết luận độ chính xác.

### 2.4 Cách xác định và kiểm tra HFOV

- **Điện thoại (ước lượng tham khảo, tùy từng máy):** `0,5x` thường quanh `100° – 105°`, **`1x` thường quanh `65° – 75°`**, `2x` quanh `35° – 40°`, `3x` quanh `25°`. Có thể ước lượng theo công thức quy đổi tiêu cự tương đương 35 mm nếu biết thông số máy (lưu ý chống rung điện tử hoặc zoom số có thể thu hẹp góc nhìn thực tế).
- **Camera giám sát / camera hành trình:** tra thông số FOV/HFOV của hãng; camera hành trình thường có góc rộng khoảng `90° – 120°`.
- **Kiểm tra chéo bằng khoảng cách vùng đo:** Nhìn dòng hiển thị khoảng cách vùng đo tính bằng mét trên giao diện (ví dụ `"cách cam 14 - 25 m"`). Nếu bạn tự đo được khoảng cách thật của đoạn đường đó (bằng thước/laser, bản đồ số hoặc khoảng cách cột đèn/vạch kẻ), sai lệch HFOV sẽ lộ ra: trong mô phỏng với vùng thật `13,9 – 27,9 m`, nhập `80°` làm vùng hiển thị thành `10,0 – 20,7 m`, còn nhập `40°` làm vùng hiển thị thành `25,5 – 49,7 m`.

---

## 3. 2 vạch vàng tạo thành vùng đo (Vùng đo)

### 3.1 2 vạch vàng trên video là gì?

Trên màn hình trực quan, **2 đường kẻ ngang màu vàng** tạo thành một **dải băng ngang** gọi là **vùng đo** (mặc định từ `8%` đến `40%` chiều cao khung hình tính **từ mép dưới** lên; công thức chuyển phần trăm `p` thành hàng ảnh `v` là `v = chiều_cao_ảnh × (1 − p / 100)`).

- **Vạch vàng dưới (cạnh "gần"):** mốc gần camera hơn (mặc định `8%` từ mép dưới, gần đáy khung hình).
- **Vạch vàng trên (cạnh "xa"):** mốc xa camera hơn (mặc định `40%` từ mép dưới, đẩy lên phía trên).

Hệ thống **chỉ thu thập mẫu để tính vận tốc khi "điểm bám" của xe (giữa cạnh dưới khung xe) nằm trong khoảng giữa 2 vạch vàng này**. Ngay bên cạnh nhãn vùng đo, giao diện quy đổi luôn 2 vạch này ra khoảng cách mét tới camera (ví dụ `cách cam 14 - 28 m`).

### 3.2 Tại sao cần 2 vạch vàng? Vướng mắc nếu KHÔNG có vùng đo (đo cả xe ở rất xa hoặc sát mép)

Nếu không giới hạn bằng vùng đo và bắt hệ thống đo mọi xe từ lúc vừa xuất hiện ở tận xa tới sát mép khung hình, sẽ gặp các vướng mắc sau:

1. **Càng xa camera, 1 pixel càng ứng với quãng đường lớn (nhiễu phóng đại mạnh):** Khung bounding box của bộ nhận diện luôn rung nhẹ khoảng `1 – 2 pixel` giữa các frame. Ở gần camera, rung `1,5 px` chỉ là vài centimet; nhưng càng lên xa (hàng ảnh càng cao), mỗi pixel đại diện cho quãng đường lớn hơn rất nhiều. Trong mô phỏng (`H = 7 m, cúi 10°, HFOV 65°`):

| Hàng ảnh `v` (trên ảnh cao `540 px`) | Khoảng cách ước lượng tới camera | 1 pixel dọc ứng với khoảng |
|---|---|---|
| `500` (gần mép dưới) | ≈ `13,8 m` | ≈ `4 cm` |
| `400` | ≈ `19,5 m` | ≈ `8 cm` |
| `350` | ≈ `24,3 m` | ≈ `12 cm` |
| `300` | ≈ `32,2 m` | ≈ `21 cm` |
| `285` (xa hơn) | ≈ `35,5 m` | ≈ `25 cm` |

   Rung `1,5 px` ở khoảng `35,5 m` tương đương sai lệch vị trí tới khoảng `37 – 38 cm` — gấp nhiều lần so với ở `13,8 m`. Khi lấy độ dốc vị trí theo thời gian, nhiễu này làm vận tốc dao động mạnh.

2. **Xe ở xa chỉ chiếm rất ít pixel nên dễ sai cả kích thước lẫn loại xe:** Một xe máy rộng thật `0,71 m` có thể rộng khoảng `53 px` ở `10 m`, `27 px` ở `20 m`, `13 px` ở `40 m`, nhưng chỉ còn khoảng **`9 px` ở `60 m`**. Khi khung xe chỉ rộng `9 – 13 px`, lệch `2 – 3 px` đã chiếm tới `20 – 30%` bề rộng xe, đồng thời bộ nhận diện cũng dễ nhầm loại xe hoặc đứt/đổi ID ở xa.

3. **Sát mép dưới khung hình dễ bị cắt khung:** Nếu vạch dưới đặt quá sát mép dưới (ví dụ `0% – 2%`), phần thân dưới/bánh xe dễ chạm đáy khung hình, làm điểm chạm mặt đường bị lệch.

### 3.3 Các kịch bản đặt vùng đo gây sai lệch hoặc mất kết quả

- **Đặt vùng quá xa (ví dụ cạnh trên đẩy lên quá cao, xa trên `35 – 40 m`):** Vận tốc dễ nhảy thất thường do nhiễu pixel phóng đại; xe nhỏ (như xe máy) ở xa nhận diện kém ổn định.
- **Đặt vùng quá ngắn (ví dụ chỉ dài khoảng `3 m`):** Xe chạy nhanh (ví dụ `40 – 50 km/h`) đi qua dải ngắn trong chưa tới `0,5 giây`, không đủ điều kiện chốt tối thiểu (mặc định tối thiểu `6` mẫu và `0,5` giây trong vùng đo) nên bị xếp vào nhóm **không đo được** (`_lost.csv`).
- **Đặt vùng hợp lý:** Dài từ khoảng `10 m` trở lên và nằm ở cự ly vừa phải (không quá xa camera). Trong mô phỏng, vùng dài khoảng `7 m` (`14 – 21 m`) có độ lệch chuẩn tỉ lệ đo/thật khoảng `0,9%`, vùng `14 m` (`14 – 28 m`) khoảng `0,6%`, vùng `25 m` (`14 – 39 m`) khoảng `0,5%`; đổi vị trí vùng đo ít làm đổi giá trị trung bình nếu mô hình đúng, nhưng tác động rõ đến độ nhiễu và số lượng xe chốt được.

### 3.4 Cách chỉnh 2 vạch vàng

- Ưu tiên giữ vùng đo ở khoảng cách nhìn rõ xe, có chiều dài đủ để xe đi qua ít nhất khoảng `0,6 – 1 giây` trở lên (thường dài từ `10 m` trở lên trên cảnh quay).
- Sau khi kéo 2 vạch vàng, luôn nhìn dòng quy đổi mét (ví dụ `cách cam 14 - 28 m`) để đối chiếu với thực tế đoạn đường.

---

## 4. Góc cúi (`pitch`) và đường chân trời xanh lơ

### 4.1 Góc cúi và đường nét đứt xanh lơ là gì?

**Góc cúi** là góc camera chúi xuống so với phương nằm ngang (`0°` là nhìn ngang song song mặt đất, `90°` là nhìn thẳng xuống).

Trên video, hệ thống vẽ **đường nét đứt màu xanh lơ (`CHAN TROI`)** biểu diễn vị trí đường chân trời tương ứng với góc cúi hiện tại:
- Camera càng chúi xuống nhiều → đường chân trời trên ảnh càng bị đẩy lên cao.
- Với ảnh cao `540 px` và `cy = 270`: cúi `0°` nằm quanh giữa khung hình (`hàng 270`), còn cúi `10°` nằm cao hơn (quanh `hàng 137`).

### 4.2 Vướng mắc nếu không có góc cúi

Trên mặt đường phẳng, điểm chạm đất càng xa camera thì nằm càng cao trên khung hình, càng gần thì nằm càng thấp. Tuy nhiên, **cùng một hàng ảnh `v` ứng với bao nhiêu mét lại phụ thuộc chặt vào góc cúi**. Với camera cao `7 m`, `HFOV = 65°`, ảnh cao `540 px`, một xe có điểm chạm đường ở **hàng `400`** ứng với:

| Góc cúi camera | `0°` | `5°` | **`10°`** | `15°` | `20°` |
|---|---|---|---|---|---|
| Khoảng cách của hàng `400` | ≈ `40,6 m` | ≈ `26,5 m` | **≈ `19,5 m`** | ≈ `15,2 m` | ≈ `12,2 m` |

Nếu không có góc cúi chính xác, hệ thống đặt xe sai vị trí dọc đường (`Z`), dẫn đến quãng đường xe đi giữa các frame và vận tốc đều bị sai.

### 4.3 Các kịch bản gây sai lệch góc cúi

Trong mô phỏng với góc cúi thật là `10°`:
- Nhập **`7°`** → vận tốc lệch khoảng **`+19%`**.
- Nhập **`13°`** → vận tốc lệch khoảng **`−13%`**.
- Nhập **`20°`** → vận tốc lệch khoảng **`−33%`**.

**Đây là hệ số nhạy nhất:** lệch khoảng **`1°` làm vận tốc lệch khoảng `5 – 6%`**. Kịch bản sai phổ biến nhất là đoán đại góc cúi bằng mắt/cảm giác thay vì căn theo hình học, hoặc đổi `HFOV` mà quên căn lại đường chân trời.

### 4.4 Cách chỉnh: căn đường chân trời xanh lơ

Trong hình học phối cảnh, các đường thẳng song song ngoài thực tế (như hai mép đường, vạch phân làn) hội tụ về một **điểm hội tụ nằm trên đường chân trời**:
1. Bấm **Start** để hiện khung hình và đường nét đứt xanh lơ (`CHAN TROI`).
2. Kéo thanh trượt **Góc cúi** sao cho đường nét đứt xanh lơ đi qua điểm hội tụ của các đường song song trên mặt đường. (Trong mô phỏng, đường chân trời lệch `5 px` gây lệch vận tốc khoảng `2%`, lệch `10 px` gây lệch khoảng `4%`.)
3. **Nếu đường xanh lơ không hiện:** có thể đường chân trời nằm ngoài khung hình (giao diện sẽ báo phía trên hoặc dưới). Khi đó không căn trực tiếp bằng mắt được; nên chọn góc quay thấy được đầu đường xa hoặc đối chiếu bằng `H` tự tính (mục 6.4).
4. **Lưu ý:** Nếu đường dốc mạnh hoặc uốn cong nhiều, điểm hội tụ không còn trùng đường chân trời lý tưởng. Và **luôn căn lại góc cúi sau mỗi lần đổi HFOV**.

---

## 5. Bề rộng thật của xe ("cây thước")

### 5.1 Bề rộng thật của xe là gì?

Hệ thống không tự đo chiều rộng từng chiếc xe ngoài đời mà dùng **kích thước trung bình theo loại xe** (4 lớp: xe máy, ô tô, bus, tải):
- **Xe máy (`motorbike`):** `0,71 m`
- **Ô tô (`car`):** `1,74 m`
- **Bus (`bus`):** `2,45 m`
- **Xe tải (`truck`):** `2,00 m`

### 5.2 Vướng mắc nếu không có "cây thước" bề rộng xe

Ảnh 2D không tự cho biết **một vật nhỏ ở gần** khác **một vật lớn ở xa** chỗ nào nếu thiếu tham chiếu kích thước. Ví dụ ở `HFOV = 65°`: một xe máy cách `10 m` và một ô tô cách `24,5 m` có thể cùng rộng khoảng `53,5 px` trên ảnh. Nếu không biết xe thuộc loại nào và loại đó rộng bao nhiêu mét ngoài đời, hệ thống không có "cây thước" để quy đổi tỉ lệ từ kích thước khung ảnh ra không gian thật. Đây cũng là lý do phân loại đúng loại xe quan trọng cho cả phần tính tỉ lệ lẫn thống kê.

### 5.3 Các kịch bản gây sai lệch từ bề rộng xe

Bề rộng xe được dùng để suy ra độ cao camera `H` cho cảnh (mục 6), nên sai lệch ở đây tác động đồng loạt:
- Bề rộng thật của xe trong cảnh lớn hơn giá trị mặc định `10%` → vận tốc lệch khoảng **`+10%`**.
- **Khung nhận diện rộng hơn thân xe `8%`** (tình huống thực tế rất hay gặp do bounding box bao cả phần rìa/bóng/gương/độ mở khung) → vận tốc thấp hơn thực tế khoảng **`−7%`**.
- Xe máy chở hàng cồng kềnh làm khung rộng hơn `0,71 m` trên nhiều xe → kéo `H` suy ra xuống thấp hơn, làm vận tốc có xu hướng thấp hơn thật.

Nhờ lấy **trung vị** trên nhiều xe, vài chiếc lẻ tẻ có kích thước khác thường không phá hỏng toàn bộ kết quả, nhưng **sai lệch có hệ thống** (ví dụ khung luôn rộng hơn thân xe) vẫn tồn tại.

### 5.4 Khi nào nên chỉnh?

Mặc định không cần chỉnh. Chỉ cân nhắc chỉnh khi một loại xe chiếm đa số và kết quả có xu hướng lệch đều do bề rộng; tuy nhiên trong thực tế, phần bù đồng nhất cho toàn cảnh thường được xử lý gọn hơn ở hệ số `k` (mục 7) sau khi kiểm tra hình học.

---

## 6. Độ cao camera `H`

### 6.1 Độ cao camera `H` là gì?

`H` là khoảng cách thẳng đứng (tính bằng mét) từ camera tới mặt đường. Trong mô hình mặt đường, khoảng cách `Z, X` và vận tốc tỉ lệ thuận với `H` (nhận diện xe và bám vết chạy trên khung hình thu nhỏ rộng `960 px`, còn `H` đóng vai trò nhân tỉ lệ ra mét).

### 6.2 Vướng mắc nếu bắt buộc tự đo và nhập `H` tay

Nếu bắt người dùng phải tự đo `H` chính xác ngoài thực tế trước khi chạy, bạn sẽ phải leo lên cầu vượt, mái hiên hoặc cột cao để đo bằng thước/thiết bị — vừa bất tiện, vừa khó tiếp cận, vừa dễ đo sai. Nếu nhập tay sai `H` (ví dụ nhập cao hơn thật `10%` có thể làm vận tốc lệch khoảng `+11%`; nhập thấp hơn `20%` có thể lệch khoảng `−19%`), toàn bộ kết quả sẽ sai theo.

### 6.3 Cách hệ thống xử lý `H`

Hệ thống hỗ trợ **tự tính `H`** từ bề rộng khung xe của các xe đã đo (lấy trung vị các mẫu của từng xe, rồi lấy **trung vị** trên các xe gần nhất, mặc định cần tối thiểu `8` xe; khi chưa đủ `8` xe thì dùng giá trị `H` dự phòng / nhập tay, mặc định `7,0 m`). Dòng đầu tab **Hệ số** cho biết hiện đang dùng `H` tự động hay nhập tay. Chỉ tắt chế độ tự động (trong phần nâng cao) khi bạn có ước lượng/đo đạc độ cao camera phù hợp và muốn cố định.

### 6.4 Dùng `H` tự tính làm phép kiểm tra chéo

Nếu bạn ước chừng được độ cao thật của camera (ví dụ cầu vượt đi bộ khoảng `5 – 8 m`), hãy đối chiếu với `H` tự tính. Trong mô phỏng với camera thật cao `7,00 m`:

| Tình huống | `H` tự tính | Ý nghĩa kiểm tra chéo |
|---|---|---|
| Các hệ số hình học đúng | `7,00 m` | Khớp với độ cao camera |
| Nhập góc cúi `13°` (thật `10°`) | `8,08 m` | Lệch khoảng `+15%` → báo hiệu góc cúi/kích thước có vấn đề |
| Nhập góc cúi `7°` | `5,90 m` | Lệch khoảng `−16%` |
| Nhập góc cúi `20°` | `10,45 m` | Lệch khoảng `+49%` |
| Bề rộng xe lớn hơn `10%` | `7,70 m` | Lệch khoảng `+10%` |
| Nhập sai `HFOV` (`58,5°` đến `80°`, đã căn chân trời) | `6,93 – 7,08 m` | **Không lộ lỗi HFOV** |

**Điểm mấu chốt:** `H` tự tính giúp phát hiện **sai góc cúi hoặc sai kích thước xe**, nhưng **không phát hiện được lỗi HFOV** (lỗi HFOV được kiểm tra qua khoảng cách vùng đo ở mục 2.4). Kết hợp cả hai giúp khoanh vùng lỗi nhanh hơn.

---

## 7. Hệ số bù `k`

### 7.1 Hệ số `k` là gì?

`k` là hệ số nhân trực tiếp vào vận tốc cuối cùng (`vận tốc hiển thị = vận tốc tính được × k`, mặc định `1,00`).

### 7.2 Vướng mắc nếu không có `k`

Ngay cả khi `HFOV` và góc cúi đã đặt hợp lý, thực tế vẫn có những sai lệch **có hệ thống** mà từng thông số hình học riêng lẻ khó đại diện hết — ví dụ khung nhận diện bao rộng hơn thân xe một chút, độ dốc nhẹ của mặt đường hoặc đặc thù kích thước phương tiện tại điểm quay. Không có `k` thì không có bước hiệu chỉnh cuối cùng để bù phần dư có hệ thống này.

### 7.3 Kịch bản lạm dụng `k` (rất dễ mắc khi làm đồ án)

Mô phỏng cho thấy một đặc điểm quan trọng: **sai HFOV hoặc sai góc cúi làm vận tốc lệch gần như cùng một tỉ lệ ở mọi làn, mọi chiều đi và mọi mức tốc độ** (ví dụ góc cúi nhập `13°` thay vì `10°` làm làn trái/giữa/phải, xe lại gần/ra xa, và các mức tốc độ `30` hay `50 km/h` đều lệch quanh `−13%` đến `−16%`). Điều này dẫn tới 3 bẫy thường gặp:
1. **Không thể suy đoán nguyên nhân chỉ từ "kiểu lệch" theo làn hay hướng** vì sai số hình học tạo độ lệch đồng đều.
2. **Dùng `k` (ví dụ `k = 1,15`) để "ép" số liệu khớp trên đúng một video** rất dễ che giấu việc nhập sai `HFOV` hoặc góc cúi.
3. **Khi chuyển sang video khác (đổi zoom, đổi góc đặt, đổi tốc độ) hoặc kiểm tra `H` tự tính / khoảng cách vùng đo**, chiếc `k` gượng ép đó sẽ không còn đúng hoặc các đại lượng khác vẫn sai bản chất.

### 7.4 Cách dùng `k` đúng nguyên tắc

- Chỉ chỉnh `k` **ở bước cuối**, sau khi đã chỉnh `HFOV`, căn góc cúi và qua các phép kiểm tra chéo (mục 9).
- Tính theo công thức: `k = vận tốc thật / vận tốc đo trung bình` trên video chuẩn.
- Khi không có vận tốc thật, giữ `k = 1,00`.
- Thông thường `k` nằm quanh mức hợp lý gần `1,00` (khoảng `0,9 – 1,1`). Nếu phải kéo `k` lệch xa `1,00` mới ra số hợp lý, hãy quay lại kiểm tra `HFOV` và góc cúi trước.

---

## 8. Các thành phần khác trong hệ thống ảnh hưởng trực tiếp tới kết quả

Ngoài 6 yếu tố trên, khi đọc log hoặc giải thích kết quả trong báo cáo, cần hiểu rõ 3 thành phần vận hành sau:

### 8.1 Điểm bám, nhận diện (YOLO + ByteTrack) và điều kiện chốt kết quả
- **Điểm bám:** lấy ở giữa cạnh dưới khung xe (chỗ xe tiếp xúc mặt đường). Nếu xe bị che khuất phần gầm/bánh hoặc khung bị cắt ở mép dưới, điểm bám sẽ lệch, kéo theo vị trí `(X, Z)` lệch.
- **Bám vết & chuyển nhãn:** bộ bám vết giữ ID qua các frame; loại xe cuối cùng của ID được tổng hợp qua các frame. Nếu xe bị che khuất lâu hoặc đổi ID giữa chừng trong vùng đo, xe có thể không đủ điều kiện chốt (mặc định tối thiểu `6` mẫu và `0,5` giây trong vùng đo) và được ghi vào file `*_lost.csv`.
- **Ngưỡng xe đứng và tốc độ tối đa:** tốc độ dưới `2 km/h` được ghi nhận là `0 km/h` (xe đứng chờ/dừng) để tránh khung rung nhẹ tạo ra vận tốc ảo nhỏ; tốc độ vượt `120 km/h` bị gắn cờ không hợp lệ (`hop_le = 0`) để loại số liệu phi lý khỏi thống kê.

### 8.2 Mốc thời gian và công tắc "Chạy mượt"
- **Với file video:** thời gian tính theo `chỉ số frame / FPS`, nên tốc độ đo không phụ thuộc vào việc máy tính hiển thị nhanh hay chậm.
- **Với webcam / IP camera:** thời gian lấy theo đồng hồ thực nên dễ chịu ảnh hưởng của độ trễ mạng — vì vậy chỉ phù hợp để demo/quan sát trực tiếp, **không dùng để đánh giá sai số chính xác**.
- **Công tắc "Chạy mượt":**
  - **Bật (mặc định):** khi máy xử lý chậm hơn FPS của video, hệ thống có thể bỏ bớt tối đa vài frame mỗi vòng để video phát gần với tốc độ thời gian thực (phù hợp demo). Nhược điểm là mỗi xe có ít mẫu hơn, xe chạy nhanh dễ không đủ mẫu chốt.
  - **Tắt:** không bỏ frame nào (phù hợp đánh giá sai số; công cụ `evaluate.py` luôn xử lý đủ mọi frame), dù tốc độ hiển thị trên màn hình có thể chậm hơn thực tế nếu máy yếu.

### 8.3 Bộ hệ số (Preset) và liên kết video
- Hệ thống phân biệt **Mặc định gốc** (trong `config.py`), **Mặc định của bạn** (`calibration.json`), và **Bộ có tên** (`presets/<tên>.json` có thể gắn với video).
- **Nguyên tắc chống tự chấm điểm:** Chỉnh hệ số trên **một** video chuẩn có vận tốc thật, lưu thành bộ hệ số gắn với video đó, rồi chạy đánh giá trên **các video khác** mà không chỉnh lại. Nếu đánh giá trên chính video đã dùng để chỉnh, kết quả sẽ "đẹp hơn thực tế" (giao diện và `evaluate.py` đều có cảnh báo cho trường hợp này).

---

## 9. Quy trình chỉnh chuẩn và 3 phép kiểm tra chéo

1. **Đặt `HFOV`:** nhập theo thông số camera / ước lượng hợp lý (mục 2.4), không chỉnh bừa để "cho đẹp".
2. **Căn góc cúi:** bấm **Start**, kéo thanh **Góc cúi** để đường nét đứt xanh lơ (`CHAN TROI`) đi qua điểm hội tụ của đường (mục 4.4).
3. **Phép kiểm tra chéo 1 — `H` tự tính:** sau khi có đủ số xe (từ `8` xe trở lên), so sánh `H` tự tính với độ cao ước lượng của camera (mục 6.4). Lệch lớn → kiểm tra lại góc cúi hoặc bề rộng xe.
4. **Phép kiểm tra chéo 2 — Khoảng cách vùng đo:** đối chiếu khoảng cách mét của 2 vạch vàng với khoảng cách thật trên đoạn đường (mục 2.4). Lệch lớn → kiểm tra lại `HFOV` rồi căn lại đường chân trời.
5. **Phép kiểm tra chéo 3 — Mức vận tốc hợp lý:** đối chiếu mặt bằng tốc độ chung với thực tế tuyến đường (ví dụ dòng xe đô thị thông thoáng thường quanh `30 – 60 km/h`, kẹt dưới `15 km/h`, đông dưới `30 km/h`). Nếu đa số xe hiện quá cao hoặc quá thấp bất thường, kiểm tra lại `HFOV` và góc cúi trước khi nghĩ tới `k`.
6. **Chỉnh `k` trên video chuẩn:** chạy video có vận tốc thật biết trước, tính `k = vận tốc thật / vận tốc đo trung bình`.
7. **Đánh giá trên video kiểm tra:** chạy các video khác bằng bộ hệ số đã lưu, **không chỉnh lại** giữa chừng.
8. **Lưu bộ hệ số:** lưu tên rõ ràng theo vị trí/mức zoom, ghi chú vận tốc thật và gắn với video tương ứng.

---

## 10. Bảng xử lý nhanh khi gặp tình huống bất thường

| Hiện tượng gặp phải | Nơi cần kiểm tra trước | Cách xử lý |
|---|---|---|
| Vận tốc đo thấp hơn thật gần như đều khắp | `H` tự tính và khoảng cách vùng đo có khớp thực tế không? | Nếu đã khớp: tăng nhẹ `k` (thường do khung xe rộng hơn thân xe). Nếu chưa khớp: sửa góc cúi / `HFOV` theo phép kiểm tra chéo |
| `H` tự tính lệch nhiều so với độ cao camera | Đường chân trời xanh lơ đã căn đúng chưa? | Căn lại góc cúi; kiểm tra lại loại xe / bề rộng xe |
| Khoảng cách vùng đo (mét) lệch so với thực tế | `HFOV` đã đúng chưa? | Nhập lại `HFOV`, sau đó căn lại đường chân trời |
| Phần lớn xe có vận tốc quá cao hoặc quá thấp vô lý | `HFOV` và góc cúi | Tốc độ quá cao: thử tăng `HFOV`; quá thấp: thử giảm `HFOV`; sau đó căn lại chân trời |
| Không thấy đường nét đứt xanh lơ | Đường chân trời nằm ngoài khung hình | Đọc thông báo trên/dưới khung hình; dùng `H` tự tính và khoảng cách vùng đo để kiểm tra |
| Nhiều xe rơi vào "không đo được" (`it_mau`) | Chiều dài vùng đo, tốc độ xe, công tắc "Chạy mượt" | Nới dài vùng đo (từ khoảng `10 m`), tắt "Chạy mượt" khi đánh giá, kiểm tra điểm che khuất |
| Giá trị `H` tự động nhảy lúc mới bắt đầu | Chưa đủ số lượng xe tối thiểu | Bình thường khi mới chạy; sẽ ổn định dần khi có đủ xe |
| Xe dừng/đứng chờ báo `0 km/h` | Ngưỡng `STOP_KMH` (mặc định `2 km/h`) | Đúng hành vi hệ thống; xe dưới `2 km/h` được ghi `0` |
| Hai video cùng chỗ quay nhưng kết quả chênh lệch lớn | Camera bị xê dịch, đổi góc hoặc đổi zoom | Tạo/nạp bộ hệ số riêng cho từng cách đặt camera |

---

## 11. Lưu ý quay video thực nghiệm và viết báo cáo

### Khi quay video bằng điện thoại để đánh giá sai số
- Đặt máy ở vị trí cao, cố định trên giá đỡ/kẹp (tránh cầm tay rung), quay ngang khung hình, nhìn dọc tuyến đường thẳng và tương đối bằng phẳng, thấy được điểm hội tụ/đầu đường xa nếu cần căn chân trời.
- Giữ cố định mức zoom (khuyến nghị `1x`), ghi lại mức zoom, tắt chống rung nếu có thể, khóa phơi sáng/lấy nét nếu máy hỗ trợ.
- Quay clip xe chạy tốc độ ổn định (đọc từ đồng hồ phương tiện, ví dụ `30`, `40`, `50 km/h`) qua vùng đo để có mốc đối chiếu, đồng thời ghi ước lượng độ cao camera và một khoảng cách chuẩn trên đường.
- Chạy đánh giá bằng **file video** (`evaluate.py`), không đánh giá sai số qua luồng camera trực tiếp qua mạng.

### Những điểm nên trình bày thẳng thắn khi báo cáo / bảo vệ
- Số liệu độ nhạy trong tài liệu này đến từ **mô phỏng**; sai số trên video thực tế chịu thêm ảnh hưởng của nhận diện/bám vết, địa hình và độ chính xác của đồng hồ tốc độ đối chứng.
- Mô hình giả định mặt đường phẳng, camera không xoay ngang (`roll = 0`), bỏ qua méo ống kính và xem các xe cùng loại có bề rộng trung bình cố định.
- Góc cúi và `HFOV` được thiết lập thủ công (căn đường chân trời + thông số camera) thay vì tự động ước lượng điểm triệt tiêu như bài báo gốc.
- Với các video tải từ mạng hoặc không có vận tốc thật, không dùng để kết luận độ chính xác của hệ thống.