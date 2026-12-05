# =====================================================================
# TRACKING XE DÙNG CHUNG: detector YOLO26 + lọc box + tracker theo data/tracking/tracker_chon.yaml
# Dùng cho app speed-monitor chạy thời gian thực (xem src/chay_speed_monitor.py) và script đo src/thu_tracker.py.
#
# Mỗi frame:
#   1. phatHien(frame) : detect conf 0.1 -> chỉ giữ lớp xe (theo tên lớp) -> bỏ box ngoài vùng mặt đường -> locBoxLongNhau
#   2. theoDoi(det)    : tracker.update -> lấy box detect thật của frame này (không lấy box Kalman)
#                        -> chỉ trả track đã xác nhận (đủ số lần khớp + conf trung bình đủ cao)
#
# Lưu ý:
#  - bước 1-2 giống BƯỚC 2 notebook 04, thêm 3 thứ mới (GĐ 5, 2026-12-02):
#      box detect thật : box Kalman đi chậm sau xe khi xe tăng / giảm tốc -> box "trễ / lệch khỏi xe"
#      xác nhận track  : box ma hay chỉ sống vài frame với conf thấp -> không hiện / không đo tốc độ
#      vùng mặt đường  : giống notebook 05, nhưng lọc TRƯỚC tracker (box ma trên vỉa hè không thành track)
#  - KHÔNG có ghepTrack (BƯỚC 2b notebook 04): phải đợi 2 s sau khi track mất mới biết có nối hay không
#    Thay bằng nối track ONLINE (noi_track): làm ngược lại - lúc 1 ID mới vừa được xác nhận thì nhìn lại các xe
#    mất dấu <= 2 s, xe nào cùng nhóm lớp + vị trí ngoại suy (theo vận tốc 10 frame cuối) khớp thì trả ID cũ
#    -> không phải trễ. Đo 2026-12-02: 11-17% số ID là mảnh tách ra của cùng 1 xe
#  - lop_on_dinh: lớp trả ra = lớp nhiều nhất của ID đến frame này (5-7.5% số ID có lớp nhảy giữa các frame)
#  - tham số đọc từ tracker_chon.yaml; thiếu khoá nào thì dùng mặc định trong macDinhThem
#  - model .engine (TensorRT) dùng y như .pt, nhưng imgsz cố định lúc xuất -> tên engine ghi cỡ ảnh
#    (vd yolo26s_736x1280_fp16.engine = cao 736 x rộng 1280), BoTrackXe tự đọc cỡ ảnh từ tên, bỏ qua kichThuocAnh.
#    Xuất engine ảnh chữ nhật 16:9 thay vì vuông 1280x1280: bớt ~42% phần đệm đen, kết quả giống .pt hơn
#    (.pt cũng tự cắt phần đệm thành 736x1280 khi gặp ảnh 1080p)
# =====================================================================
from pathlib import Path

import numpy as np
import yaml

# tham số thêm (ngoài ultralytics) -> giá trị khi tracker_chon.yaml chưa có
macDinhThem = {
    "loc_box_long_nhau": False,
    "nguong_chua": 0.85,
    "tl_lech_day": 0.25,
    "nguong_iou_trung": 0.7,
    "box_detect_that": True,        # True = trả box detect của frame này thay box Kalman
    "so_lan_xac_nhan": 3,           # track phải khớp >= 3 frame mới hiện (1 = hiện ngay như ultralytics)
    "conf_tb_hien": 0.3,            # và conf trung bình >= 0.3
    "nong_vung_duong": 0.03,        # nới vùng mặt đường ra 3% chiều rộng ảnh (xe sát mép không bị cắt)
    "lop_on_dinh": False,           # True = trả lớp xuất hiện nhiều nhất của ID (không nhảy car <-> truck giữa các frame)
    "noi_track": False,             # True = ID mới vừa xác nhận mà khớp 1 xe vừa mất dấu -> trả lại ID cũ của xe đó
    "noi_khe_toi_da": 60,           # xe mất dấu tối đa 60 frame (2 s) mới còn được nối
    "noi_sai_toi_da": 1.0,          # điểm đáy ID mới cách vị trí ngoại suy của xe cũ < 1.0 chiều cao box
    "nhom_lop": {0: 2, 2: 2, 1: 4, 3: 4, 4: 4},   # chỉ nối trong cùng nhóm: 2 bánh / 4 bánh. Chỉ dùng khi không biết
                                                   # tên lớp; có tên lớp thì nhóm theo tên (tenXe2Banh / tenXe4Banh)
}

# Nhận lớp xe theo TÊN (không theo số thứ tự) -> model train lại đổi thứ tự lớp, thêm lớp person / lớp khác,
# hay dùng model COCO gốc (80 lớp) vẫn chỉ track xe và nhóm 2 / 4 bánh vẫn đúng.
# Lưu ý: model đặt tên lớp lạ (không có trong 2 tập dưới) -> giữ mọi lớp trừ person, coi là 4 bánh (in cảnh báo)
tenXe2Banh = {"bicycle", "motorcycle", "motorbike", "scooter", "xe_may", "xe_dap"}
tenXe4Banh = {"car", "bus", "truck", "van", "pickup", "trailer", "o_to", "xe_buyt", "xe_tai"}


def docKichThuoc(chuoi):
    # "1280" -> 1280 ; "736x1280" -> [736, 1280] (cao x rộng, cách ultralytics nhận imgsz chữ nhật) ; None -> None
    if chuoi is None:
        return None
    chuoi = str(chuoi).lower()
    if "x" in chuoi:
        cao, rong = chuoi.split("x")
        return [int(cao), int(rong)]
    return int(chuoi)


def kichThuocTuTen(fileModel, macDinh):
    # engine có "_<cao>x<rộng>_" trong tên -> dùng đúng cỡ đó, không thì dùng macDinh
    import re
    timThay = re.search(r"_(\d+)x(\d+)_", Path(str(fileModel)).name)
    if timThay:
        return [int(timThay.group(1)), int(timThay.group(2))]
    return macDinh


def docTrackerChon(fileYaml):
    # đọc tracker_chon.yaml (notebook 04 BƯỚC 6) -> dict cài đặt (cả phần của ultralytics lẫn phần xử lý thêm)
    caiDat = yaml.safe_load(Path(fileYaml).read_text(encoding="utf-8"))
    if not caiDat or "tracker_type" not in caiDat:
        raise ValueError("File " + str(fileYaml) + " không có tracker_type -> chạy lại BƯỚC 6 notebook 04")
    for khoa, giaTri in macDinhThem.items():
        caiDat.setdefault(khoa, giaTri)
    return caiDat


def docVungDuong(fileJson):
    # đọc đa giác mặt đường (% chiều rộng, % chiều cao) từ:
    #   data/toc_do/he_so/<video>.json (notebook 05, khoá meta.vung_duong_pct) hoặc file chỉ có khoá vung_duong_pct
    import json
    duLieu = json.loads(Path(fileJson).read_text(encoding="utf-8"))
    vung = duLieu.get("vung_duong_pct") or duLieu.get("meta", {}).get("vung_duong_pct")
    if not vung or len(vung) < 3:
        return None
    return [(float(x), float(y)) for x, y in vung]


def timBoxThua(xyxy, conf, lop, nguongChua=0.85, tlLechDay=0.25, nguongIouTrung=0.7):
    # tìm box thừa trong 1 frame: trả về (mảng True = bỏ, conf mới của các box giữ lại)
    #  - box nằm gọn trong box lớn hơn CÙNG lớp và đáy gần trùng (xe máy không người trong xe máy có người, ...)
    #  - box trùng hẳn (IoU cao) với box KHÁC lớp điểm cao hơn (vd 1 xe vừa là car vừa là truck)
    # Lưu ý: copy từ notebook 04, sửa 1 chỗ thì sửa cả 2
    n = len(xyxy)
    conf = np.asarray(conf, dtype=float)
    lop = np.asarray(lop)
    if n < 2:
        return np.zeros(n, dtype=bool), conf.copy()
    x1 = np.maximum(xyxy[:, None, 0], xyxy[None, :, 0])
    y1 = np.maximum(xyxy[:, None, 1], xyxy[None, :, 1])
    x2 = np.minimum(xyxy[:, None, 2], xyxy[None, :, 2])
    y2 = np.minimum(xyxy[:, None, 3], xyxy[None, :, 3])
    giao = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
    dienTich = (xyxy[:, 2] - xyxy[:, 0]) * (xyxy[:, 3] - xyxy[:, 1])
    iou = giao / (dienTich[:, None] + dienTich[None, :] - giao + 1e-9)
    tlNamTrong = giao / (dienTich[:, None] + 1e-9)              # [i, j] = phần box i nằm trong box j
    caoJ = (xyxy[:, 3] - xyxy[:, 1])[None, :]
    dayGan = np.abs(xyxy[:, 3][:, None] - xyxy[:, 3][None, :]) < tlLechDay * caoJ
    longNhau = (tlNamTrong >= nguongChua) & (lop[:, None] == lop[None, :]) & dayGan & (dienTich[:, None] < dienTich[None, :])
    trungKhacLop = (iou >= nguongIouTrung) & (lop[:, None] != lop[None, :]) & (conf[:, None] < conf[None, :])
    thua = longNhau | trungKhacLop                              # [i, j] = box i thừa vì đã có box j
    np.fill_diagonal(thua, False)
    confMoi = conf.copy()
    for i, j in zip(*np.where(thua)):
        # box giữ lại lấy điểm cao nhất của box bị bỏ -> box ngoài điểm thấp vẫn đủ điểm tạo track mới
        confMoi[j] = max(confMoi[j], conf[i])
    return thua.any(axis=1), confMoi


class BoTrackXe:
    # detect + lọc + track từng frame. capNhat(frame) -> list (x1, y1, x2, y2, id, conf, tên lớp)
    def __init__(self, fileModel, fileTrackerChon, thietBi=None, kichThuocAnh=1280, nguongConf=0.1,
                 vungDuong=None, thayCaiDat=None, napModel=True):
        # vungDuong : list (x %, y %) hoặc None = cả khung hình
        # thayCaiDat: dict ghi đè tracker_chon.yaml (src/thu_tracker.py dùng để dò tham số)
        # napModel  : False = không nạp detector (thu_tracker.py chỉ cho tracker chạy trên box đã cache)
        # kichThuocAnh: None = cỡ ảnh lúc train của model (.pt lưu trong train_args), không đọc được thì 1280
        self.caiDat = docTrackerChon(fileTrackerChon)
        self.caiDat.update(thayCaiDat or {})
        self.kichThuocAnh = kichThuocTuTen(fileModel, docKichThuoc(kichThuocAnh))
        self.nguongConf = nguongConf
        self.coLoc = bool(self.caiDat["loc_box_long_nhau"])
        self.model = None
        self.tenLop = {}
        self.thietBi = thietBi or "cpu"
        if napModel:
            import torch
            from ultralytics import YOLO          # nạp muộn: import file này không cần ultralytics

            if not Path(fileModel).exists():
                raise FileNotFoundError("Không thấy model " + str(fileModel) + " (notebook 03 lưu ở model/ trên Drive)")
            self.thietBi = thietBi or ("cuda:0" if torch.cuda.is_available() else "cpu")
            self.model = YOLO(str(fileModel), task="detect")
            self.tenLop = {int(k): str(v) for k, v in self.model.names.items()}
            if self.kichThuocAnh is None:
                self.kichThuocAnh = (getattr(self.model, "ckpt", None) or {}).get("train_args", {}).get("imgsz")
        if self.kichThuocAnh is None:
            self.kichThuocAnh = 1280
        self.caiDat["device"] = self.thietBi
        self.nhomLopCache = (None, None)       # (tenLop đã tính, {chỉ số lớp xe: 2 / 4})
        self.datVungDuong(vungDuong)
        self.reset()

    def reset(self):
        # tạo tracker MỚI (ID đếm lại từ 1) -> gọi khi đổi video / phát lại từ đầu
        from ultralytics.trackers.track import TRACKER_MAP
        from ultralytics.utils import IterableSimpleNamespace
        self.tracker = TRACKER_MAP[self.caiDat["tracker_type"]](args=IterableSimpleNamespace(**self.caiDat))
        self.thongKeId = {}          # id -> [số lần khớp, tổng conf, frame cuối thấy]
        self.soFrame = 0
        self.doTre = [0.0, 0, 0]     # [tổng độ lệch box Kalman - box detect, số box, số box lệch > 10% chiều cao]
        # nối track online + lớp ổn định: "id tracker" (ultralytics đặt) khác "id trả ra" khi đã nối
        self.daHien = set()          # id tracker đã từng được trả ra (đã qua xác nhận)
        self.doiId = {}              # id tracker -> id trả ra (chỉ có khi khác nhau)
        self.chuId = {}              # id trả ra -> id tracker đang giữ nó
        self.ttRa = {}               # id trả ra -> {"lichSu": [(frame, x đáy, y đáy)], "cao", "cuoi", "demLop"}
        self.idRieng = 10 ** 6       # cấp cho track cũ "sống lại" sau khi đã nhường ID (hiếm)
        self.dsNoi = []              # (frame, id tracker mới, id cũ, sai lệch / chiều cao) -> để kiểm tra

    def datVungDuong(self, vungDuong):
        # đổi vùng mặt đường (None = cả khung). Mặt nạ tạo lại ở frame sau theo đúng kích thước ảnh
        self.vungDuong = vungDuong
        self.matNaDuong = None

    def taoMatNa(self, cao, rong):
        # mặt nạ 0/1 cỡ ảnh: 1 = trong vùng mặt đường đã nới rộng
        import cv2
        diem = (np.array(self.vungDuong) / 100.0 * [rong, cao]).astype(np.int32)
        matNa = np.zeros((cao, rong), dtype=np.uint8)
        cv2.fillPoly(matNa, [diem], 1)
        doNong = int(self.caiDat["nong_vung_duong"] * rong)
        if doNong > 0:
            matNa = cv2.dilate(matNa, np.ones((2 * doNong + 1, 2 * doNong + 1), np.uint8))
        return matNa

    def locVungDuong(self, det):
        # bỏ box có điểm đáy giữa (chỗ bánh xe chạm đường) nằm ngoài vùng mặt đường
        from ultralytics.engine.results import Boxes
        if self.vungDuong is None or len(det) == 0:
            return det
        cao, rong = det.orig_shape[:2]
        if self.matNaDuong is None or self.matNaDuong.shape != (cao, rong):
            self.matNaDuong = self.taoMatNa(cao, rong)
        xDay = np.clip(((det.xyxy[:, 0] + det.xyxy[:, 2]) / 2).astype(int), 0, rong - 1)
        yDay = np.clip(det.xyxy[:, 3].astype(int), 0, cao - 1)
        trong = self.matNaDuong[yDay, xDay] > 0
        return Boxes(det.data[trong], det.orig_shape)

    def locBoxLongNhau(self, det):
        # det: Boxes numpy (x1, y1, x2, y2, conf, lớp) -> Boxes đã bỏ box thừa
        from ultralytics.engine.results import Boxes
        if len(det) < 2:
            return det
        bo, confMoi = timBoxThua(det.xyxy, det.conf, det.cls,
                                 self.caiDat["nguong_chua"], self.caiDat["tl_lech_day"],
                                 self.caiDat["nguong_iou_trung"])
        duLieu = det.data.copy()
        duLieu[:, 4] = confMoi
        return Boxes(duLieu[~bo], det.orig_shape)

    def detectTho(self, frame):
        # chỉ chạy model -> Boxes numpy (chưa lọc). thu_tracker.py cache kết quả bước này
        ketQua = self.model.predict(frame, imgsz=self.kichThuocAnh, conf=self.nguongConf,
                                    device=self.thietBi, verbose=False)[0]
        return ketQua.boxes.cpu().numpy()

    def nhomLop(self):
        # {chỉ số lớp xe: 2 (2 bánh) / 4 (4 bánh)} tính theo TÊN lớp của model ; lớp không phải xe không có trong dict
        # Lưu ý: chưa biết tên lớp (napModel=False mà chưa gán tenLop) -> dùng nhom_lop theo số trong tracker_chon.yaml
        if self.nhomLopCache[0] is self.tenLop:
            return self.nhomLopCache[1]
        if not self.tenLop:
            nhom = {int(k): v for k, v in self.caiDat["nhom_lop"].items()}
        else:
            nhom = {k: 2 if v.lower() in tenXe2Banh else 4 for k, v in self.tenLop.items()
                    if v.lower() in tenXe2Banh | tenXe4Banh}
            if not nhom:
                print("[BoTrackXe] CẢNH BÁO: không lớp nào của model có tên xe quen (", list(self.tenLop.values()),
                      ") -> giữ mọi lớp trừ person, coi là 4 bánh. Sửa tenXe2Banh / tenXe4Banh trong tracking_xe.py")
                nhom = {k: 4 for k, v in self.tenLop.items() if v.lower() != "person"}
        self.nhomLopCache = (self.tenLop, nhom)
        return nhom

    def locDet(self, det):
        # các bước lọc trước tracker: chỉ giữ lớp xe (bỏ person, lớp khác) -> vùng mặt đường -> box lồng nhau
        from ultralytics.engine.results import Boxes
        lopXe = list(self.nhomLop())
        if self.tenLop and len(det):
            det = Boxes(det.data[np.isin(det.cls, lopXe)], det.orig_shape)
        det = self.locVungDuong(det)
        if self.coLoc:
            det = self.locBoxLongNhau(det)
        return det

    def phatHien(self, frame):
        return self.locDet(self.detectTho(frame))

    def timTrackCu(self, xDay, yDay, cao, lop, dangCo):
        # ID mới vừa xác nhận -> id trả ra của xe vừa mất dấu khớp nó nhất (None nếu không có)
        # Lưu ý: chỉ xét xe mất 1..noi_khe_toi_da frame, cùng nhóm lớp, chiều cao box gần bằng (0.6-1.67 lần)
        nhomLop = self.nhomLop()
        idTot, saiTot = None, float(self.caiDat["noi_sai_toi_da"])
        for idRa, tt in self.ttRa.items():
            khe = self.soFrame - tt["cuoi"]
            if idRa in dangCo or khe < 1 or khe > self.caiDat["noi_khe_toi_da"]:
                continue
            lopCu = max(tt["demLop"], key=tt["demLop"].get)
            if nhomLop.get(lopCu, -1) != nhomLop.get(lop, -2) or not 0.6 <= cao / tt["cao"] <= 1 / 0.6:
                continue
            lichSu = np.array(tt["lichSu"])
            vx = vy = 0.0
            if len(lichSu) >= 3:
                vx = np.polyfit(lichSu[:, 0], lichSu[:, 1], 1)[0]
                vy = np.polyfit(lichSu[:, 0], lichSu[:, 2], 1)[0]
            sai = np.hypot(lichSu[-1, 1] + vx * khe - xDay, lichSu[-1, 2] + vy * khe - yDay) / tt["cao"]
            if sai < saiTot:
                idTot, saiTot = idRa, sai
        return idTot, saiTot

    def layIdRa(self, idTrack, xDay, yDay, cao, lop, dangCo):
        # id tracker -> id trả ra (nối vào xe cũ ở lần đầu được hiện nếu noi_track bật)
        if idTrack not in self.daHien:
            self.daHien.add(idTrack)
            if self.caiDat["noi_track"]:
                idCu, sai = self.timTrackCu(xDay, yDay, cao, lop, dangCo)
                if idCu is not None:
                    self.doiId[idTrack] = idCu
                    self.chuId[idCu] = idTrack
                    fCu, xCu, yCu = self.ttRa[idCu]["lichSu"][-1]
                    self.dsNoi.append({"frame": self.soFrame, "id_moi": idTrack, "id_cu": idCu, "sai": round(float(sai), 3),
                                       "frame_cu": fCu, "x_cu": xCu, "y_cu": yCu, "cao_cu": self.ttRa[idCu]["cao"],
                                       "x_moi": xDay, "y_moi": yDay, "cao_moi": cao})
        idRa = self.doiId.get(idTrack, idTrack)
        if self.chuId.setdefault(idRa, idTrack) != idTrack:
            # track cũ tự sống lại (BoT-SORT tìm lại được) sau khi ID của nó đã trao cho track mới -> cấp ID riêng
            self.idRieng += 1
            idRa = self.doiId[idTrack] = self.idRieng
            self.chuId[idRa] = idTrack
        return idRa

    def theoDoi(self, det, frame=None):
        # tracker.update + lấy box detect thật + chỉ giữ track đã xác nhận (+ nối track, lớp ổn định nếu bật)
        # -> list (x1, y1, x2, y2, id, conf, chỉ số lớp)
        # Lưu ý: frame chỉ dùng cho GMC / ReID (đang tắt) -> thu_tracker.py truyền None được
        self.soFrame += 1
        dsTrack = self.tracker.update(det, frame)      # [x1, y1, x2, y2, id, conf, lớp, chỉ số box]
        # xe đang có mặt ở frame này -> không được đem nối cho ID mới
        dangCo = {self.doiId.get(int(t[4]), int(t[4])) for t in dsTrack if int(t[4]) in self.daHien}
        ketQua = []
        for x1, y1, x2, y2, idTrack, diem, lop, chiSo in dsTrack:
            idTrack = int(idTrack)
            tk = self.thongKeId.setdefault(idTrack, [0, 0.0, 0])
            tk[0] += 1
            tk[1] += float(diem)
            tk[2] = self.soFrame
            if tk[0] < self.caiDat["so_lan_xac_nhan"] or tk[1] / tk[0] < self.caiDat["conf_tb_hien"]:
                continue
            if 0 <= int(chiSo) < len(det):
                dx1, dy1, dx2, dy2 = det.xyxy[int(chiSo)]
                # độ trễ box = điểm đáy giữa box Kalman lệch điểm đáy giữa box detect bao nhiêu chiều cao box
                lech = np.hypot((x1 + x2 - dx1 - dx2) / 2, y2 - dy2) / max(dy2 - dy1, 1.0)
                self.doTre[0] += lech
                self.doTre[1] += 1
                self.doTre[2] += lech > 0.1
                if self.caiDat["box_detect_that"]:
                    x1, y1, x2, y2 = dx1, dy1, dx2, dy2
            lop = int(lop)
            xDay, yDay, cao = (x1 + x2) / 2, y2, max(y2 - y1, 1.0)
            idRa = self.layIdRa(idTrack, xDay, yDay, cao, lop, dangCo)
            tt = self.ttRa.setdefault(idRa, {"lichSu": [], "cao": cao, "demLop": {}})
            tt["lichSu"] = tt["lichSu"][-9:] + [(self.soFrame, xDay, yDay)]
            tt["cao"] = 0.8 * tt["cao"] + 0.2 * cao
            tt["cuoi"] = self.soFrame
            tt["demLop"][lop] = tt["demLop"].get(lop, 0) + 1
            if self.caiDat["lop_on_dinh"]:
                lop = max(tt["demLop"], key=tt["demLop"].get)
            ketQua.append((float(x1), float(y1), float(x2), float(y2), idRa, float(diem), lop))
        if self.soFrame % 300 == 0:
            # xoá thống kê của ID đã mất quá lâu (gấp đôi track_buffer) cho khỏi phình bộ nhớ
            hetHan = self.soFrame - 2 * int(self.caiDat.get("track_buffer", 30))
            self.thongKeId = {k: v for k, v in self.thongKeId.items() if v[2] >= hetHan}
            self.ttRa = {k: v for k, v in self.ttRa.items() if v["cuoi"] >= hetHan}
        return ketQua

    def capNhat(self, frame, detTho=None):
        # dùng cho app: detect + lọc + track 1 frame -> list (x1, y1, x2, y2, id, conf, tên lớp)
        # detTho: box detect đã tính sẵn ở luồng khác (src/chay_speed_monitor.py đọc trước) ; None = detect ở đây
        det = self.locDet(detTho if detTho is not None else self.detectTho(frame))
        return [(x1, y1, x2, y2, idTrack, diem, self.tenLop[lop])
                for x1, y1, x2, y2, idTrack, diem, lop in self.theoDoi(det, frame)]
