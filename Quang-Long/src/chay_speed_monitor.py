# =====================================================================
# CHẠY APP SPEED-MONITOR (references/speed-monitor) VỚI DETECTOR + TRACKER CỦA DỰ ÁN
# Không sửa code speed-monitor: chỉ thay lớp Detector (YOLOv8 + ByteTrack) bằng YOLO26s + BoT-SORT + lọc box
# (src/tracking_xe.py), phần tính tốc độ / giao diện / ghi CSV giữ nguyên.
#
# Cách chạy (từ thư mục gốc dự án, dùng python của .venv):
#   .venv/Scripts/python src/chay_speed_monitor.py                                   -> mở giao diện
#   .venv/Scripts/python src/chay_speed_monitor.py --source IMG_0170.mp4 --true-speed 40   -> dòng lệnh (evaluate.py)
#   thêm --thiet-bi cpu để ép chạy CPU ; --du-an <thư mục> nếu Drive không nằm ở G:/My Drive
#   --thay new_track_thresh=0.45 conf_tb_hien=0.35 : thử tham số khác tracker_chon.yaml mà không sửa file
#   --model <file .pt / .engine> để chọn model khác ; --kich-thuoc-anh 960 nếu dùng .pt ở 960 (engine tự đọc cỡ ảnh từ tên file)
#
# Lưu ý:
#  - model + tracker_chon.yaml đọc từ Drive (Drive for Desktop), video ở data/test/videos hiện sẵn trong danh sách "Video mẫu"
#  - mặc định dùng model/yolo26s_736x1280_fp16.engine (TensorRT, src/do_toc_do.py --xuat-engine tạo ra) nếu có,
#    không thì yolo26s_1280.pt. Engine chỉ chạy trên đúng GPU + bản TensorRT đã xuất ra nó
#  - vùng mặt đường: mở video X thì tự tìm data/toc_do/vung_duong/X.json rồi data/toc_do/he_so/X.json
#    (notebook 05 lưu ở meta.vung_duong_pct) -> box ngoài vùng bị bỏ trước tracker. Không có file -> cả khung.
#    Video / camera mới: vẽ bằng src/ve_vung_duong.py
#  - tên lớp: model của mình là "motorcycle", speed-monitor tra bề rộng xe theo "motorbike" -> đổi tên ở đây,
#    nếu không xe máy không góp vào tự tính độ cao camera H
#  - KHÔNG có bước ghép track như notebook 05 (cần trễ 2 s)
#  - hệ số camera (góc cúi, HFOV, k) chỉnh trong tab "Hệ số"; notebook 05 có lưu bộ hệ số tự tính cho từng video
#    ở data/toc_do/he_so/*.json -> chép vào references/speed-monitor/presets/ là chọn được trong app
# =====================================================================
import argparse
import queue
import sys
import threading
from pathlib import Path

import yaml

thuMucSrc = Path(__file__).resolve().parent
thuMucGoc = thuMucSrc.parent.parent
thuMucSpeedMonitor = (
    thuMucGoc if (thuMucGoc / "speed_monitor").is_dir()
    else thuMucGoc / "references" / "speed-monitor"
)
doiTenLop = {"motorcycle": "motorbike"}        # tên lớp model -> tên speed-monitor dùng để tra bề rộng xe
beRongThem = {"bicycle": 0.6}                  # speed-monitor chưa có bề rộng xe đạp (mét)
xuLyNguyenAnh = True                           # True: không thu nhỏ về 960 px như speed-monitor (detector train @1280)

thamSo = argparse.ArgumentParser(add_help=False)
thamSo.add_argument("--thiet-bi", default=None, help="cpu / cuda:0 (mặc định tự chọn)")
thamSo.add_argument("--du-an", default="G:/My Drive/Object-Detection-Vehicle-Trajectory",
                    help="thư mục dự án trên Drive (có model/ và data/)")
thamSo.add_argument("--model", default=None, help="file model .pt / .engine (mặc định engine nếu có)")
thamSo.add_argument("--kich-thuoc-anh", default="1280", help="imgsz của .pt (engine tự đọc cỡ từ tên file)")
thamSo.add_argument("--thay", nargs="*", default=[], help="ghi đè tracker_chon.yaml, vd new_track_thresh=0.45")
thamSoRieng, conLai = thamSo.parse_known_args()
thayCaiDat = {}
for cap in thamSoRieng.thay:
    khoa, _, giaTri = cap.partition("=")
    thayCaiDat[khoa] = yaml.safe_load(giaTri)      # "0.45" -> 0.45, "true" -> True

thuMucDuAn = Path(thamSoRieng.du_an)
if thamSoRieng.model:
    fileModel = Path(thamSoRieng.model)
else:
    fileModel = thuMucGoc / "model" / "yolo26s_736x1280_fp16.engine"
    if not fileModel.exists():
        fileModel = thuMucDuAn / "model" / "yolo26s_1280.pt"
fileTrackerChon = thuMucDuAn / "data" / "tracking" / "tracker_chon.yaml"
dsThuMucVung = [thuMucDuAn / "data" / "toc_do" / "vung_duong", thuMucDuAn / "data" / "toc_do" / "he_so"]
for canCo in [thuMucSpeedMonitor / "speed_monitor", fileModel, fileTrackerChon]:
    if not canCo.exists():
        sys.exit("Chưa có " + str(canCo))

sys.path.insert(0, str(thuMucSpeedMonitor))
sys.path.insert(0, str(thuMucSrc))
from speed_monitor import config as cauHinhSM      # noqa: E402
from speed_monitor import processor               # noqa: E402
from speed_monitor import video_source            # noqa: E402
from tracking_xe import BoTrackXe, docVungDuong    # noqa: E402

cauHinhSM.VIDEO_DIR = thuMucDuAn / "data" / "test" / "videos"
cauHinhSM.VEHICLE_WIDTH_M.update(beRongThem)
if xuLyNguyenAnh:
    cauHinhSM.PROCESS_WIDTH = 100000
if thamSoRieng.thiet_bi:
    cauHinhSM.DEVICE = thamSoRieng.thiet_bi

detectorDangChay = []        # DetectorXe đang chạy (để nguồn video báo vùng mặt đường cho nó)


def timVungDuong(nguon):
    # nguồn video -> đa giác mặt đường theo tên file (None nếu là camera hoặc chưa có file vùng)
    if not isinstance(nguon, str) or nguon.lower().startswith(video_source.NETWORK_PREFIXES):
        return None, None
    tenVideo = Path(nguon).stem
    for thuMuc in dsThuMucVung:
        fileVung = thuMuc / (tenVideo + ".json")
        if fileVung.exists():
            vung = docVungDuong(fileVung)
            if vung:
                return vung, fileVung
    return None, None


class DetectorXe:
    # giả làm processor.Detector của speed-monitor: cùng tên hàm detect / reset, trả list processor.Detection
    def __init__(self):
        self.boTrack = BoTrackXe(fileModel, fileTrackerChon, thietBi=cauHinhSM.DEVICE,
                                 kichThuocAnh=thamSoRieng.kich_thuoc_anh, thayCaiDat=thayCaiDat)
        self.device = self.boTrack.thietBi
        self.device_text = ("GPU " if self.device.startswith("cuda") else "CPU ") + "| " + fileModel.name + " + " \
            + self.boTrack.caiDat["tracker_type"] + (" + lọc box" if self.boTrack.coLoc else "")
        print("[DetectorXe]", self.device_text, "| lớp:", self.boTrack.tenLop)
        self.detSan = None            # (frame, box detect) do luồng đọc trước của VideoStreamBaoNguon tính sẵn
        detectorDangChay[:] = [self]

    def reset(self):
        self.boTrack.reset()

    def datNguon(self, nguon):
        vung, fileVung = timVungDuong(nguon)
        self.boTrack.datVungDuong(vung)
        print("[DetectorXe] vùng mặt đường:", fileVung if fileVung else "cả khung hình")

    def detect(self, frame):
        dsXe = []
        detTho = self.detSan[1] if self.detSan is not None and self.detSan[0] is frame else None
        for x1, y1, x2, y2, idTrack, _diem, tenLop in self.boTrack.capNhat(frame, detTho):
            dsXe.append(processor.Detection(idTrack, doiTenLop.get(tenLop, tenLop),
                                            (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
        return dsXe


class VideoStreamBaoNguon(video_source.VideoStream):
    # VideoStream của speed-monitor + 2 thứ thêm:
    #  - báo nguồn cho DetectorXe để nạp vùng mặt đường của video đó
    #    Lưu ý: app và evaluate.py đều reset pipeline TRƯỚC khi mở nguồn -> phải đặt vùng ở đây, không ở reset()
    #  - video file: 1 luồng phụ đọc + giải mã + DETECT trước tối đa 8 frame -> GPU detect frame sau trong lúc luồng
    #    chính track / tính tốc độ / vẽ frame trước (~10 ms CPU). Đo GTX 1650, engine 736x1280: 25.6 FPS (đọc tuần tự)
    #    -> 27.5 (chỉ đọc trước) -> xem docs/05 (đọc + detect trước). Mốc thời gian vẫn = số frame đã lấy / FPS.
    #    Camera giữ nguyên cách cũ (đọc frame mới nhất lúc cần).
    #    Lưu ý: chỉ luồng phụ gọi model khi đang đọc trước -> không có 2 luồng cùng chạy TensorRT
    soFrameDocTruoc = 8

    def __init__(self, source):
        super().__init__(source)
        for detector in detectorDangChay:
            detector.datNguon(source)
        self.hangDoi = None
        self.hetVideo = False
        if self.is_file:
            self.batDocTruoc()

    def batDocTruoc(self):
        self.hangDoi = queue.Queue(maxsize=self.soFrameDocTruoc)
        self.dungDoc = threading.Event()
        self.luongDoc = threading.Thread(target=self.docLienTuc, daemon=True)
        self.luongDoc.start()

    def docLienTuc(self):
        # chạy ở luồng phụ: chỉ luồng này đụng vào self.cap khi đang đọc trước
        while not self.dungDoc.is_set():
            docDuoc, frame = self.cap.read()
            detTho = None
            if docDuoc and detectorDangChay:
                detTho = detectorDangChay[0].boTrack.detectTho(frame)
            while not self.dungDoc.is_set():
                try:
                    self.hangDoi.put((docDuoc, frame, detTho), timeout=0.1)
                    break
                except queue.Full:
                    continue
            if not docDuoc:
                break

    def tatDocTruoc(self):
        if self.hangDoi is not None:
            self.dungDoc.set()
            self.luongDoc.join(timeout=2)
            self.hangDoi = None

    def read(self):
        if self.hangDoi is None:
            return super().read()
        if self.hetVideo:
            return False, None, 0.0
        docDuoc, frame, detTho = self.hangDoi.get()
        if not docDuoc:
            self.hetVideo = True
            return False, None, 0.0
        for detector in detectorDangChay:
            detector.detSan = (frame, detTho)
        self.frames_read += 1
        return True, frame, (self.frames_read - 1) / self.fps

    def skip(self, n):
        # bỏ n frame = lấy ra khỏi hàng đợi mà không xử lý (MAX_FRAME_SKIP > 0 mới gọi tới)
        if self.hangDoi is None:
            return super().skip(n)
        daBo = 0
        for _ in range(max(0, n)):
            if self.hetVideo:
                break
            docDuoc, _frame, _det = self.hangDoi.get()
            if not docDuoc:
                self.hetVideo = True
                break
            self.frames_read += 1
            daBo += 1
        return daBo

    def restart(self):
        coDocTruoc = self.hangDoi is not None
        self.tatDocTruoc()
        super().restart()
        self.hetVideo = False
        if coDocTruoc:
            self.batDocTruoc()

    def release(self):
        self.tatDocTruoc()
        super().release()


# SpeedPipeline nạp Detector bằng "from .processor import Detector" lúc tạo -> thay ở đây là đủ
processor.Detector = DetectorXe
# camera_worker / evaluate.py "from ...video_source import VideoStream" lúc import -> phải thay TRƯỚC khi import 2 file đó
video_source.VideoStream = VideoStreamBaoNguon

if __name__ == "__main__":
    if any(a in ("--source", "--list-presets") or a.startswith("--source=") for a in conLai):
        import evaluate                           # evaluate.py của speed-monitor, tham số giữ nguyên
        evaluate.main(conLai)
    else:
        from speed_monitor.app import App
        App().mainloop()
