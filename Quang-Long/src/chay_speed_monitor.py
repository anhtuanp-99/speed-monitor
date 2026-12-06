# =====================================================================
# CHẠY APP SPEED-MONITOR VỚI DETECTOR + TRACKER CỦA QUANG-LONG (YOLO26s + BoT-SORT + lọc box)
# Không sửa code nội bộ speed_monitor/: chỉ thay lớp Detector bằng BoTrackXe (Quang-Long/src/tracking_xe.py)
# hoặc đọc sẵn tracks.csv (--tracks-csv) để test không cần GPU.
#
# Có thể chạy trực tiếp qua main.py / evaluate.py với cờ --detector yolo26:
#   python main.py --detector yolo26
#   python evaluate.py --detector yolo26 --source test1.mp4 --true-speed 40
# Hoặc chạy trực tiếp script này:
#   python Quang-Long/src/chay_speed_monitor.py --source test1.mp4 --true-speed 40
# =====================================================================
import argparse
import csv
import queue
import sys
import threading
from pathlib import Path

import yaml

thuMucSrc = Path(__file__).resolve().parent
thuMucModule = thuMucSrc.parent
thuMucGoc = thuMucModule.parent
thuMucSpeedMonitor = (
    thuMucGoc if (thuMucGoc / "speed_monitor").is_dir()
    else thuMucGoc / "references" / "speed-monitor"
)
duAnMacDinh = Path("G:/My Drive/Object-Detection-Vehicle-Trajectory")
duoiVideo = {".mp4", ".avi", ".mov", ".mkv"}

doiTenLop = {"motorcycle": "motorbike"}        # tên lớp model -> tên speed-monitor dùng để tra bề rộng xe
beRongThem = {"bicycle": 0.6}                  # speed-monitor chưa có bề rộng xe đạp (mét)
xuLyNguyenAnh = True                           # True: không thu nhỏ về 960 px như speed-monitor (detector train @1280)
_ORIG_VIDEO_STREAM = None                      # lưu lớp VideoStream gốc để caiDatDetector gọi nhiều lần vẫn an toàn


def taoParser():
    thamSo = argparse.ArgumentParser(
        prog="chay_speed_monitor.py",
        description="Chạy speed_monitor với YOLO26s + BoT-SORT (hoặc tracks.csv) của Quang-Long.",
        add_help=False,
    )
    thamSo.add_argument("--thiet-bi", default=None, help="cpu / cuda:0 (mặc định tự chọn)")
    thamSo.add_argument("--du-an", default=None,
                        help="thư mục dự án trên Drive nếu dùng dữ liệu Drive (không bắt buộc)")
    thamSo.add_argument("--model", default=None,
                        help="file model .pt / .engine (mặc định tìm trong model/, weights/, Quang-Long/weights/, hoặc Drive)")
    thamSo.add_argument("--tracker", default=None,
                        help="file cấu hình tracker YAML (mặc định Quang-Long/config/tracker_chon.yaml)")
    thamSo.add_argument("--vung-duong", default=None,
                        help="file JSON vùng mặt đường (mặc định tự tìm theo tên video trong Quang-Long/config/vung_duong/)")
    thamSo.add_argument("--tracks-csv", default=None,
                        help="đọc kết quả tracking đã xuất sẵn (tracks.csv), không cần model / GPU")
    thamSo.add_argument("--kich-thuoc-anh", default="1280", help="imgsz của .pt (engine tự đọc cỡ từ tên file)")
    thamSo.add_argument("--thay", nargs="*", default=[], help="ghi đè tracker_chon.yaml, vd new_track_thresh=0.45")
    return thamSo


def timModel(chiDinh, thuMucGocDuAn=thuMucGoc, thuMucDuAn=None):
    if chiDinh:
        p = Path(chiDinh)
        if not p.exists():
            raise FileNotFoundError(f"Không thấy file model: {p}")
        return p
    ungVien = [
        thuMucGocDuAn / "model" / "yolo26s_736x1280_fp16.engine",
        thuMucGocDuAn / "model" / "best1.pt",
        thuMucGocDuAn / "weights" / "best1.pt",
    ]
    if thuMucDuAn is not None:
        ungVien.append(Path(thuMucDuAn) / "model" / "best1.pt")
        ungVien.append(Path(thuMucDuAn) / "model" / "yolo26s_1280.pt")
    for p in ungVien:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Chưa tìm thấy model YOLO26s (.pt / .engine).\n"
        "-> Đặt best1.pt vào weights/ hoặc model/, hoặc truyền --model <đường dẫn file .pt>"
    )


def timTracker(chiDinh, thuMucMod=thuMucModule, thuMucDuAn=None):
    if chiDinh:
        p = Path(chiDinh)
        if not p.exists():
            raise FileNotFoundError(f"Không thấy file tracker: {p}")
        return p
    ungVien = [thuMucMod / "config" / "tracker_chon.yaml"]
    if thuMucDuAn is not None:
        ungVien.append(Path(thuMucDuAn) / "data" / "tracking" / "tracker_chon.yaml")
    for p in ungVien:
        if p.exists():
            return p
    raise FileNotFoundError(
        "Không thấy tracker_chon.yaml (kiểm tra Quang-Long/config/tracker_chon.yaml hoặc truyền --tracker)"
    )


def chonThuMucVideo(thuMucVideoMacDinh, thuMucDuAn=None, chiDinhDuAn=False):
    thuMucDrive = Path(thuMucDuAn) / "data" / "test" / "videos" if thuMucDuAn else None
    if chiDinhDuAn and thuMucDrive and thuMucDrive.is_dir():
        return thuMucDrive
    coVideoLocal = thuMucVideoMacDinh.is_dir() and any(
        p.suffix.lower() in duoiVideo for p in thuMucVideoMacDinh.iterdir() if p.is_file()
    )
    if coVideoLocal or not (thuMucDrive and thuMucDrive.is_dir()):
        return thuMucVideoMacDinh
    return thuMucDrive


def dsThuMucVungMacDinh(thuMucMod=thuMucModule, thuMucDuAn=None):
    ds = [thuMucMod / "config" / "vung_duong"]
    if thuMucDuAn is not None:
        ds.extend([Path(thuMucDuAn) / "data" / "toc_do" / "vung_duong",
                   Path(thuMucDuAn) / "data" / "toc_do" / "he_so"])
    return ds


def timVungDuong(nguon, dsThuMucVung, fileVungChiDinh=None):
    from speed_monitor import video_source
    from tracking_xe import docVungDuong

    if fileVungChiDinh:
        p = Path(fileVungChiDinh)
        if not p.exists():
            raise FileNotFoundError(f"Không thấy file vùng mặt đường: {p}")
        return docVungDuong(p), p
    if not isinstance(nguon, str) or nguon.lower().startswith(video_source.NETWORK_PREFIXES):
        return None, None
    tenVideo = Path(nguon).stem
    for thuMuc in dsThuMucVung:
        fileVung = Path(thuMuc) / (tenVideo + ".json")
        if fileVung.exists():
            vung = docVungDuong(fileVung)
            if vung:
                return vung, fileVung
    return None, None


def taoDetectorTracksCsv(fileCsv, processor_mod):
    class DetectorTracksCsv:
        """Đọc tracks.csv (do chay_video.py / notebook 07 xuất) -> giả làm processor.Detector."""
        def __init__(self):
            self.fileCsv = Path(fileCsv)
            self.device = "csv"
            self.device_text = f"CSV | {self.fileCsv.name}"
            self.theoFrame = {}
            with open(self.fileCsv, encoding="utf-8", newline="") as f:
                for dong in csv.DictReader(f):
                    fr = int(float(dong["frame"]))
                    idXe = int(float(dong["id"]))
                    x1, y1 = float(dong["x1"]), float(dong["y1"])
                    x2, y2 = float(dong["x2"]), float(dong["y2"])
                    tenLop = (dong.get("ten_lop") or "").strip().lower()
                    tenLop = doiTenLop.get(tenLop, tenLop or "unknown")
                    self.theoFrame.setdefault(fr, []).append(
                        processor_mod.Detection(idXe, tenLop, (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1)
                    )
            self.soFrame = 0
            print(f"[DetectorTracksCsv] {self.fileCsv} | {len(self.theoFrame)} frame có xe")

        def reset(self):
            self.soFrame = 0

        def detect(self, frame):
            ketQua = self.theoFrame.get(self.soFrame, [])
            self.soFrame += 1
            return ketQua

    return DetectorTracksCsv


def caiDatDetector(model=None, tracker=None, vung_duong=None, tracks_csv=None,
                   thiet_bi=None, du_an=None, kich_thuoc_anh="1280", thay=None):
    """Cài BoTrackXe (hoặc DetectorTracksCsv) làm detector cho speed_monitor trước khi chạy App/evaluate."""
    global _ORIG_VIDEO_STREAM
    if not (thuMucSpeedMonitor / "speed_monitor").is_dir():
        sys.exit("Chưa có thư mục speed_monitor tại " + str(thuMucSpeedMonitor))
    if str(thuMucSpeedMonitor) not in sys.path:
        sys.path.insert(0, str(thuMucSpeedMonitor))
    if str(thuMucSrc) not in sys.path:
        sys.path.insert(0, str(thuMucSrc))

    thayCaiDat = {}
    for cap in (thay or []):
        khoa, _, giaTri = cap.partition("=")
        thayCaiDat[khoa] = yaml.safe_load(giaTri)      # "0.45" -> 0.45, "true" -> True

    chiDinhDuAn = du_an is not None
    thuMucDuAn = Path(du_an) if chiDinhDuAn else (duAnMacDinh if duAnMacDinh.exists() else None)

    from speed_monitor import config as cauHinhSM
    from speed_monitor import processor
    from speed_monitor import video_source

    if _ORIG_VIDEO_STREAM is None:
        _ORIG_VIDEO_STREAM = video_source.VideoStream

    cauHinhSM.VIDEO_DIR = chonThuMucVideo(cauHinhSM.VIDEO_DIR, thuMucDuAn, chiDinhDuAn)
    cauHinhSM.VEHICLE_WIDTH_M.update(beRongThem)
    if xuLyNguyenAnh:
        cauHinhSM.PROCESS_WIDTH = 100000
    if thiet_bi:
        cauHinhSM.DEVICE = thiet_bi

    if tracks_csv:
        fileCsv = Path(tracks_csv)
        if not fileCsv.exists():
            sys.exit(f"Không thấy file tracks CSV: {fileCsv}")
        processor.Detector = taoDetectorTracksCsv(fileCsv, processor)
        video_source.VideoStream = _ORIG_VIDEO_STREAM
        return

    try:
        fileModel = timModel(model, thuMucGoc, thuMucDuAn)
        fileTrackerChon = timTracker(tracker, thuMucModule, thuMucDuAn)
    except FileNotFoundError as loi:
        sys.exit(str(loi))

    dsThuMucVung = dsThuMucVungMacDinh(thuMucModule, thuMucDuAn)
    if vung_duong and not Path(vung_duong).exists():
        sys.exit(f"Không thấy file vùng mặt đường: {vung_duong}")

    from tracking_xe import BoTrackXe

    detectorDangChay = []

    class DetectorXe:
        # giả làm processor.Detector của speed-monitor: cùng tên hàm detect / reset, trả list processor.Detection
        def __init__(self):
            self.boTrack = BoTrackXe(fileModel, fileTrackerChon, thietBi=cauHinhSM.DEVICE,
                                     kichThuocAnh=kich_thuoc_anh, thayCaiDat=thayCaiDat)
            self.device = self.boTrack.thietBi
            self.device_text = ("GPU " if self.device.startswith("cuda") else "CPU ") + "| " + fileModel.name + " + " \
                + self.boTrack.caiDat["tracker_type"] + (" + lọc box" if self.boTrack.coLoc else "")
            print("[DetectorXe]", self.device_text, "| lớp:", self.boTrack.tenLop)
            self.detSan = None
            detectorDangChay[:] = [self]

        def reset(self):
            self.boTrack.reset()

        def datNguon(self, nguon):
            vung, fileVung = timVungDuong(nguon, dsThuMucVung, vung_duong)
            self.boTrack.datVungDuong(vung)
            print("[DetectorXe] vùng mặt đường:", fileVung if fileVung else "cả khung hình")

        def detect(self, frame):
            dsXe = []
            detTho = self.detSan[1] if self.detSan is not None and self.detSan[0] is frame else None
            for x1, y1, x2, y2, idTrack, _diem, tenLop in self.boTrack.capNhat(frame, detTho):
                dsXe.append(processor.Detection(idTrack, doiTenLop.get(tenLop, tenLop),
                                                (x1 + x2) / 2, (y1 + y2) / 2, x2 - x1, y2 - y1))
            return dsXe

    class VideoStreamBaoNguon(_ORIG_VIDEO_STREAM):
        # VideoStream của speed-monitor + nạp vùng mặt đường + đọc/detect trước ở luồng phụ cho video file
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

    processor.Detector = DetectorXe
    video_source.VideoStream = VideoStreamBaoNguon


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    thamSo = taoParser()

    if not (thuMucSpeedMonitor / "speed_monitor").is_dir():
        sys.exit("Chưa có thư mục speed_monitor tại " + str(thuMucSpeedMonitor))
    if str(thuMucSpeedMonitor) not in sys.path:
        sys.path.insert(0, str(thuMucSpeedMonitor))
    if str(thuMucSrc) not in sys.path:
        sys.path.insert(0, str(thuMucSrc))

    if any(a in ("-h", "--help") for a in argv):
        print(thamSo.format_help())
        print("--- Tham số dòng lệnh của evaluate.py (chuyển thẳng sang speed_monitor) ---")
        import evaluate
        evaluate.parse_args(["--help"])
        return

    thamSoRieng, conLai = thamSo.parse_known_args(argv)
    caiDatDetector(
        model=thamSoRieng.model,
        tracker=thamSoRieng.tracker,
        vung_duong=thamSoRieng.vung_duong,
        tracks_csv=thamSoRieng.tracks_csv,
        thiet_bi=thamSoRieng.thiet_bi,
        du_an=thamSoRieng.du_an,
        kich_thuoc_anh=thamSoRieng.kich_thuoc_anh,
        thay=thamSoRieng.thay,
    )

    if any(a in ("--source", "--list-presets") or a.startswith("--source=") for a in conLai):
        import evaluate
        evaluate.main(conLai)
    else:
        from speed_monitor.app import App
        App().mainloop()


if __name__ == "__main__":
    main()
