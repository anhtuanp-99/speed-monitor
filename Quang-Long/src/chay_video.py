# =====================================================================
# CHẠY DETECT + TRACKING TRÊN 1 VIDEO BẤT KỲ (dùng chung cho notebook 07 và 08)
# Các hàm ở đây lo phần "chạy được với mọi thứ": tự tìm thư mục dự án (Colab / máy local), tự chọn model,
# tự chuẩn hoá video lạ (HDR / 10-bit / FPS thay đổi -> 8-bit 30 fps như notebook 01), tự tìm vùng mặt đường.
#
# Lưu ý:
#  - model đổi (train lại, đổi tên lớp, thêm lớp, đổi cỡ ảnh) không cần sửa gì: lớp xe nhận theo TÊN
#    (tracking_xe.tenXe2Banh / tenXe4Banh), cỡ ảnh đọc từ model. Model chỉ cần là model detect của ultralytics.
#  - trên Colab file này + tracking_xe.py đọc từ Drive <dự án>/code/ -> sửa ở src/ thì chép lại lên Drive
#  - tracks CSV cùng cột với notebook 04 (frame, id, x1, y1, x2, y2, conf, lop) + cột ten_lop (tên lớp)
#    -> đọc tên lớp ở ten_lop, KHÔNG tra số lop qua dataset.yaml (model khác có thể khác thứ tự lớp)
# =====================================================================
import json
import re
import shutil
import subprocess
import time
from pathlib import Path

import numpy as np
import pandas as pd

modelMacDinh = "yolo26s_1280.pt"     # model đang dùng (GĐ 5 chốt, docs/05) ; đổi model chính thì sửa ở đây
dsThuMucDuAnGoiY = ["/content/drive/MyDrive/Object-Detection-Vehicle-Trajectory",
                    "G:/My Drive/Object-Detection-Vehicle-Trajectory"]
dsThuMucVideo = ["data/test/videos", "data/processed/videos", "data"]


def timThuMucDuAn(goiY=None):
    # thư mục dự án = thư mục có cả data/ lẫn model/
    for thuMuc in ([goiY] if goiY else []) + dsThuMucDuAnGoiY:
        if (Path(thuMuc) / "data").is_dir() and (Path(thuMuc) / "model").is_dir():
            return Path(thuMuc)
    raise RuntimeError("Không thấy thư mục dự án (cần có data/ và model/). Điền thuMucDuAn ở cell cấu hình")


def coGpu():
    try:
        import torch
        return torch.cuda.is_available()
    except ImportError:
        return False


def chonModel(thuMucDuAn, tenModel=None, thuMucEngine=None):
    # -> (file model .pt, file engine hoặc None, ghi chú)
    # tenModel: None = modelMacDinh ; tên file trong <dự án>/model/ ; hoặc đường dẫn đầy đủ (.pt / .engine / .onnx)
    # Thứ tự khi không thấy: model chỉ định -> modelMacDinh -> .pt mới sửa nhất trong model/ -> yolo26s.pt COCO (ultralytics tự tải)
    # Engine TensorRT (chỉ máy local có GPU): <thuMucEngine>/<tên model bỏ _1280>_<cao>x<rộng>_fp16.engine,
    #   chỉ dùng nếu MỚI HƠN file .pt (train lại ghi đè .pt mà chưa xuất lại engine -> engine cũ, bỏ qua)
    thuMucModel = Path(thuMucDuAn) / "model"
    ten = tenModel or modelMacDinh
    fileModel = Path(ten) if Path(ten).is_absolute() else thuMucModel / ten
    ghiChu = "chỉ định" if tenModel else "mặc định"
    if not fileModel.exists() and (thuMucModel / modelMacDinh).exists():
        fileModel, ghiChu = thuMucModel / modelMacDinh, "không thấy " + ten + " -> dùng model mặc định"
    if not fileModel.exists():
        dsPt = sorted(thuMucModel.glob("*.pt"), key=lambda f: f.stat().st_mtime)
        if dsPt:
            fileModel, ghiChu = dsPt[-1], "không thấy " + ten + " -> lấy .pt mới nhất"
        else:
            fileModel, ghiChu = Path("yolo26s.pt"), "không có model nào -> yolo26s.pt COCO gốc (chưa fine-tune)"
    if fileModel.suffix != ".pt":
        return fileModel, None, ghiChu
    fileEngine = None
    if thuMucEngine and coGpu() and fileModel.exists():
        goc = fileModel.stem.replace("_1280", "")          # cùng cách đặt tên với src/do_toc_do.py --xuat-engine
        dsEngine = [f for f in Path(thuMucEngine).glob(goc + "_*x*_fp16.engine")
                    if re.fullmatch(re.escape(goc) + r"_\d+x\d+_fp16\.engine", f.name)
                    and f.stat().st_mtime > fileModel.stat().st_mtime]
        if dsEngine:
            fileEngine = max(dsEngine, key=lambda f: int(re.search(r"_\d+x(\d+)_", f.name).group(1)))
    return fileModel, fileEngine, ghiChu


def chonTracker(thuMucDuAn):
    # tracker_chon.yaml (repo hoặc Drive) ; chưa có thì BoT-SORT mặc định của ultralytics
    for fileYaml in (Path(__file__).resolve().parent.parent / "config" / "tracker_chon.yaml",
                     Path(thuMucDuAn) / "data" / "tracking" / "tracker_chon.yaml"):
        if fileYaml.exists():
            return fileYaml, "tracker_chon.yaml"
    import ultralytics
    return Path(ultralytics.__file__).parent / "cfg" / "trackers" / "botsort.yaml", "botsort.yaml mặc định (chưa có tracker_chon.yaml)"


def taoBoTrack(fileModel, fileEngine, fileTracker, vungDuong=None):
    # BoTrackXe + chạy thử 1 ảnh đen: engine lỗi (khác GPU / thiếu tensorrt) -> quay về .pt
    from tracking_xe import BoTrackXe
    for f in [fileEngine, fileModel]:
        if f is None:
            continue
        try:
            boTrack = BoTrackXe(f, fileTracker, kichThuocAnh=None, vungDuong=vungDuong)
            boTrack.detectTho(np.zeros((720, 1280, 3), np.uint8))
            return boTrack, Path(f)
        except Exception as loi:
            if f is fileModel:
                raise
            print("Engine", Path(f).name, "lỗi (", str(loi)[:150], ") -> dùng", Path(fileModel).name)


def timVideo(video, thuMucDuAn):
    # tên (không đuôi / có đuôi) hoặc đường dẫn đầy đủ -> Path
    if Path(video).exists():
        return Path(video)
    for thuMuc in dsThuMucVideo:
        for duoi in ["", ".mp4", ".MOV", ".mov", ".avi", ".mkv"]:
            f = Path(thuMucDuAn) / thuMuc / (str(video) + duoi)
            if f.is_file():
                return f
    coSan = sorted({f.stem for t in dsThuMucVideo for f in (Path(thuMucDuAn) / t).glob("*.*")
                    if f.suffix.lower() in [".mp4", ".mov", ".avi", ".mkv"]})
    raise FileNotFoundError("Không thấy video " + str(video) + ". Có sẵn: " + ", ".join(coSan))


def thongTinFfprobe(fileVideo):
    # -> dict pix_fmt, color_transfer, r_frame_rate, avg_frame_rate (rỗng nếu không có ffprobe)
    if shutil.which("ffprobe") is None:
        return {}
    ra = subprocess.run(["ffprobe", "-v", "error", "-select_streams", "v:0", "-show_entries",
                         "stream=pix_fmt,color_transfer,r_frame_rate,avg_frame_rate", "-of", "json", str(fileVideo)],
                        capture_output=True, text=True)
    try:
        return json.loads(ra.stdout)["streams"][0]
    except Exception:
        return {}


def chuanBiVideo(fileVideo, thuMucTam, fpsChuan=30):
    # video lạ -> bản đọc được như dữ liệu train (8-bit SDR, FPS cố định) ; video đã chuẩn hoá thì dùng luôn
    # Cần chuẩn hoá khi: OpenCV không đọc được (HEVC trên Colab), 10-bit / HDR (iPhone), full range (yuvj), FPS thay đổi
    # Lưu ý: cùng chuỗi filter với BƯỚC 2 notebook 01 -> màu giống ảnh đã train ; bản chuẩn hoá để ở thuMucTam
    import cv2
    video = cv2.VideoCapture(str(fileVideo))
    docDuoc = video.read()[0]
    video.release()
    tt = thongTinFfprobe(fileVideo)
    laHdr = tt.get("color_transfer") in ("smpte2084", "arib-std-b67")
    lyDo = [l for l, dk in [("OpenCV không đọc được", not docDuoc), ("HDR", laHdr),
                            ("pix_fmt " + str(tt.get("pix_fmt")), tt and tt.get("pix_fmt") != "yuv420p"),
                            ("FPS thay đổi", tt and tt.get("r_frame_rate") != tt.get("avg_frame_rate"))] if dk]
    if not lyDo:
        return Path(fileVideo), "dùng thẳng"
    if shutil.which("ffmpeg") is None:
        if docDuoc:
            return Path(fileVideo), "nên chuẩn hoá (" + ", ".join(lyDo) + ") nhưng thiếu ffmpeg -> dùng thẳng"
        raise RuntimeError("OpenCV không đọc được " + str(fileVideo) + " và không có ffmpeg để chuyển")
    thuMucTam = Path(thuMucTam)
    thuMucTam.mkdir(parents=True, exist_ok=True)
    fileRa = thuMucTam / (Path(fileVideo).stem + "__chuan.mp4")
    if fileRa.exists() and fileRa.stat().st_mtime > Path(fileVideo).stat().st_mtime:
        return fileRa, "bản chuẩn hoá đã có (" + ", ".join(lyDo) + ")"
    dsFilter = ["fps=" + str(fpsChuan)]
    if laHdr:
        coZscale = "zscale" in subprocess.run(["ffmpeg", "-hide_banner", "-filters"], capture_output=True, text=True).stdout
        dsFilter.append("zscale=t=linear:npl=100,format=gbrpf32le,zscale=p=bt709,tonemap=hable:desat=0,"
                        "zscale=t=bt709:m=bt709:r=tv" if coZscale else "colorspace=all=bt709:iall=bt2020:fast=1")
    dsFilter.append("scale=out_range=tv,format=yuv420p")
    fileDangGhi = fileRa.with_suffix(".part.mp4")
    t0 = time.time()
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(fileVideo), "-vf", ",".join(dsFilter), "-r", str(fpsChuan),
                    "-c:v", "libx264", "-crf", "18", "-preset", "fast", "-an", str(fileDangGhi)], check=True)
    fileDangGhi.replace(fileRa)
    return fileRa, "đã chuẩn hoá (" + ", ".join(lyDo) + ", " + str(round(time.time() - t0)) + " s)"


def timVungDuong(tenVideo, thuMucDuAn):
    # data/toc_do/vung_duong/<video>.json (vẽ bằng src/ve_vung_duong.py) rồi he_so/<video>.json (notebook 05)
    from tracking_xe import docVungDuong
    for thuMuc in ["vung_duong", "he_so"]:
        f = Path(thuMucDuAn) / "data" / "toc_do" / thuMuc / (tenVideo + ".json")
        if f.exists() and docVungDuong(f):
            return docVungDuong(f), str(f)
    return None, "cả khung hình (chưa có file vùng)"


def mauTheoId(idXe):
    # màu cố định cho mỗi ID: đổi màu giữa chừng = đổi ID
    import cv2
    h = (int(idXe) * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def veTracking(anh, dsXe, vet, tiLe, vungDuong=None, dongDau=""):
    # vẽ lên anh (đã thu nhỏ theo tiLe): vùng mặt đường, vệt, box, "ID lớp", dòng thông tin trên cùng
    import cv2
    cao, rong = anh.shape[:2]
    if vungDuong:
        cv2.polylines(anh, [(np.array(vungDuong) / 100.0 * [rong, cao]).astype(np.int32)], True, (255, 0, 255), 1)
    for x1, y1, x2, y2, idXe, _conf, tenLop in dsXe:
        mau = mauTheoId(idXe)
        a1, b1, a2, b2 = (int(v * tiLe) for v in (x1, y1, x2, y2))
        if len(vet.get(idXe, [])) > 1:
            cv2.polylines(anh, [np.array(vet[idXe], np.int32)], False, mau, 2)
        cv2.rectangle(anh, (a1, b1), (a2, b2), mau, 2)
        nhan = str(idXe) + " " + tenLop
        (w, h), _ = cv2.getTextSize(nhan, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
        cv2.rectangle(anh, (a1, b1 - h - 6), (a1 + w + 4, b1), mau, -1)
        cv2.putText(anh, nhan, (a1 + 2, b1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
    if dongDau:
        cv2.rectangle(anh, (0, 0), (rong, 26), (30, 30, 30), -1)
        cv2.putText(anh, dongDau, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
    return anh


def nenH264(fileTam, fileRa, crf=26):
    # OpenCV ghi mp4v (máy nào cũng ghi được) -> ffmpeg chuyển H.264 cho nhẹ + mở được trên trình duyệt / Windows
    if shutil.which("ffmpeg"):
        try:
            subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-i", str(fileTam), "-c:v", "libx264", "-crf", str(crf),
                            "-preset", "veryfast", "-pix_fmt", "yuv420p", str(fileRa)], check=True)
            Path(fileTam).unlink()
            return
        except Exception as loi:
            print("ffmpeg lỗi (", loi, ") -> giữ bản mp4v")
    shutil.move(str(fileTam), str(fileRa))


def chayTracking(boTrack, fileVideo, vungDuong=None, soGiay=None, fileVideoRa=None, rongRa=1280,
                 thuMucAnh=None, inMoiGiay=20):
    # detect + track từng frame -> (bảng tracks, thông tin video)
    # fileVideoRa: None = không xuất video ; thuMucAnh: lưu 4 ảnh chụp (25 / 50 / 75 / 95% video)
    # Lưu ý: thời gian = số frame / FPS (đọc đủ mọi frame, không bỏ frame) -> giống app đọc video file
    import cv2
    boTrack.datVungDuong(vungDuong)
    boTrack.reset()
    video = cv2.VideoCapture(str(fileVideo))
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    if not 1 <= fps <= 240:
        fps = 30.0
    rong, cao = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    soFrameTong = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    soFrameChay = min(soFrameTong, int(soGiay * fps)) if soGiay else soFrameTong
    tiLe = min(1.0, rongRa / rong)
    kichThuocRa = (int(rong * tiLe) // 2 * 2, int(cao * tiLe) // 2 * 2)
    ghi, fileTam = None, None
    if fileVideoRa:
        fileTam = Path(fileVideoRa).with_suffix(".tam.mp4")
        ghi = cv2.VideoWriter(str(fileTam), cv2.VideoWriter_fourcc(*"mp4v"), fps, kichThuocRa)
    mocAnh = {int(soFrameChay * p) for p in (0.25, 0.5, 0.75, 0.95)}
    if thuMucAnh:
        Path(thuMucAnh).mkdir(parents=True, exist_ok=True)
    vet, dsDong, tgXuLy, soFrame, t0 = {}, [], 0.0, 0, time.time()
    while soFrame < soFrameChay:
        docDuoc, frame = video.read()
        if not docDuoc:
            break
        tBatDau = time.perf_counter()
        dsXe = boTrack.capNhat(frame)
        tgXuLy += time.perf_counter() - tBatDau
        for x1, y1, x2, y2, idXe, conf, tenLop in dsXe:
            dsDong.append((soFrame, idXe, x1, y1, x2, y2, conf, tenLop))
        if ghi is not None or soFrame in mocAnh:
            dangCo = {d[4] for d in dsXe}
            for idXe in list(vet):
                if idXe not in dangCo:
                    del vet[idXe]
            for x1, y1, x2, y2, idXe, _c, _l in dsXe:
                vet.setdefault(idXe, []).append((int((x1 + x2) / 2 * tiLe), int(y2 * tiLe)))
                vet[idXe] = vet[idXe][-int(1.5 * fps):]
            anh = cv2.resize(frame, kichThuocRa) if tiLe < 1 else frame
            dongDau = "%s | %5.1f s | %4.1f FPS | dang theo doi %d xe | tong %d ID | noi %d" % (
                Path(fileVideo).stem[:20], soFrame / fps, (soFrame + 1) / max(tgXuLy, 1e-9), len(dsXe),
                len({d[1] for d in dsDong}), len(boTrack.dsNoi))
            veTracking(anh, dsXe, vet, tiLe, vungDuong, dongDau)
            if ghi is not None:
                ghi.write(anh)
            if thuMucAnh and soFrame in mocAnh:
                cv2.imwrite(str(Path(thuMucAnh) / ("anh_%03d.jpg" % round(100 * soFrame / soFrameChay))), anh)
        soFrame += 1
        if inMoiGiay and soFrame % int(inMoiGiay * fps) == 0:
            print(f"  {soFrame / fps:6.1f} / {soFrameChay / fps:.1f} s | {soFrame / (time.time() - t0):4.1f} FPS")
    video.release()
    if ghi is not None:
        ghi.release()
        nenH264(fileTam, fileVideoRa)
    # lop = chỉ số lớp của model (giống tracks CSV notebook 04), ten_lop = tên lớp
    soTheoTen = {v: k for k, v in boTrack.tenLop.items()}
    bang = pd.DataFrame(dsDong, columns=["frame", "id", "x1", "y1", "x2", "y2", "conf", "ten_lop"])
    bang.insert(7, "lop", bang["ten_lop"].map(soTheoTen).fillna(-1).astype(int))
    bang[["x1", "y1", "x2", "y2"]] = bang[["x1", "y1", "x2", "y2"]].round(1)
    bang["conf"] = bang["conf"].round(3)
    thongTin = {"video": str(fileVideo), "rong": rong, "cao": cao, "fps": fps, "so_frame": soFrame,
                "giay": round(soFrame / fps, 2), "fps_detect_track": round(soFrame / max(tgXuLy, 1e-9), 1),
                "so_noi": len(boTrack.dsNoi)}
    return bang, thongTin


def tomTatTracks(bang, fps):
    # bảng tracks -> 1 dòng thống kê + bảng theo ID
    # xe chạy = ID đi được >= 1 lần chiều cao box của nó ; track ngắn = sống < 1 s
    if len(bang) == 0:
        return {"so_id": 0}, pd.DataFrame()
    bang = bang.assign(cx=(bang["x1"] + bang["x2"]) / 2, cao_box=bang["y2"] - bang["y1"])
    nhom = bang.groupby("id")
    theoId = pd.DataFrame({
        "frame_dau": nhom["frame"].min(), "frame_cuoi": nhom["frame"].max(), "so_frame": nhom.size(),
        "giay": (nhom["frame"].max() - nhom["frame"].min() + 1) / fps,
        "di_xa_px": np.hypot(nhom["cx"].last() - nhom["cx"].first(), nhom["y2"].last() - nhom["y2"].first()),
        "cao_box_tv": nhom["cao_box"].median(), "conf_tb": nhom["conf"].mean(), "ten_lop": nhom["ten_lop"].last()})
    theoId["xe_chay"] = theoId["di_xa_px"] >= theoId["cao_box_tv"]
    chay = theoId[theoId["xe_chay"]]
    giay = (bang["frame"].max() + 1) / fps
    tomTat = {"so_id": len(theoId), "xe_chay": len(chay), "xe_chay_phut": round(len(chay) / giay * 60, 1),
              "dung_yen": int((~theoId["xe_chay"]).sum()), "track_ngan_1s": int((theoId["giay"] < 1).sum()),
              "track_xe_chay_tv_giay": round(float(chay["giay"].median()), 1) if len(chay) else 0.0,
              "lop_xe_chay": ", ".join(f"{k} {v}" for k, v in chay["ten_lop"].value_counts().items())}
    return tomTat, theoId
