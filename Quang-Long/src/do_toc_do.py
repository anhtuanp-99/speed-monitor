# =====================================================================
# ĐO TỐC ĐỘ DETECT + TRACK TRÊN MÁY LOCAL (GĐ 5) + XUẤT ENGINE TENSORRT + SO KẾT QUẢ .pt / .engine
#
# Cách chạy (từ thư mục gốc dự án):
#   .venv/Scripts/python src/do_toc_do.py --xuat-engine yolo26s_1280.pt --kich-thuoc-anh 736x1280
#       -> model/yolo26s_736x1280_fp16.engine (xuất ngay trên GPU máy này, ~5-8 phút)
#       Lưu ý: video 16:9 thì xuất ảnh chữ nhật (736x1280, 544x960), không xuất vuông 1280 (phí ~42% cho phần đệm)
#   .venv/Scripts/python src/do_toc_do.py --do "G:/.../model/yolo26s_1280.pt@1280" "model/yolo26s_736x1280_fp16.engine@1280"
#       -> bảng ms / frame từng khâu: đọc frame, detect, lọc box, tracker, FPS tổng
#   .venv/Scripts/python src/do_toc_do.py --so-sanh "G:/.../yolo26s_1280.pt" "model/yolo26s_736x1280_fp16.engine" --kich-thuoc-anh 1280
#       -> % box của .pt có box .engine khớp (cùng lớp, IoU >= 0.9) + chênh conf
#
# Lưu ý:
#  - đo trên video 1080p thật (mặc định IMG_0170) vì app xử lý nguyên ảnh, không thu nhỏ
#  - bỏ 20 frame đầu (khởi động GPU / TensorRT) rồi mới tính giờ
#  - engine gắn với GPU + bản TensorRT: đổi máy / cài lại TensorRT thì phải xuất lại
#  - GTX 1650 không có tensor core nhưng FP16 vẫn nhanh gấp ~2 lần FP32
# =====================================================================
import argparse
import shutil
import sys
import time
from pathlib import Path

import cv2
import numpy as np

thuMucSrc = Path(__file__).resolve().parent
thuMucGoc = thuMucSrc.parent.parent
sys.path.insert(0, str(thuMucSrc))
from tracking_xe import BoTrackXe, docKichThuoc        # noqa: E402

thamSo = argparse.ArgumentParser()
thamSo.add_argument("--du-an", default="G:/My Drive/Object-Detection-Vehicle-Trajectory")
thamSo.add_argument("--video", default="IMG_0170.mp4", help="tên file trong data/test/videos")
thamSo.add_argument("--so-frame", type=int, default=300)
thamSo.add_argument("--kich-thuoc-anh", default="1280", help="1280 hoặc 736x1280 (cao x rộng)")
thamSo.add_argument("--xuat-engine", default=None, help="tên file .pt trong model/ trên Drive")
thamSo.add_argument("--do", nargs="*", default=None, help="danh sách model@imgsz cần đo")
thamSo.add_argument("--so-sanh", nargs=2, default=None, help="2 model (.pt và .engine) cần so kết quả")
args = thamSo.parse_args()

thuMucDuAn = Path(args.du_an)
kichThuocTrain = 1280                                   # imgsz lúc train, nằm trong tên .pt (yolo26s_1280...)
fileTrackerLocal = thuMucSrc.parent / "config" / "tracker_chon.yaml"
fileTrackerChon = fileTrackerLocal if fileTrackerLocal.exists() else thuMucDuAn / "data" / "tracking" / "tracker_chon.yaml"
fileVideo = next(
    (p for p in (Path(args.video), thuMucGoc / "video" / args.video, thuMucDuAn / "data" / "test" / "videos" / args.video) if p.exists()),
    thuMucDuAn / "data" / "test" / "videos" / args.video,
)


def docFrame(soFrame):
    # đọc soFrame frame đầu video vào RAM (đọc từ Drive chậm, không muốn tính vào giờ detect)
    video = cv2.VideoCapture(str(fileVideo))
    dsFrame = []
    t0 = time.perf_counter()
    while len(dsFrame) < soFrame:
        docDuoc, frame = video.read()
        if not docDuoc:
            break
        dsFrame.append(frame)
    msDoc = 1000 * (time.perf_counter() - t0) / max(len(dsFrame), 1)
    video.release()
    print("Video", args.video, ":", len(dsFrame), "frame", dsFrame[0].shape[1], "x", dsFrame[0].shape[0],
          "| đọc + giải mã", round(msDoc, 1), "ms/frame")
    return dsFrame, msDoc


def xuatEngine():
    from ultralytics import YOLO
    filePt = next(
        (p for p in (Path(args.xuat_engine), thuMucGoc / "model" / args.xuat_engine,
                     thuMucGoc / "weights" / args.xuat_engine, thuMucDuAn / "model" / args.xuat_engine) if p.exists()),
        thuMucDuAn / "model" / args.xuat_engine,
    )
    # yolo26s_1280.pt -> yolo26s_736x1280_fp16.engine ; yolo26s_1280_nguoi_di_bo.pt -> yolo26s_nguoi_di_bo_736x1280_fp16.engine
    # Lưu ý: không cắt chỉ lấy "yolo26s" -> model train lại sẽ ghi đè engine của model cũ
    tenEngine = filePt.stem.replace("_" + str(kichThuocTrain), "") + "_" + str(args.kich_thuoc_anh) + "_fp16.engine"
    fileDich = thuMucGoc / "model" / tenEngine
    # Lưu ý: chép .pt xuống ổ local trước -> ultralytics ghi file tạm .onnx / .engine cạnh .pt, không ghi lên Drive
    thuMucTam = thuMucGoc / "model" / "tam_xuat"
    thuMucTam.mkdir(parents=True, exist_ok=True)
    filePtTam = thuMucTam / filePt.name
    shutil.copy2(filePt, filePtTam)
    t0 = time.time()
    fileRa = YOLO(str(filePtTam)).export(format="engine", half=True, imgsz=docKichThuoc(args.kich_thuoc_anh),
                                          workspace=2, batch=1, device=0)
    shutil.move(str(fileRa), str(fileDich))
    print("Đã xuất", fileDich, "sau", round(time.time() - t0), "s")


def doMotModel(fileModel, kichThuocAnh, dsFrame, msDoc):
    boTrack = BoTrackXe(fileModel, fileTrackerChon, kichThuocAnh=kichThuocAnh)
    soKhoiDong = 20
    tg = {"detect": 0.0, "loc": 0.0, "tracker": 0.0}
    soBox = 0
    for i, frame in enumerate(dsFrame):
        if i == soKhoiDong:
            tg = {k: 0.0 for k in tg}
            soBox = 0
            boTrack.reset()
        t0 = time.perf_counter()
        det = boTrack.detectTho(frame)          # .cpu() bên trong chờ GPU xong -> đo đúng
        t1 = time.perf_counter()
        det = boTrack.locDet(det)
        t2 = time.perf_counter()
        dsXe = boTrack.theoDoi(det, frame)
        t3 = time.perf_counter()
        tg["detect"] += t1 - t0
        tg["loc"] += t2 - t1
        tg["tracker"] += t3 - t2
        soBox += len(dsXe)
    soFrameTinh = len(dsFrame) - soKhoiDong
    ms = {k: 1000 * v / soFrameTinh for k, v in tg.items()}
    msTong = sum(ms.values())
    return {"model": Path(fileModel).name, "imgsz": str(boTrack.kichThuocAnh), "ms_doc": round(msDoc, 1),
            "ms_detect": round(ms["detect"], 1), "ms_loc": round(ms["loc"], 2), "ms_tracker": round(ms["tracker"], 1),
            "fps_detect_track": round(1000 / msTong, 1), "fps_ca_doc": round(1000 / (msTong + msDoc), 1),
            "xe_moi_frame": round(soBox / soFrameTinh, 1)}


def soSanh(fileA, fileB, dsFrame):
    # mỗi box của A (.pt) tìm box cùng lớp của B (.engine) có IoU lớn nhất
    boA = BoTrackXe(fileA, fileTrackerChon, kichThuocAnh=args.kich_thuoc_anh)
    boB = BoTrackXe(fileB, fileTrackerChon, kichThuocAnh=args.kich_thuoc_anh)
    tongA, khop, chenhConf, tongB = 0, 0, [], 0
    for frame in dsFrame:
        a = boA.detectTho(frame)
        b = boB.detectTho(frame)
        a = a[a.conf >= 0.25]                    # chỉ so box đủ điểm để tạo track; box 0.1-0.25 nhấp nháy nhiều
        b = b[b.conf >= 0.2]
        tongA += len(a)
        tongB += len(b)
        if len(a) == 0 or len(b) == 0:
            continue
        x1 = np.maximum(a.xyxy[:, None, 0], b.xyxy[None, :, 0])
        y1 = np.maximum(a.xyxy[:, None, 1], b.xyxy[None, :, 1])
        x2 = np.minimum(a.xyxy[:, None, 2], b.xyxy[None, :, 2])
        y2 = np.minimum(a.xyxy[:, None, 3], b.xyxy[None, :, 3])
        giao = np.clip(x2 - x1, 0, None) * np.clip(y2 - y1, 0, None)
        dtA = (a.xyxy[:, 2] - a.xyxy[:, 0]) * (a.xyxy[:, 3] - a.xyxy[:, 1])
        dtB = (b.xyxy[:, 2] - b.xyxy[:, 0]) * (b.xyxy[:, 3] - b.xyxy[:, 1])
        iou = giao / (dtA[:, None] + dtB[None, :] - giao + 1e-9)
        iou[a.cls[:, None] != b.cls[None, :]] = 0
        j = iou.argmax(axis=1)
        tot = iou[np.arange(len(a)), j] >= 0.9
        khop += int(tot.sum())
        chenhConf += list(np.abs(a.conf[tot] - b.conf[j[tot]]))
    print("Box conf >= 0.25 của", Path(fileA).name, ":", tongA, "| khớp", Path(fileB).name, "(cùng lớp, IoU >= 0.9):",
          khop, "=", round(100 * khop / max(tongA, 1), 1), "%")
    print("Chênh conf trung vị", round(float(np.median(chenhConf)), 4) if chenhConf else "-",
          "| p95", round(float(np.percentile(chenhConf, 95)), 4) if chenhConf else "-")


if args.xuat_engine:
    xuatEngine()
if args.do:
    dsFrame, msDoc = docFrame(args.so_frame)
    dsKetQua = []
    for cauHinh in args.do:
        fileModel, _, kichThuoc = cauHinh.rpartition("@")
        dsKetQua.append(doMotModel(fileModel, kichThuoc, dsFrame, msDoc))
        print(dsKetQua[-1])
    import pandas as pd
    print()
    print(pd.DataFrame(dsKetQua).to_markdown(index=False))
if args.so_sanh:
    dsFrame, _ = docFrame(args.so_frame)
    soSanh(args.so_sanh[0], args.so_sanh[1], dsFrame)
