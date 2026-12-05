# =====================================================================
# DEMO DETECTION + TRACKING TRÊN LOẠT VIDEO (trước khi giao cho bên thuật toán tốc độ)
# Mỗi video -> 1 video có vẽ: box + "ID lớp" (màu theo ID: đổi màu = đổi ID), vệt đường đi 1.5 s, vùng mặt đường,
# dòng trên cùng: tên video, giây, FPS xử lý, số xe đang theo dõi, tổng ID, số lần nối track.
# Cuối cùng in + lưu bảng tổng kết (demo/tong_ket.csv) và 1 ảnh chụp giữa mỗi video (demo/anh/).
#
# Cách chạy (từ thư mục gốc dự án):
#   .venv/Scripts/python src/demo_tracking.py                       -> 9 video ngày chưa dùng để chỉnh tracker
#   .venv/Scripts/python src/demo_tracking.py --video IMG_0169 IMG_9468 --khong-vung   -> chạy cả khung (so sánh)
#
# Lưu ý:
#  - đúng như app: model engine + tracker_chon.yaml + vùng mặt đường của video (data/toc_do/vung_duong/ rồi he_so/)
#  - FPS ở đây = detect + track tuần tự (không có luồng đọc trước như app -> app nhanh hơn ~1.3 lần)
#  - "xe chạy" trong bảng = ID đi được >= 1 lần chiều cao box của nó (giống "xe thật" của thu_tracker.py, bỏ điều kiện vùng)
#  - video ra thu nhỏ còn rộng 1280 cho nhẹ; demo/ không commit
# =====================================================================
import argparse
import collections
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import pandas as pd

thuMucSrc = Path(__file__).resolve().parent
thuMucGoc = thuMucSrc.parent.parent
sys.path.insert(0, str(thuMucSrc))
from tracking_xe import BoTrackXe, docVungDuong        # noqa: E402

dsVideoMacDinh = ["IMG_0169", "IMG_0172", "IMG_0173", "IMG_9468", "IMG_9471", "IMG_9472",
                  "1K79VO8I8_6FAK6C", "1K79VO8LS_6FAK6C", "1K79VO8PD_6FAK6C"]
thamSo = argparse.ArgumentParser()
thamSo.add_argument("--video", nargs="*", default=dsVideoMacDinh, help="tên video (không đuôi)")
thamSo.add_argument("--du-an", default="G:/My Drive/Object-Detection-Vehicle-Trajectory")
thamSo.add_argument("--model", default=str(thuMucGoc / "model" / "yolo26s_736x1280_fp16.engine"))
thamSo.add_argument("--ra", default=str(thuMucGoc / "demo"))
thamSo.add_argument("--khong-vung", action="store_true", help="bỏ vùng mặt đường (cả khung hình)")
thamSo.add_argument("--rong-ra", type=int, default=1280)
args = thamSo.parse_args()

thuMucDuAn = Path(args.du_an)
thuMucRa = Path(args.ra)
(thuMucRa / "anh").mkdir(parents=True, exist_ok=True)
hauTo = "_khong_vung" if args.khong_vung else ""


def timVideo(ten):
    for thuMuc in ["processed/videos", "test/videos"]:
        f = thuMucDuAn / "data" / thuMuc / (ten + ".mp4")
        if f.exists():
            return f
    sys.exit("Không thấy video " + ten)


def timVung(ten):
    for thuMuc in ["vung_duong", "he_so"]:
        f = thuMucDuAn / "data" / "toc_do" / thuMuc / (ten + ".json")
        if f.exists():
            return docVungDuong(f), f.parent.name
    return None, "-"


def mauTheoId(idXe):
    # màu cố định cho mỗi ID (sáng, dễ nhìn trên nền đường)
    h = (int(idXe) * 47) % 180
    return tuple(int(c) for c in cv2.cvtColor(np.uint8([[[h, 220, 255]]]), cv2.COLOR_HSV2BGR)[0, 0])


def moGhiVideo(fileRa, fps, kichThuoc):
    # avc1 (H.264) mở được trên mọi máy; bản OpenCV không có thì dùng mp4v (VLC mở được)
    for ma in ["avc1", "mp4v"]:
        ghi = cv2.VideoWriter(str(fileRa), cv2.VideoWriter_fourcc(*ma), fps, kichThuoc)
        if ghi.isOpened():
            return ghi
    sys.exit("Không mở được VideoWriter")


boTrack = BoTrackXe(args.model, thuMucDuAn / "data" / "tracking" / "tracker_chon.yaml")
dsTongKet = []
for tenVideo in args.video:
    vung, nguonVung = (None, "không dùng") if args.khong_vung else timVung(tenVideo)
    boTrack.datVungDuong(vung)
    boTrack.reset()
    video = cv2.VideoCapture(str(timVideo(tenVideo)))
    fps = video.get(cv2.CAP_PROP_FPS) or 30.0
    soFrameTong = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
    rong, cao = int(video.get(cv2.CAP_PROP_FRAME_WIDTH)), int(video.get(cv2.CAP_PROP_FRAME_HEIGHT))
    tiLe = min(1.0, args.rong_ra / rong)
    kichThuocRa = (int(rong * tiLe) // 2 * 2, int(cao * tiLe) // 2 * 2)
    ghi = moGhiVideo(thuMucRa / (tenVideo + hauTo + ".mp4"), fps, kichThuocRa)
    if vung:
        duongVien = (np.array(vung) / 100.0 * kichThuocRa).astype(np.int32)
    vet = collections.defaultdict(lambda: collections.deque(maxlen=int(1.5 * fps)))
    thongKe = {}                 # id -> [frame đầu, frame cuối, số frame, x0, y0, x, y, [cao], lớp]
    tgXuLy, soFrame = 0.0, 0
    while True:
        docDuoc, frame = video.read()
        if not docDuoc:
            break
        t0 = time.perf_counter()
        dsXe = boTrack.capNhat(frame)
        tgXuLy += time.perf_counter() - t0
        soFrame += 1
        anh = cv2.resize(frame, kichThuocRa) if tiLe < 1 else frame
        if vung:
            cv2.polylines(anh, [duongVien], True, (255, 0, 255), 1)
        dangCo = set()
        for x1, y1, x2, y2, idXe, _conf, tenLop in dsXe:
            dangCo.add(idXe)
            tk = thongKe.setdefault(idXe, [soFrame, soFrame, 0, (x1 + x2) / 2, y2, 0, 0, [], tenLop])
            tk[1], tk[2], tk[5], tk[6], tk[8] = soFrame, tk[2] + 1, (x1 + x2) / 2, y2, tenLop
            tk[7].append(y2 - y1)
            mau = mauTheoId(idXe)
            a1, b1, a2, b2 = (int(v * tiLe) for v in (x1, y1, x2, y2))
            vet[idXe].append(((a1 + a2) // 2, b2))
            cv2.polylines(anh, [np.array(vet[idXe], np.int32)], False, mau, 2)
            cv2.rectangle(anh, (a1, b1), (a2, b2), mau, 2)
            nhan = str(idXe) + " " + tenLop
            (w, h), _ = cv2.getTextSize(nhan, cv2.FONT_HERSHEY_SIMPLEX, 0.45, 1)
            cv2.rectangle(anh, (a1, b1 - h - 6), (a1 + w + 4, b1), mau, -1)
            cv2.putText(anh, nhan, (a1 + 2, b1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        for idCu in [k for k in vet if k not in dangCo]:
            del vet[idCu]
        dong = "%s | %5.1f s | xu ly %4.1f FPS | dang theo doi %d xe | tong %d ID | noi %d" % (
            tenVideo[:20], soFrame / fps, soFrame / max(tgXuLy, 1e-9), len(dsXe), len(thongKe), len(boTrack.dsNoi))
        cv2.rectangle(anh, (0, 0), (kichThuocRa[0], 26), (30, 30, 30), -1)
        cv2.putText(anh, dong, (8, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        ghi.write(anh)
        if soFrame == soFrameTong // 2:
            cv2.imwrite(str(thuMucRa / "anh" / (tenVideo + hauTo + ".jpg")), anh)
    video.release()
    ghi.release()

    # tổng kết theo ID
    dsId = pd.DataFrame([{"giay": (v[1] - v[0] + 1) / fps, "di_xa": np.hypot(v[5] - v[3], v[6] - v[4]),
                          "cao": float(np.median(v[7])), "lop": v[8]} for v in thongKe.values()])
    chay = dsId[dsId["di_xa"] >= dsId["cao"]] if len(dsId) else dsId
    dsTongKet.append({
        "video": tenVideo, "giay": round(soFrame / fps, 1), "anh": str(rong) + "x" + str(cao), "vung": nguonVung,
        "fps_detect_track": round(soFrame / max(tgXuLy, 1e-9), 1), "so_id": len(dsId), "xe_chay": len(chay),
        "xe_chay_phut": round(len(chay) / (soFrame / fps / 60), 1),
        "track_ngan_1s": int((dsId["giay"] < 1).sum()) if len(dsId) else 0,
        "dung_yen": int(len(dsId) - len(chay)), "track_dai_tv_giay": round(float(chay["giay"].median()), 1) if len(chay) else 0,
        "so_noi": len(boTrack.dsNoi),
        "lop_xe_chay": ", ".join(k + " " + str(v) for k, v in chay["lop"].value_counts().items()) if len(chay) else ""})
    print(dsTongKet[-1])

bang = pd.DataFrame(dsTongKet)
fileBang = thuMucRa / ("tong_ket" + hauTo + ".csv")
bang.to_csv(fileBang, index=False)
print()
print(bang.drop(columns=["lop_xe_chay"]).to_markdown(index=False))
print("\nVideo + ảnh ở", thuMucRa, "| bảng:", fileBang)
