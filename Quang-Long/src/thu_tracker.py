# =====================================================================
# DÒ THAM SỐ LỌC BOX MA + TRACKER TRÊN BOX DETECT ĐÃ CACHE (GĐ 5, chạy local)
#
# Cách chạy (từ thư mục gốc dự án):
#   .venv/Scripts/python src/thu_tracker.py --cache            -> detect 3 video đo tốc độ 1 lần, lưu
#                                                                 data/tracking/det/<model>/<video>.npz trên Drive
#   .venv/Scripts/python src/thu_tracker.py                    -> chạy mọi cách lọc trong dsCachThu trên box đã cache (chỉ CPU)
#   thêm --model <file> để cache / thử model khác (vd model train lại ở notebook 06)
#
# Chỉ số (giống BƯỚC 3 notebook 04, tính trên track ĐƯỢC HIỆN, tức sau xác nhận):
#   id_moi_giua_khung_phut : xe đã to rõ (cao >= 5% ảnh, cách mép > 3%) mà ID mới -> đứt / đổi ID (thấp = tốt)
#   mat_giua_khung_phut    : track mất giữa khung dù xe to rõ (thấp = tốt)
#   tl_track_vun           : tỉ lệ ID sống < 15 frame (thấp = tốt)
#   xe_that_frame          : box / frame thuộc "xe thật" = track >= 50% thời gian trong vùng mặt đường VÀ đi được
#                            >= 1 lần chiều cao box của nó -> xe đang chạy cần đo tốc độ (cao = tốt, chống "lười")
#   track_ma_phut          : track được hiện mà KHÔNG phải xe thật (vỉa hè, đứng yên, mảnh vụn) (thấp = tốt)
#   ngoai_duong_phut / dung_yen_phut : 2 phần của track ma (ngoài vùng đường ; trong đường nhưng không đi được)
#   do_tre_tb              : điểm đáy box Kalman lệch box detect bao nhiêu chiều cao box (trung bình)
#   tl_tre_10              : tỉ lệ box lệch > 10% chiều cao -> box "trễ / lệch khỏi xe" nếu hiện box Kalman
# Lưu ý:
#  - vùng mặt đường lấy từ data/toc_do/vung_duong/<video>.json (vẽ tay) rồi he_so/<video>.json (notebook 05).
#    Dùng để CHẤM cả cách không lọc vùng
#  - --video <tên> : chạy video khác (vd video chưa dùng để chỉnh ngưỡng), kết quả ghi file riêng có tên video
#  - luật chọn: ít track_ma_phut nhất, với xe_that_frame >= 97% cách nhiều nhất
#    Lưu ý: KHÔNG dùng conf để định nghĩa box ma (cách lọc theo conf sẽ tự thắng); id_moi_giua_khung tăng giả khi
#    xác nhận nhiều frame (track hiện muộn vài frame -> điểm đầu đã vào giữa khung) -> chỉ để xem, không dùng chọn
#  - --buoc 2 / 3 = chỉ đưa 1 / 2 / 3 frame cho tracker (giả lập máy chậm phải bỏ frame)
# =====================================================================
import argparse
import json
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

thamSo = argparse.ArgumentParser()
thamSo.add_argument("--du-an", default="G:/My Drive/Object-Detection-Vehicle-Trajectory")
thamSo.add_argument("--model", default=str(thuMucGoc / "model" / "yolo26s_736x1280_fp16.engine"))
thamSo.add_argument("--kich-thuoc-anh", default="1280")
thamSo.add_argument("--cache", action="store_true", help="detect và lưu box (cần GPU)")
thamSo.add_argument("--buoc", type=int, default=1, help="đưa 1 frame mỗi <buoc> frame cho tracker")
thamSo.add_argument("--chi", nargs="*", default=None, help="chỉ chạy các cách có tên này")
thamSo.add_argument("--video", nargs="*", default=None, help="tên video (không đuôi) thay cho 3 video đo tốc độ, "
                    "vd video chưa dùng để chỉnh ngưỡng")
args = thamSo.parse_args()

thuMucDuAn = Path(args.du_an)
fileTrackerChon = thuMucDuAn / "data" / "tracking" / "tracker_chon.yaml"
dsVideo = args.video or ["IMG_9470", "IMG_0170", "1K79VO8VT_6FAK6C"]      # mặc định: 3 video dùng đo tốc độ
tenModelCache = Path(args.model).stem.replace("_fp16", "")  # .pt và .engine cùng model dùng chung tên thư mục
thuMucCache = thuMucDuAn / "data" / "tracking" / "det" / tenModelCache
thuMucKetQua = thuMucDuAn / "data" / "tracking" / "thu_tracker"

# các cách lọc cần so: tên -> (ghi đè tracker_chon.yaml, có lọc vùng mặt đường không)
cuNhuApp = {"box_detect_that": False, "so_lan_xac_nhan": 1, "conf_tb_hien": 0.0}
dsCachThu = {
    "hien_tai": (cuNhuApp, False),                                         # app trước GĐ 5
    "box_that": ({**cuNhuApp, "box_detect_that": True}, False),
    "box_that_xn3": ({"box_detect_that": True, "so_lan_xac_nhan": 3, "conf_tb_hien": 0.3}, False),
    "box_that_xn3_vung": ({"box_detect_that": True, "so_lan_xac_nhan": 3, "conf_tb_hien": 0.3}, True),
    "box_that_xn5_vung": ({"box_detect_that": True, "so_lan_xac_nhan": 5, "conf_tb_hien": 0.3}, True),
    "box_that_xn3c4_vung": ({"box_detect_that": True, "so_lan_xac_nhan": 3, "conf_tb_hien": 0.4}, True),
}
# dò ngưỡng tạo track (new_track_thresh) x conf TB để hiện, trên nền xác nhận 3 frame + vùng mặt đường
# Lưu ý: lần 1 (2026-12-02) track_high_thresh 0.35 không khác 0.25 -> giữ 0.25
for nguongMoi in [0.25, 0.35, 0.45, 0.55]:
    for confHien in [0.3, 0.35, 0.4]:
        dsCachThu["moi" + str(int(nguongMoi * 100)) + "_c" + str(int(confHien * 100))] = (
            {"box_detect_that": True, "so_lan_xac_nhan": 3, "conf_tb_hien": confHien,
             "new_track_thresh": nguongMoi}, True)

# lớp ổn định + nối track online (2026-12-02) trên nền cấu hình đang dùng moi45_c35
nenDangDung = {"box_detect_that": True, "so_lan_xac_nhan": 3, "conf_tb_hien": 0.35, "new_track_thresh": 0.45}
dsCachThu["moi45_c35_lop"] = ({**nenDangDung, "lop_on_dinh": True}, True)
for saiNoi in [0.5, 0.7, 1.0, 1.5]:
    dsCachThu["moi45_c35_noi" + str(int(saiNoi * 10)).zfill(2)] = (
        {**nenDangDung, "lop_on_dinh": True, "noi_track": True, "noi_sai_toi_da": saiNoi}, True)

# Lưu ý: tracker_chon.yaml đã bật lop_on_dinh + noi_track -> cách nào không ghi rõ thì tắt, để bảng cũ so được
for tenCach, (thay, coVung) in list(dsCachThu.items()):
    dsCachThu[tenCach] = ({"lop_on_dinh": False, "noi_track": False, **thay}, coVung)

# chấm điểm (giống notebook 04)
leBien = 0.03
caoToiThieu = 0.05
boQuaDauCuoi = 15


def taoCache():
    from ultralytics.engine.results import Boxes  # noqa: F401  (kiểm tra có ultralytics)
    thuMucCache.mkdir(parents=True, exist_ok=True)
    boTrack = BoTrackXe(args.model, fileTrackerChon, kichThuocAnh=args.kich_thuoc_anh)
    for tenVideo in dsVideo:
        fileCache = thuMucCache / (tenVideo + ".npz")
        if fileCache.exists():
            print(tenVideo, ": đã có cache -> bỏ qua")
            continue
        video = cv2.VideoCapture(str(thuMucDuAn / "data" / "test" / "videos" / (tenVideo + ".mp4")))
        fps = video.get(cv2.CAP_PROP_FPS) or 30.0
        dsDuLieu, batDau = [], [0]
        t0 = time.time()
        cao = rong = 0
        while True:
            docDuoc, frame = video.read()
            if not docDuoc:
                break
            cao, rong = frame.shape[:2]
            det = boTrack.detectTho(frame)
            dsDuLieu.append(det.data.astype(np.float32))
            batDau.append(batDau[-1] + len(det))
            if len(batDau) % 900 == 0:
                print("   ", tenVideo, len(batDau) - 1, "frame,", round(time.time() - t0), "s")
        video.release()
        np.savez_compressed(fileCache, du_lieu=np.concatenate(dsDuLieu), bat_dau=np.array(batDau),
                            cao=cao, rong=rong, fps=fps, ten_lop=json.dumps(boTrack.tenLop))
        print(tenVideo, ":", len(batDau) - 1, "frame,", round(time.time() - t0), "s ->", fileCache)


def trongVung(xDay, yDay, vung, rong, cao):
    # điểm đáy (pixel) có nằm trong đa giác mặt đường (%) không (không nới rộng)
    if vung is None:
        return np.ones(len(xDay), dtype=bool)
    duongVien = (np.array(vung) / 100.0 * [rong, cao]).astype(np.float32).reshape(-1, 1, 2)
    return np.array([cv2.pointPolygonTest(duongVien, (float(x), float(y)), False) >= 0 for x, y in zip(xDay, yDay)])


def chayMotCach(tenCach, cache, vung):
    from ultralytics.engine.results import Boxes
    thayCaiDat, coVung = dsCachThu[tenCach]
    boTrack = BoTrackXe(None, fileTrackerChon, vungDuong=vung if coVung else None,
                        thayCaiDat=thayCaiDat, napModel=False)
    boTrack.tenLop = {int(k): v for k, v in json.loads(str(cache["ten_lop"])).items()}
    duLieu, batDau = cache["du_lieu"], cache["bat_dau"]
    cao, rong = int(cache["cao"]), int(cache["rong"])
    banGhi = []
    t0 = time.perf_counter()
    for f in range(0, len(batDau) - 1, args.buoc):
        det = Boxes(duLieu[batDau[f]:batDau[f + 1]].astype(np.float64), (cao, rong))
        det = boTrack.locDet(det)
        for x1, y1, x2, y2, idTrack, diem, lop in boTrack.theoDoi(det):
            banGhi.append((f, idTrack, x1, y1, x2, y2, diem, lop))
    msTracker = 1000 * (time.perf_counter() - t0) / max((len(batDau) - 1) // args.buoc, 1)
    bang = pd.DataFrame(banGhi, columns=["frame", "id", "x1", "y1", "x2", "y2", "conf", "lop"])
    dsNoiGanNhat[:] = boTrack.dsNoi                     # để kiểm tra tận mắt các cặp được nối
    return bang, msTracker, boTrack.doTre


dsNoiGanNhat = []


def chamDiem(bang, soFrame, fps, cao, rong, vung):
    phut = soFrame / fps / 60
    if len(bang) == 0:
        return {}
    bang = bang.copy()
    bang["trong_duong"] = trongVung((bang["x1"] + bang["x2"]) / 2, bang["y2"], vung, rong, cao)

    def giuaKhung(dong):
        cachMep = min(dong["x1"], dong["y1"], rong - dong["x2"], cao - dong["y2"])
        return cachMep > leBien * min(rong, cao) and (dong["y2"] - dong["y1"]) >= caoToiThieu * cao

    dsDong = []
    for _, g in bang.groupby("id"):
        g = g.sort_values("frame")
        dau, cuoi = g.iloc[0], g.iloc[-1]
        giay = (cuoi["frame"] - dau["frame"] + 1) / fps
        caoTb = float((g["y2"] - g["y1"]).median())
        diXa = float(np.hypot((cuoi["x1"] + cuoi["x2"] - dau["x1"] - dau["x2"]) / 2, cuoi["y2"] - dau["y2"]))
        trongDuong = g["trong_duong"].mean() >= 0.5
        xeThat = trongDuong and diXa >= caoTb
        dsDong.append({
            "moi_giua_khung": dau["frame"] >= boQuaDauCuoi and giuaKhung(dau),
            "mat_giua_khung": cuoi["frame"] < soFrame - boQuaDauCuoi - args.buoc and giuaKhung(cuoi),
            "vun": len(g) * args.buoc < 15,
            "xe_that": xeThat, "ngoai_duong": not trongDuong, "dung_yen": trongDuong and not xeThat,
            "so_box": len(g), "giay": giay})
    t = pd.DataFrame(dsDong)
    soFrameDua = soFrame // args.buoc
    return {"so_id": len(t),
            "id_moi_giua_khung_phut": t["moi_giua_khung"].sum() / phut,
            "mat_giua_khung_phut": t["mat_giua_khung"].sum() / phut,
            "tl_track_vun": t["vun"].mean(),
            "track_dai_tb_giay": t["giay"].median(),
            "xe_that_frame": t.loc[t["xe_that"], "so_box"].sum() / soFrameDua,
            "track_ma_phut": (~t["xe_that"]).sum() / phut,
            "ngoai_duong_phut": t["ngoai_duong"].sum() / phut,
            "dung_yen_phut": t["dung_yen"].sum() / phut,
            "so_xe_that": int(t["xe_that"].sum())}


def thuMoiCach():
    dsKetQua = []
    for tenVideo in dsVideo:
        fileCache = thuMucCache / (tenVideo + ".npz")
        if not fileCache.exists():
            sys.exit("Chưa có " + str(fileCache) + " -> chạy với --cache trước")
        cache = np.load(fileCache)
        vung = None                     # giống app: vẽ tay (src/ve_vung_duong.py) trước, rồi hệ số notebook 05
        for thuMuc in ["vung_duong", "he_so"]:
            fileVung = thuMucDuAn / "data" / "toc_do" / thuMuc / (tenVideo + ".json")
            if vung is None and fileVung.exists():
                vung = docVungDuong(fileVung)
        if vung is None:
            print(tenVideo, ": CHƯA CÓ vùng mặt đường -> chấm cả khung (ngoai_duong_phut = 0)")
        soFrame, fps = len(cache["bat_dau"]) - 1, float(cache["fps"])
        for tenCach in dsCachThu:
            if args.chi and tenCach not in args.chi:
                continue
            bang, msTracker, doTre = chayMotCach(tenCach, cache, vung)
            diem = chamDiem(bang, soFrame, fps, int(cache["cao"]), int(cache["rong"]), vung)
            diem.update({"so_noi": len(dsNoiGanNhat), "lop_doi_tl": float((bang.groupby("id")["lop"].nunique() > 1).mean())})
            diem.update({"cach": tenCach, "video": tenVideo, "phut": soFrame / fps / 60, "ms_tracker": msTracker,
                         "do_tre_tb": doTre[0] / max(doTre[1], 1), "tl_tre_10": doTre[2] / max(doTre[1], 1)})
            dsKetQua.append(diem)
            print(tenVideo[:12], tenCach, {k: round(v, 3) for k, v in diem.items() if isinstance(v, float)})
    bang = pd.DataFrame(dsKetQua)
    # gộp 3 video, trọng số theo thời lượng (giống notebook 04)
    dsCot = ["id_moi_giua_khung_phut", "mat_giua_khung_phut", "tl_track_vun", "track_dai_tb_giay",
             "xe_that_frame", "track_ma_phut", "ngoai_duong_phut", "dung_yen_phut", "ms_tracker", "do_tre_tb", "tl_tre_10",
             "lop_doi_tl"]
    tong = bang.groupby("cach").apply(
        lambda g: pd.Series({c: np.average(g[c], weights=g["phut"]) for c in dsCot}
                            | {"so_id": g["so_id"].sum(), "so_xe_that": g["so_xe_that"].sum(), "so_noi": g["so_noi"].sum()}),
        include_groups=False).reset_index()
    tong["dat"] = tong["xe_that_frame"] >= 0.97 * tong["xe_that_frame"].max()
    tong = tong.sort_values(["dat", "track_ma_phut"], ascending=[False, True])
    thuMucKetQua.mkdir(parents=True, exist_ok=True)
    hauTo = tenModelCache + ("_buoc" + str(args.buoc) if args.buoc > 1 else "") \
        + ("_" + "_".join(v[:12] for v in args.video) if args.video else "")     # không ghi đè bảng 3 video
    bang.to_csv(thuMucKetQua / ("theo_video_" + hauTo + ".csv"), index=False)
    tong.to_csv(thuMucKetQua / ("tong_" + hauTo + ".csv"), index=False)
    print()
    print("Gộp", len(dsVideo), "video (model", tenModelCache + ", bước", str(args.buoc) + "):")
    print(tong.round(3).to_markdown(index=False))
    if tong["dat"].any():
        print("\n-> chọn:", tong.iloc[0]["cach"], dsCachThu[tong.iloc[0]["cach"]])


if args.cache:
    taoCache()
else:
    thuMoiCach()
