# =====================================================================
# VẼ VÙNG MẶT ĐƯỜNG CHO 1 VIDEO MỚI -> data/toc_do/vung_duong/<tên video>.json
# App (src/chay_speed_monitor.py) mở video cùng tên thì tự nạp vùng này, bỏ box ma trên vỉa hè trước tracker.
#
# Cách chạy (từ thư mục gốc dự án):
#   .venv/Scripts/python src/ve_vung_duong.py <đường dẫn video> [--giay 2]
#   chuột trái: thêm đỉnh | chuột phải: xoá đỉnh cuối | Enter: lưu | Esc: thoát không lưu
#
# Lưu ý:
#  - chỉ vẽ phần mặt đường xe CHẠY (bỏ vỉa hè, chỗ đỗ xe); app tự nới rộng 3% để xe sát mép không bị cắt
#  - toạ độ lưu theo % chiều rộng / cao -> dùng được cho mọi độ phân giải của cùng góc quay
#  - video đã có bộ hệ số notebook 05 (data/toc_do/he_so/<video>.json) thì app dùng vùng trong đó, không cần vẽ
# =====================================================================
import argparse
import json
from pathlib import Path

import cv2
import numpy as np

thamSo = argparse.ArgumentParser()
thamSo.add_argument("video")
thamSo.add_argument("--giay", type=float, default=2.0, help="lấy frame ở giây thứ mấy để vẽ")
thamSo.add_argument("--du-an", default=None, help="thư mục Drive nếu muốn lưu vào data/toc_do/vung_duong/")
args = thamSo.parse_args()

video = cv2.VideoCapture(args.video)
video.set(cv2.CAP_PROP_POS_MSEC, args.giay * 1000)
docDuoc, anhGoc = video.read()
video.release()
if not docDuoc:
    raise SystemExit("Không đọc được frame từ " + args.video)
cao, rong = anhGoc.shape[:2]
tiLe = min(1.0, 1280 / rong)                    # thu nhỏ cho vừa màn hình, toạ độ vẫn tính theo ảnh gốc
dsDiem = []


def ve():
    anh = cv2.resize(anhGoc, None, fx=tiLe, fy=tiLe)
    for i in range(1, 10):                      # lưới 10% cho dễ canh
        cv2.line(anh, (int(i * rong * tiLe / 10), 0), (int(i * rong * tiLe / 10), anh.shape[0]), (80, 80, 80), 1)
        cv2.line(anh, (0, int(i * cao * tiLe / 10)), (anh.shape[1], int(i * cao * tiLe / 10)), (80, 80, 80), 1)
    if dsDiem:
        diem = (np.array(dsDiem) * tiLe).astype(np.int32)
        lop = anh.copy()
        if len(diem) >= 3:
            cv2.fillPoly(lop, [diem], (255, 0, 255))
        anh = cv2.addWeighted(lop, 0.3, anh, 0.7, 0)
        cv2.polylines(anh, [diem], len(diem) >= 3, (255, 0, 255), 2)
    cv2.putText(anh, "trai: them diem | phai: xoa | Enter: luu | Esc: thoat", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 255), 2)
    cv2.imshow("ve vung mat duong", anh)


def chuot(suKien, x, y, *_):
    if suKien == cv2.EVENT_LBUTTONDOWN:
        dsDiem.append((x / tiLe, y / tiLe))
    elif suKien == cv2.EVENT_RBUTTONDOWN and dsDiem:
        dsDiem.pop()
    ve()


ve()
cv2.setMouseCallback("ve vung mat duong", chuot)
while True:
    phim = cv2.waitKey(50) & 0xFF
    if phim == 27:
        print("Thoát, không lưu")
        break
    if phim == 13 and len(dsDiem) >= 3:
        if args.du_an:
            thuMucLuu = Path(args.du_an) / "data" / "toc_do" / "vung_duong"
        else:
            thuMucLuu = Path(__file__).resolve().parent.parent / "config" / "vung_duong"
        fileLuu = thuMucLuu / (Path(args.video).stem + ".json")
        fileLuu.parent.mkdir(parents=True, exist_ok=True)
        phanTram = [[round(100 * x / rong, 1), round(100 * y / cao, 1)] for x, y in dsDiem]
        fileLuu.write_text(json.dumps({"vung_duong_pct": phanTram, "anh": [rong, cao]}, indent=1), encoding="utf-8")
        print("Đã lưu", fileLuu)
        break
cv2.destroyAllWindows()
