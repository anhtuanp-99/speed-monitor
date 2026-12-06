# =====================================================================
# ĐỐI CHIẾU TRỰC TIẾP: baseline speed_monitor (evaluate.py) vs YOLO26s + BoT-SORT (chay_speed_monitor.py)
# Chạy cả 2 trên cùng video / preset / hệ số và in bảng so sánh kết quả từ file JSON + CSV sinh ra.
#
# Ví dụ:
#   python Quang-Long/src/so_sanh_model.py --source test1.mp4 --true-speed 40 --model weights/best1.pt
#   python Quang-Long/src/so_sanh_model.py --source test1.mp4 --preset "video2( H = 7m )" --tracks-csv tracks.csv --no-video
#   python Quang-Long/src/so_sanh_model.py --file logs/.../speed_goc.json logs/.../speed_moi.json
# =====================================================================
import argparse
import csv
import json
import os
import re
import subprocess
import sys
import time
from pathlib import Path

thuMucSrc = Path(__file__).resolve().parent
thuMucGoc = thuMucSrc.parent.parent

_RE_CSV = re.compile(r"Đã xử lý (\d+) frame\. CSV:\s*(.+)")
_RE_JSON = re.compile(r"Tóm tắt phiên \(JSON\):\s*(.+)")
_RE_VIDEO = re.compile(r"Video có nhãn:\s*(.+)")


def taoParser():
    p = argparse.ArgumentParser(
        prog="so_sanh_model.py",
        description="Chạy đối chiếu evaluate.py (mặc định) và chay_speed_monitor.py (model Quang-Long) trên cùng video.",
        add_help=False,
    )
    p.add_argument("--file", nargs=2, metavar=("JSON_GOC", "JSON_MOI"), default=None,
                   help="chỉ so sánh 2 file speed_*.json đã chạy sẵn, không chạy lại video")
    p.add_argument("--model", default=None, help="file model .pt / .engine truyền sang chay_speed_monitor.py")
    p.add_argument("--tracker", default=None, help="file tracker YAML truyền sang chay_speed_monitor.py")
    p.add_argument("--vung-duong", default=None, help="file JSON vùng mặt đường truyền sang chay_speed_monitor.py")
    p.add_argument("--tracks-csv", default=None, help="file tracks.csv truyền sang chay_speed_monitor.py")
    p.add_argument("--thiet-bi", default=None, help="cpu / cuda:0 cho chay_speed_monitor.py")
    p.add_argument("--du-an", default=None, help="thư mục Drive (nếu có) cho chay_speed_monitor.py")
    p.add_argument("--kich-thuoc-anh", default=None, help="imgsz cho .pt")
    p.add_argument("--thay", nargs="*", default=None, help="ghi đè tham số tracker_chon.yaml")
    return p


def phanTichStdout(text):
    kq = {"so_frame": None, "csv": None, "json": None, "video": None}
    for dong in text.splitlines():
        if m := _RE_CSV.search(dong):
            kq["so_frame"] = int(m.group(1))
            kq["csv"] = m.group(2).strip()
        elif m := _RE_JSON.search(dong):
            kq["json"] = m.group(1).strip()
        elif m := _RE_VIDEO.search(dong):
            kq["video"] = m.group(1).strip()
    return kq


def demDuoi5Kmh(csvPath):
    p = Path(csvPath)
    if not p.exists():
        return None
    dem = 0
    with open(p, encoding="utf-8", newline="") as f:
        for dong in csv.DictReader(f):
            if dong.get("hop_le") == "1" and float(dong["toc_do_kmh"]) < 5.0:
                dem += 1
    return dem


def docTomTat(jsonPath, soFrame=None, thoiGianS=None, videoPath=None):
    p = Path(jsonPath)
    doc = json.loads(p.read_text(encoding="utf-8"))
    kq = doc.get("ket_qua") or {}
    csvName = (doc.get("phien") or {}).get("csv")
    csvPath = p.parent / csvName if csvName else p.with_suffix(".csv")
    khongDo = sum(sum(lyDo.values()) for lyDo in (kq.get("khong_do_duoc") or {}).values())
    return {
        "json": str(p),
        "csv": str(csvPath) if csvPath.exists() else None,
        "video": videoPath,
        "so_frame": soFrame,
        "thoi_gian_s": thoiGianS,
        "fps": (soFrame / thoiGianS) if (soFrame and thoiGianS and thoiGianS > 0) else None,
        "hop_le": kq.get("so_xe_hop_le", 0),
        "bi_loai": kq.get("so_xe_bi_loai", 0),
        "khong_do_duoc": khongDo,
        "duoi_5_kmh": demDuoi5Kmh(csvPath),
        "do_cao": kq.get("do_cao_camera") or {},
        "dong_xe": kq.get("dong_xe"),
        "theo_loai_xe": kq.get("theo_loai_xe") or {},
        "sai_so": kq.get("sai_so_so_voi_toc_do_that"),
    }


def _fmt(val, suffix=""):
    return "-" if val is None else f"{val}{suffix}"


def _fmtH(h):
    if not h:
        return "-"
    cheDo = "tự động" if h.get("tu_dong") else "nhập tay"
    return f"{h.get('gia_tri_m')} m ({cheDo}, {h.get('so_xe_de_tinh', 0)} xe)"


def _fmtDongXe(d):
    if not d:
        return "-"
    return f"{d['tb_kmh']:.1f} km/h ({d['so_xe']} xe, {d['tinh_trang']})"


def taoBangSoSanh(goc, moi, tenGoc="Baseline (evaluate.py)", tenMoi="Quang-Long (YOLO26s+BoT-SORT)"):
    hang = [
        ("Thời gian / FPS",
         f"{goc['thoi_gian_s']:.1f}s ({goc['fps']:.1f} FPS)" if goc.get("fps") else "-",
         f"{moi['thoi_gian_s']:.1f}s ({moi['fps']:.1f} FPS)" if moi.get("fps") else "-"),
        ("Xe đo hợp lệ", str(goc["hop_le"]), str(moi["hop_le"])),
        ("Xe bị loại (>120 km/h)", str(goc["bi_loai"]), str(moi["bi_loai"])),
        ("Không đo được (ít mẫu)", str(goc["khong_do_duoc"]), str(moi["khong_do_duoc"])),
        ("Bản ghi < 5 km/h (hợp lệ)", _fmt(goc["duoi_5_kmh"]), _fmt(moi["duoi_5_kmh"])),
        ("Độ cao camera H", _fmtH(goc["do_cao"]), _fmtH(moi["do_cao"])),
        ("Tốc độ dòng xe", _fmtDongXe(goc["dong_xe"]), _fmtDongXe(moi["dong_xe"])),
    ]

    loai = sorted(set(goc["theo_loai_xe"]) | set(moi["theo_loai_xe"]))
    for ten in loai:
        a, b = goc["theo_loai_xe"].get(ten), moi["theo_loai_xe"].get(ten)
        hang.append((
            f"  Loại {ten}",
            f"{a['so_xe']} xe, TB {a['tb_kmh']:.1f} km/h" if a else "-",
            f"{b['so_xe']} xe, TB {b['tb_kmh']:.1f} km/h" if b else "-",
        ))

    if goc.get("sai_so") or moi.get("sai_so"):
        sa, sb = goc.get("sai_so") or {}, moi.get("sai_so") or {}
        hang.extend([
            ("Lệch TB (bias)",
             f"{sa['lech_tb_kmh']:+.2f} km/h" if "lech_tb_kmh" in sa else "-",
             f"{sb['lech_tb_kmh']:+.2f} km/h" if "lech_tb_kmh" in sb else "-"),
            ("Sai số tuyệt đối TB (MAE)",
             f"{sa['sai_so_tuyet_doi_tb_kmh']:.2f} km/h ({sa['sai_so_phan_tram']:.1f}%)" if "sai_so_tuyet_doi_tb_kmh" in sa else "-",
             f"{sb['sai_so_tuyet_doi_tb_kmh']:.2f} km/h ({sb['sai_so_phan_tram']:.1f}%)" if "sai_so_tuyet_doi_tb_kmh" in sb else "-"),
            ("Trung vị sai số",
             f"{sa['trung_vi_kmh']:.2f} km/h" if "trung_vi_kmh" in sa else "-",
             f"{sb['trung_vi_kmh']:.2f} km/h" if "trung_vi_kmh" in sb else "-"),
        ])

    w0 = max(len("Chỉ số"), *(len(r[0]) for r in hang))
    w1 = max(len(tenGoc), *(len(r[1]) for r in hang))
    w2 = max(len(tenMoi), *(len(r[2]) for r in hang))
    dong = [
        f"{'Chỉ số':<{w0}} | {tenGoc:<{w1}} | {tenMoi:<{w2}}",
        f"{'-' * w0}-+-{'-' * w1}-+-{'-' * w2}",
        *(f"{r[0]:<{w0}} | {r[1]:<{w1}} | {r[2]:<{w2}}" for r in hang),
        "",
        f"Baseline JSON : {goc['json']}",
        f"Baseline CSV  : {goc['csv'] or '-'}",
        f"Model mới JSON: {moi['json']}",
        f"Model mới CSV : {moi['csv'] or '-'}",
    ]
    if goc.get("video") or moi.get("video"):
        dong.append(f"Baseline video : {goc.get('video') or '-'}")
        dong.append(f"Model mới video: {moi.get('video') or '-'}")
    return "\n".join(dong)


def chayLenh(ten, cmd):
    print(f"\n=== [{ten}] ===")
    print("Lệnh:", " ".join(cmd))
    env = {**os.environ, "PYTHONIOENCODING": "utf-8"}
    t0 = time.perf_counter()
    proc = subprocess.run(cmd, cwd=str(thuMucGoc), env=env, capture_output=True, text=True, encoding="utf-8", errors="replace")
    dt = time.perf_counter() - t0
    if proc.stdout:
        print(proc.stdout.rstrip())
    if proc.returncode != 0:
        if proc.stderr:
            print(proc.stderr.rstrip(), file=sys.stderr)
        raise SystemExit(f"[{ten}] thất bại (mã thoát {proc.returncode})")
    meta = phanTichStdout(proc.stdout)
    if not meta["json"]:
        raise SystemExit(f"[{ten}] không tìm thấy dòng đường dẫn JSON trong output")
    return docTomTat(meta["json"], soFrame=meta["so_frame"], thoiGianS=dt, videoPath=meta["video"])


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = taoParser()
    if any(a in ("-h", "--help") for a in argv):
        print(parser.format_help())
        print("Mọi tham số còn lại (--source, --preset, --true-speed, --max-frames, --no-video, ...) được truyền cho cả 2 lệnh.")
        return

    args, conLai = parser.parse_known_args(argv)
    if args.file:
        goc = docTomTat(args.file[0])
        moi = docTomTat(args.file[1])
        print(taoBangSoSanh(goc, moi))
        return

    if not any(a == "--source" or a.startswith("--source=") for a in conLai):
        raise SystemExit("Thiếu --source <video> (hoặc dùng --file <json_goc> <json_moi>)")

    cmdGoc = [sys.executable, str(thuMucGoc / "evaluate.py"), *conLai]
    cmdMoi = [sys.executable, str(thuMucSrc / "chay_speed_monitor.py")]
    for flag, val in (("--model", args.model), ("--tracker", args.tracker), ("--vung-duong", args.vung_duong),
                      ("--tracks-csv", args.tracks_csv), ("--thiet-bi", args.thiet_bi), ("--du-an", args.du_an),
                      ("--kich-thuoc-anh", args.kich_thuoc_anh)):
        if val is not None:
            cmdMoi.extend([flag, val])
    if args.thay:
        cmdMoi.append("--thay")
        cmdMoi.extend(args.thay)
    cmdMoi.extend(conLai)

    goc = chayLenh("Baseline speed_monitor", cmdGoc)
    moi = chayLenh("Quang-Long YOLO26s + BoT-SORT", cmdMoi)
    print("\n================ BẢNG ĐỐI CHIẾU ================\n")
    print(taoBangSoSanh(goc, moi))


if __name__ == "__main__":
    main()
