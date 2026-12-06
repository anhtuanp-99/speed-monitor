"""Điểm khởi chạy giao diện: python main.py [--detector yolo26]"""
import argparse
import sys
from pathlib import Path


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="Mở giao diện ước lượng vận tốc xe")
    p.add_argument("--detector", choices=("default", "yolo26"), default="default",
                   help="Bộ nhận diện + bám vết: default (YOLOv8+ByteTrack) hoặc yolo26 (YOLO26s+BoT-SORT)")
    p.add_argument("--model", default=None, help="File model .pt / .engine (dùng với --detector yolo26)")
    p.add_argument("--tracker", default=None, help="File cấu hình tracker YAML (dùng với --detector yolo26)")
    p.add_argument("--vung-duong", default=None, help="File JSON vùng mặt đường (dùng với --detector yolo26)")
    p.add_argument("--tracks-csv", default=None, help="File tracks.csv chạy sẵn (dùng với --detector yolo26)")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    if args.detector == "yolo26":
        ql_src = str(Path(__file__).resolve().parent / "Quang-Long" / "src")
        if ql_src not in sys.path:
            sys.path.insert(0, ql_src)
        import chay_speed_monitor
        chay_speed_monitor.caiDatDetector(
            model=args.model, tracker=args.tracker,
            vung_duong=args.vung_duong, tracks_csv=args.tracks_csv,
        )
    from speed_monitor.app import App
    App().mainloop()


if __name__ == "__main__":
    main()
