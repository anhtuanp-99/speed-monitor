import csv
import json
import sys
import tempfile
import unittest
from pathlib import Path

import numpy as np

REPO_ROOT = Path(__file__).resolve().parent.parent.parent
QL_SRC = REPO_ROOT / "Quang-Long" / "src"
for p in (str(REPO_ROOT), str(QL_SRC)):
    if p not in sys.path:
        sys.path.insert(0, p)

import chay_speed_monitor as bridge  # noqa: E402
import so_sanh_model as compare      # noqa: E402
import tracking_xe                   # noqa: E402
from speed_monitor import processor  # noqa: E402
from speed_monitor.camera_model import CalibParams  # noqa: E402
from speed_monitor.pipeline import SpeedPipeline    # noqa: E402
from tests.simulation import FPS, FRAME_H, FRAME_W, Scene  # noqa: E402


class BridgeConfigTest(unittest.TestCase):
    def test_bundled_tracker_yaml_loads(self):
        tracker_path = bridge.timTracker(None, thuMucDuAn=None)
        self.assertEqual(tracker_path, REPO_ROOT / "Quang-Long" / "config" / "tracker_chon.yaml")
        cfg = tracking_xe.docTrackerChon(tracker_path)
        self.assertEqual(cfg["tracker_type"], "botsort")
        self.assertEqual(cfg["new_track_thresh"], 0.45)
        self.assertTrue(cfg["lop_on_dinh"])
        self.assertTrue(cfg["noi_track"])

    def test_model_resolution_prefers_local_without_drive(self):
        self.assertTrue((REPO_ROOT / "weights" / "best1.pt").exists())
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            weights_pt = root / "weights" / "best1.pt"
            weights_pt.parent.mkdir(parents=True)
            weights_pt.write_bytes(b"pt")
            self.assertEqual(bridge.timModel(None, thuMucGocDuAn=root, thuMucDuAn=None), weights_pt)

            model_pt = root / "model" / "best1.pt"
            model_pt.parent.mkdir(parents=True)
            model_pt.write_bytes(b"pt2")
            self.assertEqual(bridge.timModel(None, thuMucGocDuAn=root, thuMucDuAn=None), model_pt)

    def test_main_and_evaluate_accept_detector_yolo26_flag(self):
        import evaluate
        import main as app_main

        self.assertEqual(app_main.parse_args([]).detector, "default")
        self.assertEqual(app_main.parse_args(["--detector", "yolo26"]).detector, "yolo26")
        args = evaluate.parse_args(["--detector", "yolo26", "--source", "test1.mp4", "--true-speed", "40"])
        self.assertEqual(args.detector, "yolo26")
        self.assertEqual(args.source, "test1.mp4")
        self.assertEqual(args.true_speed, 40.0)

    def test_video_dir_keeps_local_folder_when_drive_absent_or_local_has_videos(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            local_vid = root / "video"
            drive_dir = root / "drive"
            drive_vid = drive_dir / "data" / "test" / "videos"
            local_vid.mkdir(parents=True)
            drive_vid.mkdir(parents=True)

            # No Drive -> stays local
            self.assertEqual(bridge.chonThuMucVideo(local_vid, None, False), local_vid)
            # Local empty, Drive exists -> falls back to Drive
            self.assertEqual(bridge.chonThuMucVideo(local_vid, drive_dir, False), drive_vid)
            # Local has video -> keeps local
            (local_vid / "sample.mp4").write_bytes(b"mp4")
            self.assertEqual(bridge.chonThuMucVideo(local_vid, drive_dir, False), local_vid)
            # Explicit --du-an -> prefers Drive
            self.assertEqual(bridge.chonThuMucVideo(local_vid, drive_dir, True), drive_vid)

    def test_roi_resolution_from_local_config(self):
        with tempfile.TemporaryDirectory() as tmp:
            roi_dir = Path(tmp) / "vung_duong"
            roi_dir.mkdir()
            roi_file = roi_dir / "clip1.json"
            roi_file.write_text(json.dumps({"vung_duong_pct": [[10, 20], [90, 20], [90, 95], [10, 95]]}),
                                encoding="utf-8")
            vung, found = bridge.timVungDuong("clip1.mp4", [roi_dir])
            self.assertEqual(found, roi_file)
            self.assertEqual(len(vung), 4)


class TracksCsvPipelineTest(unittest.TestCase):
    def test_tracks_csv_detector_drives_speed_pipeline_and_maps_motorcycle(self):
        scene = Scene()
        with tempfile.TemporaryDirectory() as tmp:
            csv_path = Path(tmp) / "tracks.csv"
            with open(csv_path, "w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["frame", "id", "x1", "y1", "x2", "y2", "conf", "lop", "ten_lop"])
                z = 60.0
                for frame_idx in range(350):
                    if z < 5.0:
                        break
                    u, v, depth = scene.camera.pixel_from_ground(0.0, z, scene.height_m, 0.75)
                    _u, v0, _ = scene.camera.pixel_from_ground(0.0, z, scene.height_m)
                    w_px = scene.camera.f * 0.71 / depth
                    if 0 <= v0 < FRAME_H and 0 <= u < FRAME_W:
                        w.writerow([frame_idx, 42, u - w_px / 2, v0 - 40.0, u + w_px / 2, v0, 0.9, 2, "motorcycle"])
                    z -= 36.0 / 3.6 / FPS

            det_cls = bridge.taoDetectorTracksCsv(csv_path, processor)
            pipe = SpeedPipeline(detector=det_cls(), params=CalibParams(auto_height=False, height_m=7.0))
            pipe.reset()
            recs = []
            for k in range(360):
                _, new_recs = pipe.process(np.zeros((FRAME_H, FRAME_W, 3), dtype=np.uint8), k / FPS)
                recs.extend(new_recs)

            self.assertEqual(len(recs), 1)
            self.assertEqual(recs[0].class_name, "motorbike")
            self.assertAlmostEqual(recs[0].speed_kmh, 36.0, delta=0.8)


class CompareToolTest(unittest.TestCase):
    def test_stdout_parse_and_table_rendering(self):
        out = (
            "\nĐã xử lý 120 frame. CSV: logs/2026-12-06/speed_10-00-00.csv\n"
            "Tóm tắt phiên (JSON): logs/2026-12-06/speed_10-00-00.json\n"
            "Video có nhãn: logs/2026-12-06/speed_10-00-00.mp4\n"
        )
        meta = compare.phanTichStdout(out)
        self.assertEqual(meta["so_frame"], 120)
        self.assertTrue(meta["json"].endswith("speed_10-00-00.json"))
        self.assertTrue(meta["video"].endswith("speed_10-00-00.mp4"))

        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            for name, valid, lost, speeds, mae in (
                ("goc", 10, 4, [2.0, 38.0], 4.5),
                ("moi", 14, 1, [40.2], 1.2),
            ):
                csv_f = d / f"{name}.csv"
                with open(csv_f, "w", newline="", encoding="utf-8") as f:
                    w = csv.writer(f)
                    w.writerow(["toc_do_kmh", "hop_le"])
                    for sp in speeds:
                        w.writerow([sp, 1])
                json_f = d / f"{name}.json"
                json_f.write_text(json.dumps({
                    "phien": {"csv": csv_f.name},
                    "ket_qua": {
                        "so_xe_hop_le": valid,
                        "so_xe_bi_loai": 0,
                        "khong_do_duoc": {"car": {"it_mau": lost}},
                        "do_cao_camera": {"gia_tri_m": 7.0, "tu_dong": True, "so_xe_de_tinh": valid},
                        "dong_xe": {"so_xe": valid, "tb_kmh": 39.0, "tinh_trang": "thong thoang"},
                        "theo_loai_xe": {"car": {"so_xe": valid, "tb_kmh": 39.0}},
                        "sai_so_so_voi_toc_do_that": {
                            "lech_tb_kmh": -0.5, "sai_so_tuyet_doi_tb_kmh": mae,
                            "sai_so_phan_tram": mae * 2.5, "trung_vi_kmh": mae,
                        },
                    },
                }), encoding="utf-8")

            goc = compare.docTomTat(d / "goc.json", soFrame=120, thoiGianS=6.0)
            moi = compare.docTomTat(d / "moi.json", soFrame=120, thoiGianS=4.0)
            self.assertEqual(goc["duoi_5_kmh"], 1)
            self.assertEqual(moi["duoi_5_kmh"], 0)
            table = compare.taoBangSoSanh(goc, moi)
            self.assertIn("Xe đo hợp lệ", table)
            self.assertIn("Sai số tuyệt đối TB (MAE)", table)
            self.assertIn("30.0 FPS", table)


if __name__ == "__main__":
    unittest.main()
