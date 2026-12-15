"""Vehicle tracking only (detector + ByteTrack) on a video file, with the pipeline's settings (commit ed032c6 = today for
tracking): YOLOv8s @960 + configs/tracking/bytetrack_v8s_imgsz960_agnostic_20261201.yaml, frames sampled at --fps (pipeline: 10).
Frames are read sequentially (grab) and timed by the decoder PTS. No scene config, no rules.
Outputs in <out>: overlay.mp4 (boxes + track ids), tracks.jsonl, summary.json. Without ground truth, summary.json counts
fragmentation candidates: a track that ends and another that starts within FRAG_GAP_S, near the predicted place
(<= max(40 px, 0.6 x box height)), same family (2-wheel / 4-wheel) -> likely the same vehicle cut into two IDs.
Usage: track_video_20261127.py <video> <out dir> [--fps 10] [--max-seconds N] [--weights W] [--no-agnostic-nms] [--set key=value ...]
                              [--coco] [--imgsz N] [--ignore x,y,w,h ...]
  --coco   : W is a COCO checkpoint (e.g. weights/yolo11x.pt); only car/motorcycle/bus/truck are kept and renumbered to the
             4-class table (car, motorcycle, bus, truck) so the tracker sees the same namespace as v8s (2/12/2026)
  --ignore : drop detections whose centre lies in this region (e.g. a burned-in logo), repeatable
  --set overrides tracker settings, e.g. --set track_buffer=90 --set tracker_type=botsort --set gmc_method=sparseOptFlow
"""
import argparse
import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.run_tracking_pilot import detector_names  # noqa: E402
from src.tracking.bytetrack_adapter import create_ultralytics_adapter  # noqa: E402
from src.tracking.pilot_runtime import LoggedBoundsBackend  # noqa: E402
from src.tracking.schemas import FrameInfo  # noqa: E402
from src.tracking.yolo_adapter import YoloAdapter  # noqa: E402

TRACK_CONFIG = ROOT / "configs/tracking/bytetrack_v8s_imgsz960_agnostic_20261201.yaml"
FRAG_GAP_S = 1.0
FAMILY = {"motorcycle": "2w"}


def fragments(tracks, gap_s=FRAG_GAP_S):
    """tracks: {id: [(t, (x1,y1,x2,y2), cls), ...]} sorted by t -> list of (ended_id, started_id, gap_s, distance_px)."""
    out, used = [], set()
    ends = sorted(((pts[-1][0], tid) for tid, pts in tracks.items()))
    for t_end, a in ends:
        pa = tracks[a]
        x1, y1, x2, y2 = pa[-1][1]; h = y2 - y1
        prev = pa[max(0, len(pa) - 4)]
        dt = t_end - prev[0]
        vx = ((x1 + x2) / 2 - (prev[1][0] + prev[1][2]) / 2) / dt if dt > 0 else 0.0
        vy = (y2 - prev[1][3]) / dt if dt > 0 else 0.0
        best = None
        for b, pb in tracks.items():
            gap = pb[0][0] - t_end
            if b == a or b in used or not 0 < gap <= gap_s or FAMILY.get(pb[0][2], "4w") != FAMILY.get(pa[-1][2], "4w"):
                continue
            bx1, by1, bx2, by2 = pb[0][1]
            d = (((bx1 + bx2) / 2 - ((x1 + x2) / 2 + vx * gap)) ** 2 + (by2 - (y2 + vy * gap)) ** 2) ** 0.5
            if d <= max(40.0, 0.6 * h) and (best is None or d < best[1]):
                best = (b, d, gap)
        if best:
            used.add(best[0]); out.append((a, best[0], round(best[2], 2), round(best[1], 1)))
    return out


COCO_TO_4 = {2: 0, 3: 1, 5: 2, 7: 3}  # COCO car, motorcycle, bus, truck -> 4-class table
COCO_4 = {0: "car", 1: "motorcycle", 2: "bus", 3: "truck"}


def to_four_classes(pred):
    """Renumber a COCO result (already filtered to COCO_TO_4) into the 4-class namespace the tracker was built with."""
    data = pred.boxes.data.clone()
    for coco, four in COCO_TO_4.items():
        data[pred.boxes.data[:, 5] == coco, 5] = four
    pred.update(boxes=data)
    pred.names = dict(COCO_4)
    return pred


def main():
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("video"); p.add_argument("out"); p.add_argument("--fps", type=float, default=10.0)
    p.add_argument("--max-seconds", type=float); p.add_argument("--weights")
    p.add_argument("--no-agnostic-nms", action="store_true", help="per-class NMS (configs before 1/12/2026)")
    p.add_argument("--set", action="append", default=[], help="tracker setting override key=value (yaml-parsed value)")
    p.add_argument("--coco", action="store_true", help="COCO checkpoint: keep car/motorcycle/bus/truck as the 4-class table")
    p.add_argument("--imgsz", type=int, help="detector input size (default: config)")
    p.add_argument("--half", action="store_true", help="fp16 inference, as the pipeline config of 7/12/2026")
    p.add_argument("--ignore", action="append", default=[], help="x,y,w,h region; detections centred inside are dropped")
    a = p.parse_args()
    out = Path(a.out)
    if out.exists():
        raise FileExistsError(out)
    out.mkdir(parents=True)
    cfg = yaml.safe_load(TRACK_CONFIG.read_text(encoding="utf-8")); det = cfg["detector"]
    agnostic = det.get("agnostic_nms", False) and not a.no_agnostic_nms
    from ultralytics import YOLO
    model = YOLO(a.weights or str(ROOT / det["model_path"]))
    names = detector_names(COCO_4 if a.coco else model.names)
    imgsz = a.imgsz or det["imgsz"]
    ignore = [tuple(map(float, r.split(","))) for r in a.ignore]
    cap = cv2.VideoCapture(a.video); fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    W, H = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    settings = dict(cfg["tracker"])
    for kv in a.set:
        key, value = kv.split("=", 1); settings[key] = yaml.safe_load(value)
    if settings.get("tracker_type") == "botsort":  # BoT-SORT keys absent from the ByteTrack config: ultralytics defaults, no ReID
        for key, value in {"gmc_method": "sparseOptFlow", "proximity_thresh": 0.5, "appearance_thresh": 0.8, "with_reid": False, "model": "auto"}.items():
            settings.setdefault(key, value)
    tracker = create_ultralytics_adapter(settings, names, a.fps, allow_execution=True)
    tracker.backend = LoggedBoundsBackend(tracker.backend, W, H)
    adapter = YoloAdapter(names, det["minimum_confidence"])
    writer = cv2.VideoWriter(str(out / "overlay.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), a.fps, (W, H))
    tracks, k, idx, next_t = {}, 0, -1, 0.0
    with (out / "tracks.jsonl").open("w", encoding="utf-8") as f:
        while True:
            if not cap.grab():
                break
            idx += 1
            t = cap.get(cv2.CAP_PROP_POS_MSEC) / 1000.0
            if t + 1e-6 < next_t:
                continue
            if a.max_seconds and t > a.max_seconds:
                break
            next_t += 1.0 / a.fps
            ok, img = cap.retrieve()
            if not ok:
                break
            info = FrameInfo(Path(a.video).stem, k, k + 1, W, H, float(a.fps), 10 ** 7); k += 1
            pred = model.predict(img, imgsz=imgsz, conf=det["minimum_confidence"], iou=det["nms_iou"], max_det=det["max_det"], agnostic_nms=agnostic, half=a.half,
                                 classes=list(COCO_TO_4) if a.coco else None, verbose=False)[0]
            if a.coco:
                pred = to_four_classes(pred)
            if ignore:
                pred = pred[[not any(rx <= (b[0] + b[2]) / 2 <= rx + rw and ry <= (b[1] + b[3]) / 2 <= ry + rh for rx, ry, rw, rh in ignore)
                             for b in pred.boxes.xyxy.tolist()]]
            for tr in tracker.update(adapter.adapt(pred, info), image=img).tracks:
                box = tuple(round(v, 1) for v in tr.bbox_xyxy)
                tracks.setdefault(tr.track_id, []).append((round(t, 3), box, tr.class_name))
                f.write(json.dumps({"t": round(t, 3), "frame": idx, "track_id": tr.track_id, "class": tr.class_name, "conf": round(tr.confidence, 3), "bbox_xyxy": box}) + "\n")
                x1, y1, x2, y2 = map(int, box)
                cv2.rectangle(img, (x1, y1), (x2, y2), (0, 200, 255), 2)
                cv2.putText(img, f"{tr.track_id} {tr.class_name}", (x1, max(12, y1 - 3)), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 200, 255), 1)
            cv2.putText(img, f"t={t:7.1f}s", (8, H - 10), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
            writer.write(img)
    writer.release(); cap.release()
    frag = fragments(tracks)
    lengths = sorted(pts[-1][0] - pts[0][0] for pts in tracks.values())
    summary = {"video": a.video, "weights": a.weights or det["model_path"], "coco": a.coco, "imgsz": imgsz, "half": a.half, "ignore": a.ignore, "tracking_config": str(TRACK_CONFIG.relative_to(ROOT)), "overrides": a.set, "agnostic_nms": agnostic, "sample_fps": a.fps,
               "source_fps": fps, "frames_processed": k, "seconds": round(k / a.fps, 1), "tracks": len(tracks),
               "tracks_shorter_than_1s": sum(l < 1.0 for l in lengths), "median_track_s": lengths[len(lengths) // 2] if lengths else None,
               "fragmentation_candidates": len(frag), "fragment_pairs": frag[:200], "bounds_events": len(tracker.backend.events)}
    (out / "summary.json").write_text(json.dumps(summary, indent=1), encoding="utf-8")
    print(json.dumps({k2: v for k2, v in summary.items() if k2 != "fragment_pairs"}))


if __name__ == "__main__":
    demo = {1: [(0.0, (100, 100, 140, 180), "car"), (0.3, (100, 80, 140, 160), "car")], 2: [(0.6, (100, 62, 140, 142), "car")],
            3: [(0.6, (500, 500, 520, 540), "motorcycle")]}
    assert [f[:2] for f in fragments(demo)] == [(1, 2)]
    main()
