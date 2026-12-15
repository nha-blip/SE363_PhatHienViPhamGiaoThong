from itertools import islice
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
import scripts.run_red_light_pipeline as P
from scripts.build_roi_classifier_detections import classify


def read_signals_per_crop(colour_model, image, signals, detections, use_position):
    readings = []
    for signal in signals:
        roi = signal["roi_xyxy"]
        box = P.a_in_roi(detections, roi)
        layout = signal.get("lamp_layout")
        by_pos = P.read_by_position(P.cut(image, roi), layout) if use_position and layout else None
        got = (
            by_pos
            or (classify(colour_model, P.cut(image, P.grow(box["xyxy"], 0.3)), 0.5) if box else None)
            or classify(colour_model, P.cut(image, P.grow(roi, 0.2)), 0.5)
        )
        if got:
            readings.append({"xyxy": roi, "cls": got[0], "conf": got[1]})
    return readings


def test_batched_reader_matches_per_crop_on_bellevue_frames(monkeypatch):
    torch = pytest.importorskip("torch")
    if not torch.cuda.is_available():
        pytest.skip("CUDA is required for the Bellevue equivalence test")
    for weights in (P.LIGHT_WEIGHTS, P.COLOUR_WEIGHTS):
        if not weights.is_file():
            pytest.skip(f"Missing weights: {weights}")
    YOLO = pytest.importorskip("ultralytics").YOLO

    config = P.load_active(P.ROOT / "configs/scene_configs/bellevue_ne12th_v2.json")
    ref = config["reference_image"]
    reference_image = cv2.imread(str(P.ROOT / ref["path"]))
    assert reference_image is not None
    monkeypatch.setattr(P, "REFERENCE", {"image": reference_image})
    monkeypatch.setattr(P, "TIMEBASE", {})

    light_model = YOLO(str(P.LIGHT_WEIGHTS))
    single_model = YOLO(str(P.COLOUR_WEIGHTS))
    batched_model = YOLO(str(P.COLOUR_WEIGHTS))
    frames = P.frames_for(config["camera_id"], ref["width"], ref["height"])
    scene_frames = ((index, image) for _, index, image, _ in frames if image is not None)
    checked_frames = checked_readings = 0
    for index, image in islice(scene_frames, 0, 90, 3):
        boxes = light_model.predict(image, imgsz=960, conf=0.1, verbose=False)[0].boxes
        detections = [
            {"xyxy": box, "cls": P.LIGHT_NAMES[int(cls)], "conf": float(conf)}
            for box, cls, conf in zip(boxes.xyxy.tolist(), boxes.cls.tolist(), boxes.conf.tolist())
        ]
        expected = read_signals_per_crop(single_model, image, config["signals"], detections, use_position=True)
        actual = P.read_signals(batched_model, image, config["signals"], detections, use_position=True)
        assert [(r["xyxy"], r["cls"]) for r in actual] == [
            (r["xyxy"], r["cls"]) for r in expected
        ], f"Signal readings differ at source frame {index}"
        for got, want in zip(actual, expected):
            assert abs(got["conf"] - want["conf"]) <= 1e-3, (index, got, want)
        checked_frames += 1
        checked_readings += len(expected)

    assert checked_frames == 30
    assert checked_readings > 0


def test_batched_reader_preserves_priority_order_and_skips_invalid_crops():
    image = np.zeros((24, 60, 3), dtype=np.uint8)
    image[:4, 15:25] = (0, 0, 255)
    signals = [
        {"roi_xyxy": [0, 0, 10, 10]},
        {"roi_xyxy": [15, 0, 25, 12], "lamp_layout": "vertical3"},
        {"roi_xyxy": [30, 0, 40, 10]},
        {"roi_xyxy": [45, 0, 55, 10]},
        {"roi_xyxy": [100, 100, 101, 101]},
    ]
    detections = [
        {"xyxy": box, "conf": 0.9}
        for box in ([2, 2, 8, 8], [17, 2, 23, 8], [32, 2, 38, 8], [49, 4, 50, 5])
    ]

    def prediction(top1, conf):
        return SimpleNamespace(probs=SimpleNamespace(top1=top1, top1conf=conf))

    model = Mock(names=["red", "green", "yellow", "none"])
    model.predict.side_effect = [
        [prediction(0, 0.49), prediction(1, 0.5)],
        [prediction(2, 0.8), prediction(3, 0.97)],
    ]

    assert P.read_signals(model, image, signals, detections, use_position=True) == [
        {"xyxy": signals[0]["roi_xyxy"], "cls": "yellow", "conf": 0.8},
        {"xyxy": signals[1]["roi_xyxy"], "cls": "red", "conf": 1.0},
        {"xyxy": signals[2]["roi_xyxy"], "cls": "green", "conf": 0.5},
    ]
    assert model.predict.call_count == 2
    batch_shapes = []
    for call in model.predict.call_args_list:
        (patches,) = call.args
        assert isinstance(patches, list)
        assert call.kwargs == {"imgsz": 64, "verbose": False}
        batch_shapes.append([patch.shape[:2] for patch in patches])
    assert batch_shapes == [[(10, 10), (10, 10)], [(12, 12), (12, 14)]]
