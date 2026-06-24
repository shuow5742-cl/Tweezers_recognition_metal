#!/usr/bin/env python3
"""Run the v9 tweezer-tip detector on a video.

The detector logic is imported from the still-image script in the parent
directory, so the video output uses the same candidate scoring, endpoint
refinement, and drawing style as the good *_tips_v9.png results.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import pickle
import sys
import time
from pathlib import Path

import cv2


SCRIPT_DIR = Path(__file__).resolve().parent
RECOGNITION_DIR = SCRIPT_DIR.parent
DETECTOR_PATH = RECOGNITION_DIR / "detect_tweezer_tips_v9.py"
DEFAULT_MODEL_PATH = RECOGNITION_DIR / "tip_endpoint_model.pkl"
DEFAULT_VIDEO_PATH = SCRIPT_DIR / "1.mp4"


def load_detector():
    spec = importlib.util.spec_from_file_location("tweezer_tip_detector_v9", DETECTOR_PATH)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"cannot load detector script: {DETECTOR_PATH}")
    module = importlib.util.module_from_spec(spec)
    sys.modules["tweezer_tip_detector_v9"] = module
    spec.loader.exec_module(module)
    return module


def load_model(model_path: Path):
    if not model_path.exists():
        print(f"Model not found, using fallback heuristic: {model_path}")
        return None
    with model_path.open("rb") as f:
        payload = pickle.load(f)
    if isinstance(payload, dict) and "model" in payload:
        return payload["model"]
    return payload


def draw_result_scaled(frame, selected, scale: float):
    out = frame.copy()
    for item in selected:
        c = item["candidate"]
        entry = tuple(int(round(v / scale)) for v in c.entry)
        tip = tuple(int(round(v / scale)) for v in c.tip)
        cv2.line(out, entry, tip, (30, 30, 255), 5, cv2.LINE_AA)
        cv2.circle(out, tip, 13, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(out, tip, 11, (70, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(out, tip, 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, tip, 2, (70, 255, 0), -1, cv2.LINE_AA)
    return out


def detect_frame(detector, frame, model, scale: float):
    if scale != 1.0:
        image_for_detection = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
    else:
        image_for_detection = frame

    gray = cv2.cvtColor(image_for_detection, cv2.COLOR_BGR2GRAY)
    extractor = detector.FeatureExtractor(gray)
    scored = detector.score_candidates(gray, model)
    selected = detector.select_branches(scored, extractor)
    selected = detector.refine_closed_tip_depth(selected, gray.shape)
    selected, tip_refinement = detector.refine_tip_endpoints(selected, gray)
    annotated = detector.draw_result(frame, selected) if scale == 1.0 else draw_result_scaled(frame, selected, scale)
    return annotated, selected, len(scored), tip_refinement


def serialize_selected_scaled(detector, item, scale: float):
    data = detector.serialize_selected(item)
    if scale != 1.0:
        data["entry"] = [round(float(v) / scale, 2) for v in data["entry"]]
        data["tip"] = [round(float(v) / scale, 2) for v in data["tip"]]
        data["length"] = round(float(data["length"]) / scale, 2)
    return data


def serialize_frame(detector, frame_index, selected, candidate_count, elapsed_ms, tip_refinement, scale: float):
    return {
        "frame_index": frame_index,
        "branches": [serialize_selected_scaled(detector, item, scale) for item in selected],
        "candidate_count": candidate_count,
        "elapsed_ms": round(elapsed_ms, 2),
        "tip_refinement": tip_refinement,
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Detect and display metal tweezer tips in a video.")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO_PATH), help="Input video path.")
    parser.add_argument("--output", default="", help="Annotated output video path.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="tip_endpoint_model.pkl path.")
    parser.add_argument("--display", action="store_true", help="Show annotated frames while processing.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for testing.")
    parser.add_argument("--report", default="", help="Optional JSON report path.")
    parser.add_argument(
        "--scale",
        type=float,
        default=0.5,
        help="Detection scale. 0.5 is much faster; 1.0 runs at full video resolution.",
    )
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not (0.1 <= args.scale <= 1.0):
        raise ValueError("--scale must be between 0.1 and 1.0")

    output_path = Path(args.output) if args.output else video_path.with_name(f"{video_path.stem}_tips_v9.mp4")
    report_path = Path(args.report) if args.report else output_path.with_suffix(".json")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    detector = load_detector()
    model = load_model(Path(args.model))

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    writer = cv2.VideoWriter(
        str(output_path),
        cv2.VideoWriter_fourcc(*"mp4v"),
        fps,
        (width, height),
    )
    if not writer.isOpened():
        raise RuntimeError(f"cannot write video: {output_path}")

    frame_reports = []
    processed = 0
    started = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and processed >= args.max_frames:
            break

        t0 = time.time()
        annotated, selected, candidate_count, tip_refinement = detect_frame(detector, frame, model, args.scale)
        elapsed_ms = (time.time() - t0) * 1000.0

        writer.write(annotated)
        frame_reports.append(
            serialize_frame(detector, processed, selected, candidate_count, elapsed_ms, tip_refinement, args.scale)
        )

        processed += 1
        if processed == 1 or processed % 25 == 0:
            tips = [serialize_selected_scaled(detector, item, args.scale)["tip"] for item in selected]
            print(f"frame {processed}/{total_frames or '?'} tips={tips} elapsed_ms={elapsed_ms:.1f}")

        if args.display:
            cv2.imshow("tweezer tips v9", annotated)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    cap.release()
    writer.release()
    if args.display:
        cv2.destroyAllWindows()

    report = {
        "strategy": "v9 still-image detector applied frame-by-frame to video",
        "video": str(video_path),
        "output": str(output_path),
        "model": str(Path(args.model)),
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "processed_frames": processed,
        "scale": args.scale,
        "wall_time_sec": round(time.time() - started, 2),
        "frames": frame_reports,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Output video: {output_path}")
    print(f"Report: {report_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
