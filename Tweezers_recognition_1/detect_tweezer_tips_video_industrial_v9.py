#!/usr/bin/env python3
"""Industrial-speed video tweezer-tip recognition.

This script reuses the accurate v9 still-image detector as a keyframe detector,
then tracks the detected tweezer tips between keyframes with Lucas-Kanade optical
flow. Heavy Hough/feature/model detection is only used for initialization,
periodic correction, and recovery after tracking loss.
"""

from __future__ import annotations

import argparse
import importlib.util
import json
import math
import pickle
import sys
import time
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


SCRIPT_DIR = Path(__file__).resolve().parent
RECOGNITION_DIR = SCRIPT_DIR.parent
DETECTOR_PATH = RECOGNITION_DIR / "detect_tweezer_tips_v9.py"
DEFAULT_MODEL_PATH = RECOGNITION_DIR / "tip_endpoint_model.pkl"
DEFAULT_VIDEO_PATH = SCRIPT_DIR / "1.mp4"


@dataclass
class BranchTrack:
    entry: np.ndarray
    tip: np.ndarray
    probability: float
    score: float
    age: int = 0
    lost: int = 0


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


def point_inside(point: np.ndarray, width: int, height: int) -> bool:
    return 0 <= float(point[0]) < width and 0 <= float(point[1]) < height


def resize_for_detection(frame: np.ndarray, scale: float) -> np.ndarray:
    if scale == 1.0:
        return frame
    return cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)


def run_keyframe_detector(detector, frame: np.ndarray, model, scale: float):
    image = resize_for_detection(frame, scale)
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    extractor = detector.FeatureExtractor(gray)
    scored = detector.score_candidates(gray, model)
    selected = detector.select_branches(scored, extractor)
    selected = detector.refine_closed_tip_depth(selected, gray.shape)
    selected, tip_refinement = detector.refine_tip_endpoints(selected, gray)

    tracks: list[BranchTrack] = []
    for item in selected:
        c = item["candidate"]
        tracks.append(
            BranchTrack(
                entry=np.array(c.entry, dtype=np.float32) / scale,
                tip=np.array(c.tip, dtype=np.float32) / scale,
                probability=float(item.get("probability", 0.0)),
                score=float(item.get("score", 0.0)),
            )
        )
    return tracks, len(scored), tip_refinement


def template_recover_tip(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    tip: np.ndarray,
    width: int,
    height: int,
    patch_radius: int = 18,
    search_radius: int = 140,
    min_score: float = 0.38,
):
    x = int(round(float(tip[0])))
    y = int(round(float(tip[1])))
    if x - patch_radius < 0 or y - patch_radius < 0:
        return None
    if x + patch_radius + 1 > width or y + patch_radius + 1 > height:
        return None

    template = prev_gray[y - patch_radius : y + patch_radius + 1, x - patch_radius : x + patch_radius + 1]
    sx1 = max(0, x - search_radius)
    sy1 = max(0, y - search_radius)
    sx2 = min(width, x + search_radius + 1)
    sy2 = min(height, y + search_radius + 1)
    search = gray[sy1:sy2, sx1:sx2]
    if search.shape[0] < template.shape[0] or search.shape[1] < template.shape[1]:
        return None

    result = cv2.matchTemplate(search, template, cv2.TM_CCOEFF_NORMED)
    _min_val, max_val, _min_loc, max_loc = cv2.minMaxLoc(result)
    if max_val < min_score:
        return None
    recovered = np.array(
        [sx1 + max_loc[0] + patch_radius, sy1 + max_loc[1] + patch_radius],
        dtype=np.float32,
    )
    if float(np.linalg.norm(recovered - tip)) > search_radius:
        return None
    return recovered


def track_with_optical_flow(
    prev_gray: np.ndarray,
    gray: np.ndarray,
    tracks: list[BranchTrack],
    width: int,
    height: int,
    max_flow_error: float,
    max_motion: float,
):
    if not tracks:
        return []

    pts0 = np.array([track.tip for track in tracks], dtype=np.float32).reshape(-1, 1, 2)
    pts1, status, err = cv2.calcOpticalFlowPyrLK(
        prev_gray,
        gray,
        pts0,
        None,
        winSize=(41, 41),
        maxLevel=4,
        criteria=(cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 24, 0.02),
    )
    if pts1 is None or status is None:
        pts1 = pts0.copy()
        status = np.zeros((len(pts0), 1), dtype=np.uint8)

    err = np.full((len(pts0), 1), max_flow_error + 1.0, dtype=np.float32) if err is None else err
    next_tracks: list[BranchTrack] = []
    for idx, old in enumerate(tracks):
        new_tip = None
        used_template = False
        if bool(status[idx, 0]):
            lk_tip = pts1[idx, 0].astype(np.float32)
            tip_err = float(err[idx, 0])
            tip_move = float(np.linalg.norm(lk_tip - old.tip))
            if tip_err <= max_flow_error and tip_move <= max_motion and point_inside(lk_tip, width, height):
                new_tip = lk_tip

        if new_tip is None:
            recovered = template_recover_tip(prev_gray, gray, old.tip, width, height)
            if recovered is not None:
                new_tip = recovered
                used_template = True

        if new_tip is None:
            continue

        delta = new_tip - old.tip
        if float(np.linalg.norm(delta)) > max_motion * 1.25:
            continue
        new_entry = old.entry + delta
        length = float(np.linalg.norm(new_tip - new_entry))
        if length < 40.0:
            continue
        if not point_inside(new_tip, width, height):
            continue

        next_tracks.append(
            BranchTrack(
                entry=new_entry,
                tip=new_tip,
                probability=max(0.25, old.probability * (0.996 if used_template else 0.998)),
                score=old.score,
                age=old.age + 1,
                lost=0,
            )
        )
    return next_tracks


def merge_detection_with_tracks(
    tracked: list[BranchTrack],
    detected: list[BranchTrack],
    max_correction_distance: float,
):
    if not detected:
        return tracked
    if not tracked:
        return detected

    merged: list[BranchTrack] = []
    used_detected: set[int] = set()
    for old in tracked:
        best_i = None
        best_d = float("inf")
        for i, det in enumerate(detected):
            if i in used_detected:
                continue
            d = float(np.linalg.norm(det.tip - old.tip))
            if d < best_d:
                best_d = d
                best_i = i
        if best_i is not None and best_d <= max_correction_distance:
            det = detected[best_i]
            used_detected.add(best_i)
            merged.append(
                BranchTrack(
                    entry=0.35 * old.entry + 0.65 * det.entry,
                    tip=0.35 * old.tip + 0.65 * det.tip,
                    probability=det.probability,
                    score=det.score,
                    age=0,
                )
            )
        else:
            merged.append(old)

    for i, det in enumerate(detected):
        if i not in used_detected and len(merged) < 2:
            merged.append(det)
    return merged[:2]


def draw_tracks(frame: np.ndarray, tracks: list[BranchTrack], mode: str):
    out = frame.copy()
    for track in tracks:
        entry = tuple(int(round(v)) for v in track.entry)
        tip = tuple(int(round(v)) for v in track.tip)
        cv2.line(out, entry, tip, (30, 30, 255), 5, cv2.LINE_AA)
        cv2.circle(out, tip, 13, (0, 0, 0), 2, cv2.LINE_AA)
        cv2.circle(out, tip, 11, (70, 255, 0), 2, cv2.LINE_AA)
        cv2.circle(out, tip, 3, (0, 0, 0), -1, cv2.LINE_AA)
        cv2.circle(out, tip, 2, (70, 255, 0), -1, cv2.LINE_AA)
    cv2.putText(out, mode, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(out, mode, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.72, (255, 255, 255), 1, cv2.LINE_AA)
    return out


def serialize_tracks(tracks: list[BranchTrack]):
    rows = []
    for track in tracks:
        rows.append(
            {
                "entry": [round(float(v), 2) for v in track.entry],
                "tip": [round(float(v), 2) for v in track.tip],
                "probability": round(float(track.probability), 4),
                "score": round(float(track.score), 4),
                "age": int(track.age),
            }
        )
    return rows


def parse_args():
    parser = argparse.ArgumentParser(description="Industrial-speed tweezer-tip video recognition.")
    parser.add_argument("--video", default=str(DEFAULT_VIDEO_PATH), help="Input video path.")
    parser.add_argument("--output", default="", help="Annotated output video path.")
    parser.add_argument("--model", default=str(DEFAULT_MODEL_PATH), help="tip_endpoint_model.pkl path.")
    parser.add_argument("--display", action="store_true", help="Show annotated frames while processing.")
    parser.add_argument("--max-frames", type=int, default=0, help="Optional limit for testing.")
    parser.add_argument("--detector-scale", type=float, default=0.35, help="Scale for keyframe detector.")
    parser.add_argument("--keyframe-interval", type=int, default=30, help="Run full detector every N frames.")
    parser.add_argument("--max-flow-error", type=float, default=45.0, help="Optical-flow error threshold.")
    parser.add_argument("--max-motion", type=float, default=180.0, help="Maximum tip motion per frame.")
    parser.add_argument("--correction-distance", type=float, default=150.0, help="Maximum keyframe correction distance.")
    parser.add_argument("--report-stride", type=int, default=5, help="Write one JSON frame record every N frames.")
    return parser.parse_args()


def main():
    args = parse_args()
    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    if not (0.1 <= args.detector_scale <= 1.0):
        raise ValueError("--detector-scale must be between 0.1 and 1.0")
    if args.keyframe_interval < 1:
        raise ValueError("--keyframe-interval must be >= 1")

    output_path = Path(args.output) if args.output else video_path.with_name(f"{video_path.stem}_tips_v9_industrial.mp4")
    report_path = output_path.with_suffix(".json")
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

    writer = cv2.VideoWriter(str(output_path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (width, height))
    if not writer.isOpened():
        raise RuntimeError(f"cannot write video: {output_path}")

    tracks: list[BranchTrack] = []
    prev_gray = None
    frame_reports = []
    processed = 0
    detector_frames = 0
    tracked_frames = 0
    started = time.time()

    while True:
        ok, frame = cap.read()
        if not ok:
            break
        if args.max_frames and processed >= args.max_frames:
            break

        t0 = time.time()
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        mode = "TRACK"
        candidate_count = 0
        tip_refinement = []

        need_detector = processed == 0 or not tracks or processed % args.keyframe_interval == 0
        if prev_gray is not None and tracks and not need_detector:
            next_tracks = track_with_optical_flow(
                prev_gray,
                gray,
                tracks,
                width,
                height,
                args.max_flow_error,
                args.max_motion,
            )
            if next_tracks:
                tracks = next_tracks
                tracked_frames += 1
            else:
                need_detector = True

        if need_detector:
            detected, candidate_count, tip_refinement = run_keyframe_detector(
                detector, frame, model, args.detector_scale
            )
            tracks = merge_detection_with_tracks(tracks, detected, args.correction_distance)
            detector_frames += 1
            mode = "DETECT" if detected else "LOST"

        elapsed_ms = (time.time() - t0) * 1000.0
        annotated = draw_tracks(frame, tracks, mode)
        writer.write(annotated)

        if processed % max(1, args.report_stride) == 0 or mode != "TRACK":
            frame_reports.append(
                {
                    "frame_index": processed,
                    "mode": mode,
                    "elapsed_ms": round(elapsed_ms, 2),
                    "candidate_count": candidate_count,
                    "tips": serialize_tracks(tracks),
                    "tip_refinement": tip_refinement,
                }
            )

        processed += 1
        prev_gray = gray

        if processed == 1 or processed % 100 == 0:
            tips = [row["tip"] for row in serialize_tracks(tracks)]
            print(f"frame {processed}/{total_frames or '?'} mode={mode} tips={tips} elapsed_ms={elapsed_ms:.1f}")

        if args.display:
            cv2.imshow("tweezer tips industrial v9", annotated)
            if cv2.waitKey(1) & 0xFF in (27, ord("q")):
                break

    cap.release()
    writer.release()
    if args.display:
        cv2.destroyAllWindows()

    wall_time = time.time() - started
    report = {
        "strategy": "v9 keyframe detector plus Lucas-Kanade optical-flow tracking",
        "video": str(video_path),
        "output": str(output_path),
        "model": str(Path(args.model)),
        "fps": fps,
        "width": width,
        "height": height,
        "total_frames": total_frames,
        "processed_frames": processed,
        "detector_frames": detector_frames,
        "tracked_frames": tracked_frames,
        "detector_scale": args.detector_scale,
        "keyframe_interval": args.keyframe_interval,
        "wall_time_sec": round(wall_time, 2),
        "avg_processing_fps": round(processed / wall_time, 2) if wall_time > 0 else None,
        "frames": frame_reports,
    }
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Output video: {output_path}")
    print(f"Report: {report_path}")
    print(f"Processed FPS: {report['avg_processing_fps']}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
