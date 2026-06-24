#!/usr/bin/env python3
"""
Detect two tweezer branches and mark their tips in still images. v3 hybrid detector.

This v2 detector does not assume the tweezers enter from the top. The two
branches may enter from any image edge. A branch candidate is a thick, dark,
long structure with one end near an image border; its tip is the opposite end,
farther inside the image.

Output:
- annotated *_tips_v2.png files
- contact_sheet.jpg
- report.json
"""

from __future__ import annotations

import argparse
import glob
import json
import math
import os
from dataclasses import dataclass, asdict
from pathlib import Path

import cv2
import numpy as np


IMAGE_PATTERNS = ("*.bmp", "*.png", "*.jpg", "*.jpeg", "*.tif", "*.tiff")


@dataclass
class LineCandidate:
    segment: tuple[float, float, float, float]
    entry: tuple[float, float]
    tip: tuple[float, float]
    entry_side: str
    entry_border_distance: float
    tip_border_distance: float
    length: float
    angle: float
    score: float
    mask_name: str
    gray_mean: float
    support: float


def point_dist(a: tuple[float, float], b: tuple[float, float]) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 180.0
    return min(d, 180.0 - d)


def border_distance(p: tuple[float, float], w: int, h: int) -> float:
    x, y = p
    return min(x, w - 1 - x, y, h - 1 - y)


def nearest_side(p: tuple[float, float], w: int, h: int) -> str:
    x, y = p
    return min(
        (("L", x), ("R", w - 1 - x), ("T", y), ("B", h - 1 - y)),
        key=lambda item: item[1],
    )[0]


def segment_angle(x1: float, y1: float, x2: float, y2: float) -> float:
    return (math.degrees(math.atan2(y2 - y1, x2 - x1)) + 180.0) % 180.0


def make_masks(gray: np.ndarray) -> list[tuple[str, np.ndarray]]:
    """Build thick dark masks; fine hairs are suppressed by opening."""
    masks: list[tuple[str, np.ndarray]] = []

    open_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    close_kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13))

    for threshold in (80, 100, 120, 140, 160, 180):
        mask = (gray < threshold).astype("uint8") * 255
        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
        area_fraction = float(mask.mean() / 255.0)
        if 0.001 < area_fraction < 0.22:
            masks.append((f"gray<{threshold}", mask))

    # Relative darkness helps when the whole frame is darker or the metal is gray,
    # not black. It still requires gray<205 to avoid pure highlight edges.
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
    )
    darkness = cv2.subtract(background, gray)
    dark_threshold = max(25.0, float(np.percentile(darkness, 93)))
    mask = ((darkness > dark_threshold) & (gray < 205)).astype("uint8") * 255
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, open_kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, close_kernel)
    area_fraction = float(mask.mean() / 255.0)
    if 0.001 < area_fraction < 0.25:
        masks.append((f"relative_dark>{dark_threshold:.0f}", mask))

    return masks


def sample_line_support(
    gray: np.ndarray,
    mask: np.ndarray,
    x1: float,
    y1: float,
    x2: float,
    y2: float,
    half_width: int = 5,
) -> tuple[float, float]:
    length = max(1.0, point_dist((x1, y1), (x2, y2)))
    n = max(25, min(180, int(length / 5)))
    dx = (x2 - x1) / length
    dy = (y2 - y1) / length
    nx = -dy
    ny = dx
    h, w = gray.shape[:2]

    values = []
    supports = []
    for i in range(n):
        t = i / (n - 1) if n > 1 else 0.5
        cx = x1 + (x2 - x1) * t
        cy = y1 + (y2 - y1) * t
        for offset in range(-half_width, half_width + 1, 2):
            x = int(round(cx + nx * offset))
            y = int(round(cy + ny * offset))
            if 0 <= x < w and 0 <= y < h:
                values.append(int(gray[y, x]))
                supports.append(mask[y, x] > 0)

    if not values:
        return 255.0, 0.0
    return float(np.mean(values)), float(np.mean(supports))


def collect_candidates(gray: np.ndarray) -> list[LineCandidate]:
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    border_tol = max(70.0, min_dim * 0.075)
    min_length = max(120.0, min_dim * 0.10)
    hough_threshold = max(55, int(min_dim * 0.035))
    max_line_gap = max(35, int(min_dim * 0.035))

    candidates: list[LineCandidate] = []
    for mask_name, mask in make_masks(gray):
        lines = cv2.HoughLinesP(
            mask,
            rho=1,
            theta=np.pi / 180.0,
            threshold=hough_threshold,
            minLineLength=int(min_length),
            maxLineGap=max_line_gap,
        )
        if lines is None:
            continue

        for line in lines[:, 0, :]:
            x1, y1, x2, y2 = map(float, line)
            p1 = (x1, y1)
            p2 = (x2, y2)
            length = point_dist(p1, p2)
            if length < min_length:
                continue

            d1 = border_distance(p1, w, h)
            d2 = border_distance(p2, w, h)
            if min(d1, d2) > border_tol:
                continue

            if d1 <= d2:
                entry, tip = p1, p2
                entry_dist, tip_dist = d1, d2
            else:
                entry, tip = p2, p1
                entry_dist, tip_dist = d2, d1

            inward_gain = tip_dist - entry_dist
            if inward_gain < max(70.0, min_dim * 0.055):
                continue

            gray_mean, support = sample_line_support(gray, mask, x1, y1, x2, y2)
            if support < 0.20 or gray_mean > 195.0:
                continue

            angle = segment_angle(x1, y1, x2, y2)
            score = (
                length
                + 1.60 * inward_gain
                + 80.0 * support
                + max(0.0, 190.0 - gray_mean)
                - 0.40 * entry_dist
            )
            candidates.append(
                LineCandidate(
                    segment=(x1, y1, x2, y2),
                    entry=entry,
                    tip=tip,
                    entry_side=nearest_side(entry, w, h),
                    entry_border_distance=entry_dist,
                    tip_border_distance=tip_dist,
                    length=length,
                    angle=angle,
                    score=score,
                    mask_name=mask_name,
                    gray_mean=gray_mean,
                    support=support,
                )
            )

    # Remove almost identical Hough duplicates from different thresholds.
    kept: list[LineCandidate] = []
    for candidate in sorted(candidates, key=lambda c: c.score, reverse=True):
        duplicate = False
        for old in kept:
            if (
                candidate.entry_side == old.entry_side
                and angle_diff(candidate.angle, old.angle) < 3.0
                and point_dist(candidate.entry, old.entry) < 25.0
                and point_dist(candidate.tip, old.tip) < 35.0
            ):
                duplicate = True
                break
        if not duplicate:
            kept.append(candidate)

    return kept[:180]


def collect_component_candidates(gray: np.ndarray) -> list[LineCandidate]:
    """Component-level candidates are used when the two opened prongs are separate blobs."""
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    border_tol = max(70.0, min_dim * 0.075)
    min_length = max(180.0, min_dim * 0.12)
    min_area = 8000

    candidates: list[LineCandidate] = []
    for mask_name, mask in make_masks(gray):
        binary = (mask > 0).astype("uint8")
        num_labels, labels, stats, _centroids = cv2.connectedComponentsWithStats(binary, 8)
        for label in range(1, num_labels):
            x, y, bw, bh, area = stats[label]
            if area < min_area:
                continue
            if min(x, w - (x + bw), y, h - (y + bh)) > border_tol:
                continue

            ys, xs = np.where(labels == label)
            if len(xs) > 15000:
                step = max(1, len(xs) // 15000)
                xs = xs[::step]
                ys = ys[::step]
            points = np.column_stack([xs.astype("float32"), ys.astype("float32")])
            mean = points.mean(axis=0)
            centered = points - mean
            cov = np.cov(centered.T)
            values, vectors = np.linalg.eigh(cov)
            axis = vectors[:, values.argmax()]
            projection = centered @ axis
            lo, hi = np.percentile(projection, [1, 99])
            length = float(hi - lo)
            if length < min_length:
                continue

            end_band = max(1.0, 0.03 * (hi - lo))
            p_lo = points[projection <= lo + end_band].mean(axis=0)
            p_hi = points[projection >= hi - end_band].mean(axis=0)
            e1 = (float(p_lo[0]), float(p_lo[1]))
            e2 = (float(p_hi[0]), float(p_hi[1]))
            d1 = border_distance(e1, w, h)
            d2 = border_distance(e2, w, h)
            if min(d1, d2) > border_tol:
                continue
            if d1 <= d2:
                entry, tip = e1, e2
                entry_dist, tip_dist = d1, d2
            else:
                entry, tip = e2, e1
                entry_dist, tip_dist = d2, d1
            if tip_dist - entry_dist < max(60.0, min_dim * 0.04):
                continue

            component_pixels = gray[labels == label]
            gray_mean = float(component_pixels.mean())
            angle = segment_angle(entry[0], entry[1], tip[0], tip[1])
            score = (
                length
                + 1.55 * (tip_dist - entry_dist)
                + min(450.0, math.sqrt(float(area)) * 2.2)
                + max(0.0, 190.0 - gray_mean)
                - 0.30 * entry_dist
            )
            candidate = LineCandidate(
                segment=(entry[0], entry[1], tip[0], tip[1]),
                entry=entry,
                tip=tip,
                entry_side=nearest_side(entry, w, h),
                entry_border_distance=entry_dist,
                tip_border_distance=tip_dist,
                length=length,
                angle=angle,
                score=score,
                mask_name=f"{mask_name}#component:{label}",
                gray_mean=gray_mean,
                support=1.0,
            )
            candidates.append(candidate)

    return candidates


def candidate_source(candidate: LineCandidate) -> str:
    return "component" if "#component:" in candidate.mask_name else "hough"


def component_group(candidate: LineCandidate) -> tuple[str, str] | None:
    if "#component:" not in candidate.mask_name:
        return None
    mask_name, component_id = candidate.mask_name.split("#component:", 1)
    return mask_name, component_id


def are_distinct_components(a: LineCandidate, b: LineCandidate) -> bool:
    ga = component_group(a)
    gb = component_group(b)
    return ga is not None and gb is not None and ga[0] == gb[0] and ga[1] != gb[1]


def are_same_components(a: LineCandidate, b: LineCandidate) -> bool:
    ga = component_group(a)
    gb = component_group(b)
    return ga is not None and gb is not None and ga == gb


def all_branch_candidates(gray: np.ndarray) -> list[LineCandidate]:
    candidates = collect_component_candidates(gray) + collect_candidates(gray)
    return sorted(candidates, key=lambda c: c.score, reverse=True)[:260]


def choose_branch_pair(gray: np.ndarray) -> tuple[LineCandidate, LineCandidate, dict]:
    h, w = gray.shape[:2]
    min_dim = min(h, w)
    candidates = all_branch_candidates(gray)
    best: tuple[float, LineCandidate, LineCandidate, dict] | None = None

    for i, a in enumerate(candidates):
        for b in candidates[i + 1 :]:
            if a.entry_side != b.entry_side:
                continue

            entry_sep = point_dist(a.entry, b.entry)
            tip_sep = point_dist(a.tip, b.tip)
            line_sep = (entry_sep + tip_sep) * 0.5
            angle_sep = angle_diff(a.angle, b.angle)
            distinct_components = are_distinct_components(a, b)
            same_components = are_same_components(a, b)

            # The opened-prong case is handled by distinct components. Otherwise
            # use line geometry so a merged/closed tweezer can still produce two
            # branch lines ending at nearly the same tip.
            if max(entry_sep, tip_sep, line_sep) < max(90.0, min_dim * 0.06):
                continue
            if not distinct_components:
                if max(entry_sep, tip_sep, line_sep) < max(115.0, min_dim * 0.075):
                    continue
                if angle_sep < 4.0 and line_sep < max(130.0, min_dim * 0.085):
                    continue

            score = (
                a.score
                + b.score
                + 0.12 * min(entry_sep, min_dim * 0.70)
                + 0.12 * min(tip_sep, min_dim * 0.70)
                + 0.03 * min(max(entry_sep, tip_sep), min_dim * 0.90)
            )

            if distinct_components:
                score += 1800.0
                if candidate_source(a) == "component" and candidate_source(b) == "component":
                    score += 250.0
            else:
                # Component centerlines are not reliable when the two prongs are
                # merged. In that case Hough branch/boundary lines are preferred.
                if candidate_source(a) == "component":
                    score -= 700.0
                if candidate_source(b) == "component":
                    score -= 700.0

            if same_components and tip_sep < 70.0 and entry_sep > 140.0 and angle_sep < 12.0:
                score -= 900.0
            if same_components and tip_sep < 35.0 and entry_sep > 120.0:
                score -= 500.0
            if not distinct_components and tip_sep < 45.0 and entry_sep < 80.0:
                score -= 1000.0

            info = {
                "entry_separation": entry_sep,
                "tip_separation": tip_sep,
                "angle_separation": angle_sep,
                "candidate_count": len(candidates),
                "pair_score": score,
                "distinct_components": distinct_components,
                "same_components": same_components,
                "source1": candidate_source(a),
                "source2": candidate_source(b),
            }
            if best is None or score > best[0]:
                best = score, a, b, info

    if best is None:
        raise RuntimeError(f"no valid branch pair found; candidates={len(candidates)}")

    _, a, b, info = best
    return a, b, info


def draw_cross(
    image: np.ndarray,
    point: tuple[float, float],
    color: tuple[int, int, int] = (80, 255, 0),
    size: int = 30,
    thickness: int = 6,
) -> None:
    x = int(round(point[0]))
    y = int(round(point[1]))
    cv2.line(image, (x - size, y - size), (x + size, y + size), color, thickness, cv2.LINE_AA)
    cv2.line(image, (x - size, y + size), (x + size, y - size), color, thickness, cv2.LINE_AA)
    cv2.circle(image, (x, y), max(8, size // 3), color, max(2, thickness // 2), cv2.LINE_AA)


def draw_candidate(image: np.ndarray, candidate: LineCandidate, color: tuple[int, int, int]) -> None:
    entry = tuple(int(round(v)) for v in candidate.entry)
    tip = tuple(int(round(v)) for v in candidate.tip)
    cv2.line(image, entry, tip, color, 6, cv2.LINE_AA)
    draw_cross(image, candidate.tip)


def annotate(image: np.ndarray, a: LineCandidate, b: LineCandidate, info: dict) -> np.ndarray:
    out = image.copy()
    red = (30, 30, 255)
    draw_candidate(out, a, red)
    draw_candidate(out, b, red)

    return out


def serialize_candidate(candidate: LineCandidate) -> dict:
    data = asdict(candidate)
    for key in ("segment", "entry", "tip"):
        data[key] = [round(float(v), 2) for v in data[key]]
    for key in (
        "entry_border_distance",
        "tip_border_distance",
        "length",
        "angle",
        "score",
        "gray_mean",
        "support",
    ):
        data[key] = round(float(data[key]), 3)
    return data


def process_image(path: Path, output_dir: Path) -> dict:
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f"cannot read image: {path}")
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    branch1, branch2, info = choose_branch_pair(gray)
    annotated = annotate(image, branch1, branch2, info)

    out_path = output_dir / f"{path.stem}_tips_v3.png"
    cv2.imwrite(str(out_path), annotated)

    return {
        "image": str(path),
        "output": str(out_path),
        "status": "ok",
        "branch1": serialize_candidate(branch1),
        "branch2": serialize_candidate(branch2),
        "entry_separation": round(float(info["entry_separation"]), 2),
        "tip_separation": round(float(info["tip_separation"]), 2),
        "angle_separation": round(float(info["angle_separation"]), 2),
        "candidate_count": int(info["candidate_count"]),
        "pair_score": round(float(info["pair_score"]), 2),
    }


def image_paths(input_dir: Path) -> list[Path]:
    paths: list[Path] = []
    for pattern in IMAGE_PATTERNS:
        paths.extend(Path(p) for p in glob.glob(str(input_dir / pattern)))
    return sorted(paths)


def make_contact_sheet(output_dir: Path) -> str | None:
    paths = sorted(output_dir.glob("*_tips_v3.png"))
    if not paths:
        return None

    thumbs = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        thumb = cv2.resize(image, (384, 288), interpolation=cv2.INTER_AREA)
        name = path.name.replace("_tips_v3.png", "")
        cv2.putText(thumb, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255, 255, 255), 2, cv2.LINE_AA)
        cv2.putText(thumb, name, (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
        thumbs.append(thumb)

    if not thumbs:
        return None

    cols = 4
    rows = int(math.ceil(len(thumbs) / cols))
    sheet = np.full((rows * 288, cols * 384, 3), 255, dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        row, col = divmod(i, cols)
        sheet[row * 288 : (row + 1) * 288, col * 384 : (col + 1) * 384] = thumb

    sheet_path = output_dir / "contact_sheet.jpg"
    cv2.imwrite(str(sheet_path), sheet)
    return str(sheet_path)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Detect tweezer branches with hybrid component/Hough strategy and mark tips.")
    parser.add_argument("--input-dir", default="/home/shuow/公共/ws061510")
    parser.add_argument("--output-dir", default="/home/shuow/公共/ws061510/061510_3")
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results = []
    failures = []
    for path in image_paths(input_dir):
        # Avoid accidentally processing previous output images if input_dir is changed.
        if output_dir in path.parents:
            continue
        try:
            result = process_image(path, output_dir)
            results.append(result)
            print(
                "OK",
                os.path.basename(path),
                "side=",
                result["branch1"]["entry_side"],
                "tip1=",
                result["branch1"]["tip"],
                "tip2=",
                result["branch2"]["tip"],
                "tip_sep=",
                result["tip_separation"],
            )
        except Exception as exc:
            failure = {"image": str(path), "status": "failed", "error": str(exc)}
            failures.append(failure)
            print("FAILED", os.path.basename(path), str(exc))

    contact_sheet = make_contact_sheet(output_dir)
    report = {
        "strategy": "v3 hybrid: separate dark components for opened tweezers, Hough branch lines for closed/merged tweezers; tip is the endpoint farther from the entry edge",
        "input_dir": str(input_dir),
        "output_dir": str(output_dir),
        "total": len(results) + len(failures),
        "ok": len(results),
        "failed": len(failures),
        "contact_sheet": contact_sheet,
        "results": results,
        "failures": failures,
    }
    report_path = output_dir / "report.json"
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Report: {report_path}")
    if contact_sheet:
        print(f"Contact sheet: {contact_sheet}")
    return 0 if not failures else 2


if __name__ == "__main__":
    raise SystemExit(main())
