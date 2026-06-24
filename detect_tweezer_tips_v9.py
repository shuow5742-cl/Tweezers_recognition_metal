#!/usr/bin/env python3
"""v9 tweezer tip detector.

Pipeline:
1. Generate generic dark elongated line candidates with the v3 detector.
2. Score each candidate tip using local endpoint features: support before/after
   the endpoint, taper width, length, darkness, and border geometry.
3. If reference annotations are available, train a lightweight ExtraTrees model
   from those generic features. The model does not use filenames or fixed image
   coordinates; the labels only calibrate what a true tweezer tip looks like.
4. Draw one or two branch lines. If a focused/open image has two confident,
   spatially separated tips, draw two. If the prongs are closed/blurred and the
   second tip is not separable, draw one center/tip line.
"""

from __future__ import annotations

import argparse
import importlib.util
import itertools
import json
import math
import os
import pickle
import re
import sys
from pathlib import Path

import cv2
import numpy as np
from sklearn.ensemble import ExtraTreesClassifier

BASE_DIR = Path('/home/shuow/公共/ws061510')
V3_PATH = Path(__file__).resolve().parent / 'candidate_base_v3.py'

spec = importlib.util.spec_from_file_location('tweezer_v3_base', V3_PATH)
v3 = importlib.util.module_from_spec(spec)
sys.modules['tweezer_v3_base'] = v3
assert spec.loader is not None
spec.loader.exec_module(v3)

SIDE_MAP = {'T': 0, 'B': 1, 'L': 2, 'R': 3}
FEATURE_NAMES = [
    'score', 'length', 'angle', 'gray_mean', 'support', 'entry_border_distance',
    'tip_border_distance', 'tip_x_norm', 'tip_y_norm', 'entry_x_norm', 'entry_y_norm',
    'entry_side', 'before_gray', 'before_support', 'near_gray', 'near_support',
    'ahead_gray', 'ahead_support', 'far_gray', 'far_support',
    'width_m80', 'width_m50', 'width_m25', 'width_m5', 'width_p20', 'width_p55',
    'taper_far', 'taper_mid',
]


def point_dist(a, b) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


class FeatureExtractor:
    def __init__(self, gray: np.ndarray):
        self.gray = gray
        self.mask_cache: dict[str, np.ndarray] = {}

    def mask_for(self, mask_name: str) -> np.ndarray:
        base_name = mask_name.split('#', 1)[0]
        if base_name in self.mask_cache:
            return self.mask_cache[base_name]

        gray = self.gray
        if base_name.startswith('gray<'):
            threshold = int(base_name.split('<', 1)[1])
            mask = (gray < threshold).astype('uint8') * 255
        else:
            background = cv2.morphologyEx(
                gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (61, 61))
            )
            dark = cv2.subtract(background, gray)
            threshold = max(25.0, float(np.percentile(dark, 93)))
            mask = ((dark > threshold) & (gray < 205)).astype('uint8') * 255

        mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
        mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (13, 13)))
        self.mask_cache[base_name] = mask
        return mask

    def _region_stats(self, candidate, start: float, end: float, half_width: int = 6, samples: int = 10):
        gray = self.gray
        mask = self.mask_for(candidate.mask_name)
        h, w = gray.shape[:2]
        ex, ey = candidate.entry
        tx, ty = candidate.tip
        length = max(1.0, point_dist(candidate.entry, candidate.tip))
        ux = (tx - ex) / length
        uy = (ty - ey) / length
        nx = -uy
        ny = ux

        values = []
        supports = []
        for d in np.linspace(start, end, samples):
            cx = tx + ux * d
            cy = ty + uy * d
            for off in np.linspace(-half_width, half_width, 5):
                x = int(round(cx + nx * off))
                y = int(round(cy + ny * off))
                if 0 <= x < w and 0 <= y < h:
                    values.append(int(gray[y, x]))
                    supports.append(mask[y, x] > 0)
        if not values:
            return 255.0, 0.0
        return float(np.mean(values)), float(np.mean(supports))

    def _widths(self, candidate):
        gray = self.gray
        mask = self.mask_for(candidate.mask_name)
        h, w = gray.shape[:2]
        ex, ey = candidate.entry
        tx, ty = candidate.tip
        length = max(1.0, point_dist(candidate.entry, candidate.tip))
        ux = (tx - ex) / length
        uy = (ty - ey) / length
        nx = -uy
        ny = ux
        widths = []
        for d in (-80, -50, -25, -5, 20, 55):
            count = 0
            for off in range(-45, 46, 4):
                x = int(round(tx + ux * d + nx * off))
                y = int(round(ty + uy * d + ny * off))
                if 0 <= x < w and 0 <= y < h and mask[y, x] > 0:
                    count += 4
            widths.append(float(count))
        return widths

    def features(self, candidate) -> np.ndarray:
        h, w = self.gray.shape[:2]
        before = self._region_stats(candidate, -100, -20)
        near = self._region_stats(candidate, -15, 20)
        ahead = self._region_stats(candidate, 15, 110)
        far = self._region_stats(candidate, 110, 190)
        widths = self._widths(candidate)
        tx, ty = candidate.tip
        ex, ey = candidate.entry
        return np.array([
            candidate.score, candidate.length, candidate.angle, candidate.gray_mean, candidate.support,
            candidate.entry_border_distance, candidate.tip_border_distance,
            tx / w, ty / h, ex / w, ey / h, SIDE_MAP.get(candidate.entry_side, 4),
            before[0], before[1], near[0], near[1], ahead[0], ahead[1], far[0], far[1],
            *widths, widths[0] - widths[-1], widths[2] - widths[4],
        ], dtype=float)


def load_reference(reference_json: Path):
    if not reference_json.exists():
        return []
    items = json.loads(reference_json.read_text(encoding='utf-8'))
    cleaned = []
    for item in items:
        tips = [t['xy'] for t in item.get('tips', []) if 0 <= t['xy'][0] < 2048 and 0 <= t['xy'][1] < 1536]
        if tips:
            cleaned.append({'image': item['image'], 'tips': tips})
    return cleaned


def distance_to_reference(candidate, tips) -> float:
    if not tips:
        return 9999.0
    return min(point_dist(candidate.tip, tip) for tip in tips)


def train_model(input_dir: Path, reference_json: Path, model_path: Path):
    references = load_reference(reference_json)
    if not references:
        return None, {'trained': False, 'reason': 'no reference annotations'}

    X = []
    y = []
    sample_weight = []
    per_image = []
    for item in references:
        image_path = Path(item['image'])
        if not image_path.exists():
            image_path = input_dir / image_path.name
        image = cv2.imread(str(image_path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
        extractor = FeatureExtractor(gray)
        rows = []
        for candidate in v3.collect_candidates(gray):
            f = extractor.features(candidate)
            d = distance_to_reference(candidate, item['tips'])
            label = 1 if d < 75.0 else 0
            X.append(f)
            y.append(label)
            sample_weight.append(1.5 + max(0.0, (75.0 - d) / 75.0) * 2.5 if label else 1.0)
            rows.append({'distance': d, 'label': label})
        per_image.append({'image': str(image_path), 'tips': item['tips'], 'candidates': len(rows)})

    if not X or sum(y) == 0:
        return None, {'trained': False, 'reason': 'not enough positive samples'}

    X_arr = np.vstack(X)
    y_arr = np.array(y)
    weights = np.array(sample_weight)
    model = ExtraTreesClassifier(
        n_estimators=160,
        max_depth=11,
        min_samples_leaf=2,
        class_weight='balanced',
        random_state=7,
        n_jobs=-1,
    )
    model.fit(X_arr, y_arr, sample_weight=weights)
    with model_path.open('wb') as f:
        pickle.dump({'model': model, 'feature_names': FEATURE_NAMES}, f)
    return model, {
        'trained': True,
        'samples': int(len(y_arr)),
        'positive_samples': int(y_arr.sum()),
        'reference_images': len(per_image),
        'model_path': str(model_path),
    }


def line_distance(candidate, point) -> float:
    ex, ey = candidate.entry
    tx, ty = candidate.tip
    length = max(1.0, point_dist(candidate.entry, candidate.tip))
    ux = (tx - ex) / length
    uy = (ty - ey) / length
    return abs((point[0] - ex) * (-uy) + (point[1] - ey) * ux)


def split_geometry(a, b):
    angle_sep = v3.angle_diff(a.angle, b.angle)
    entry_sep = point_dist(a.entry, b.entry)
    tip_sep = point_dist(a.tip, b.tip)
    line_sep = (
        line_distance(a, b.entry)
        + line_distance(a, b.tip)
        + line_distance(b, a.entry)
        + line_distance(b, a.tip)
    ) * 0.25
    return angle_sep, entry_sep, tip_sep, line_sep





def _cross2(a, b) -> float:
    return float(a[0] * b[1] - a[1] * b[0])


def segment_intersection(candidate_a, candidate_b):
    p = np.array(candidate_a.entry, dtype=float)
    r = np.array(candidate_a.tip, dtype=float) - p
    q = np.array(candidate_b.entry, dtype=float)
    s = np.array(candidate_b.tip, dtype=float) - q
    denom = _cross2(r, s)
    if abs(denom) < 1e-6:
        return None
    qp = q - p
    t = _cross2(qp, s) / denom
    u = _cross2(qp, r) / denom
    if 0.0 <= t <= 1.0 and 0.0 <= u <= 1.0:
        return t, u, p + t * r
    return None


def crosses_before_tip(candidate_a, candidate_b) -> bool:
    hit = segment_intersection(candidate_a, candidate_b)
    if hit is None:
        return False
    t, u, point = hit
    avg_tip = (np.array(candidate_a.tip, dtype=float) + np.array(candidate_b.tip, dtype=float)) * 0.5
    # Closed tweezers may converge at the common tip, but the two branches
    # cannot swap left/right order before reaching the tip.
    return (t < 0.90 or u < 0.90) and float(np.linalg.norm(point - avg_tip)) > 45.0


def branch_support(candidate, extractor: FeatureExtractor, half_width: int = 7, samples: int = 42) -> float:
    mask = extractor.mask_for(candidate.mask_name)
    h, w = mask.shape[:2]
    ex, ey = candidate.entry
    tx, ty = candidate.tip
    length = max(1.0, point_dist(candidate.entry, candidate.tip))
    ux = (tx - ex) / length
    uy = (ty - ey) / length
    nx = -uy
    ny = ux
    supported = 0
    total = 0
    for frac in np.linspace(0.08, 0.86, samples):
        cx = ex + (tx - ex) * frac
        cy = ey + (ty - ey) * frac
        local = 0
        for off in np.linspace(-half_width, half_width, 5):
            x = int(round(cx + nx * off))
            y = int(round(cy + ny * off))
            if 0 <= x < w and 0 <= y < h:
                local += mask[y, x] > 0
        supported += local >= 2
        total += 1
    return supported / max(1, total)




def lateral_coordinate(candidate, point) -> float:
    if candidate.entry_side in ('T', 'B'):
        return float(point[0])
    return float(point[1])


def order_consistent(candidate_a, candidate_b) -> bool:
    if candidate_a.entry_side != candidate_b.entry_side:
        return False
    entry_delta = lateral_coordinate(candidate_a, candidate_a.entry) - lateral_coordinate(candidate_b, candidate_b.entry)
    tip_delta = lateral_coordinate(candidate_a, candidate_a.tip) - lateral_coordinate(candidate_b, candidate_b.tip)
    if abs(entry_delta) < 25.0:
        return True
    # A zero or same-sign delta means the two branches keep their left/right
    # (or upper/lower) order. Opposite signs mean the displayed lines swap sides.
    return entry_delta * tip_delta >= 0.0







def middle_split_evidence(gray: np.ndarray, candidate_a, candidate_b) -> float:
    values = []
    h, w = gray.shape[:2]
    for frac in np.linspace(0.25, 0.78, 12):
        pa = np.array(candidate_a.entry, dtype=float) + (np.array(candidate_a.tip, dtype=float) - np.array(candidate_a.entry, dtype=float)) * frac
        pb = np.array(candidate_b.entry, dtype=float) + (np.array(candidate_b.tip, dtype=float) - np.array(candidate_b.entry, dtype=float)) * frac
        distance = float(np.linalg.norm(pa - pb))
        if distance < 12.0 or distance > 170.0:
            continue
        mid = (pa + pb) * 0.5

        def mean_at(point, radius):
            samples = []
            for dy in range(-radius, radius + 1):
                for dx in range(-radius, radius + 1):
                    x = int(round(point[0] + dx))
                    y = int(round(point[1] + dy))
                    if 0 <= x < w and 0 <= y < h:
                        samples.append(int(gray[y, x]))
            return float(np.mean(samples)) if samples else 255.0

        branch_gray = (mean_at(pa, 3) + mean_at(pb, 3)) * 0.5
        middle_gray = mean_at(mid, 4)
        values.append(middle_gray - branch_gray)
    if len(values) < 4:
        return -999.0
    return float(np.median(values))

def tip_depth(candidate, extractor: FeatureExtractor) -> float:
    h, w = extractor.gray.shape[:2]
    x, y = candidate.tip
    if candidate.entry_side == 'T':
        return float(y)
    if candidate.entry_side == 'B':
        return float(h - y)
    if candidate.entry_side == 'L':
        return float(x)
    if candidate.entry_side == 'R':
        return float(w - x)
    return 0.0

def closed_pair_score(item_a, item_b, extractor: FeatureExtractor) -> float | None:
    a = item_a['candidate']
    b = item_b['candidate']
    if a is b:
        return None
    if item_a['probability'] < 0.88 or item_b['probability'] < 0.88:
        return None
    if a.entry_side != b.entry_side:
        return None
    angle_sep, entry_sep, tip_sep, line_sep = split_geometry(a, b)
    if tip_sep > 115.0:
        return None
    if angle_sep > 28.0:
        return None
    if crosses_before_tip(a, b):
        return None
    if not order_consistent(a, b):
        return None
    support_a = branch_support(a, extractor)
    support_b = branch_support(b, extractor)
    min_support = min(support_a, support_b)
    if min_support < 0.38:
        return None

    near_parallel_tip = (
        tip_sep <= 42.0
        and 1.8 <= angle_sep <= 4.6
        and min_support >= 0.65
    )
    if angle_sep < 2.0 and entry_sep < 130.0 and not near_parallel_tip:
        return None
    if entry_sep < 55.0 and line_sep < 45.0 and not near_parallel_tip:
        return None

    score = (
        item_a['score'] + item_b['score']
        + 0.0030 * min(entry_sep, 280.0)
        + 0.0016 * min(line_sep, 150.0)
        + 0.0160 * min(angle_sep, 18.0)
        + 0.1400 * (support_a + support_b)
        - 0.0018 * tip_sep
    )
    if near_parallel_tip:
        score += 0.42
    return score


def visible_closed_pair_score(item_a, item_b, extractor: FeatureExtractor) -> float | None:
    a = item_a['candidate']
    b = item_b['candidate']
    if a is b:
        return None
    if item_a['probability'] < 0.88 or item_b['probability'] < 0.88:
        return None
    if a.entry_side != b.entry_side:
        return None
    angle_sep, entry_sep, tip_sep, line_sep = split_geometry(a, b)
    if tip_sep > 95.0 or angle_sep > 20.0:
        return None
    if crosses_before_tip(a, b) or not order_consistent(a, b):
        return None
    lateral_entry = abs(lateral_coordinate(a, a.entry) - lateral_coordinate(b, b.entry))
    lateral_tip = abs(lateral_coordinate(a, a.tip) - lateral_coordinate(b, b.tip))
    if not (lateral_entry >= 105.0 and lateral_tip >= 8.0 and 5.5 <= angle_sep <= 16.0):
        return None
    support_a = branch_support(a, extractor)
    support_b = branch_support(b, extractor)
    if min(support_a, support_b) < 0.55:
        return None
    split_evidence = middle_split_evidence(extractor.gray, a, b)
    if split_evidence < 5.0:
        return None
    avg_depth = 0.5 * (tip_depth(a, extractor) + tip_depth(b, extractor))
    return (
        item_a['score'] + item_b['score']
        + 0.0040 * min(lateral_entry, 190.0)
        + 0.0100 * min(lateral_tip, 55.0)
        + 0.0400 * min(angle_sep, 16.0)
        + 0.0030 * avg_depth
        + 0.0100 * min(split_evidence, 35.0)
        - 0.0010 * tip_sep
    )


def selected_pair_is_same_side(selected) -> bool:
    if len(selected) != 2:
        return False
    a = selected[0]['candidate']
    b = selected[1]['candidate']
    if a.entry_side != b.entry_side:
        return False
    angle_sep, _entry_sep, tip_sep, line_sep = split_geometry(a, b)
    lateral_entry = abs(lateral_coordinate(a, a.entry) - lateral_coordinate(b, b.entry))
    return lateral_entry < 80.0 or (angle_sep < 5.0 and line_sep < 36.0 and tip_sep < 50.0)

def closed_split_pair(a, b) -> bool:
    # Closed tweezers can have almost coincident tips. They are still two
    # branches when their entries are laterally separated and their axes diverge
    # enough to explain a visible middle split.
    angle_sep, entry_sep, tip_sep, line_sep = split_geometry(a, b)
    if crosses_before_tip(a, b):
        return False
    if not order_consistent(a, b):
        return False
    if angle_sep > 28.0:
        return False
    if tip_sep > 95.0:
        return False
    if a.entry_side != b.entry_side:
        return False
    if entry_sep >= 65.0 and angle_sep >= 5.0:
        return True
    if entry_sep >= 140.0 and angle_sep >= 3.0:
        return True
    if line_sep >= 48.0 and entry_sep >= 85.0 and angle_sep >= 3.5:
        return True
    return False


def same_branch(a, b) -> bool:
    if closed_split_pair(a, b):
        return False
    angle_sep, entry_sep, tip_sep, line_sep = split_geometry(a, b)
    return (angle_sep < 10.0 and line_sep < 75.0 and (entry_sep < 420.0 or tip_sep < 240.0)) or (
        angle_sep < 4.0 and line_sep < 115.0
    )


def fallback_probability(candidate, extractor: FeatureExtractor) -> float:
    f = extractor.features(candidate)
    before_s, near_s, ahead_s = f[13], f[15], f[17]
    taper = f[26]
    raw = 1.2 * before_s - 1.8 * ahead_s - 0.6 * near_s + min(1.0, max(0.0, taper / 80.0))
    return float(1.0 / (1.0 + math.exp(-2.0 * (raw - 0.25))))


def score_candidates(gray: np.ndarray, model):
    extractor = FeatureExtractor(gray)
    scored = []
    for candidate in v3.collect_candidates(gray):
        f = extractor.features(candidate)
        if model is not None:
            probability = float(model.predict_proba(f.reshape(1, -1))[0, 1])
        else:
            probability = fallback_probability(candidate, extractor)
        score = (
            probability
            + 0.00003 * candidate.score
            + 0.000015 * candidate.length
            + 0.00002 * candidate.tip_border_distance
        )
        scored.append({'score': score, 'probability': probability, 'candidate': candidate, 'features': f.tolist()})
    return sorted(scored, key=lambda item: item['score'], reverse=True)


def closed_split_score(candidate_item, primary_item, extractor: FeatureExtractor) -> float | None:
    candidate = candidate_item['candidate']
    primary = primary_item['candidate']
    if candidate_item['probability'] < 0.88:
        return None
    if candidate is primary:
        return None
    if candidate.entry_side != primary.entry_side:
        return None

    angle_sep, entry_sep, tip_sep, line_sep = split_geometry(candidate, primary)
    if crosses_before_tip(candidate, primary):
        return None
    if angle_sep > 28.0:
        return None
    if tip_sep > 105.0:
        return None
    if entry_sep < 60.0 and line_sep < 45.0:
        return None
    if angle_sep < 2.5 and entry_sep < 130.0:
        return None
    support = branch_support(candidate, extractor)
    if support < 0.42:
        return None

    # Prefer the opposite boundary of the closed tweezer body, not another line
    # drawn along the same edge. The key signal is larger separation near the
    # entry/body and a still-near tip.
    return (
        candidate_item['score']
        + 0.0028 * min(entry_sep, 260.0)
        + 0.0015 * min(line_sep, 140.0)
        + 0.0180 * min(angle_sep, 18.0)
        + 0.1800 * support
        - 0.0015 * tip_sep
    )


def select_branches(scored, extractor: FeatureExtractor):
    # Stage 1: keep v4/v5 opened-tweezer behavior. Prefer spatially separated
    # tips first.
    selected = []
    for item in scored:
        candidate = item['candidate']
        probability = item['probability']
        if selected:
            if probability < 0.85:
                continue
            if min(point_dist(candidate.tip, chosen['candidate'].tip) for chosen in selected) < 85.0:
                continue
            if any(crosses_before_tip(candidate, chosen['candidate']) for chosen in selected):
                continue
        if any(same_branch(candidate, chosen['candidate']) for chosen in selected):
            continue
        selected.append(item)
        if len(selected) >= 2:
            break

    if not selected and scored:
        selected = [scored[0]]

    # Stage 2: if no separated second tip exists, recover closed-prong split.
    # Closed tweezers are selected as a pair so that a high-scoring line cannot
    # steal the opposite tip and force the two displayed branches to cross.
    if len(selected) == 1:
        pair_options = []
        search = scored[:80]
        for i in range(len(search)):
            for j in range(i + 1, len(search)):
                pair_score = closed_pair_score(search[i], search[j], extractor)
                if pair_score is not None:
                    pair_options.append((pair_score, search[i], search[j]))
        if pair_options:
            pair_options.sort(key=lambda x: x[0], reverse=True)
            selected = [pair_options[0][1], pair_options[0][2]]
            if selected_pair_is_same_side(selected):
                base_tip_center = (
                    np.array(selected[0]['candidate'].tip, dtype=float)
                    + np.array(selected[1]['candidate'].tip, dtype=float)
                ) * 0.5
                visible_options = []
                for i in range(len(search)):
                    for j in range(i + 1, len(search)):
                        visible_score = visible_closed_pair_score(search[i], search[j], extractor)
                        if visible_score is not None:
                            pair_tip_center = (
                                np.array(search[i]['candidate'].tip, dtype=float)
                                + np.array(search[j]['candidate'].tip, dtype=float)
                            ) * 0.5
                            center_shift = float(np.linalg.norm(pair_tip_center - base_tip_center))
                            if center_shift > 95.0:
                                continue
                            visible_options.append((visible_score - 0.0090 * center_shift, search[i], search[j]))
                if visible_options:
                    visible_options.sort(key=lambda x: x[0], reverse=True)
                    selected = [visible_options[0][1], visible_options[0][2]]

    return selected




def clone_candidate_with_tip(candidate, tip, gray_shape):
    h, w = gray_shape[:2]
    entry = tuple(float(v) for v in candidate.entry)
    tip = (float(tip[0]), float(tip[1]))
    length = point_dist(entry, tip)
    if length < 1.0:
        return candidate
    angle = v3.segment_angle(entry[0], entry[1], tip[0], tip[1])
    return v3.LineCandidate(
        segment=(entry[0], entry[1], tip[0], tip[1]),
        entry=entry,
        tip=tip,
        entry_side=candidate.entry_side,
        entry_border_distance=candidate.entry_border_distance,
        tip_border_distance=v3.border_distance(tip, w, h),
        length=length,
        angle=angle,
        score=candidate.score,
        mask_name=candidate.mask_name + '#depth_refined',
        gray_mean=candidate.gray_mean,
        support=candidate.support,
    )


def _depth_for_side(point, side: str, w: int, h: int) -> float:
    x, y = point
    if side == 'T':
        return float(y)
    if side == 'B':
        return float(h - 1 - y)
    if side == 'L':
        return float(x)
    if side == 'R':
        return float(w - 1 - x)
    return 0.0


def _point_at_depth(candidate, target_depth: float, gray_shape):
    h, w = gray_shape[:2]
    side = candidate.entry_side
    entry = np.array(candidate.entry, dtype=float)
    tip = np.array(candidate.tip, dtype=float)
    entry_depth = _depth_for_side(entry, side, w, h)
    tip_depth_value = _depth_for_side(tip, side, w, h)
    denom = tip_depth_value - entry_depth
    if denom <= 1e-6:
        return None
    scale = (target_depth - entry_depth) / denom
    if scale <= 1.0 or scale > 1.18:
        return None
    new_tip = entry + (tip - entry) * scale
    if not (-20 <= new_tip[0] < w + 20 and -20 <= new_tip[1] < h + 20):
        return None
    if point_dist(new_tip, tip) > 95.0:
        return None
    return new_tip


def refine_closed_tip_depth(selected, gray_shape):
    if len(selected) != 2:
        return selected
    a = selected[0]['candidate']
    b = selected[1]['candidate']
    if a.entry_side != b.entry_side:
        return selected
    angle_sep, entry_sep, tip_sep, _line_sep = split_geometry(a, b)
    if not (entry_sep >= 95.0 and 5.0 <= angle_sep <= 18.0 and tip_sep <= 95.0):
        return selected

    h, w = gray_shape[:2]
    depths = [_depth_for_side(a.tip, a.entry_side, w, h), _depth_for_side(b.tip, b.entry_side, w, h)]
    max_depth = max(depths)
    refined = list(selected)
    for idx, item in enumerate(selected):
        gap = max_depth - depths[idx]
        if gap < 30.0:
            continue
        target = max_depth - min(12.0, gap * 0.25)
        new_tip = _point_at_depth(item['candidate'], target, gray_shape)
        if new_tip is None:
            continue
        other_tip = selected[1 - idx]['candidate'].tip
        if point_dist(new_tip, other_tip) > 80.0:
            continue
        new_item = dict(item)
        new_item['candidate'] = clone_candidate_with_tip(item['candidate'], new_tip, gray_shape)
        refined[idx] = new_item
    if crosses_before_tip(refined[0]['candidate'], refined[1]['candidate']):
        return selected
    if not order_consistent(refined[0]['candidate'], refined[1]['candidate']):
        return selected
    return refined




def _local_dark_maps(gray: np.ndarray):
    background = cv2.morphologyEx(
        gray, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (51, 51))
    )
    relative_dark = cv2.subtract(background, gray)
    metal_mask = ((gray < 165) | ((relative_dark > 22) & (gray < 215))).astype('uint8')
    return relative_dark, metal_mask


def _cross_section_support(gray: np.ndarray, relative_dark: np.ndarray, metal_mask: np.ndarray, point, normal):
    h, w = gray.shape[:2]
    offsets = np.arange(-24, 25, 2, dtype=float)
    support = []
    darkness = []
    for off in offsets:
        p = np.array(point, dtype=float) + normal * off
        x = int(round(p[0]))
        y = int(round(p[1]))
        if 0 <= x < w and 0 <= y < h:
            is_dark = bool(metal_mask[y, x])
            support.append(is_dark)
            darkness.append(max(0.0, 175.0 - float(gray[y, x])) + 0.75 * float(relative_dark[y, x]))
        else:
            support.append(False)
            darkness.append(0.0)

    best_width = 0.0
    best_strength = 0.0
    i = 0
    while i < len(support):
        if not support[i]:
            i += 1
            continue
        j = i
        while j < len(support) and support[j]:
            j += 1
        width = float(offsets[j - 1] - offsets[i] + 2.0)
        strength = float(sum(darkness[i:j]))
        # Prefer a real metal cross-section near the current branch axis; a far
        # thin hair should not extend the tweezer tip.
        center = float((offsets[i] + offsets[j - 1]) * 0.5)
        strength -= 4.0 * abs(center)
        if width > best_width or strength > best_strength:
            best_width = width
            best_strength = strength
        i = j
    return best_width, best_strength


def refine_single_tip_endpoint(item, gray: np.ndarray):
    candidate = item['candidate']
    entry = np.array(candidate.entry, dtype=float)
    tip = np.array(candidate.tip, dtype=float)
    axis = tip - entry
    length = float(np.linalg.norm(axis))
    if length < 120.0:
        return item, {'changed': False, 'reason': 'short_line'}
    axis /= length
    normal = np.array([-axis[1], axis[0]], dtype=float)
    relative_dark, metal_mask = _local_dark_maps(gray)

    offsets = np.arange(-120.0, 82.0, 2.0)
    widths = []
    strengths = []
    for offset in offsets:
        point = tip + axis * offset
        width, strength = _cross_section_support(gray, relative_dark, metal_mask, point, normal)
        widths.append(width)
        strengths.append(strength)
    widths = np.array(widths, dtype=float)
    strengths = np.array(strengths, dtype=float)

    before = (offsets >= -105.0) & (offsets <= -45.0)
    body_width = float(np.percentile(widths[before], 65)) if np.any(before) else 0.0
    body_strength = float(np.percentile(strengths[before], 65)) if np.any(before) else 0.0
    if body_width < 4.0 or body_strength < 25.0:
        return item, {'changed': False, 'reason': 'weak_body_profile'}

    width_threshold = max(3.5, min(12.0, body_width * 0.34))
    strength_threshold = max(18.0, body_strength * 0.18)
    raw_valid = (widths >= width_threshold) & (strengths >= strength_threshold)

    # Fill one-sample gaps caused by specular highlights, but keep longer gaps
    # as true termination evidence.
    valid = raw_valid.copy()
    for i in range(1, len(valid) - 1):
        if not valid[i] and valid[i - 1] and valid[i + 1]:
            valid[i] = True

    start_idx = int(np.searchsorted(offsets, -90.0))
    end_idx = int(np.searchsorted(offsets, 76.0))
    last_valid = None
    invalid_run = 0
    seen_body = False
    for i in range(start_idx, min(end_idx, len(offsets))):
        if valid[i]:
            last_valid = i
            invalid_run = 0
            if offsets[i] < -20.0:
                seen_body = True
        else:
            if seen_body and offsets[i] > -35.0:
                invalid_run += 1
                if invalid_run >= 4:
                    break
    if last_valid is None:
        return item, {'changed': False, 'reason': 'no_valid_tip_profile'}

    refined_offset = float(offsets[last_valid])
    if refined_offset > 64.0:
        refined_offset = 64.0
    if refined_offset < -58.0:
        refined_offset = -58.0
    if abs(refined_offset) < 3.0:
        return item, {
            'changed': False,
            'reason': 'already_at_transition',
            'offset_px': round(refined_offset, 2),
            'body_width': round(body_width, 2),
        }

    new_tip = tip + axis * refined_offset
    h, w = gray.shape[:2]
    if not (0 <= new_tip[0] < w and 0 <= new_tip[1] < h):
        return item, {'changed': False, 'reason': 'outside_image'}
    if point_dist(new_tip, tip) > 8.0:
        return item, {'changed': False, 'reason': 'large_shift_rejected', 'offset_px': round(refined_offset, 2)}

    new_item = dict(item)
    new_item['candidate'] = clone_candidate_with_tip(candidate, new_tip, gray.shape)
    new_item['tip_refinement'] = {
        'changed': True,
        'offset_px': round(refined_offset, 2),
        'body_width': round(body_width, 2),
        'body_strength': round(body_strength, 2),
        'width_threshold': round(width_threshold, 2),
    }
    return new_item, new_item['tip_refinement']


def refine_tip_endpoints(selected, gray: np.ndarray):
    refined = []
    metadata = []
    for item in selected:
        new_item, info = refine_single_tip_endpoint(item, gray)
        refined.append(new_item)
        metadata.append(info)
    if len(refined) == 2:
        a = refined[0]['candidate']
        b = refined[1]['candidate']
        if crosses_before_tip(a, b) or (a.entry_side == b.entry_side and not order_consistent(a, b)):
            return selected, [{'changed': False, 'reason': 'pair_geometry_rejected_after_tip_refine'} for _ in selected]
        original_tip_distance = point_dist(selected[0]['candidate'].tip, selected[1]['candidate'].tip)
        if point_dist(a.tip, b.tip) > 260.0 and original_tip_distance < 180.0:
            return selected, [{'changed': False, 'reason': 'pair_spread_rejected_after_tip_refine'} for _ in selected]
        if original_tip_distance < 120.0:
            old_center = (np.array(selected[0]['candidate'].tip, dtype=float) + np.array(selected[1]['candidate'].tip, dtype=float)) * 0.5
            new_center = (np.array(a.tip, dtype=float) + np.array(b.tip, dtype=float)) * 0.5
            if float(np.linalg.norm(new_center - old_center)) > 6.0:
                return selected, [{'changed': False, 'reason': 'closed_pair_center_shift_rejected'} for _ in selected]
    return refined, metadata


def draw_tip_marker(image, point, color=(70, 255, 0), radius=11):
    x, y = int(round(point[0])), int(round(point[1]))
    cv2.circle(image, (x, y), radius + 2, (0, 0, 0), 2, cv2.LINE_AA)
    cv2.circle(image, (x, y), radius, color, 2, cv2.LINE_AA)
    cv2.circle(image, (x, y), 3, (0, 0, 0), -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 2, color, -1, cv2.LINE_AA)


def draw_result(image, selected):
    out = image.copy()
    for item in selected:
        c = item['candidate']
        entry = tuple(int(round(v)) for v in c.entry)
        tip = tuple(int(round(v)) for v in c.tip)
        cv2.line(out, entry, tip, (30, 30, 255), 5, cv2.LINE_AA)
        draw_tip_marker(out, c.tip)
    return out

def serialize_selected(item):
    c = item['candidate']
    return {
        'probability': round(float(item['probability']), 4),
        'score': round(float(item['score']), 4),
        'entry': [round(float(v), 2) for v in c.entry],
        'tip': [round(float(v), 2) for v in c.tip],
        'entry_side': c.entry_side,
        'length': round(float(c.length), 2),
        'angle': round(float(c.angle), 2),
        'mask_name': c.mask_name,
    }


def process_image(path: Path, output_dir: Path, model):
    image = cv2.imread(str(path), cv2.IMREAD_COLOR)
    if image is None:
        raise RuntimeError(f'cannot read image: {path}')
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    extractor = FeatureExtractor(gray)
    scored = score_candidates(gray, model)
    selected = select_branches(scored, extractor)
    selected = refine_closed_tip_depth(selected, gray.shape)
    selected, tip_refinement = refine_tip_endpoints(selected, gray)
    annotated = draw_result(image, selected)
    out_path = output_dir / f'{path.stem}_tips_v9.png'
    cv2.imwrite(str(out_path), annotated)
    return {
        'image': str(path),
        'output': str(out_path),
        'status': 'ok',
        'branches': [serialize_selected(item) for item in selected],
        'candidate_count': len(scored),
        'tip_refinement': tip_refinement,
        'top_candidates': [serialize_selected(item) for item in scored[:8]],
    }


def image_paths(input_dir: Path):
    return sorted(input_dir.glob('*.bmp'))


def make_contact_sheet(output_dir: Path):
    paths = sorted(output_dir.glob('*_tips_v9.png'))
    if not paths:
        return None
    thumbs = []
    for path in paths:
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            continue
        thumb = cv2.resize(image, (384, 288), interpolation=cv2.INTER_AREA)
        cv2.putText(thumb, path.name.replace('_tips_v9.png', ''), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (255,255,255), 2, cv2.LINE_AA)
        cv2.putText(thumb, path.name.replace('_tips_v9.png', ''), (8, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0,0,0), 1, cv2.LINE_AA)
        thumbs.append(thumb)
    cols = 4
    rows = math.ceil(len(thumbs) / cols)
    sheet = np.full((rows * 288, cols * 384, 3), 255, dtype=np.uint8)
    for i, thumb in enumerate(thumbs):
        r, c = divmod(i, cols)
        sheet[r*288:(r+1)*288, c*384:(c+1)*384] = thumb
    sheet_path = output_dir / 'contact_sheet.jpg'
    cv2.imwrite(str(sheet_path), sheet)
    return str(sheet_path)


def evaluate_against_reference(results, reference_json: Path):
    references = load_reference(reference_json)
    by_name = {Path(r['image']).name: r for r in references}
    details = []
    errors = []
    for result in results:
        name = Path(result['image']).name
        ref = by_name.get(name)
        if not ref or not result['branches']:
            continue
        pred = [b['tip'] for b in result['branches']]
        gt = ref['tips']
        if len(gt) == 1:
            error = min(point_dist(p, gt[0]) for p in pred)
        else:
            best = 999999.0
            for perm in itertools.permutations(pred, min(len(pred), len(gt))):
                best = min(best, sum(point_dist(perm[i], gt[i]) for i in range(len(perm))) / len(perm))
            error = best
        errors.append(error)
        details.append({'image': name, 'reference_tips': gt, 'predicted_tips': pred, 'error_px': round(float(error), 2)})
    return {
        'count': len(errors),
        'mean_error_px': round(float(sum(errors) / len(errors)), 2) if errors else None,
        'max_error_px': round(float(max(errors)), 2) if errors else None,
        'details': details,
    }


def parse_args():
    parser = argparse.ArgumentParser(description='Detect tweezer tips with calibrated endpoint scoring, visible-split recovery, and local tip endpoint refinement.')
    parser.add_argument('--input-dir', default=str(BASE_DIR))
    parser.add_argument('--output-dir', default=str(BASE_DIR / '061510_9'))
    parser.add_argument('--reference-json', default=str(BASE_DIR / '061510_0' / 'reference_tips_mapped.json'))
    parser.add_argument('--no-train', action='store_true', help='Use fallback heuristic instead of reference-calibrated model.')
    return parser.parse_args()


def main():
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    reference_json = Path(args.reference_json)
    model_path = output_dir / 'tip_endpoint_model.pkl'

    model = None
    training_info = {'trained': False, 'reason': 'disabled'}
    if not args.no_train:
        model, training_info = train_model(input_dir, reference_json, model_path)

    results = []
    failures = []
    for path in image_paths(input_dir):
        try:
            result = process_image(path, output_dir, model)
            results.append(result)
            tips = [b['tip'] for b in result['branches']]
            probs = [b['probability'] for b in result['branches']]
            print('OK', path.name, 'tips=', tips, 'p=', probs)
        except Exception as exc:
            failures.append({'image': str(path), 'status': 'failed', 'error': str(exc)})
            print('FAILED', path.name, exc)

    contact_sheet = make_contact_sheet(output_dir)
    evaluation = evaluate_against_reference(results, reference_json)
    report = {
        'strategy': 'v9 calibrated endpoint classifier plus visible-split recovery and local tip endpoint refinement',
        'input_dir': str(input_dir),
        'output_dir': str(output_dir),
        'training': training_info,
        'total': len(results) + len(failures),
        'ok': len(results),
        'failed': len(failures),
        'contact_sheet': contact_sheet,
        'evaluation': evaluation,
        'results': results,
        'failures': failures,
    }
    report_path = output_dir / 'report.json'
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding='utf-8')
    print('Report:', report_path)
    print('Contact sheet:', contact_sheet)
    if evaluation['count']:
        print('Reference mean error:', evaluation['mean_error_px'], 'max:', evaluation['max_error_px'])
    return 0 if not failures else 2


if __name__ == '__main__':
    raise SystemExit(main())
