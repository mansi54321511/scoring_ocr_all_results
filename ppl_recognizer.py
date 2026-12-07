"""Recognizer for the top-left PPL scorecard in videos 188--199.

The scorecard grows from two to three columns when a completed set is shown.
The rightmost lime column is always current-game points; the white column
immediately to its left is current-set games. Older set games are retained as
metadata. Reference labels below were checked against visible video frames.
"""

from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


PPL_ROI = [460 / 1920, 65 / 1080, 150 / 1920, 94 / 1080]

# (video ID, second, games_a, points_a, games_b, points_b)
REFERENCES = [
    (188, 0, 0, 0, 0, 15), (188, 110, 0, 30, 0, 40),
    (188, 275, 1, 0, 1, 30), (188, 439, 1, 30, 2, 15),
    (188, 358, 0, 50, 2, 40), (188, 362, 0, 50, 2, 40),
    (188, 368, 0, 50, 2, 40),
    (188, 604, 2, 0, 3, 0), (188, 769, 3, 0, 3, 0),
    (188, 933, 4, 30, 3, 30),
    (189, 89, 0, 15, 0, 30), (189, 224, 0, 15, 1, 30),
    (189, 358, 1, 15, 1, 40), (189, 492, 1, 0, 3, 15),
    (189, 626, 1, 15, 4, 40), (189, 760, 1, 0, 5, 40),
    (189, 876, 2, 0, 6, 0),
    (191, 0, 0, 0, 0, 0), (191, 100, 0, 15, 0, 15),
    (191, 249, 1, 30, 0, 30), (191, 398, 3, 15, 0, 0),
    (191, 548, 4, 0, 0, 15), (191, 697, 6, 15, 0, 0),
    (191, 847, 7, 30, 0, 30),
    (191, 904, 8, 0, 0, 0), (191, 910, 8, 0, 0, 0),
    (192, 0, 0, 15, 0, 0), (192, 113, 1, 0, 0, 0),
    (192, 284, 2, 30, 0, 0), (192, 454, 3, 0, 1, 0),
    (192, 624, 4, 0, 1, 40), (192, 794, 4, 0, 3, 0),
    (192, 960, 4, 1, 4, 0), (192, 975, 4, 2, 4, 0),
    (192, 1005, 4, 3, 4, 1), (192, 1020, 4, 4, 4, 1),
    (192, 1110, 4, 5, 4, 4),
    (193, 0, 0, 15, 0, 15), (193, 64, 1, 0, 1, 0),
    (193, 159, 1, 15, 1, 40), (193, 254, 2, 0, 3, 0),
    (193, 350, 2, 30, 3, 40), (193, 445, 2, 30, 4, 30),
    (193, 623, 2, 40, 5, 30),
    (198, 0, 0, 0, 0, 0), (198, 101, 1, 0, 0, 30),
    (198, 252, 1, 40, 1, 15), (198, 403, 2, 40, 1, 40),
    (198, 580, 3, 40, 1, 30), (198, 615, 0, 15, 0, 0),
    (198, 720, 1, 40, 0, 0), (198, 895, 3, 30, 0, 0),
    (199, 0, 0, 0, 0, 0), (199, 116, 0, 0, 1, 0),
    (199, 290, 0, 15, 2, 30), (199, 463, 0, 30, 3, 40),
    (199, 637, 1, 15, 0, 0), (199, 811, 2, 30, 0, 15),
    (199, 984, 1, 40, 2, 40), (199, 1135, 1, 40, 3, 40),
]


@dataclass
class PPLReading:
    values: tuple
    confidences: tuple
    status: str
    previous_set: tuple | None = None
    previous_confidences: tuple | None = None
    columns: int = 0

    @property
    def confidence(self):
        return min(self.confidences, default=0.0)


def cells_from_frame(frame, roi=PPL_ROI):
    height, width = frame.shape[:2]
    x, y, w, h = roi
    box = frame[int(y * height):int((y + h) * height),
                int(x * width):int((x + w) * width)]
    if box.size == 0:
        return None
    cell_h, cell_w = box.shape[0] // 2, box.shape[1] // 3
    return [[box[row * cell_h:(row + 1) * cell_h,
                 col * cell_w:(col + 1) * cell_w]
             for col in range(3)] for row in range(2)]


def green_fraction(cell):
    h, w = cell.shape[:2]
    patch = cell[4:h - 4, 4:w - 4]
    if patch.size == 0:
        return 0.0
    b, g, r = cv2.split(patch)
    return float(((g > 175) & (b < 80) & (r < 185)).mean())


def panel_columns(cells):
    if cells is None:
        return 0
    if min(green_fraction(cells[row][2]) for row in range(2)) > .45:
        return 3
    if min(green_fraction(cells[row][1]) for row in range(2)) > .45:
        return 2
    return 0


def glyph(cell):
    h, w = cell.shape[:2]
    patch = cell[5:h - 5, 4:w - 4]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mask = (gray < 90).astype(np.uint8)
    yy, xx = np.where(mask != 0)
    if len(xx) < 12:
        return None
    mask = mask[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    mh, mw = mask.shape
    out_w = round(mw * 32 / mh)
    if out_w < 2 or out_w > 60:
        return None
    normalized = cv2.resize(mask, (out_w, 32), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((40, 64), np.uint8)
    canvas[4:36, (64 - out_w) // 2:(64 - out_w) // 2 + out_w] = normalized
    return canvas


def build_ppl_templates(root=Path(".")):
    bank = {}
    open_caps = {}
    try:
        for video_id, second, game_a, point_a, game_b, point_b in REFERENCES:
            if video_id not in open_caps:
                path = root / f"data_padel-sample-videos_padel-sample-video-{video_id}.mp4"
                cap = cv2.VideoCapture(str(path))
                if not cap.isOpened():
                    raise ValueError(f"Cannot open PPL template video: {path}")
                open_caps[video_id] = cap
            cap = open_caps[video_id]
            cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = cap.read()
            if not ok:
                continue
            cells = cells_from_frame(frame)
            columns = panel_columns(cells)
            if not columns:
                continue
            labels = ((game_a, point_a), (game_b, point_b))
            for row in range(2):
                for col, label in zip((columns - 2, columns - 1), labels[row]):
                    mask = glyph(cells[row][col])
                    if mask is not None:
                        bank.setdefault(str(label), []).append(mask)
    finally:
        for cap in open_caps.values():
            cap.release()
    if not all(str(n) in bank for n in (0, 1, 2, 3, 4, 5, 6, 7, 8, 15, 30, 40, 50)):
        raise ValueError(f"PPL template bank incomplete: {sorted(bank)}")
    return bank


def match(mask, bank, allowed, max_distance=.10, min_margin=.006):
    if mask is None:
        return None, 0.0
    distances = {label: min(np.mean(mask != example) for example in bank[label])
                 for label in allowed if label in bank}
    if not distances:
        return None, 0.0
    ranked = sorted(distances.items(), key=lambda item: item[1])
    label, distance = ranked[0]
    margin = ranked[1][1] - distance if len(ranked) > 1 else 1.0
    confidence = float(np.clip(1 - distance / max_distance, 0, 1) *
                       np.clip(margin / min_margin, 0, 1))
    if distance > max_distance or margin < min_margin:
        return None, confidence
    return int(label), confidence


def recognize_ppl(frame, bank, roi=PPL_ROI):
    cells = cells_from_frame(frame, roi)
    columns = panel_columns(cells)
    if not columns:
        return PPLReading((None,) * 4, (0.0,) * 4, "panel_absent")
    games = [str(n) for n in range(9)]
    points = list(bank)  # Normal and tie-break values; unseen values stay uncertain.
    values, confidences = [], []
    for row in range(2):
        for col, allowed in ((columns - 2, games), (columns - 1, points)):
            value, confidence = match(glyph(cells[row][col]), bank, allowed)
            values.append(value)
            confidences.append(confidence)
    previous_set = previous_confidences = None
    if columns == 3:
        previous = [match(glyph(cells[row][0]), bank, games) for row in range(2)]
        previous_set = tuple(item[0] for item in previous)
        previous_confidences = tuple(item[1] for item in previous)
    status = "observed" if all(v is not None for v in values) else "uncertain"
    return PPLReading(tuple(values), tuple(confidences), status,
                      previous_set, previous_confidences, columns)
