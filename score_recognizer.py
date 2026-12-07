"""Fixed-layout score recognition and temporal confirmation.

Templates are made from manually checked frames in video 012.  The labels are
reference data, not guesses made from the frames being decoded.
"""

from dataclasses import dataclass

import cv2
import numpy as np


# (second, games_top, points_top, games_bottom, points_bottom).
# Frames at these times were checked against the visible scoreboard.
REFERENCE_STATES_012 = [
    (0, 0, 0, 4, 15),
    (20, 0, 30, 4, 15),
    (60, 0, 40, 4, 40),
    (100, 0, 0, 5, 0),
    (150, 0, 0, 5, 40),
    (200, 1, 30, 5, 15),
    (250, 1, 40, 5, 30),
    (300, 2, 0, 5, 40),
    (350, 2, 30, 6, 15),
    (450, 3, 0, 6, 40),
    (470, 3, 0, 7, 0),
]


@dataclass
class Reading:
    values: tuple
    confidences: tuple
    status: str

    @property
    def confidence(self):
        return min(self.confidences, default=0.0)


def split_cells(frame, roi):
    """Use the existing unpadded ROI and equal 2x2 cell boundaries."""
    height, width = frame.shape[:2]
    x, y, w, h = roi
    box = frame[int(y * height):int((y + h) * height),
                int(x * width):int((x + w) * width)]
    if box.size == 0:
        return None
    cell_h, cell_w = box.shape[0] // 2, box.shape[1] // 2
    return [box[r * cell_h:(r + 1) * cell_h,
                c * cell_w:(c + 1) * cell_w]
            for r in range(2) for c in range(2)]


def glyph(cell, index):
    """Extract black type from the known colored score rectangles.

    Fractions allow the same geometry at another video resolution.  Keeping
    the whole value together distinguishes 15 from 5 and 40 from 4.
    """
    h, w = cell.shape[:2]
    left = index % 2 == 0
    top = index < 2
    x0, x1 = (0.38, 0.80) if left else (0.05, 0.65)
    y0, y1 = (0.30, 0.84) if top else (0.06, 0.65)
    patch = cell[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)]
    if patch.size == 0:
        return None
    gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
    mask = (gray < 95).astype(np.uint8)
    yy, xx = np.where(mask != 0)
    if len(xx) < 12:
        return None
    # Exclude saturated borders and stray shapes through the fixed inner crop.
    mask = mask[yy.min():yy.max() + 1, xx.min():xx.max() + 1]
    mh, mw = mask.shape
    scale = 32 / max(mh, 1)
    out_w = max(1, round(mw * scale))
    if out_w > 60:
        return None
    normalized = cv2.resize(mask, (out_w, 32), interpolation=cv2.INTER_NEAREST)
    canvas = np.zeros((40, 64), np.uint8)
    canvas[4:36, (64 - out_w) // 2:(64 - out_w) // 2 + out_w] = normalized
    return canvas


def panel_visible(cells):
    if cells is None:
        return False
    # The games boxes are lime; the points boxes are near white.  Check
    # generous areas so digits and the server marker cannot dominate.
    for row in range(2):
        left, right = cells[2 * row:2 * row + 2]
        lh, lw = left.shape[:2]
        rh, rw = right.shape[:2]
        lime = left[int(.18 * lh):int(.83 * lh), int(.26 * lw):int(.9 * lw)]
        white = right[int(.18 * rh):int(.83 * rh), int(.08 * rw):int(.67 * rw)]
        if lime.size == 0 or white.size == 0:
            return False
        lb, lg, lr = cv2.split(lime)
        bright_lime = (lg > 105) & (lr > 105) & (lb < 160)
        bright_white = (white.min(axis=2) > 155)
        if bright_lime.mean() < .36 or bright_white.mean() < .42:
            return False
    return True


def build_templates(video, roi, references=REFERENCE_STATES_012):
    cap = cv2.VideoCapture(str(video))
    if not cap.isOpened():
        raise ValueError(f"Cannot open reference video: {video}")
    templates = [dict() for _ in range(4)]
    try:
        for second, *labels in references:
            # Multiple independently decoded frames per value, from both
            # rows and many points in the match.
            anchors = {}
            for offset in (0, -.4, .4):
                cap.set(cv2.CAP_PROP_POS_MSEC, (second + offset) * 1000)
                ok, frame = cap.read()
                if not ok:
                    continue
                cells = split_cells(frame, roi)
                if not panel_visible(cells):
                    continue
                for i, label in enumerate(labels):
                    mask = glyph(cells[i], i)
                    if mask is not None:
                        if offset == 0:
                            anchors[i] = mask
                        elif i not in anchors or np.mean(mask != anchors[i]) > .025:
                            continue
                        # The two rows share one font and one column-specific
                        # set of allowed values.
                        for target in (i % 2, i % 2 + 2):
                            templates[target].setdefault(str(label), []).append(mask)
    finally:
        cap.release()
    for i, bank in enumerate(templates):
        if not bank:
            raise ValueError(f"No score templates for cell {i}")
    return templates


def recognize(frame, roi, templates, max_distance=.09, min_margin=.006):
    cells = split_cells(frame, roi)
    if not panel_visible(cells):
        return Reading((None,) * 4, (0.0,) * 4, "panel_absent")
    values, confidences = [], []
    for i, cell in enumerate(cells):
        observed = glyph(cell, i)
        if observed is None:
            values.append(None)
            confidences.append(0.0)
            continue
        distances = {}
        for label, examples in templates[i].items():
            # Slight shifts and compression changes are tolerated by using
            # the best matching reference for each complete value.
            distances[label] = min(np.mean(observed != example) for example in examples)
        ranked = sorted(distances.items(), key=lambda item: item[1])
        label, distance = ranked[0]
        margin = ranked[1][1] - distance if len(ranked) > 1 else 1.0
        confidence = float(np.clip(1 - distance / max_distance, 0, 1) *
                           np.clip(margin / min_margin, 0, 1))
        if distance > max_distance or margin < min_margin:
            values.append(None)
        else:
            values.append(int(label))
        confidences.append(confidence)
    status = "observed" if all(v is not None for v in values) else "uncertain"
    return Reading(tuple(values), tuple(confidences), status)


class StableScores:
    """Confirm a complete state only after consecutive matching samples."""

    def __init__(self, min_run=3):
        self.min_run = min_run
        self.candidate = None
        self.start = None
        self.count = 0
        self.current = None
        self.transitions = []

    def update(self, t_sec, reading):
        if reading.status != "observed":
            self.candidate = None
            self.count = 0
            return "panel_absent" if reading.status == "panel_absent" else "uncertain"
        state = reading.values
        if state != self.candidate:
            self.candidate, self.start, self.count = state, t_sec, 1
        else:
            self.count += 1
        if state == self.current:
            return "stable"
        if self.count < self.min_run:
            return "pending"
        game_decrease = self.current is not None and any(
            state[i] < self.current[i] for i in (0, 2)
        )
        # Do not impose the normal 0/15/30/40 point cycle here.  Scoreboards
        # can display advantage, tie-break numbers, or post-match states.
        # Persist a new complete state only after direct visual confirmation.
        before = self.current
        self.current = state
        self.transitions.append((self.start, before, state))
        if game_decrease:
            return ("confirmed_set_reset_review" if (state[0], state[2]) == (0, 0)
                    else "confirmed_correction_review")
        return "confirmed"
