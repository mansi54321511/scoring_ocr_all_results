
"""
Scorecard extraction pipeline.

Commands
  roi      Register videos with a manually measured scorecard region
  preview  Save frames with the region drawn and print OCR readings
  filter   Optional automatic scorecard region detection
  extract  Match fixed-font score templates and write score CSV files
  validate  Run the same extraction on a short clip (default 30 seconds)

Requires:
  opencv-python, numpy, pytesseract, tqdm
  Tesseract OCR Windows executable
"""

import argparse
import csv
import glob
import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytesseract
from tqdm import tqdm

from score_recognizer import build_templates, recognize, StableScores
from ppl_recognizer import build_ppl_templates, recognize_ppl


# Tesseract executable installed on this Windows machine
pytesseract.pytesseract.tesseract_cmd = (
    r"C:\Program Files\Tesseract-OCR\tesseract.exe"
)


VIDEO_EXT = {".mp4", ".mov", ".mkv", ".avi", ".webm"}
SAMPLE_SIZE = (640, 360)


# ---------- helpers ----------

def collect_videos(paths):
    vids = []

    for arg in paths:
        for m in glob.glob(arg) or [arg]:
            p = Path(m)

            if p.is_dir():
                vids += [
                    v for v in p.rglob("*")
                    if v.suffix.lower() in VIDEO_EXT
                ]
            else:
                vids.append(p)

    return sorted(set(vids))


def sample_frames(path, n=24):
    cap = cv2.VideoCapture(str(path))
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    frames = []

    if total > 0:
        for idx in np.linspace(
            total * 0.05,
            total * 0.95,
            n
        ).astype(int):

            cap.set(cv2.CAP_PROP_POS_FRAMES, int(idx))
            ok, frame = cap.read()

            if ok:
                frames.append(
                    cv2.resize(frame, SAMPLE_SIZE)
                )

    cap.release()
    return frames


def find_overlay(frames):
    """
    Return normalized (x, y, w, h) of the most
    scorecard-like static box, or None.
    """

    if len(frames) < 8:
        return None

    gray = np.stack([
        cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)
        for f in frames
    ]).astype(np.float32)

    std = gray.std(axis=0)
    median = np.median(gray, axis=0).astype(np.uint8)

    static = (std < 10).astype(np.uint8)

    edges = cv2.dilate(
        cv2.Canny(median, 80, 160),
        np.ones((5, 5), np.uint8)
    )

    mask = cv2.bitwise_and(
        static,
        (edges > 0).astype(np.uint8)
    )

    mask = cv2.morphologyEx(
        mask,
        cv2.MORPH_CLOSE,
        np.ones((15, 15), np.uint8)
    )

    n, _, stats, _ = cv2.connectedComponentsWithStats(mask)

    W, H = SAMPLE_SIZE
    best = None
    best_score = 0.0

    for i in range(1, n):
        x, y, w, h, area = stats[i]

        frac = (w * h) / (W * H)
        aspect = w / max(h, 1)

        near_edge = (
            x < 0.35 * W or
            x + w > 0.65 * W
        )

        near_edge = near_edge and (
            y < 0.35 * H or
            y + h > 0.65 * H
        )

        if (
            0.005 < frac < 0.12
            and 1.5 < aspect < 8
            and near_edge
        ):
            score = area / (w * h)

            if score > best_score:
                best = (
                    x / W,
                    y / H,
                    w / W,
                    h / H
                )
                best_score = score

    return best


def crop(frame, roi, pad=0.01):
    H, W = frame.shape[:2]
    x, y, w, h = roi

    x0 = max(int((x - pad) * W), 0)
    y0 = max(int((y - pad) * H), 0)

    x1 = min(int((x + w + pad) * W), W)
    y1 = min(int((y + h + pad) * H), H)

    return frame[y0:y1, x0:x1]


# ---------- OCR ----------

def ocr(img, digits_only=False, psm=7, method="otsu"):
    """
    OCR an image using the selected preprocessing method.

    methods:
      otsu
      adaptive_mean
      adaptive_gaussian
    """

    if img is None or img.size == 0:
        return ""

    if len(img.shape) == 2:
        gray = img
    else:
        gray = cv2.cvtColor(
            img,
            cv2.COLOR_BGR2GRAY
        )

    # Enlarge small score digits
    gray = cv2.resize(
        gray,
        None,
        fx=5,
        fy=5,
        interpolation=cv2.INTER_CUBIC
    )

    gray = cv2.GaussianBlur(
        gray,
        (3, 3),
        0
    )

    if method == "adaptive_mean":
        processed = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_MEAN_C,
            cv2.THRESH_BINARY,
            31,
            7
        )

    elif method == "adaptive_gaussian":
        processed = cv2.adaptiveThreshold(
            gray,
            255,
            cv2.ADAPTIVE_THRESH_GAUSSIAN_C,
            cv2.THRESH_BINARY,
            31,
            7
        )

    else:
        _, processed = cv2.threshold(
            gray,
            0,
            255,
            cv2.THRESH_BINARY + cv2.THRESH_OTSU
        )

        # Ensure black digits on white background
        if processed.mean() < 127:
            processed = 255 - processed

    # Add white padding around the digit
    processed = cv2.copyMakeBorder(
        processed,
        30,
        30,
        30,
        30,
        cv2.BORDER_CONSTANT,
        value=255
    )

    config = f"--psm {psm}"

    if digits_only:
        config += (
            " -c tessedit_char_whitelist=0123456789"
        )

    result = pytesseract.image_to_string(
        processed,
        config=config
    )

    return result.strip()


# ---------- cell-based scorecard OCR ----------

def read_cells(frame, roi, grid):
    """
    OCR each cell of a rows x cols score grid separately.

    Returns a row-major list of digit strings.

    For a 2x2 grid:
      [top-left, top-right, bottom-left, bottom-right]
    """

    H, W = frame.shape[:2]

    x, y, w, h = roi

    x0 = int(x * W)
    y0 = int(y * H)
    x1 = int((x + w) * W)
    y1 = int((y + h) * H)

    box = frame[y0:y1, x0:x1]

    rows, cols = grid

    if box.size == 0:
        return [""] * (rows * cols)

    cell_height = box.shape[0] // rows
    cell_width = box.shape[1] // cols

    cells = []

    for r in range(rows):
        for c in range(cols):

            cell = box[
                r * cell_height:(r + 1) * cell_height,
                c * cell_width:(c + 1) * cell_width
            ]

            # Trim a small margin from the cell boundaries
            margin = int(
                0.10 * min(cell.shape[:2])
            )

            if margin:
                cell = cell[
                    margin:cell.shape[0] - margin,
                    margin:cell.shape[1] - margin
                ]

            # Select the preprocessing method that worked
            # best in the manual OCR tests.
            method = {
                (0, 0): "otsu",
                (0, 1): "adaptive_mean",
                (1, 0): "adaptive_mean",
                (1, 1): "adaptive_gaussian",
            }.get((r, c), "otsu")

            text = ocr(
                cell,
                digits_only=True,
                psm=7,
                method=method
            )

            digits = re.sub(r"\D", "", text)

            # In this particular P3L scorecard layout,
            # the bottom-left cell has a stray vertical
            # bar that Tesseract sometimes reads as "1".
            # If it reads "15", the actual game value
            # in this cell is the final digit: "5".
            if (
                (r, c) == (1, 0)
                and len(digits) > 1
                and digits.startswith("1")
            ):
                digits = digits[-1]

            cells.append(digits)

    return cells


# ---------- ROI registration ----------

def run_roi(args):
    roi = [
        float(v)
        for v in args.roi.split(",")
    ]

    grid = (
        [
            int(v)
            for v in args.grid.lower().split("x")
        ]
        if args.grid
        else None
    )

    new_items = []

    for video in collect_videos(args.videos):
        item = {
            "video": str(video),
            "roi": roi
        }

        if grid:
            item["grid"] = grid

        new_items.append(item)

    out = Path(args.out)

    items = []

    if args.append and out.exists():
        replaced = {
            item["video"]
            for item in new_items
        }

        items = [
            item
            for item in json.loads(out.read_text())
            if item["video"] not in replaced
        ]

    items += new_items

    out.write_text(
        json.dumps(items, indent=2)
    )

    print(
        f"{len(new_items)} videos registered, "
        f"{len(items)} total in {out}"
    )


# ---------- preview ----------

def run_preview(args):
    items = json.loads(
        Path(args.candidates).read_text()
    )
    p3l_items = [item for item in items if item.get("layout", "p3l") == "p3l"]
    templates = (build_templates(args.reference_video, p3l_items[0]["roi"])
                 if p3l_items else None)
    ppl_templates = (build_ppl_templates()
                     if any(item.get("layout") == "ppl" for item in items) else None)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    for item in items:
        name = Path(item["video"]).stem

        cap = cv2.VideoCapture(
            item["video"]
        )

        total = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        fps = (
            cap.get(cv2.CAP_PROP_FPS)
            or 30
        )

        for tag, idx in (
            ("t1", int(fps)),
            ("mid", int(total * 0.3))
        ):

            cap.set(
                cv2.CAP_PROP_POS_FRAMES,
                idx
            )

            ok, frame = cap.read()

            if not ok:
                print(
                    f"{name} [{tag}]: "
                    "could not read frame"
                )
                continue

            reading = (recognize_ppl(frame, ppl_templates, item["roi"])
                       if item.get("layout") == "ppl"
                       else recognize(frame, item["roi"], templates))

            H, W = frame.shape[:2]

            x, y, w, h = item["roi"]

            p0 = (
                int(x * W),
                int(y * H)
            )

            p1 = (
                int((x + w) * W),
                int((y + h) * H)
            )

            cv2.rectangle(
                frame,
                p0,
                p1,
                (0, 0, 255),
                2
            )

            if item.get("grid"):
                rows, cols = item["grid"]

                for r in range(1, rows):
                    yy = (
                        p0[1]
                        + (p1[1] - p0[1]) * r // rows
                    )

                    cv2.line(
                        frame,
                        (p0[0], yy),
                        (p1[0], yy),
                        (0, 255, 0),
                        1
                    )

                for c in range(1, cols):
                    xx = (
                        p0[0]
                        + (p1[0] - p0[0]) * c // cols
                    )

                    cv2.line(
                        frame,
                        (xx, p0[1]),
                        (xx, p1[1]),
                        (0, 255, 0),
                        1
                    )

            cv2.imwrite(
                str(out / f"{name}_{tag}.jpg"),
                frame
            )

            print(
                f"{name} [{tag}]: "
                f"cells read = {reading.values}, "
                f"confidence = {reading.confidence:.3f}, "
                f"status = {reading.status}"
            )

        cap.release()

    print(
        f"\nImages saved in {out}/. "
        "Red box = region, green lines = cell splits."
    )


# ---------- automatic filter (optional) ----------

def run_filter(args):
    videos = collect_videos(
        [args.videos]
    )

    results = []

    for video in videos:
        frames = sample_frames(video)

        roi = find_overlay(frames)

        if roi is None:
            print(
                f"[no overlay] {video.name}"
            )
            continue

        hits = sum(
            bool(
                re.search(
                    r"\d",
                    ocr(
                        crop(frame, roi),
                        digits_only=True
                    )
                )
            )
            for frame in frames
        )

        ratio = hits / len(frames)

        keep = ratio >= 0.6

        print(
            f"[{'KEEP' if keep else 'skip'}] "
            f"{video.name} "
            f"roi={tuple(round(r, 3) for r in roi)} "
            f"digit_ratio={ratio:.2f}"
        )

        if keep:
            results.append({
                "video": str(video),
                "roi": roi,
                "digit_ratio": ratio
            })

        if len(results) >= args.max:
            break

    Path(args.out).write_text(
        json.dumps(results, indent=2)
    )

    print(
        f"\n{len(results)} candidates written "
        f"to {args.out}. Check the regions before extracting."
    )


# ---------- extraction with progress bar ----------

def run_extract_tesseract(args):
    items = json.loads(
        Path(args.candidates).read_text()
    )

    out_dir = Path(args.out)
    out_dir.mkdir(
        parents=True,
        exist_ok=True
    )

    for item in items:
        video_path = item["video"]

        cap = cv2.VideoCapture(
            video_path
        )

        if not cap.isOpened():
            print(
                f"[ERROR] Could not open {video_path}"
            )
            continue

        fps = (
            cap.get(cv2.CAP_PROP_FPS)
            or 30
        )

        total_frames = int(
            cap.get(cv2.CAP_PROP_FRAME_COUNT)
        )

        step = max(
            int(round(fps * args.interval)),
            1
        )

        rows = []
        frame_index = 0

        video_name = Path(video_path).name

        with tqdm(
            total=total_frames if total_frames > 0 else None,
            desc=video_name,
            unit="frame",
            dynamic_ncols=True
        ) as progress:

            while True:
                grabbed = cap.grab()

                if not grabbed:
                    break

                if frame_index % step == 0:
                    ok, frame = cap.retrieve()

                    if ok:
                        if item.get("grid"):
                            cells = read_cells(
                                frame,
                                item["roi"],
                                item["grid"]
                            )

                            text = " | ".join(cells)

                            # Only write numbers when every
                            # cell has a readable digit.
                            nums = (
                                cells
                                if all(
                                    c.isdigit()
                                    for c in cells
                                )
                                else []
                            )

                        else:
                            text = ocr(
                                crop(
                                    frame,
                                    item["roi"]
                                )
                            )

                            nums = re.findall(
                                r"\d+",
                                text
                            )

                        rows.append([
                            round(
                                frame_index / fps,
                                2
                            ),
                            text.replace(
                                "\n",
                                " | "
                            ),
                            " ".join(nums)
                        ])

                frame_index += 1
                progress.update(1)

        cap.release()

        out = (
            out_dir
            / (
                Path(video_path).stem
                + ".csv"
            )
        )

        with open(
            out,
            "w",
            newline="",
            encoding="utf-8"
        ) as file:

            writer = csv.writer(file)

            writer.writerow([
                "t_sec",
                "raw_text",
                "numbers"
            ])

            writer.writerows(rows)

        print(
            f"wrote {out} ({len(rows)} rows)"
        )


def run_extract(args):
    """Recognize the fixed scoreboard and emit compatible, reviewable CSVs."""
    items = json.loads(Path(args.candidates).read_text())
    out_dir = Path(args.out)
    out_dir.mkdir(parents=True, exist_ok=True)
    p3l_items = [item for item in items if item.get("layout", "p3l") == "p3l"]
    templates = (build_templates(args.reference_video, p3l_items[0]["roi"])
                 if p3l_items else None)
    ppl_templates = (build_ppl_templates()
                     if any(item.get("layout") == "ppl" for item in items) else None)

    for item in items:
        cap = cv2.VideoCapture(item["video"])
        if not cap.isOpened():
            print(f"[ERROR] Could not open {item['video']}")
            continue
        fps = cap.get(cv2.CAP_PROP_FPS) or 30
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        start = max(0, round(args.start * fps))
        stop = (min(total, round((args.start + args.duration) * fps))
                if args.duration is not None else total)
        cap.set(cv2.CAP_PROP_POS_FRAMES, start)
        step = max(1, round(fps * args.interval))
        tracker = StableScores(args.min_run)
        rows = []
        pending_rows = []
        pending_value = None
        index = start
        with tqdm(total=max(0, stop - start), desc=Path(item["video"]).name,
                  unit="frame", dynamic_ncols=True, mininterval=10) as progress:
            while index < stop:
                if not cap.grab():
                    break
                if (index - start) % step == 0:
                    ok, frame = cap.retrieve()
                    if ok:
                        t_sec = round(index / fps, 2)
                        reading = (recognize_ppl(frame, ppl_templates, item["roi"])
                                   if item.get("layout") == "ppl"
                                   else recognize(frame, item["roi"], templates))
                        status = tracker.update(t_sec, reading)
                        observed = " | ".join("?" if v is None else
                                              "AD" if v == 50 and i in (1, 3) else str(v)
                                              for i, v in enumerate(reading.values))
                        numbers = (" ".join(map(str, tracker.current))
                                   if status in ("stable", "confirmed",
                                                 "confirmed_set_reset_review",
                                                 "confirmed_correction_review") else "")
                        if status == "pending":
                            if reading.values != pending_value:
                                pending_rows = []
                                pending_value = reading.values
                            pending_rows.append(len(rows))
                        elif status in ("confirmed", "confirmed_set_reset_review",
                                        "confirmed_correction_review"):
                            # Backfill only the observations that earned this
                            # confirmation. The existing event converter then
                            # timestamps the first observed frame.
                            for row_index in pending_rows:
                                if rows[row_index][1] == observed:
                                    rows[row_index][2] = numbers
                                    rows[row_index][4] = "confirmed_backfill"
                            pending_rows = []
                            pending_value = None
                        else:
                            pending_rows = []
                            pending_value = None
                        previous_set = getattr(reading, "previous_set", None)
                        previous_confidences = getattr(reading, "previous_confidences", None)
                        rows.append([t_sec, observed, numbers,
                                     round(reading.confidence, 3), status,
                                     " ".join(f"{x:.3f}" for x in reading.confidences),
                                     tracker.start if status.startswith("confirmed") else "",
                                     getattr(reading, "columns", 2),
                                     "" if previous_set is None or previous_set[0] is None else previous_set[0],
                                     "" if previous_set is None or previous_set[1] is None else previous_set[1],
                                     "" if previous_confidences is None else
                                     " ".join(f"{x:.3f}" for x in previous_confidences)])
                index += 1
                progress.update(1)
        cap.release()
        out = out_dir / (Path(item["video"]).stem + ".csv")
        with open(out, "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            header = ["t_sec", "raw_text", "numbers", "confidence",
                      "status", "cell_confidences", "first_seen_t_sec",
                      "scorecard_columns", "previous_set_a", "previous_set_b",
                      "previous_set_confidences"]
            writer.writerow(header)
            writer.writerows(rows)
        review_rows = [row for row in rows if row[4] in
                       ("uncertain", "review_transition", "panel_absent", "pending",
                        "confirmed_set_reset_review", "confirmed_correction_review")]
        review_dir = out_dir / "review"
        review_dir.mkdir(exist_ok=True)
        with open(review_dir / (Path(item["video"]).stem + "_review.csv"),
                  "w", newline="", encoding="utf-8") as file:
            writer = csv.writer(file)
            writer.writerow(header)
            writer.writerows(review_rows)
        print(f"wrote {out} ({len(rows)} samples)")
        print(f"  review rows: {len(review_rows)}")
        for t, before, after in tracker.transitions:
            print(f"  {t:.2f}s: {before} -> {after}")


# ---------- command-line interface ----------

if __name__ == "__main__":
    parser = argparse.ArgumentParser()

    sub = parser.add_subparsers(
        dest="cmd",
        required=True
    )

    # ROI command
    roi_parser = sub.add_parser("roi")

    roi_parser.add_argument(
        "videos",
        nargs="+",
        help="Video files, folders or quoted globs"
    )

    roi_parser.add_argument(
        "--roi",
        required=True,
        help="x,y,w,h as fractions of the frame"
    )

    roi_parser.add_argument(
        "--grid",
        default=None,
        help="Score grid as ROWSxCOLS, e.g. 2x2"
    )

    roi_parser.add_argument(
        "--out",
        default="candidates.json"
    )

    roi_parser.add_argument(
        "--append",
        action="store_true",
        help="Keep existing entries and replace matching videos"
    )

    roi_parser.set_defaults(
        fn=run_roi
    )

    # Preview command
    preview_parser = sub.add_parser("preview")

    preview_parser.add_argument(
        "candidates"
    )

    preview_parser.add_argument(
        "--out",
        default="previews"
    )
    preview_parser.add_argument("--reference-video", default="data_padel-sample-videos_padel-sample-video-012.mp4")

    preview_parser.set_defaults(
        fn=run_preview
    )

    # Filter command
    filter_parser = sub.add_parser("filter")

    filter_parser.add_argument(
        "videos"
    )

    filter_parser.add_argument(
        "--out",
        default="candidates.json"
    )

    filter_parser.add_argument(
        "--max",
        type=int,
        default=20
    )

    filter_parser.set_defaults(
        fn=run_filter
    )

    # Extract command
    extract_parser = sub.add_parser("extract")

    extract_parser.add_argument(
        "candidates"
    )

    extract_parser.add_argument(
        "--out",
        default="scores"
    )

    extract_parser.add_argument(
        "--interval",
        type=float,
        default=1.0,
        help="Seconds between OCR samples"
    )
    extract_parser.add_argument("--reference-video", default="data_padel-sample-videos_padel-sample-video-012.mp4")
    extract_parser.add_argument("--min-run", type=int, default=3)
    extract_parser.add_argument("--start", type=float, default=0.0)
    extract_parser.add_argument("--duration", type=float, default=None,
                                help="Only process this many seconds from --start")

    extract_parser.set_defaults(
        fn=run_extract
    )

    validate_parser = sub.add_parser("validate", help="Process a short clip before a full run")
    validate_parser.add_argument("candidates")
    validate_parser.add_argument("--out", default="validation")
    validate_parser.add_argument("--reference-video", default="data_padel-sample-videos_padel-sample-video-012.mp4")
    validate_parser.add_argument("--min-run", type=int, default=3)
    validate_parser.add_argument("--start", type=float, default=0.0)
    validate_parser.add_argument("--duration", type=float, default=30.0)
    validate_parser.add_argument("--interval", type=float, default=1.0)
    validate_parser.set_defaults(fn=run_extract)

    args = parser.parse_args()
    args.fn(args)
