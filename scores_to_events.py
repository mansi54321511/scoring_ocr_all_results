
"""
Convert score sample CSVs (t_sec, raw_text, numbers) into event timelines.

For each input CSV it writes:
  <video>_events.csv  one row per confirmed score change
  <video>_states.csv  cleaned score state per sample (blank where OCR was unusable)
  <video>_review.csv  uncertain source samples, when status metadata is present
and across all videos:
  all_events.csv      every video's events in one table
  all_rejected.csv    changes that were rejected as illegal (review these by hand)
  all_review.csv      source samples and flagged transitions needing review

Examples:
  # two numbers on the card: team A score, team B score
  python scores_to_events.py scores/ --fields score_a,score_b --out clean/

  # four numbers (games and points per team); only games must never decrease
  python scores_to_events.py scores/ --fields games_a,points_a,games_b,points_b \
      --monotonic games_a,games_b --out clean/

  # padel card: rows are teams, columns are games and current-game points
  python scores_to_events.py scores/ --fields games_a,points_a,games_b,points_b \
      --padel --out clean/

The PPL recognizer stores a visible "AD" advantage as numeric point code 50
in `numbers` for compatibility with this CSV format. `raw_text` retains AD.

Field order must match the order the numbers appear in the card, reading
top to bottom. Use the suffixes _a and _b if you want the scorer column filled.
"""
import argparse
import csv
from pathlib import Path


# ---------- parsing ----------
def parse_state(numbers, n_fields, skip_first, extra, allowed):
    toks = numbers.split()[skip_first:]
    if len(toks) > n_fields:
        if extra == "first":
            toks = toks[:n_fields]
        elif extra == "last":
            toks = toks[-n_fields:]
        else:
            return None
    if len(toks) != n_fields:
        return None
    try:
        state = tuple(int(t) for t in toks)
    except ValueError:
        return None
    for i, ok_vals in allowed.items():
        if state[i] not in ok_vals:  # impossible value, almost certainly a misread
            return None
    return state


def load_samples(path, n_fields, skip_first, extra, allowed):
    samples = []
    with open(path, newline="") as f:
        for r in csv.DictReader(f):
            samples.append((float(r["t_sec"]), parse_state(r["numbers"], n_fields, skip_first, extra, allowed)))
    return samples


def load_source_reviews(path):
    """Retain observations omitted from `numbers` by the recognizer."""
    with open(path, newline="", encoding="utf-8") as f:
        return [r for r in csv.DictReader(f)
                if r.get("status") in
                {"uncertain", "panel_absent", "pending", "review_transition",
                 "confirmed_set_reset_review", "confirmed_correction_review"}]


NORMAL_POINTS = (0, 15, 30, 40)


def padel_transition(before, after):
    """Classify a displayed change without assuming special scores are invalid."""
    game_delta = (after[0] - before[0], after[2] - before[2])
    if any(d < 0 for d in game_delta):
        if after[0] == after[2] == 0:
            # The overlay may have reset for a new set. There is no set
            # counter in this four-cell crop, so accept with a review flag.
            return "set_reset_review", False
        return "game_decrease_review", False
    if any(d > 1 for d in game_delta):
        return "game_jump", False
    if sum(d > 0 for d in game_delta) > 1:
        return "multi_game", False
    if any(d > 0 for d in game_delta):
        if after[1] == 50 or after[3] == 50:
            return "game_points_unreset_review", False
        return "ok", False  # points normally reset on a game change
    old_points = (before[1], before[3])
    new_points = (after[1], after[3])
    if any(v not in NORMAL_POINTS for v in old_points + new_points):
        return "special_score", False
    steps = [NORMAL_POINTS.index(new) - NORMAL_POINTS.index(old)
             for old, new in zip(old_points, new_points)]
    if any(d < 0 for d in steps):
        return "point_decrease", False
    if sum(d != 0 for d in steps) > 1:
        return "multi_point", False
    if any(d > 1 for d in steps):
        return "point_jump", False
    return "ok", False


# ---------- cleaning ----------
def build_events(samples, mono_idx, min_run, max_jump, padel=False):
    """
    A new state is accepted only after it appears in min_run consecutive valid
    samples. Unreadable samples break a run. The event time is the first sample
    where the new state appeared, not the sample that confirmed it.
    """
    events, rejected = [], []
    current = None
    cand, cand_start, cand_n = None, None, 0
    recent_correction = None

    for t, st in samples:
        if st is None:
            cand, cand_n = None, 0
            continue
        if st == cand:
            cand_n += 1
        else:
            cand, cand_start, cand_n = st, t, 1
        if cand_n != min_run or cand == current:
            continue

        if current is None:
            current = cand
            events.append({"t_sec": cand_start, "before": None, "after": cand, "flag": "init"})
            continue

        if padel:
            flag, reject = padel_transition(current, cand)
            if reject:
                rejected.append({"t_sec": cand_start, "before": current,
                                 "after": cand, "flag": flag})
                continue
            if flag == "ok" and recent_correction is not None:
                correction_time, before_correction = recent_correction
                restored = any(current[i] < before_correction[i] <= cand[i]
                               for i in (0, 2))
                if restored and cand_start - correction_time <= 30:
                    flag = "correction_recovery_review"
            if flag == "game_decrease_review":
                recent_correction = (cand_start, current)
        else:
            delta = [a - b for a, b in zip(cand, current)]
            if any(delta[i] < 0 for i in mono_idx):
                rejected.append({"t_sec": cand_start, "before": current, "after": cand, "flag": "decrease"})
                continue

            inc = [i for i in mono_idx if delta[i] > 0]
            flags = []
            if any(delta[i] > max_jump for i in inc):
                flags.append("jump")
            if len(inc) > 1:
                flags.append("multi")
            flag = "+".join(flags) or "ok"
        events.append({
            "t_sec": cand_start, "before": current, "after": cand,
            "flag": flag,
        })
        current = cand

    return events, rejected


def scorer_of(fields, before, after, padel=False):
    if before is None:
        return ""
    if padel:
        game_a, game_b = after[0] > before[0], after[2] > before[2]
        if game_a or game_b:
            return "both" if game_a and game_b else "a" if game_a else "b"
        point_a, point_b = after[1] > before[1], after[3] > before[3]
        return "both" if point_a and point_b else "a" if point_a else "b" if point_b else ""
    a = any(after[i] > before[i] for i, f in enumerate(fields) if f.endswith("_a"))
    b = any(after[i] > before[i] for i, f in enumerate(fields) if f.endswith("_b"))
    return "both" if a and b else "a" if a else "b" if b else ""


def clean_states(samples, events):
    out, ei, cur = [], 0, None
    for t, st in samples:
        while ei < len(events) and events[ei]["t_sec"] <= t:
            cur = events[ei]["after"]
            ei += 1
        out.append((t, cur if st is not None else None))
    return out


# ---------- writing ----------
def event_row(video_id, fields, e, padel=False):
    before = e["before"] if e["before"] is not None else [""] * len(fields)
    scorer = ("" if padel and e["flag"].endswith("_review")
              else scorer_of(fields, e["before"], e["after"], padel))
    return (
        [video_id, round(e["t_sec"], 2), e["flag"], scorer]
        + list(before) + list(e["after"])
    )


def event_header(fields):
    return (["video_id", "t_sec", "flag", "scorer"]
            + [f"before_{f}" for f in fields] + [f"after_{f}" for f in fields])


REVIEW_HEADER = ["video_id", "t_sec", "kind", "raw_text", "numbers",
                 "confidence", "cell_confidences"]


def source_review_row(video_id, row):
    return [video_id, row["t_sec"], row["status"], row.get("raw_text", ""),
            row.get("numbers", ""), row.get("confidence", ""),
            row.get("cell_confidences", "")]


def event_review_row(video_id, event):
    return [video_id, round(event["t_sec"], 2), "event_" + event["flag"],
            "", " ".join(map(str, event["after"])), "", ""]


def write_csv(path, header, rows):
    with open(path, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(header)
        w.writerows(rows)


# ---------- main ----------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("inputs", help="a raw CSV or a folder of raw CSVs")
    ap.add_argument("--fields", required=True, help="comma separated field names, in card order")
    ap.add_argument("--out", default="clean")
    ap.add_argument("--padel", action="store_true",
                    help="use Padel game/point transition checks for four fields")
    ap.add_argument("--monotonic", default=None,
                    help="fields that must never decrease (default: all fields, or 'none' for no check)")
    ap.add_argument("--min-run", type=int, default=3, help="consecutive samples needed to confirm a change")
    ap.add_argument("--max-jump", type=int, default=1, help="largest normal increase per change; more is flagged")
    ap.add_argument("--skip-first", type=int, default=0, help="ignore this many leading numbers (e.g. rankings)")
    ap.add_argument("--extra", choices=["none", "first", "last"], default="none",
                    help="if OCR returns more numbers than fields, keep the first or last ones (default: treat as unreadable)")
    ap.add_argument("--allowed", action="append", default=[],
                    help='legal values, e.g. "points_a,points_b:0,15,30,40" (repeatable)')
    a = ap.parse_args()

    fields = [f.strip() for f in a.fields.split(",")]
    if a.padel and fields != ["games_a", "points_a", "games_b", "points_b"]:
        ap.error("--padel requires --fields games_a,points_a,games_b,points_b")
    if a.padel and a.monotonic not in (None, "none"):
        ap.error("--padel applies its own game counter check; omit --monotonic")
    if a.padel or (a.monotonic and a.monotonic.lower() == "none"):
        mono = []
    else:
        mono = [f.strip() for f in a.monotonic.split(",")] if a.monotonic else fields
    allowed = {}
    for spec in a.allowed:
        names, vals = spec.split(":")
        vals = {int(v) for v in vals.split(",")}
        for n in names.split(","):
            allowed[fields.index(n.strip())] = vals
    mono_idx = [fields.index(f) for f in mono]

    src = Path(a.inputs)
    csvs = sorted(src.glob("*.csv")) if src.is_dir() else [src]
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)

    all_events, all_rejected, all_review = [], [], []
    for p in csvs:
        vid = p.stem
        samples = load_samples(p, len(fields), a.skip_first, a.extra, allowed)
        events, rejected = build_events(samples, mono_idx, a.min_run, a.max_jump,
                                        padel=a.padel)
        states = clean_states(samples, events)

        ev_rows = [event_row(vid, fields, e, a.padel) for e in events]
        write_csv(out / f"{vid}_events.csv", event_header(fields), ev_rows)
        write_csv(out / f"{vid}_states.csv", ["t_sec"] + fields,
                  [[round(t, 2)] + (list(s) if s else [""] * len(fields)) for t, s in states])
        review_rows = [source_review_row(vid, r) for r in load_source_reviews(p)]
        review_rows += [event_review_row(vid, e) for e in events
                        if e["flag"] not in ("init", "ok")]
        review_rows += [event_review_row(vid, e) for e in rejected]
        write_csv(out / f"{vid}_review.csv", REVIEW_HEADER, review_rows)
        all_events += ev_rows
        all_rejected += [event_row(vid, fields, e, a.padel) for e in rejected]
        all_review += review_rows

        valid = sum(1 for _, s in samples if s is not None)
        changes = [e for e in events if e["flag"] != "init"]
        flagged = [e for e in changes if e["flag"] != "ok"]
        final = events[-1]["after"] if events else None
        print(f"{vid}: {valid}/{len(samples)} readable ({100 * valid / max(len(samples), 1):.0f}%), "
              f"{len(changes)} changes, {len(flagged)} flagged, {len(rejected)} rejected, "
              f"{len(review_rows)} review rows, final={final}")

    write_csv(out / "all_events.csv", event_header(fields), all_events)
    write_csv(out / "all_rejected.csv", event_header(fields), all_rejected)
    write_csv(out / "all_review.csv", REVIEW_HEADER, all_review)
    print(f"\nWrote cleaned files to {out}/")


if __name__ == "__main__":
    main()
