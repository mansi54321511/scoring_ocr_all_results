"""Make seekable score-change highlights and a match-outcome review sheet."""
import argparse
import csv
import json
from pathlib import Path


SCORE_FIELDS = ("games_a", "points_a", "games_b", "points_b")
HIGHLIGHT_FIELDS = (
    "video_id", "video_path", "scoreboard_side", "timestamp_sec", "timestamp_hms",
    "seek_start_sec", "seek_end_sec", "event_type", "confirmed_team_scored",
    "scorer_candidate", "review_required", "review_flag", "before_score", "after_score",
)
OUTCOME_FIELDS = (
    "video_id", "video_path", "scoreboard_side", "last_visible_score",
    "last_visible_games_leader", "previous_set_a", "previous_set_b",
    "match_winner", "winner_status",
)


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def write_csv(path, fields, rows):
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fields)
        writer.writeheader()
        writer.writerows(rows)


def score(row, prefix):
    values = [row.get(f"{prefix}_{field}", "") for field in SCORE_FIELDS]
    return " / ".join(values) if all(value != "" for value in values) else ""


def clock_time(seconds):
    whole = int(seconds)
    return f"{whole // 3600:02d}:{whole // 60 % 60:02d}:{whole % 60:02d}"


def event_type(row):
    before = [int(row[f"before_{field}"]) for field in SCORE_FIELDS]
    after = [int(row[f"after_{field}"]) for field in SCORE_FIELDS]
    game_delta = [after[i] - before[i] for i in (0, 2)]
    if any(delta < 0 for delta in game_delta):
        return "display_reset_or_correction"
    if any(delta > 0 for delta in game_delta):
        return "game_change"
    return "point_change"


def make_highlights(events, manifest):
    rows = []
    for event in events:
        if event["flag"] == "init":
            continue
        video = manifest[event["video_id"]]
        seconds = float(event["t_sec"])
        flagged = event["flag"] != "ok"
        rows.append({
            "video_id": event["video_id"],
            "video_path": video["video"],
            "scoreboard_side": "right" if video["layout"] == "p3l" else "left",
            "timestamp_sec": event["t_sec"],
            "timestamp_hms": clock_time(seconds),
            "seek_start_sec": max(0, seconds - 5),
            "seek_end_sec": seconds + 5,
            "event_type": event_type(event),
            "confirmed_team_scored": event["scorer"] if not flagged else "",
            "scorer_candidate": event["scorer"],
            "review_required": "yes" if flagged else "no",
            "review_flag": event["flag"] if flagged else "",
            "before_score": score(event, "before"),
            "after_score": score(event, "after"),
        })
    return rows


def make_outcomes(summaries, manifest):
    rows = []
    for item in summaries:
        video = manifest[item["video_id"]]
        games_a, games_b = int(item["final_games_a"]), int(item["final_games_b"])
        leader = "A" if games_a > games_b else "B" if games_b > games_a else "tied"
        rows.append({
            "video_id": item["video_id"],
            "video_path": video["video"],
            "scoreboard_side": "right" if video["layout"] == "p3l" else "left",
            "last_visible_score": " / ".join(item[f"final_{field}"] for field in SCORE_FIELDS),
            "last_visible_games_leader": leader,
            "previous_set_a": item["previous_set_a"],
            "previous_set_b": item["previous_set_b"],
            "match_winner": "",
            "winner_status": "needs_match_completion_verification",
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("clean_dir", type=Path)
    args = parser.parse_args()
    with args.manifest.open(encoding="utf-8") as file:
        manifest = {Path(video["video"]).stem: video for video in json.load(file)}
    events = read_csv(args.clean_dir / "all_events.csv")
    summaries = read_csv(args.clean_dir / "summary_all_12.csv")
    highlights = make_highlights(events, manifest)
    outcomes = make_outcomes(summaries, manifest)
    write_csv(args.clean_dir / "score_change_highlights.csv", HIGHLIGHT_FIELDS, highlights)
    write_csv(args.clean_dir / "match_outcomes_review.csv", OUTCOME_FIELDS, outcomes)
    print(f"Wrote {len(highlights)} highlights and {len(outcomes)} outcome review rows")


if __name__ == "__main__":
    main()
