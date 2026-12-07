"""Summarize the score and event CSVs produced for a video batch."""
import argparse
import csv
from pathlib import Path


FIELDS = [
    "video_id", "samples", "readable_samples", "readable_pct",
    "confirmed_changes", "flagged_changes", "review_rows",
    "final_games_a", "final_points_a", "final_games_b", "final_points_b",
    "previous_set_a", "previous_set_b",
]


def read_csv(path):
    with path.open(newline="", encoding="utf-8") as file:
        return list(csv.DictReader(file))


def summarize(raw_dir, clean_dir):
    rows = []
    for source in sorted(raw_dir.glob("*.csv")):
        video_id = source.stem
        samples = read_csv(source)
        events = read_csv(clean_dir / f"{video_id}_events.csv")
        reviews = read_csv(clean_dir / f"{video_id}_review.csv")
        readable = sum(len(row["numbers"].split()) == 4 for row in samples)
        changes = [event for event in events if event["flag"] != "init"]
        final = events[-1] if events else {}
        previous = next((row for row in reversed(samples)
                         if row.get("previous_set_a") and row.get("previous_set_b")), {})
        rows.append({
            "video_id": video_id,
            "samples": len(samples),
            "readable_samples": readable,
            "readable_pct": round(100 * readable / len(samples), 1) if samples else 0,
            "confirmed_changes": len(changes),
            "flagged_changes": sum(event["flag"] != "ok" for event in changes),
            "review_rows": len(reviews),
            **{f"final_{field}": final.get(f"after_{field}", "")
               for field in ("games_a", "points_a", "games_b", "points_b")},
            "previous_set_a": previous.get("previous_set_a", ""),
            "previous_set_b": previous.get("previous_set_b", ""),
        })
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("raw_dir", type=Path)
    parser.add_argument("clean_dir", type=Path)
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    rows = summarize(args.raw_dir, args.clean_dir)
    output = args.out or args.clean_dir / "summary_all_12.csv"
    with output.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    print(f"Wrote {len(rows)} video summaries to {output}")


if __name__ == "__main__":
    main()
