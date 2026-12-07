# Padel scoreboard extraction report

## Scope and status

Twelve MP4 files in the workspace were processed at one-second intervals.
`191.mp4` and `191 (1).mp4` have identical source hashes, so the set contains
11 distinct video files. The repository package contains code and final CSV
outputs. Source videos total 10,593,858,890 bytes (about 10.6 GB) and are
excluded from ordinary Git.

The score-change timeline is complete as an extraction artifact. Match winners
remain **unverified**: a last visible game lead does not establish that the
match ended, and the overlays do not always expose every set or completion
state. The outcome review CSV intentionally leaves `match_winner` blank.

## Scoreboard regions

| Files | Side | Overlay | ROI (relative x, y, width, height) |
| --- | --- | --- | --- |
| 012–015 | Right | P3L, 2 × 2 | 0.875, 0.05, 0.065, 0.11 |
| 188, 189, 191, 191 (1), 192, 193, 198, 199 | Left | PPL, 2 or 3 columns | 0.239583, 0.060185, 0.078125, 0.087037 |

Two preview frames were generated for each file to check the selected region.
The panel is absent at the opening preview of video 189 and present later.
The PPL third column, when visible, carries previous-set values separately
from the four current-score fields.

## Method

1. Read each video at one-second intervals using the calibrated region for
   its overlay.
2. Match scoreboard glyphs against examples from multiple frames and cells.
   The recognizer handles numeric scores, `AD`, and integer tie-break points.
3. Confirm a displayed change only after stable consecutive observations.
   Retain the first observed timestamp of the confirmed state.
4. Convert confirmed states to point or game changes. Keep unusual transitions,
   corrections, set resets, absent panels, and low-confidence observations in
   review CSVs.

Team A is the top scoreboard row; team B is the bottom row. Numeric score order
is `games_a,points_a,games_b,points_b`. A displayed `AD` is represented by
numeric code `50` for CSV compatibility, with `AD` preserved in `raw_text`.

## Batch results

The 12 files produced 11,964 sampled seconds, of which 11,546 (96.5%) were
readable. The converter produced 563 confirmed score changes, including 53
flagged transitions for review. The combined review table contains 480 rows;
348 are samples where the scoreboard was absent. No transition was silently
discarded as an illegal score.

| Video | Side | Readable | Changes | Flagged | Last displayed four-cell score |
| --- | --- | ---: | ---: | ---: | --- |
| 012 | Right | 97.5% | 30 | 4 | 3 / 0 / 7 / 0 |
| 013 | Right | 98.6% | 52 | 3 | 7 / 0 / 2 / 0 |
| 014 | Right | 99.5% | 38 | 2 | 5 / 0 / 3 / 0 |
| 015 | Right | 99.0% | 61 | 2 | 4 / 0 / 7 / 0 |
| 188 | Left | 95.2% | 57 | 14 | 5 / 0 / 3 / 0 |
| 189 | Left | 91.3% | 40 | 2 | 2 / 0 / 6 / 0 |
| 191 (1) | Left | 91.4% | 41 | 0 | 8 / 0 / 0 / 0 |
| 191 | Left | 91.4% | 41 | 0 | 8 / 0 / 0 / 0 |
| 192 | Left | 98.6% | 60 | 16 | 4 / 5 / 4 / 4 |
| 193 | Left | 96.2% | 32 | 4 | 2 / 40 / 5 / 30 |
| 198 | Left | 98.1% | 52 | 1 | 4 / 0 / 0 / 0 |
| 199 | Left | 99.3% | 59 | 5 | 1 / 0 / 4 / 0 |

These are last **visible** states, not certified final match results. Video 192
contains integer points during a tie-break. The recognizer correctly reads the
visible 8–0 game display in both 191 files at 904 seconds.

## Output files

| Location | Contents |
| --- | --- |
| `scores_all_12_final/<video>.csv` | One-second score samples, confidence, status, and previous-set metadata |
| `clean_all_12_final/<video>_events.csv` | Confirmed changes with source timestamp and scorer candidate |
| `clean_all_12_final/<video>_states.csv` | Cleaned score state for each sampled second |
| `clean_all_12_final/<video>_review.csv` | Observations and transitions needing inspection |
| `clean_all_12_final/all_events.csv` | Combined initial states and changes |
| `clean_all_12_final/all_review.csv` | Combined review queue |
| `clean_all_12_final/score_change_highlights.csv` | Seekable score changes with a 5-second lead and trail |
| `clean_all_12_final/match_outcomes_review.csv` | Last visible leaders and unverified winner fields |
| `clean_all_12_final/summary_all_12.csv` | Per-video counts and last visible states |

## Validation and remaining review

Seventeen focused unit tests passed: 15 recognizer/event tests and 2 highlight
tests. Checks also confirmed that the 12 manifest entries have 12 score CSVs,
event timestamps are ordered per video, state rows match sample rows, and the
combined events match the per-video event files. The two 191 source MP4 hashes
are identical.

The 53 flagged transitions need visual review before using them as scored
points. The outcome sheet needs a verified match-completion rule and a mapping
from top/bottom rows to the actual team names before assigning winners.
