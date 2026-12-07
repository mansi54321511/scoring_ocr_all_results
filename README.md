# Padel scoreboard extraction

This project reads fixed scoreboard overlays from Padel videos, records a score
sample every second, and converts stable changes into timestamped events.

The processed 12-file batch is documented in [REPORT.md](REPORT.md). Its final
CSV files are in [`scores_all_12_final/`](scores_all_12_final/) and
[`clean_all_12_final/`](clean_all_12_final/).

## Use the results

- [`score_change_highlights.csv`](clean_all_12_final/score_change_highlights.csv):
  score-change timestamps, seek windows, before/after scores, and a confirmed
  scoring side when available.
- [`all_events.csv`](clean_all_12_final/all_events.csv): all initial states and
  confirmed transitions across the 12 files.
- [`all_review.csv`](clean_all_12_final/all_review.csv): uncertain observations,
  absent overlays, and flagged transitions.
- [`match_outcomes_review.csv`](clean_all_12_final/match_outcomes_review.csv):
  last visible leader and a blank winner field pending match-completion review.

Team A is the top scoreboard row; team B is the bottom row. Score fields are
`games_a,points_a,games_b,points_b`. A visible `AD` advantage is encoded as
`50` in the numeric CSV field and retained as `AD` in raw text.

## Reproduce with local videos

Place the 12 MP4 files named in `candidates_all.json` in this directory. They
are not stored in this repository because they total about 10.6 GB.

```powershell
python -m pip install -r requirements.txt
python scorecard_pipeline.py preview candidates_all.json --out previews_all_12
python scorecard_pipeline.py extract candidates_all.json --out scores_all_12_final --interval 1
python scores_to_events.py scores_all_12_final --fields games_a,points_a,games_b,points_b --padel --out clean_all_12_final
python summarize_results.py scores_all_12_final clean_all_12_final
python make_highlights.py candidates_all.json clean_all_12_final
```

The preview step saves frames with the selected scoreboard region drawn.
`scorecard_pipeline.py` also supports short validation runs; see its command
help before processing all videos.

Run the focused tests with:

```powershell
python -m unittest -v test_score_recognizer test_ppl_recognizer test_scores_to_events test_make_highlights
```

The source MP4s are required to rebuild the fixed-font reference templates.
`pytesseract` remains a dependency of legacy commands in the pipeline; the
fixed-font recognizers perform the final score extraction.
