import unittest

from make_highlights import make_highlights, make_outcomes


class HighlightTests(unittest.TestCase):
    def setUp(self):
        self.manifest = {"clip": {"video": "clip.mp4", "layout": "ppl"}}

    def test_confirmed_event_is_seekable_and_review_event_has_no_confirmed_scorer(self):
        base = {
            "video_id": "clip", "t_sec": "65.0", "scorer": "a",
            "before_games_a": "0", "before_points_a": "0",
            "before_games_b": "0", "before_points_b": "0",
            "after_games_a": "0", "after_points_a": "15",
            "after_games_b": "0", "after_points_b": "0",
        }
        highlights = make_highlights(
            [{**base, "flag": "ok"}, {**base, "t_sec": "80.0", "flag": "point_jump"}],
            self.manifest,
        )
        self.assertEqual(highlights[0]["timestamp_hms"], "00:01:05")
        self.assertEqual(highlights[0]["seek_start_sec"], 60.0)
        self.assertEqual(highlights[0]["scoreboard_side"], "left")
        self.assertEqual(highlights[0]["confirmed_team_scored"], "a")
        self.assertEqual(highlights[1]["confirmed_team_scored"], "")
        self.assertEqual(highlights[1]["review_required"], "yes")

    def test_last_visible_leader_is_not_assumed_to_be_match_winner(self):
        summary = {
            "video_id": "clip", "final_games_a": "6", "final_points_a": "0",
            "final_games_b": "2", "final_points_b": "0",
            "previous_set_a": "", "previous_set_b": "",
        }
        outcome = make_outcomes([summary], self.manifest)[0]
        self.assertEqual(outcome["last_visible_games_leader"], "A")
        self.assertEqual(outcome["match_winner"], "")


if __name__ == "__main__":
    unittest.main()
