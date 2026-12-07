import io
import unittest
from unittest.mock import patch

from scores_to_events import (build_events, load_source_reviews,
                              padel_transition, scorer_of)


class PadelEventsTests(unittest.TestCase):
    def test_game_win_with_point_reset_has_one_scorer(self):
        before = (0, 40, 4, 40)
        after = (0, 0, 5, 0)
        self.assertEqual(padel_transition(before, after), ("ok", False))
        fields = ["games_a", "points_a", "games_b", "points_b"]
        self.assertEqual(scorer_of(fields, before, after, padel=True), "b")

    def test_unusual_display_changes_are_flagged_without_losing_state(self):
        self.assertEqual(padel_transition((0, 0, 5, 0), (0, 0, 5, 30)),
                         ("point_jump", False))
        self.assertEqual(padel_transition((0, 40, 5, 40), (0, 41, 5, 40)),
                         ("special_score", False))
        self.assertEqual(padel_transition((0, 0, 5, 40), (0, 0, 4, 40)),
                         ("game_decrease_review", False))
        self.assertEqual(padel_transition((3, 0, 7, 0), (0, 0, 0, 0)),
                         ("set_reset_review", False))
        self.assertEqual(padel_transition((0, 50, 2, 40), (1, 50, 2, 40)),
                         ("game_points_unreset_review", False))

    def test_transition_time_is_first_stable_sample(self):
        samples = [(0, (0, 0, 4, 15)), (1, (0, 0, 4, 15)),
                   (2, (0, 0, 4, 15)), (6, (0, 15, 4, 15)),
                   (7, (0, 15, 4, 15)), (8, (0, 15, 4, 15))]
        events, rejected = build_events(samples, [], 3, 1, padel=True)
        self.assertEqual([e["t_sec"] for e in events], [0, 6])
        self.assertFalse(rejected)

    def test_quick_recovery_from_display_correction_is_reviewed(self):
        samples = [(150, (0, 0, 5, 40)), (155, (0, 0, 4, 40)),
                   (158, (1, 0, 4, 40)), (170, (1, 15, 5, 0))]
        events, rejected = build_events(samples, [], 1, 1, padel=True)
        self.assertEqual([e["flag"] for e in events],
                         ["init", "game_decrease_review", "ok",
                          "correction_recovery_review"])
        self.assertFalse(rejected)

    def test_source_uncertainty_is_kept_for_review(self):
        data = "t_sec,numbers,status\n1,,uncertain\n2,0 0 4 15,stable\n"
        with patch("builtins.open", return_value=io.StringIO(data)):
            self.assertEqual([r["t_sec"] for r in load_source_reviews("unused.csv")], ["1"])


if __name__ == "__main__":
    unittest.main()
