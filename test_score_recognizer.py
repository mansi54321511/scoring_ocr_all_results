import unittest
from pathlib import Path

import cv2

from score_recognizer import Reading, StableScores, build_templates, recognize


VIDEO = Path("data_padel-sample-videos_padel-sample-video-012.mp4")
ROI = [0.875, 0.05, 0.065, 0.11]


class ScoreRecognizerTests(unittest.TestCase):
    def test_confirmed_change_keeps_first_observation_time(self):
        tracker = StableScores(min_run=3)
        a = Reading((0, 0, 4, 15), (1,) * 4, "observed")
        b = Reading((0, 15, 4, 15), (1,) * 4, "observed")
        for t in (0, 1, 2):
            tracker.update(t, a)
        for t in (6, 7, 8):
            tracker.update(t, b)
        self.assertEqual(tracker.transitions[-1], (6, a.values, b.values))

    def test_game_decrease_is_reviewed(self):
        tracker = StableScores(min_run=3)
        initial = Reading((0, 0, 5, 40), (1,) * 4, "observed")
        correction = Reading((0, 0, 4, 40), (1,) * 4, "observed")
        for t in (150, 151, 152):
            tracker.update(t, initial)
        statuses = [tracker.update(t, correction) for t in (155, 156, 157)]
        self.assertEqual(statuses[-1], "confirmed_correction_review")
        self.assertEqual(tracker.current, correction.values)
        self.assertEqual(len(tracker.transitions), 2)

    def test_zero_zero_game_reset_is_confirmed_for_review(self):
        tracker = StableScores(min_run=3)
        ending = Reading((3, 0, 7, 0), (1,) * 4, "observed")
        reset = Reading((0, 0, 0, 0), (1,) * 4, "observed")
        for t in (0, 1, 2):
            tracker.update(t, ending)
        statuses = [tracker.update(t, reset) for t in (10, 11, 12)]
        self.assertEqual(statuses[-1], "confirmed_set_reset_review")
        self.assertEqual(tracker.transitions[-1], (10, ending.values, reset.values))

    @unittest.skipUnless(VIDEO.exists(), "sample video unavailable")
    def test_held_out_video_frames(self):
        bank = build_templates(VIDEO, ROI)
        cap = cv2.VideoCapture(str(VIDEO))
        try:
            expected = {
                1: (0, 0, 4, 15),
                40: (0, 30, 4, 30),
                240: (1, 40, 5, 15),
                469: (3, 0, 7, 0),
            }
            for second, state in expected.items():
                cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
                ok, frame = cap.read()
                self.assertTrue(ok)
                self.assertEqual(recognize(frame, ROI, bank).values, state)
            cap.set(cv2.CAP_PROP_POS_MSEC, 479000)
            ok, frame = cap.read()
            self.assertTrue(ok)
            self.assertEqual(recognize(frame, ROI, bank).status, "panel_absent")
        finally:
            cap.release()


if __name__ == "__main__":
    unittest.main()
