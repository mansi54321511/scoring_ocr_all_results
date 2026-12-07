import unittest

import cv2

from ppl_recognizer import build_ppl_templates, recognize_ppl


class PPLRecognizerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.bank = build_ppl_templates()

    def frame(self, video_id, second):
        path = f"data_padel-sample-videos_padel-sample-video-{video_id}.mp4"
        cap = cv2.VideoCapture(path)
        try:
            cap.set(cv2.CAP_PROP_POS_MSEC, second * 1000)
            ok, frame = cap.read()
            self.assertTrue(ok, f"could not read {path} at {second}s")
            return frame
        finally:
            cap.release()

    def test_two_column_score(self):
        reading = recognize_ppl(self.frame(188, 500), self.bank)
        self.assertEqual(reading.columns, 2)
        self.assertEqual(reading.values, (2, 0, 2, 0))

    def test_tie_break_uses_integer_points(self):
        reading = recognize_ppl(self.frame(192, 990), self.bank)
        self.assertEqual(reading.values, (4, 2, 4, 1))

    def test_advantage_is_distinct_from_numeric_points(self):
        reading = recognize_ppl(self.frame(188, 360), self.bank)
        self.assertEqual(reading.values, (0, 50, 2, 40))

    def test_three_columns_keep_previous_set_separate(self):
        reading = recognize_ppl(self.frame(199, 750), self.bank)
        self.assertEqual(reading.columns, 3)
        self.assertEqual(reading.values, (2, 0, 0, 0))
        self.assertEqual(reading.previous_set, (0, 4))

    def test_eight_game_score_is_not_read_as_three(self):
        reading = recognize_ppl(self.frame(191, 912), self.bank)
        self.assertEqual(reading.values, (8, 0, 0, 0))

    def test_absent_panel(self):
        reading = recognize_ppl(self.frame(189, 1), self.bank)
        self.assertEqual(reading.status, "panel_absent")


if __name__ == "__main__":
    unittest.main()
