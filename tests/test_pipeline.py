import unittest

from can_lss_mamba.behavior import behavior_features, zscore_features
from can_lss_mamba.pipeline import build_augmented_features, build_base_features
from can_lss_mamba.postprocess import adjust_probabilities
from can_lss_mamba.preprocessing import CANRecord, compute_dt, parse_data_field, time_diff_features


class TestPreprocessing(unittest.TestCase):
    def test_parse_data_field(self):
        arr = parse_data_field("01 02 03")
        self.assertEqual(len(arr), 8)
        self.assertEqual(arr[0], 1)
        self.assertEqual(arr[3], 0)

    def test_compute_dt_global(self):
        t = [1.0, 1.1, 1.4]
        dt = compute_dt(t)
        self.assertAlmostEqual(dt[0], 0.0, places=6)
        self.assertAlmostEqual(dt[1], 0.1, places=6)
        self.assertAlmostEqual(dt[2], 0.3, places=6)

    def test_time_features_shape(self):
        dt = [0.0, 0.1, 0.2, 0.1, 0.5]
        feat = time_diff_features(dt)
        self.assertEqual(len(feat), 5)
        self.assertEqual(len(feat[0]), 8)


class TestBehavior(unittest.TestCase):
    def test_behavior_shape(self):
        y = [0, 1, 1, 2, 0, 3, 1, 0]
        phi = behavior_features(y, k_attack=3)
        self.assertEqual(len(phi), 8)
        self.assertEqual(len(phi[0]), 6 * 3 + 12)

    def test_zscore(self):
        x = [[1.0, 2.0], [3.0, 4.0]]
        z, m, s = zscore_features(x)
        self.assertEqual(len(z), 2)
        self.assertEqual(len(m), 2)
        self.assertEqual(len(s), 2)


class TestPipeline(unittest.TestCase):
    def test_build_features(self):
        recs = [
            CANRecord(0.0, 1, 8, [1, 2, 3, 4, 5, 6, 7, 8]),
            CANRecord(0.1, 1, 8, [2, 3, 4, 5, 6, 7, 8, 9]),
            CANRecord(0.2, 2, 8, [3, 4, 5, 6, 7, 8, 9, 10]),
        ]
        base = build_base_features(recs)
        self.assertEqual(len(base["x_base"]), 3)
        self.assertEqual(len(base["x_base"][0]), 18)

        y_hat = [0, 1, 2]
        aug = build_augmented_features(base["x_base"], y_hat_temp=y_hat, k_attack=2)
        self.assertEqual(len(aug["x_full"]), 3)

    def test_adjust_probabilities(self):
        probs = [
            [0.8, 0.1, 0.1],
            [0.7, 0.2, 0.1],
            [0.6, 0.3, 0.1],
        ]
        y = [1, 1, 2]
        adj = adjust_probabilities(probs, y, w=1)
        self.assertEqual(len(adj), 3)
        for row in adj:
            self.assertAlmostEqual(sum(row), 1.0, places=6)


if __name__ == "__main__":
    unittest.main()
