import unittest

import numpy as np
import torch

from study1.deep.tune_transitions import ResidualCycle, ResidualEndpoint, inner_split


class TuningTests(unittest.TestCase):
    def test_inner_subject_and_outer_subject_stay_disjoint(self):
        people = np.repeat(["A", "B", "C"], 8)
        trials = np.array([str(i // 2) for i in range(24)])
        outer = np.flatnonzero(people != "C")
        train, val = inner_split(outer, people, trials, "LOSO")
        self.assertFalse(set(people[train]) & set(people[val]))
        self.assertNotIn("C", people[train])
        self.assertNotIn("C", people[val])
        self.assertEqual(set(train) | set(val), set(outer))

    def test_within_subject_validation_holds_out_whole_trial(self):
        people = np.repeat("A", 24)
        trials = np.repeat([f"walk{i}" for i in range(12)], 2)
        outer = np.arange(20)
        train, val = inner_split(outer, people, trials, "within-subject")
        self.assertFalse(set(trials[train]) & set(trials[val]))
        self.assertFalse(set(train) & set(val))
        self.assertEqual(set(train) | set(val), set(outer))

    def test_missing_validation_classes_are_not_silently_accepted(self):
        people = np.repeat("A", 10)
        trials = np.repeat([f"walk{i}" for i in range(5)], 2)
        y = np.repeat([0, 1, 0, 1, 0], 2)
        # Each five-fold validation chunk has only one whole trial and one class.
        with self.assertRaises(ValueError):
            inner_split(np.arange(10), people, trials, "within-subject", y)

    def test_residual_network_input_shapes(self):
        self.assertEqual(ResidualCycle(6)(torch.zeros(2, 100, 8)).shape, (2, 6))
        for n in (20, 30, 40):
            self.assertEqual(ResidualEndpoint(7)(torch.zeros(2, n, 8)).shape, (2, 7))

    def test_residual_endpoint_cannot_see_after_the_endpoint(self):
        from study1.deep.run_deep import TrailingWindows
        np.random.seed(7)
        stream = np.random.randn(90, 8).astype(np.float32)
        windows = TrailingWindows(stream, np.array([45]), 40)
        net = ResidualEndpoint(7).eval()
        a = net(torch.from_numpy(windows[np.array([0])])).detach()
        stream[46:] = 10000
        b = net(torch.from_numpy(windows[np.array([0])])).detach()
        torch.testing.assert_close(a, b)


if __name__ == "__main__":
    unittest.main()
