import unittest

import numpy as np
import torch
from torch.nn import functional as F

from study1.deep.models import CausalTCN, CycleCNN
from study1.deep.run_deep import TrailingWindows, class_weights, cycle_data, normalize_training


class DeepTests(unittest.TestCase):
    def test_heads_accept_expected_inputs(self):
        self.assertEqual(CycleCNN(6)(torch.zeros(2, 100, 8)).shape, (2, 6))
        tcn = CausalTCN(7)
        for length in (20, 30, 40):
            self.assertEqual(tcn(torch.zeros(2, length, 8)).shape, (2, 7))

    def test_compact_tcn_matches_dilated_convolution(self):
        torch.manual_seed(7)
        tcn = CausalTCN(7).eval()
        x = torch.randn(2, 40, 8)
        conventional = F.pad(x.transpose(1, 2), (24, 0))
        for i, layer in enumerate(tcn.layers):
            older, newer = layer.weight.chunk(2, dim=1)
            kernel = torch.stack((older, newer), dim=2)
            conventional = F.relu(F.conv1d(conventional, kernel, layer.bias, dilation=32 >> i))
        torch.testing.assert_close(tcn(x), tcn.readout(conventional[..., 0]))

    def test_window_ends_at_time_t_and_does_not_change_with_later_samples(self):
        stream = np.arange(640).reshape(80, 8).astype(np.float32)
        ends = np.array([45, 60])
        indices = np.array([0, 1])
        windows = TrailingWindows(stream, ends, 40)
        original = windows[indices].copy()
        np.testing.assert_array_equal(original[:, -1], stream[ends])
        stream[61:] = -1
        np.testing.assert_array_equal(windows[indices], original)

    def test_normalization_and_weights(self):
        x = np.stack((np.zeros((2, 8)), np.ones((2, 8)))).astype(np.float32)
        mean, sd = normalize_training(x)
        np.testing.assert_allclose(mean, 0.5)
        np.testing.assert_allclose(sd, 0.5)
        counts = np.array([4, 1])
        weights = class_weights(np.repeat([0, 1], counts), 2)
        self.assertGreater(weights[1], weights[0])
        self.assertAlmostEqual(np.average(weights, weights=counts), 1.0)

    def test_cycle_excludes_calibration_and_uses_shared_cycle_boundaries(self):
        graphs = []
        for i in range(1, 4):
            x = np.ones((400, 8), np.float32)
            graphs.append(dict(subject="S", record=f"walk_{i}", trial=1,
                               fmg=x, estimated=np.zeros_like(x, bool), baseline=np.ones(8),
                               rise=100, valleys=[112 + 12 * k for k in range(12)], rest=260, n=400))
        dirs = {("S", f"walk_{i}", 1): "short_to_long" for i in range(1, 4)}
        curves, labels, _, trials, _ = cycle_data(graphs, dirs)
        self.assertEqual(curves.shape, (12, 100, 8))
        self.assertEqual(set(labels), {0, 1, 2, 3, 5})
        self.assertEqual(set(trials), {"S/walk_3/1"})
        np.testing.assert_array_equal(curves, 0)
        graphs[-1]["estimated"][95, 0] = True
        self.assertEqual(len(cycle_data(graphs, dirs)[0]), 0)


if __name__ == "__main__":
    unittest.main()
