"""Compare per-cycle FMG representations on the same provisional healthy LOSO folds."""

import csv
import hashlib
import pickle

import numpy as np
import torch
from torch import nn

from common.evaluate import loso_splits
from common.labels import CLASSES, directions
from study1.cycle.run_extra import COMPARTMENTS
from study1.deep.models import CycleCNN
from study1.deep.run_deep import CNN_EPOCHS, ROOT, RESULTS, cycle_data, save, summarize, train_predictions


class MultistreamCNN(nn.Module):
    """Encode the four thigh compartments separately, then combine their features."""

    def __init__(self, classes):
        super().__init__()
        self.groups = tuple(tuple(channels) for channels in COMPARTMENTS.values())
        self.streams = nn.ModuleList(
            nn.Sequential(
                nn.Conv1d(len(channels), 8, 7, stride=2, padding=3), nn.ReLU(),
                nn.Conv1d(8, 8, 5, stride=2, padding=2), nn.ReLU(),
                nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            )
            for channels in self.groups
        )
        self.readout = nn.Sequential(nn.Dropout(0.15), nn.Linear(32 * len(self.groups), classes))

    def forward(self, x):
        features = [stream(x[:, :, channels].transpose(1, 2))
                    for channels, stream in zip(self.groups, self.streams)]
        return self.readout(torch.cat(features, dim=1))


def log_spectra(curves):
    """Compute local spectra in resampled cycle coordinates, with no fitted parameters."""
    frames = np.lib.stride_tricks.sliding_window_view(curves, 20, axis=1)[:, ::5]
    spectrum = np.fft.rfft(frames * np.hanning(20), axis=-1)
    return np.log1p(np.abs(spectrum) ** 2).reshape(len(curves), frames.shape[1], -1).astype(np.float32)


class SpectralCNN(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.layers = nn.Sequential(
            nn.Conv1d(88, 16, 1), nn.ReLU(),
            nn.Conv1d(16, 24, 3, padding=1), nn.ReLU(),
            nn.AdaptiveAvgPool1d(4), nn.Flatten(),
            nn.Dropout(0.15), nn.Linear(96, classes),
        )

    def forward(self, x):
        return self.layers(x.transpose(1, 2))


def add_paired_intervals(outputs):
    """Resample held-out participants after averaging each participant across seeds."""
    subjects = sorted({row["subject"] for row in outputs[0][2]})
    draws = np.random.default_rng(11).integers(len(subjects), size=(10000, len(subjects)))
    for metric in ("balanced_accuracy", "macro_f1"):
        reference = None
        for summary, _, rows, _ in outputs:
            values = np.array([np.mean([r[metric] for r in rows if r["subject"] == s])
                               for s in subjects])
            if reference is None:
                reference = values
            delta = values - reference
            low, high = np.quantile(delta[draws].mean(axis=1), [0.025, 0.975])
            summary.update({
                f"{metric}_change_vs_raw_pp": round(float(delta.mean()), 2),
                f"{metric}_change_ci_low_pp": round(float(low), 2),
                f"{metric}_change_ci_high_pp": round(float(high), 2),
            })


def main():
    torch.set_num_threads(4)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    dataset = ROOT / "datasets" / "healthy_graphs.pkl"
    content = dataset.read_bytes()
    graphs = pickle.loads(content)
    dirs, _ = directions(graphs)
    curves, y, people, _, _ = cycle_data(graphs, dirs)
    folds = list(loso_splits(people))
    config = {"protocol": "LOSO", "population": "healthy", "epochs": CNN_EPOCHS,
              "dataset_sha256": hashlib.sha256(content).hexdigest(), "labels": "provisional"}
    outputs = []
    for name, inputs, model in (
        ("CNN_raw", curves, CycleCNN),
        ("CNN_multistream", curves, MultistreamCNN),
        ("CNN_time_frequency", log_spectra(curves), SpectralCNN),
    ):
        print(name, flush=True)
        preds = train_predictions(inputs, y, folds, np.ones(len(y), dtype=bool),
                                  model, len(CLASSES), CNN_EPOCHS)
        outputs.append(summarize({**config, "model": name}, y, preds, people, CLASSES))
    # Historical tuned rows are references; the paired intervals use the matched raw rerun.
    with (RESULTS / "deep_tuned_comparison.csv").open(encoding="utf-8", newline="") as handle:
        reference = next(row for row in csv.DictReader(handle)
                         if row["track"] == "cycle" and row["protocol"] == "LOSO"
                         and row["model"] == "CNN_tuned")
    add_paired_intervals(outputs)
    for summary, *_ in outputs:
        summary["historical_tuned_cnn_ba_pct"] = reference["balanced_accuracy_mean"]
        summary["historical_tuned_cnn_macro_f1_pct"] = reference["macro_f1_mean"]
    save("representations", outputs)


if __name__ == "__main__":
    main()
