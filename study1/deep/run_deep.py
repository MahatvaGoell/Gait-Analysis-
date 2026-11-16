"""M3: fixed-epoch CNN and causal TCN experiments on provisional FMG labels."""
from __future__ import annotations

import argparse
import csv
import pickle
from time import perf_counter

import numpy as np
import torch
from torch import nn
from threadpoolctl import threadpool_limits

from common.evaluate import confusion, loso_splits, scores, within_subject_splits
from common.labels import CLASSES, cycle_windows, directions
from study1.cycle.run_cycle import MODELS, features, resample
from study1.deep.models import CausalTCN, CycleCNN
from study1.realtime.run_realtime import LABELS, RESULTS, ROOT, build, calibration_trials, delays, false_switches

SEEDS = (11, 29, 47)
CNN_EPOCHS = 15
TCN_EPOCHS = 8
TCN_TRAIN_STRIDE = 24  # Train every 240 ms; evaluate every measured 20 ms endpoint.
TRAIN_BATCH = 512
EVAL_BATCH = 2048
EVENTS = ("GI", "transition", "GT")
DIRECTIONS = {"short_to_long", "long_to_short"}
EVENT_FIELDS = ("false_switches_per_trial_median", "transition_window_precision_pct") + tuple(
    f"{event}_{measure}" for event in EVENTS for measure in ("detected_pct", "delay_median_ms")
)


def cycle_data(graphs, dirs):
    """Use shared cycle boundaries/resampling and the measured pre-rise baseline."""
    cal = calibration_trials(graphs, dirs)
    curves, labels, people, trials, durations = [], [], [], [], []
    for g in graphs:
        key = (g["subject"], g["record"], g["trial"])
        if key in cal or dirs[key] not in DIRECTIONS:
            continue
        rise = g["rise"]
        x, estimated = g["fmg"], g["estimated"]
        start = max(0, rise - 50)
        if rise <= start or estimated[start:rise].any() or not np.isfinite(x[start:rise]).all():
            continue
        baseline = g["baseline"]
        for label, a, b, _ in cycle_windows(g, dirs[key]):
            segment = x[a:b + 1]
            if len(segment) < 2 or estimated[a:b + 1].any() or not np.isfinite(segment).all():
                continue
            curves.append(resample(segment - baseline))
            labels.append(CLASSES.index(label))
            people.append(g["subject"])
            trials.append("/".join(map(str, key)))
            durations.append((b - a) / 100.0)
    return np.asarray(curves), np.array(labels), np.array(people), np.array(trials), np.array(durations)


class TrailingWindows:
    """Index raw windows on demand; endpoint m includes m and no later sample."""

    def __init__(self, stream, ends, length):
        self.stream = stream
        self.ends = ends
        self.offsets = np.arange(1 - length, 1)

    def __getitem__(self, items):
        return self.stream[self.ends[items, None] + self.offsets]


def realtime_data(graphs, dirs):
    data = build(graphs, dirs, 40, include_features=False)
    channel_streams = [g["fmg"] for g in graphs]
    starts = np.r_[0, np.cumsum([len(x) for x in channel_streams])]
    ends = np.concatenate([starts[d["graph"]] + d["t"] for d in data])
    counts = [len(d["t"]) for d in data]
    subjects = np.repeat([d["subject"] for d in data], counts)
    trials = np.repeat(["/".join(map(str, d["trial_key"])) for d in data], counts)
    y = np.concatenate([np.array([LABELS.index(label) for label in d["y"]]) for d in data])
    mask = np.concatenate([(d["t"] - d["t"][0]) % TCN_TRAIN_STRIDE == 0 for d in data])
    return data, np.concatenate(channel_streams), ends, y, subjects, trials, mask


def normalize_training(x):
    mean = x.mean(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd = x.std(axis=(0, 1), dtype=np.float64).astype(np.float32)
    sd[sd < 1e-6] = 1
    return mean, sd


def class_weights(y, classes):
    count = np.bincount(y, minlength=classes)
    if np.any(count == 0):
        raise ValueError(f"Training fold is missing a class: {count}")
    weights = np.sqrt(1.0 / count)
    return (weights / np.average(weights, weights=count)).astype(np.float32)


def fit(factory, n_classes, train_x, train_y, seed, epochs):
    torch.manual_seed(seed)
    model = factory(n_classes)
    opt = torch.optim.AdamW(model.parameters(), lr=0.002, weight_decay=0.0001)
    loss = nn.CrossEntropyLoss(weight=torch.from_numpy(class_weights(train_y, n_classes)))
    xt = torch.from_numpy(train_x)
    yt = torch.from_numpy(train_y.astype(np.int64, copy=False))
    model.train()
    for _ in range(epochs):
        for batch in torch.randperm(len(yt)).split(TRAIN_BATCH):
            opt.zero_grad(set_to_none=True)
            error = loss(model(xt[batch]), yt[batch])
            error.backward()
            opt.step()
    return model.eval()


def train_predictions(inputs, y, folds, allowed, factory, n_classes, epochs):
    preds = {s: np.full(len(y), -1, dtype=int) for s in SEEDS}
    for name, train, test in folds:
        if len(test) == 0:
            continue
        started = perf_counter()
        train = train[allowed[train]]
        train_x = inputs[train].astype(np.float32, copy=False)
        mean, sd = normalize_training(train_x)
        train_x = (train_x - mean) / sd
        for seed in SEEDS:
            if np.any(preds[seed][test] != -1):
                raise ValueError(f"Overlapping held-out folds: {name}")
            model = fit(factory, n_classes, train_x, y[train], seed, epochs)
            with torch.inference_mode():
                for p in range(0, len(test), EVAL_BATCH):
                    batch = test[p:p + EVAL_BATCH]
                    x = (inputs[batch].astype(np.float32, copy=False) - mean) / sd
                    preds[seed][batch] = model(torch.from_numpy(x)).argmax(1).numpy()
        print(f"  completed {name} ({len(train)} train, {len(test)} test) in {perf_counter() - started:.1f}s",
              flush=True)
    if any((p < 0).any() for p in preds.values()):
        raise ValueError("A sample did not receive a held-out prediction")
    return preds


def event_metrics(pred, y, data):
    by_event = {e: [] for e in EVENTS}
    switches = []
    decoded = np.asarray(LABELS)[pred]
    start = 0
    for d in data:
        stop = start + len(d["t"])
        for event, value in delays(decoded[start:stop], d["t"], d).items():
            by_event[event].append(value)
        switches.append(false_switches(pred[start:stop], y[start:stop], d["t"]))
        start = stop
    out = {"false_switches_per_trial_median": float(np.median(switches))}
    for event, values in by_event.items():
        ok = np.asarray(values)[np.isfinite(values)]
        out[f"{event}_detected_pct"] = 100 * len(ok) / len(data)
        out[f"{event}_delay_median_ms"] = float(np.median(ok)) * 1000 if len(ok) else None
    return out


def summarize(config, y, preds, people, labels, data=None):
    indices = list(range(len(labels)))
    masks = {s: people == s for s in sorted(set(people))}
    subj_rows, seed_rows, cm_rows = [], [], []
    for seed, pred in preds.items():
        base = {**config, "seed": seed}
        rows = []
        for subject, mask in masks.items():
            vals = scores(y[mask], pred[mask], indices)
            rows.append({**base, "subject": subject, "scored_windows": int(mask.sum()),
                         **{k: float(vals[k] * 100) for k in ("balanced_accuracy", "macro_f1")},
                         **{f"recall_{label}": float(vals[f"recall_{i}"] * 100)
                            for i, label in enumerate(labels)}})
        subj_rows.extend(rows)
        row = dict(base)
        for key in ("balanced_accuracy", "macro_f1"):
            vals = [r[key] for r in rows]
            row[f"{key}_mean"] = float(np.mean(vals))
            row[f"{key}_sd"] = float(np.std(vals))
        matrix = confusion(y, pred, indices)
        cm_rows.extend({**base, "true_class": label, **dict(zip(labels, matrix[i]))}
                       for i, label in enumerate(labels))
        if data is not None:
            row.update(event_metrics(pred, y, data))
            forward, reverse = [labels.index(c) for c in sorted(DIRECTIONS)]
            total = matrix[:, [forward, reverse]].sum()
            row["transition_window_precision_pct"] = (
                100 * (matrix[forward, forward] + matrix[reverse, reverse]) / total if total else None
            )
        seed_rows.append(row)

    row = {**config, "seeds": len(preds), "scored_subjects": len(masks), "scored_windows": len(y),
           "scored_limb_trials": len(data) if data is not None else ""}
    for key in ("balanced_accuracy", "macro_f1"):
        values = [r[f"{key}_mean"] for r in seed_rows]
        person_means = [np.mean([r[key] for r in subj_rows if r["subject"] == s]) for s in masks]
        row[f"{key}_mean"] = round(float(np.mean(values)), 2)
        row[f"{key}_sd"] = round(float(np.std(person_means)), 2)
        row[f"{key}_seed_sd"] = round(float(np.std(values)), 2) if len(values) > 1 else ""
    pooled = scores(np.tile(y, len(preds)), np.concatenate(list(preds.values())), indices)
    row.update({f"recall_{label}": round(float(pooled[f"recall_{i}"] * 100), 2)
                for i, label in enumerate(labels)})
    if data is not None:
        for key in EVENT_FIELDS:
            vals = [r[key] for r in seed_rows if r[key] is not None]
            row[key] = round(float(np.mean(vals)), 2) if vals else ""
    print(f"{config}: BA {row['balanced_accuracy_mean']} +/- {row['balanced_accuracy_sd']}, "
          f"macro-F1 {row['macro_f1_mean']} +/- {row['macro_f1_sd']}", flush=True)
    return row, seed_rows, subj_rows, cm_rows


def write_csv(path, rows):
    keys = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=keys, lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def save(track, outputs):
    prefix = RESULTS / f"deep_{track}"
    for name, idx in (("summary", 0), ("seeds", 1), ("per_subject", 2), ("confusion", 3)):
        rows = [out[idx] for out in outputs] if idx == 0 else [r for out in outputs for r in out[idx]]
        write_csv(prefix.with_name(f"{prefix.name}_{name}.csv"), rows)


def run_cycle(graphs, dirs):
    curves, y, people, trials, duration = cycle_data(graphs, dirs)
    X = np.asarray([features(c, True) for c in curves])
    outputs = []
    print(f"CNN/SVM matched cohort: {len(y)} cycles", flush=True)
    for protocol, folds in (("LOSO", list(loso_splits(people))),
                            ("within-subject", list(within_subject_splits(people, trials)))):
        baseline = np.column_stack((X, duration)) if protocol == "LOSO" else X
        svm = np.full(len(y), -1, dtype=int)
        for _, train, test in folds:
            if len(test):
                model = MODELS["SVM"]()
                model.fit(baseline[train], y[train])
                svm[test] = model.predict(baseline[test])
        if (svm < 0).any():
            raise ValueError("Missing SVM out-of-fold predictions")
        config = {"track": "cycle", "window_ms": "", "protocol": protocol, "epochs": ""}
        outputs.append(summarize({**config, "model": "SVM_matched"}, y, {0: svm}, people, CLASSES))
        pred = train_predictions(curves, y, folds, np.ones(len(y), bool), CycleCNN, len(CLASSES), CNN_EPOCHS)
        outputs.append(summarize({**config, "model": "CNN", "epochs": CNN_EPOCHS}, y, pred, people, CLASSES))
    save("cycle", outputs)


def run_tcn(graphs, dirs):
    data, stream, ends, y, people, trials, mask = realtime_data(graphs, dirs)
    print(f"Matched TCN/M2 cohort: {len(y)} windows, {len(data)} limb trials", flush=True)
    outputs = []
    for length in (40, 30, 20):
        protocols = {"LOSO": list(loso_splits(people))}
        if length == 40:
            protocols["within-subject"] = list(within_subject_splits(people, trials))
        for protocol, folds in protocols.items():
            print(f"TCN {length * 10} ms {protocol}", flush=True)
            pred = train_predictions(TrailingWindows(stream, ends, length), y, folds, mask,
                                     CausalTCN, len(LABELS), TCN_EPOCHS)
            config = {"track": "realtime", "model": "TCN", "window_ms": length * 10,
                      "protocol": protocol, "epochs": TCN_EPOCHS}
            outputs.append(summarize(config, y, pred, people, LABELS, data))
        save("tcn", outputs)


def combine():
    rows = []
    for track in ("cycle", "tcn"):
        with (RESULTS / f"deep_{track}_summary.csv").open(encoding="utf-8", newline="") as f:
            rows.extend(csv.DictReader(f))
    expected = {(model, "", protocol) for model in ("CNN", "SVM_matched")
                for protocol in ("LOSO", "within-subject")} | {
        ("TCN", length, "LOSO") for length in ("200", "300", "400")
    } | {("TCN", "400", "within-subject")}
    found = {(r["model"], r["window_ms"], r["protocol"]) for r in rows}
    if found != expected or len(rows) != len(expected):
        raise ValueError(f"Deep experiments incomplete: missing {sorted(expected - found)}")
    write_csv(RESULTS / "deep_summary.csv", rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("cycle", "tcn", "combine"), required=True)
    parser.add_argument("--threads", default=4, type=int)
    args = parser.parse_args()
    if args.track == "combine":
        combine()
        return
    if args.threads < 1:
        parser.error("--threads must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with (ROOT / "datasets" / "healthy_graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    dirs, _ = directions(graphs)
    RESULTS.mkdir(exist_ok=True)
    with threadpool_limits(limits=args.threads):
        (run_cycle if args.track == "cycle" else run_tcn)(graphs, dirs)


if __name__ == "__main__":
    main()
