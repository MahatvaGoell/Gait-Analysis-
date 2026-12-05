"""Training-only tuning: one inner held-out subject/trial fold, then outer refits."""
from __future__ import annotations

import argparse
from collections import Counter
import csv
from dataclasses import asdict, dataclass
import hashlib
import pickle
from time import perf_counter

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from threadpoolctl import threadpool_limits

from common.evaluate import loso_splits, scores, within_subject_splits
from common.labels import CLASSES, directions
from study1.deep.models import CycleCNN, CausalTCN
from study1.deep.run_deep import (SEEDS, RESULTS, ROOT, EVAL_BATCH, TCN_TRAIN_STRIDE,
                                 TrailingWindows, cycle_data, realtime_data,
                                 normalize_training, summarize, write_csv)
from study1.realtime.run_realtime import LABELS

MAX_EPOCHS = 35
PATIENCE = 8
MIN_EPOCHS = 12
BATCH_SIZE = 128


class ResidualCycle(nn.Module):
    def __init__(self, classes):
        super().__init__()
        self.input = nn.Conv1d(8, 24, 5, padding=2)
        self.block = nn.Sequential(nn.Conv1d(24, 24, 5, padding=2), nn.GELU(),
                                   nn.Conv1d(24, 24, 3, padding=1))
        self.pool = nn.AdaptiveAvgPool1d(4)
        self.head = nn.Sequential(nn.Linear(96, 48), nn.GELU(), nn.Dropout(.1), nn.Linear(48, classes))

    def forward(self, x):
        x = F.gelu(self.input(x.transpose(1, 2)))
        x = F.gelu(x + self.block(x))
        return self.head(self.pool(x).flatten(1))


class ResidualEndpoint(nn.Module):
    """Causal two-tap dilations with a linear skip path from the newer half."""
    receptive_field = 64

    def __init__(self, classes):
        super().__init__()
        self.input = nn.Linear(8, 24)
        self.blocks = nn.ModuleList(nn.Linear(48, 24) for _ in range(6))
        self.head = nn.Sequential(nn.Linear(24, 24), nn.GELU(), nn.Linear(24, classes))

    def forward(self, x):
        if not 1 <= x.shape[1] <= 64:
            raise ValueError("Expected at most 64 past samples")
        x = F.pad(x, (0, 0, 64 - x.shape[1], 0))
        x = self.input(x)
        for block in self.blocks:
            half = x.shape[1] // 2
            x = F.gelu(x[:, half:] + block(torch.cat((x[:, :half], x[:, half:]), dim=-1)))
        return self.head(x[:, 0])


@dataclass(frozen=True)
class Candidate:
    name: str
    residual: bool
    weight_power: float
    lr: float


CANDIDATES = (
    Candidate("original_balanced", False, 1.0, .002),
    Candidate("residual_balanced", True, 1.0, .001),
    Candidate("residual_sqrt", True, .5, .002),
)


def factory(track, candidate, classes):
    if track == "cycle":
        return (ResidualCycle if candidate.residual else CycleCNN)(classes)
    return (ResidualEndpoint if candidate.residual else CausalTCN)(classes)


def inner_split(outer_train, people, trials, protocol, y=None):
    """Use only shared splitters; no outer test labels enter model selection."""
    if protocol == "LOSO":
        folds = loso_splits(people[outer_train])
    else:
        folds = within_subject_splits(people[outer_train], trials[outer_train])
    for _, train, val in folds:
        a, b = outer_train[train], outer_train[val]
        if y is None or (set(y[a]) == set(y[b]) == set(y[outer_train])):
            return a, b
    raise ValueError("No shared inner split contains all outer-training classes")


def index_hash(indices):
    return hashlib.sha256(np.asarray(indices, dtype=np.int64).tobytes()).hexdigest()


def predict(model, inputs, indices, mean, sd):
    pieces = []
    model.eval()
    with torch.inference_mode():
        for start in range(0, len(indices), EVAL_BATCH):
            batch = indices[start:start + EVAL_BATCH]
            x = (inputs[batch].astype(np.float32) - mean) / sd
            pieces.append(model(torch.from_numpy(x)).argmax(1).numpy())
    return np.concatenate(pieces)


def train(track, candidate, classes, x, y, seed, *, epochs, validation=None, batch_size=BATCH_SIZE):
    torch.manual_seed(seed)
    model = factory(track, candidate, classes)
    count = np.bincount(y, minlength=classes)
    if not count.all():
        raise ValueError(f"Missing training class: {count}")
    weight = count.astype(float) ** -candidate.weight_power
    weight /= np.average(weight, weights=count)
    loss_fn = nn.CrossEntropyLoss(weight=torch.tensor(weight, dtype=torch.float32))
    optimizer = torch.optim.AdamW(model.parameters(), lr=candidate.lr, weight_decay=1e-4)
    xt, yt = torch.from_numpy(x), torch.from_numpy(y.astype(np.int64))
    history, best, best_epoch, waiting = [], -np.inf, 0, 0
    for epoch in range(1, epochs + 1):
        model.train()
        total, updates = 0.0, 0
        for batch in torch.randperm(len(y)).split(batch_size):
            optimizer.zero_grad(set_to_none=True)
            loss = loss_fn(model(xt[batch]), yt[batch])
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5)
            optimizer.step()
            total += float(loss.detach()) * len(batch)
            updates += 1
        if validation is None:
            continue
        vx, vy = validation
        model.eval()
        with torch.inference_mode():
            pred = np.concatenate([model(vx[i:i + EVAL_BATCH]).argmax(1).numpy()
                                   for i in range(0, len(vy), EVAL_BATCH)])
        metric = scores(vy, pred, np.arange(classes))
        record = {"epoch": epoch, "train_loss": total / len(y), "updates": updates,
                  "validation_macro_f1": float(metric["macro_f1"]),
                  "validation_balanced_accuracy": float(metric["balanced_accuracy"]),
                  "validation_transition_recall": float(np.mean(
                      [metric[f"recall_{k}"] for k in ((3, 4) if classes == 6 else (4, 5))]))}
        history.append(record)
        current = metric["macro_f1"]
        if current > best + 1e-5:
            best, best_epoch, waiting = current, epoch, 0
        else:
            waiting += 1
        if epoch >= MIN_EPOCHS and waiting >= PATIENCE:
            break
    return model.eval(), history, best_epoch


def run(track, protocol, batch_size=BATCH_SIZE, subject=None):
    with (ROOT / "datasets/healthy_graphs.pkl").open("rb") as f:
        graphs = pickle.load(f)
    dirs, _ = directions(graphs)
    data = None
    if track == "cycle":
        inputs, y, people, trials, _ = cycle_data(graphs, dirs)
        allowed = np.ones(len(y), bool)
        labels = CLASSES
    else:
        data, stream, ends, y, people, trials, allowed = realtime_data(graphs, dirs)
        inputs = TrailingWindows(stream, ends, 40)
        labels = LABELS
    splits = list(loso_splits(people) if protocol == "LOSO" else within_subject_splits(people, trials))
    if subject is not None:
        if protocol != "within-subject" or subject not in set(people):
            raise ValueError("Subject shards apply only to existing within-subject participants")
        splits = [fold for fold in splits if str(fold[0]).split("#")[0] == subject]
    print(f"{track} {protocol}: {len(y)} samples; {dict(Counter(y))}", flush=True)
    out = {seed: np.full(len(y), -1, dtype=int) for seed in SEEDS}
    tuning, history, choices = [], [], []
    for name, outer_train, test in splits:
        if not len(test):
            continue
        started = perf_counter()
        inner_train, val = inner_split(outer_train, people, trials, protocol, y)
        assert not np.intersect1d(inner_train, test).size and not np.intersect1d(val, test).size
        assert not np.intersect1d(inner_train, val).size
        inner_train = inner_train[allowed[inner_train]]
        # Validation uses the same deterministic stride for efficiency, with no test involvement.
        val = val[allowed[val]]
        if not len(val):
            raise ValueError(f"No inner validation examples for {name}")
        x = inputs[inner_train].astype(np.float32)
        mean, sd = normalize_training(x)
        x = (x - mean) / sd
        vx = torch.from_numpy((inputs[val].astype(np.float32) - mean) / sd)
        logs = []
        for candidate in CANDIDATES:
            _, trace, best_epoch = train(track, candidate, len(labels), x, y[inner_train], 11,
                                        epochs=MAX_EPOCHS, validation=(vx, y[val]), batch_size=batch_size)
            best = trace[best_epoch - 1]
            row = {"fold": name, **asdict(candidate), "best_epoch": best_epoch, **best}
            tuning.append(row)
            history.extend({"fold": name, "candidate": candidate.name, **r} for r in trace)
            logs.append((best["validation_macro_f1"], candidate, best_epoch))
        # Tie-break is stable candidate order; the test set is still untouched.
        _, chosen, epochs = max(logs, key=lambda item: item[0])
        refit = outer_train[allowed[outer_train]]
        x = inputs[refit].astype(np.float32)
        mean, sd = normalize_training(x)
        x = (x - mean) / sd
        choices.append({"fold": name, "candidate": chosen.name, "epochs": epochs, "batch_size": batch_size,
                        "inner_train_samples": len(inner_train), "inner_validation_samples": len(val),
                        "refit_samples": len(refit), "test_samples": len(test),
                        "validation_subjects": " ".join(sorted(set(people[val]))),
                        "outer_test_subjects": " ".join(sorted(set(people[test]))),
                        "inner_train_hash": index_hash(inner_train), "validation_hash": index_hash(val),
                        "test_hash": index_hash(test), "refit_hash": index_hash(refit)})
        for seed in SEEDS:
            model, _, _ = train(track, chosen, len(labels), x, y[refit], seed,
                                epochs=epochs, batch_size=batch_size)
            assert (out[seed][test] < 0).all()
            out[seed][test] = predict(model, inputs, test, mean, sd)
        print(f"  {name}: chose {chosen.name}, {epochs} epochs ({perf_counter() - started:.1f}s)", flush=True)
        prefix = f"deep_tuned_{track}_{protocol.replace('-', '_').lower()}"
        if subject is not None:
            prefix += f"_part_{subject}"
        # Checkpoint only selection records; never report partial out-of-fold results as final.
        for suffix, records in (("tuning", tuning), ("history", history), ("choices", choices)):
            write_csv(RESULTS / f"{prefix}_{suffix}.csv", records)
    if subject is not None:
        mask = people == subject
        assert all((p[mask] >= 0).all() and (p[~mask] == -1).all() for p in out.values())
        cache = ROOT / "datasets" / "deep_tuning_cache"
        cache.mkdir(exist_ok=True)
        np.savez_compressed(cache / f"{track}_{subject}.npz",
                            **{f"p{seed}": p[mask] for seed, p in out.items()},
                            y=y[mask], signature=experiment_signature())
        return
    assert all((p >= 0).all() for p in out.values())
    config = {"track": track, "model": "CNN_tuned" if track == "cycle" else "TCN_tuned",
              "window_ms": "" if track == "cycle" else 400, "protocol": protocol,
              "epochs": "inner_validation_selected", "batch_size": batch_size}
    result = summarize(config, y, out, people, labels, data)
    for suffix, rows in (("summary", [result[0]]), ("seeds", result[1]),
                         ("per_subject", result[2]), ("confusion", result[3])):
        write_csv(RESULTS / f"{prefix}_{suffix}.csv", rows)


def experiment_signature():
    digest = hashlib.sha256()
    for path in (ROOT / "study1/deep/tune_transitions.py", ROOT / "study1/deep/models.py",
                 ROOT / "common/labels.py", ROOT / "common/evaluate.py",
                 ROOT / "datasets/healthy_graphs.pkl"):
        digest.update(path.read_bytes())
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", choices=("cycle", "tcn"), required=True)
    parser.add_argument("--protocol", choices=("LOSO", "within-subject"), default="LOSO")
    parser.add_argument("--threads", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=BATCH_SIZE)
    args = parser.parse_args()
    if args.threads < 1 or args.batch_size < 1:
        parser.error("Threads and batch size must be positive")
    torch.set_num_threads(args.threads)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with threadpool_limits(limits=args.threads):
        run(args.track, args.protocol, args.batch_size)


if __name__ == "__main__":
    main()
