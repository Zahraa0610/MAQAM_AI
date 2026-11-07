"""Read-only frozen data loading, reproducible training and validation for NB06.

No preprocessing entrypoint is called. No test example or test task is evaluated.
Only models/lstm_v1 is written by the notebook.
"""

from collections import Counter, defaultdict
from dataclasses import asdict, dataclass
import hashlib
import json
import math
import os
from pathlib import Path
import random
import time

import numpy as np
import torch
from torch import nn
from torch.utils.data import Dataset, DataLoader

from src import ngram as N
from src import taqasim as T
from src import taqasim_preprocessing as P
from src.lstm_model import MaqamLSTM, ModelConfig, load_checkpoint, save_checkpoint, generate


def seed_everything(seed=42, threads=4):
    os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(threads)
    torch.use_deterministic_algorithms(True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def snapshot_inputs(root):
    """Byte fingerprints used to prove input files and the baseline were not changed."""
    root = Path(root)
    paths = [p for directory in ("configs", "data/raw", "data/processed", "models/ngram_v1")
             for p in (root / directory).rglob("*") if p.is_file()]
    paths += list((root / "notebooks").glob("0[1-5]*.ipynb"))
    return {p.relative_to(root).as_posix(): T.sha256(p.read_bytes()) for p in sorted(paths)}


class FrozenExamples(Dataset):
    """Materialize *only* the exported causal contexts; retain provenance per row."""

    def __init__(self, performances, examples, vocab, split, authorized_ids):
        if split not in ("train", "validation"):
            raise ValueError("Only training or validation data are allowed in Notebook 06")
        self.split = split
        self.examples = examples
        self.authorized_ids = frozenset(authorized_ids)
        self.performances = {p["performance_id"]: p for p in performances}
        if len(self.performances) != len(performances) or set(self.performances) != set(authorized_ids):
            raise ValueError("Performance membership differs from authorized frozen IDs")
        if any(p["split"] != split for p in performances):
            raise ValueError("Non-training performance supplied to training" if split == "train"
                             else "Non-validation performance supplied to validation")
        if examples != list(P.iter_examples(performances, vocab)):
            raise ValueError("Examples differ from the frozen causal context/target references")
        self.contexts = torch.full((len(examples), P.MAX_CONTEXT), vocab[P.PAD], dtype=torch.long)
        self.lengths = torch.empty(len(examples), dtype=torch.long)
        self.targets = torch.empty(len(examples), dtype=torch.long)
        self.maqams = torch.empty(len(examples), dtype=torch.long)
        self.sequences = {pid: P.sequence_ids(p, vocab) for pid, p in self.performances.items()}
        for i, e in enumerate(examples):
            pid = e["performance_id"]
            if pid not in self.authorized_ids or e["split"] != split:
                raise ValueError("Example is not from the authorized split")
            sequence = self.sequences[pid]
            context = sequence[e["context_start"]:e["target_position"]]
            if not 1 <= len(context) <= 64 or e["target_id"] != sequence[e["target_position"]]:
                raise ValueError("Invalid causal context or target")
            if any(not 0 <= t < len(vocab) for t in context + [e["target_id"]]):
                raise ValueError("Token outside frozen vocabulary")
            self.contexts[i, :len(context)] = torch.tensor(context)
            self.lengths[i] = len(context)
            self.targets[i] = e["target_id"]
            self.maqams[i] = e["maqam_id"]

    def require_training(self):
        if (self.split != "train" or any(p["split"] != "train" for p in self.performances.values())
                or any(e["performance_id"] not in self.authorized_ids or e["split"] != "train"
                       for e in self.examples)):
            raise ValueError("Only authorized frozen training performances may be trained")

    def __len__(self):
        return len(self.examples)

    def __getitem__(self, i):
        return self.contexts[i], self.lengths[i], self.maqams[i], self.targets[i], i


def load_frozen_data(root):
    root = Path(root)
    output = root / P.OUTPUT_DIR
    manifest = json.loads((output / "artifact_manifest.json").read_text(encoding="utf-8"))
    # Hash files without evaluating held-out test targets.
    for name, expected in manifest.items():
        if T.sha256((output / name).read_bytes()) != expected:
            raise RuntimeError(f"Frozen export fingerprint mismatch: {name}")
    for name in (P.SPLIT_FREEZE, P.TASK_FREEZE):
        if (json.loads((root / P.CONFIG_DIR / name).read_text(encoding="utf-8")) !=
                json.loads((output / name).read_text(encoding="utf-8"))):
            raise RuntimeError(f"Tracked and exported frozen manifests differ: {name}")
    freeze = json.loads((output / P.SPLIT_FREEZE).read_text(encoding="utf-8"))
    vocabulary = json.loads((output / "vocabulary.json").read_text(encoding="utf-8"))
    vocab = vocabulary["token_to_id"]
    if len(vocab) != 374 or vocabulary["maqam_to_id"] != P.MAQAM_TO_ID:
        raise RuntimeError("Expected original 374-token vocabulary and maqam mapping")
    all_performances = [json.loads(line) for line in (output / "performances.jsonl").read_text(encoding="utf-8").splitlines()]
    if len({p["performance_id"] for p in all_performances}) != len(all_performances):
        raise RuntimeError("Duplicate performance IDs")
    for split in ("validation", "test"):
        expected = {p["performance_id"] for p in freeze[split]}
        actual = {p["performance_id"] for p in all_performances if p["split"] == split}
        if expected != actual:
            raise RuntimeError(f"Frozen {split} membership differs")
        lookup = {p["performance_id"]: p for p in all_performances}
        for record in freeze[split]:
            if any(lookup[record["performance_id"]][key] != value for key, value in record.items()):
                raise RuntimeError(f"Frozen {split} provenance differs")
    train = [p for p in all_performances if p["split"] == "train"]
    validation = [p for p in all_performances if p["split"] == "validation"]
    held_ids = {p["performance_id"] for s in ("validation", "test") for p in freeze[s]}
    if len(train) != freeze["train_count"] or len(train) != 139 or len(validation) != 20:
        raise RuntimeError("Frozen performance counts differ")
    if held_ids & {p["performance_id"] for p in train}:
        raise RuntimeError("Held-out performance in training")
    datasets = {}
    for split, performances, count in (("train", train, 90571), ("validation", validation, 11835)):
        examples = [json.loads(line) for line in (output / f"{split}_examples.jsonl").read_text(encoding="utf-8").splitlines()]
        if len(examples) != count:
            raise RuntimeError(f"Expected {count} {split} examples")
        datasets[split] = FrozenExamples(performances, examples, vocab, split,
                                         {p["performance_id"] for p in performances})
    tasks = [t for t in json.loads((output / P.TASK_FREEZE).read_text(encoding="utf-8"))["tasks"]
             if t["split"] == "validation"]
    for task in tasks:
        p = datasets["validation"].performances[task["performance_id"]]
        for label, start, end in [("prompt", task["prompt_start"], task["cut"])] + [
                (f"continuation_{n}", task["cut"], task[f"end_{n}"]) for n in (16, 32)]:
            if T.sha256(" ".join(p["tokens"][start:end]).encode()) != task[f"{label}_sha256"]:
                raise RuntimeError("Frozen validation task content differs")
    return {**datasets, "vocabulary": vocabulary, "tasks": tasks,
            "vocabulary_sha256": T.sha256((output / "vocabulary.json").read_bytes())}


def metric_summary(rows):
    loss = float(np.mean([r["nll"] for r in rows]))
    return {"targets": len(rows), "cross_entropy_bits": loss / math.log(2),
            "perplexity": math.exp(loss), "accuracy": float(np.mean([r["correct"] for r in rows])),
            "top5_accuracy": float(np.mean([r["top5"] for r in rows]))}


def grouped_metrics(rows):
    """Token weighting and equal-performance weighting, including each group."""
    selections = {"all": rows}
    for field in ("maqam", "dataset_group"):
        for value in sorted({r[field] for r in rows}):
            selections[f"{field}/{value}"] = [r for r in rows if r[field] == value]
    output = []
    for label, selected in selections.items():
        output.append({"group": label, "weighting": "token", **metric_summary(selected)})
        by_perf = defaultdict(list)
        for row in selected:
            by_perf[row["performance_id"]].append(row)
        summaries = [metric_summary(values) for values in by_perf.values()]
        macro = {k: float(np.mean([s[k] for s in summaries]))
                 for k in ("cross_entropy_bits", "accuracy", "top5_accuracy")}
        macro["perplexity"] = 2 ** macro["cross_entropy_bits"]
        output.append({"group": label, "weighting": "performance", "targets": len(selected),
                       "performances": len(by_perf), **macro})
    return output


def make_loader(dataset, batch_size, shuffle=False, seed=42):
    return DataLoader(dataset, batch_size=batch_size, shuffle=shuffle, num_workers=0,
                      generator=torch.Generator().manual_seed(seed))


@torch.inference_mode()
def evaluate(model, dataset, batch_size=256, return_rows=True):
    if dataset.split not in ("train", "validation"):
        raise ValueError("No test evaluation in Notebook 06")
    model.eval()
    device = next(model.parameters()).device
    rows, total, count = [], 0.0, 0
    for x, lengths, maqams, targets, indices in make_loader(dataset, batch_size):
        logits = model(x.to(device), lengths.to(device), maqams.to(device))
        losses = nn.functional.cross_entropy(logits, targets.to(device), reduction="none",
                                             ignore_index=model.config.pad_id)
        total += losses.sum().item()
        count += len(targets)
        if return_rows:
            top5 = torch.argsort(logits, descending=True, stable=True)[:, :5].cpu()
            for i, target, loss, predictions in zip(indices.tolist(), targets.tolist(), losses.tolist(), top5.tolist()):
                e = dataset.examples[i]
                p = dataset.performances[e["performance_id"]]
                rows.append({"performance_id": p["performance_id"], "maqam": p["maqam"],
                             "dataset_group": p["dataset_group"], "position": e["target_position"],
                             "nll": loss, "correct": target == predictions[0], "top5": target in predictions})
    return rows if return_rows else total / count


@dataclass
class TrainingConfig:
    seed: int = 42
    batch_size: int = 256
    learning_rate: float = 0.001
    weight_decay: float = 0.0001
    max_epochs: int = 16
    patience: int = 3
    min_delta: float = 0.001
    gradient_clip: float = 1.0
    threads: int = 4


def train_model(model, training, validation, output, config, vocabulary_sha256, resume=False):
    """Early stop on validation CE; reload the best checkpoint before returning."""
    training.require_training()
    if validation.split != "validation" or training.authorized_ids & validation.authorized_ids:
        raise ValueError("Validation must be disjoint from frozen training performances")
    seed_everything(config.seed, config.threads)
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.learning_rate, weight_decay=config.weight_decay)
    criterion = nn.CrossEntropyLoss(ignore_index=model.config.pad_id)
    device = next(model.parameters()).device
    loader = make_loader(training, config.batch_size, shuffle=True, seed=config.seed)
    best, stopping_best, stale, history = float("inf"), float("inf"), 0, []
    recovery = None
    if resume and (output / "training_state.pt").exists():
        state = torch.load(output / "training_state.pt", map_location=device, weights_only=True)
        if (state["vocabulary_sha256"] != vocabulary_sha256
                or state["training_ids"] != sorted(training.authorized_ids)
                or state["model_config"] != asdict(model.config)
                or state["training_config"] != asdict(config)):
            raise ValueError("Resume state does not match frozen inputs or training configuration")
        model.load_state_dict(state["model"])
        optimizer.load_state_dict(state["optimizer"])
        torch.set_rng_state(state["torch_rng"].cpu())
        if torch.cuda.is_available() and state["cuda_rng"]:
            torch.cuda.set_rng_state_all([rng.cpu() for rng in state["cuda_rng"]])
        loader.generator.set_state(state["loader_rng"].cpu())
        best, stopping_best, stale, history = state["best"], state["stopping_best"], state["stale"], state["history"]
        recovery = state["recovery"]
        print(f"Resumed complete optimizer/RNG state after epoch {len(history)}", flush=True)
    elif resume and (output / "best.pt").exists() and (output / "history.json").exists():
        # Recovery of the first interrupted run, made before epoch-state saving
        # existed. Preserve its actual history; never imply that Adam resumed.
        recovered, metadata = load_checkpoint(output / "best.pt", device, vocabulary_sha256)
        if metadata["training_ids"] != sorted(training.authorized_ids):
            raise ValueError("Recovery training membership differs")
        model.load_state_dict(recovered.state_dict())
        history = json.loads((output / "history.json").read_text(encoding="utf-8"))
        if metadata["epoch"] != len(history):
            raise ValueError("Weight-only recovery requires the last completed epoch to be the best")
        recovery = {"optimizer_reset_after_epoch": len(history),
                    "reason": "Initial Jupyter cell timed out; only best weights/history were available."}
        best = stopping_best = metadata["validation_nll"]
        # Keep a replayable copy of the recovery starting point.
        save_checkpoint(model, output / "recovery_start.pt", metadata)
        save_checkpoint(model, output / "best.pt", {**metadata, "recovery": recovery})
        (output / "recovery_history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        print(f"Weight-only recovery after epoch {len(history)}; Adam and random streams explicitly reset", flush=True)
    for epoch in range(len(history) + 1, config.max_epochs + 1):
        if stale >= config.patience:
            break
        start = time.perf_counter()
        model.train()
        total, seen = 0.0, 0
        for x, lengths, maqams, targets, _ in loader:
            optimizer.zero_grad(set_to_none=True)
            logits = model(x.to(device), lengths.to(device), maqams.to(device))
            loss = criterion(logits, targets.to(device))
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), config.gradient_clip)
            optimizer.step()
            total += loss.item() * len(targets)
            seen += len(targets)
        # Same dropout-free, full-window protocol for both curves.
        train_loss = evaluate(model, training, config.batch_size, return_rows=False)
        val_loss = evaluate(model, validation, config.batch_size, return_rows=False)
        row = {"epoch": epoch, "optimization_nll": total / seen, "train_nll": train_loss,
               "validation_nll": val_loss, "seconds": time.perf_counter() - start}
        history.append(row)
        print(f"Epoch {epoch:02d}: train={train_loss / math.log(2):.4f} bits, "
              f"validation={val_loss / math.log(2):.4f} bits, {row['seconds']:.1f}s", flush=True)
        if val_loss < best:
            best = val_loss
            save_checkpoint(model, output / "best.pt", {
                "epoch": epoch, "validation_nll": val_loss, "training_ids": sorted(training.authorized_ids),
                "vocabulary_sha256": vocabulary_sha256, "training_config": asdict(config),
                "recovery": recovery, "test_set_used": False})
        if val_loss < stopping_best - config.min_delta:
            stopping_best, stale = val_loss, 0
        else:
            stale += 1
        (output / "history.json").write_text(json.dumps(history, indent=2) + "\n", encoding="utf-8")
        torch.save({"model": model.state_dict(), "optimizer": optimizer.state_dict(),
                    "model_config": asdict(model.config), "training_config": asdict(config),
                    "training_ids": sorted(training.authorized_ids), "vocabulary_sha256": vocabulary_sha256,
                    "best": best, "stopping_best": stopping_best, "stale": stale, "history": history,
                    "recovery": recovery, "torch_rng": torch.get_rng_state(),
                    "cuda_rng": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else [],
                    "loader_rng": loader.generator.get_state()}, output / "training_state.pt")
        if stale >= config.patience:
            break
    best_model, metadata = load_checkpoint(output / "best.pt", device, vocabulary_sha256)
    return best_model, history, metadata


def verify_baseline(root, data):
    """Independently refit, and verify the existing baseline without writing it."""
    root = Path(root)
    vocab = data["vocabulary"]["token_to_id"]
    metadata = json.loads((root / N.MODEL_DIR / "metadata.json").read_text(encoding="utf-8"))
    if metadata["vocabulary_sha256"] != data["vocabulary_sha256"] or metadata["order"] != 4:
        raise RuntimeError("Baseline uses a different vocabulary or selected order")
    models, rows = {}, []
    for maqam in ("Bayati", "Rast"):
        train = [p for p in data["train"].performances.values() if p["maqam"] == maqam]
        val = [p for p in data["validation"].performances.values() if p["maqam"] == maqam]
        model = N.load(root / N.MODEL_DIR / f"{maqam.lower()}_order4.json.gz")
        refit = N.fit(train, 4, vocab, maqam)
        if model.training_ids != refit.training_ids or model.training_ids != metadata["training_performances"][maqam]:
            raise RuntimeError("Baseline training membership differs")
        saved_rows, refit_rows = N.evaluate(model, val, vocab), N.evaluate(refit, val, vocab)
        if saved_rows != refit_rows:
            raise RuntimeError("Baseline artifact differs from independent refit")
        measured = N.summarize(saved_rows)
        if any(not np.isclose(value, metadata["validation"][maqam][key]) for key, value in measured.items()):
            raise RuntimeError("Baseline metadata metrics differ from actual predictions")
        rows.extend(saved_rows)
        models[maqam] = model
    return models, rows


def continuation_statistics(prompt, continuation):
    """Descriptive, with large leap = >=12 semitones, including the prompt boundary."""
    def pitches(tokens):
        return [int(t.split(":")[1]) for t in tokens if t.startswith("N:") and not t.startswith("N:UNK")]
    prompt_pitches, output_pitches = pitches(prompt), pitches(continuation)
    path = prompt_pitches[-1:] + output_pitches
    leaps = [abs(b - a) for a, b in zip(path, path[1:])]
    stats = N.sequence_statistics(continuation)
    stats.update(pitch_range=max(output_pitches) - min(output_pitches) if output_pitches else 0,
                 large_leap_fraction=float(np.mean([v >= 12 for v in leaps])) if leaps else 0,
                 max_leap=max(leaps, default=0),
                 outside_prompt_register_fraction=float(np.mean([
                     p < min(prompt_pitches) or p > max(prompt_pitches) for p in output_pitches
                 ])) if prompt_pitches and output_pitches else 0,
                 rest_frequency=stats["rests"] / len(continuation) if continuation else 0,
                 break_frequency=stats["breaks"] / len(continuation) if continuation else 0)
    return stats


def generate_comparison(model, baselines, data, output):
    """Same frozen validation prompts, lengths, seeds and safeguards for both models."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)
    vocab = data["vocabulary"]["token_to_id"]
    id_to_token = {i: t for t, i in vocab.items()}
    rows, generations = [], []
    for length in (16, 32):
        for task in data["tasks"]:
            if task["split"] != "validation":
                raise ValueError("Only validation tasks can be generated in Notebook 06")
            p = data["validation"].performances[task["performance_id"]]
            prompt = p["token_ids"][task["prompt_start"]:task["cut"]]
            prompt_tokens = [id_to_token[t] for t in prompt]
            reference = p["tokens"][task["cut"]:task["cut"] + length]
            record = {"task_id": task["task_id"], "maqam": task["maqam"],
                      "dataset_group": task["dataset_group"], "length": length,
                      "seed": 42, "temperature": 1.0, "prompt": prompt_tokens, "reference": reference}
            stream = f"{task['task_id']}:{length}"
            for label in ("ngram", "lstm"):
                if label == "ngram":
                    g = N.generate(baselines[task["maqam"]], prompt, length, vocab,
                                   N.task_rng(42, stream), temperature=1.0)
                else:
                    g = generate(model, prompt, P.MAQAM_TO_ID[task["maqam"]], length, vocab,
                                 N.task_rng(42, stream), temperature=1.0)
                record[label] = [id_to_token[t] for t in g["ids"]]
                record[f"{label}_blocked_eos_probability"] = g["mean_masked_eos_probability"]
                if len(g["ids"]) != length:
                    raise RuntimeError("Fixed-length generation ended early")
            for label in ("reference", "ngram", "lstm"):
                stats = continuation_statistics(prompt_tokens, record[label])
                rows.append({"model": label, "length": length, "maqam": task["maqam"],
                             "dataset_group": task["dataset_group"], "task_id": task["task_id"], **stats})
            generations.append(record)
    (output / "validation_generations.json").write_text(json.dumps(generations, indent=2) + "\n", encoding="utf-8")
    (output / "diagnostics_per_task.json").write_text(json.dumps(rows, indent=2) + "\n", encoding="utf-8")
    summary = []
    scalars = ("pitch_range", "distinct_pitches", "large_leap_fraction", "max_leap",
               "repeated_4gram_share", "outside_prompt_register_fraction", "rest_frequency", "break_frequency")
    for length in (16, 32):
        reference = [r for r in rows if r["length"] == length and r["model"] == "reference"]
        ref_bins = sum((Counter(r["duration_bins"]) for r in reference), Counter())
        for label in ("reference", "ngram", "lstm"):
            selected = [r for r in rows if r["length"] == length and r["model"] == label]
            bins = sum((Counter(r["duration_bins"]) for r in selected), Counter())
            summary.append({"model": label, "length": length, "tasks": len(selected),
                            **{key: float(np.mean([r[key] for r in selected])) for key in scalars},
                            "duration_TVD_vs_reference": N.total_variation(bins, ref_bins),
                            "duration_bins": dict(bins)})
    (output / "diagnostics_summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    # One sample per maqam x dataset group x horizon, selected by frozen task order.
    chosen, seen = [], set()
    for record in generations:
        key = (record["maqam"], record["dataset_group"], record["length"])
        if key in seen:
            continue
        seen.add(key)
        name = record["task_id"].replace(":", "_") + f"_{record['length']}"
        for label in ("reference", "ngram", "lstm"):
            N.render_midi(record["prompt"] + record[label], record["maqam"],
                          data["vocabulary"]["duration_edges_s"], output / "samples" / f"{name}_{label}.mid",
                          cut=len(record["prompt"]))
        chosen.append(record)
    (output / "samples" / "sample_index.json").write_text(json.dumps(chosen, indent=2) + "\n", encoding="utf-8")
    return generations, summary, chosen
