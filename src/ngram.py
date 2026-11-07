"""Interpolated Kneser-Ney n-gram baseline for taqasim_v1 next-event prediction (Notebook 05).

The model reads the frozen Notebook 04 export; it never re-splits or re-tokenizes
data. Only performances whose frozen split is "train" can be used for fitting.
No test-set metric is computed here.
"""

from collections import Counter, defaultdict
import gzip
import json
import math
from pathlib import Path
import zlib

import mido
import numpy as np

from src import taqasim as T
from src import taqasim_preprocessing as P

ORDERS = (1, 2, 3, 4, 5, 6)
SEED = 42
TEMPERATURE = 1.0            # fixed before any generation: sample from the model's own distribution
MODEL_DIR = Path("models/ngram_v1")
SILENCE_TOKENS = (P.BREAK, "R:r1", "R:r2")
CHECKED_EXPORTS = ("performances.jsonl", "vocabulary.json", "train_examples.jsonl", "validation_examples.jsonl")


# ---------------------------------------------------------------- frozen data

def load_dataset(root):
    """Load the Notebook 04 export and check it against hashes and the tracked manifests."""
    root = Path(root)
    output = root / P.OUTPUT_DIR
    manifest = json.loads((output / "artifact_manifest.json").read_text(encoding="utf-8"))
    for name in CHECKED_EXPORTS:
        if T.sha256((output / name).read_bytes()) != manifest[name]:
            raise RuntimeError(f"{name} differs from artifact_manifest.json; re-run Notebook 04")
    with (output / "performances.jsonl").open(encoding="utf-8") as handle:
        performances = [json.loads(line) for line in handle]
    vocabulary = json.loads((output / "vocabulary.json").read_text(encoding="utf-8"))
    freeze = json.loads((root / P.CONFIG_DIR / P.SPLIT_FREEZE).read_text(encoding="utf-8"))
    tasks = json.loads((root / P.CONFIG_DIR / P.TASK_FREEZE).read_text(encoding="utf-8"))["tasks"]
    for split in ("validation", "test"):
        expected = {e["performance_id"] for e in freeze[split]}
        if expected != {p["performance_id"] for p in performances if p["split"] == split}:
            raise RuntimeError(f"Exported {split} membership differs from the tracked freeze")
    if sum(p["split"] == "train" for p in performances) != freeze["train_count"]:
        raise RuntimeError("Exported training count differs from the tracked freeze")
    by_id = {p["performance_id"]: p for p in performances}
    for task in tasks:
        tokens = by_id[task["performance_id"]]["tokens"]
        spans = [("prompt", task["prompt_start"], task["cut"])] + [
            (f"continuation_{n}", task["cut"], task[f"end_{n}"]) for n in P.CONTINUATION_EVENTS]
        for name, start, end in spans:
            if T.sha256(" ".join(tokens[start:end]).encode()) != task[f"{name}_sha256"]:
                raise RuntimeError(f"Task {task['task_id']} {name} no longer matches the exported tokens")
    return {"performances": performances, "vocabulary": vocabulary, "tasks": tasks, "freeze": freeze}


def target_sequence(performance, token_to_id):
    """Event IDs followed by <EOS>: exactly the targets of Notebook 04's next-event examples."""
    return list(performance["token_ids"]) + [token_to_id[P.EOS]]


# ---------------------------------------------------------------- model

def _discount(counts):
    """Ney's absolute discount D = n1 / (n1 + 2 n2) from count-of-counts.

    Falls back to 0.5 when n1 or n2 is zero (tiny data), where the formula would
    give D = 1 (discard all observed counts) or D = 0 (no smoothing).
    """
    frequency = Counter(counts)
    n1, n2 = frequency[1], frequency[2]
    return n1 / (n1 + 2 * n2) if n1 and n2 else 0.5


class NGramModel:
    """Interpolated Kneser-Ney model of order n over a fixed token vocabulary.

    P_k(w | h) = max(c_k(h, w) - D_k, 0) / c_k(h) + D_k * N1+(h .) / c_k(h) * P_{k-1}(w | h[1:])

    The highest order uses raw counts; lower orders use continuation counts
    (the number of distinct tokens seen before the k-gram), which estimate how
    readily a token follows *new* contexts. The recursion ends in a uniform
    distribution over the support (every token except <PAD> and <BOS>), so every
    supported token keeps a non-zero probability. A history never seen at level k
    contributes nothing at that level (pure backoff to level k-1). Each level's
    weights sum to one, so the result is a normalized distribution.
    """

    def __init__(self, order, vocab_size, pad_id, bos_id, levels, discounts, maqam, training_ids):
        self.order, self.vocab_size, self.pad_id, self.bos_id = order, vocab_size, pad_id, bos_id
        self.levels, self.discounts, self.maqam = levels, discounts, maqam
        self.training_ids = sorted(training_ids)
        self.base = np.full(vocab_size, 1.0)
        self.base[[pad_id, bos_id]] = 0.0
        self.base /= self.base.sum()

    def _history(self, history):
        """Last n-1 tokens; shorter histories are left-padded with <BOS> (start of performance)."""
        if self.order == 1:
            return ()
        history = tuple(history)[-(self.order - 1):]
        return (self.bos_id,) * (self.order - 1 - len(history)) + history

    def distribution(self, history):
        history = self._history(history)
        p = self.base
        for k in range(1, self.order + 1):
            entry = self.levels[k - 1].get(history[len(history) - (k - 1):] if k > 1 else ())
            if entry is None:
                continue
            ids, counts, total, types = entry
            d = self.discounts[k - 1]
            mixed = (d * types / total) * p
            mixed[ids] += np.maximum(counts - d, 0.0) / total
            p = mixed
        return p

    def longest_seen_history(self, history):
        """Length of the longest suffix of the history observed in training (0 to n-1)."""
        history = self._history(history)
        return max(k - 1 for k in range(1, self.order + 1)
                   if (history[len(history) - (k - 1):] if k > 1 else ()) in self.levels[k - 1])

    def top_count(self, history, token):
        """Raw training count c(h, w) at the full order: 0 means an unsmoothed model gives p = 0."""
        entry = self.levels[-1].get(self._history(history))
        if entry is None:
            return 0
        ids, counts, _, _ = entry
        match = np.nonzero(ids == token)[0]
        return int(counts[match[0]]) if len(match) else 0


def fit(performances, order, token_to_id, maqam=None, exclude=()):
    """Fit on frozen training performances of one maqam (or all, if maqam is None).

    Raises if any validation or test performance is passed in, so held-out data
    cannot reach the counts by mistake. `exclude` drops named training
    performances (used only for the documented sensitivity check).
    """
    leaked = sorted(p["performance_id"] for p in performances if p["split"] != "train")
    if leaked:
        raise ValueError(f"Only training performances may be fitted; got {leaked[:3]}")
    if order < 1:
        raise ValueError("Order must be at least 1")
    chosen = [p for p in performances if (maqam is None or p["maqam"] == maqam)
              and p["performance_id"] not in set(exclude)]
    if not chosen:
        raise ValueError("No training performances selected")
    bos = token_to_id[P.BOS]
    raw = defaultdict(Counter)
    preceding = [defaultdict(set) for _ in range(order)]
    for p in chosen:
        padded = [bos] * (order - 1) + target_sequence(p, token_to_id)
        for i in range(order - 1, len(padded)):
            raw[tuple(padded[i - order + 1:i])][padded[i]] += 1
            for k in range(1, order):
                preceding[k][(tuple(padded[i - k + 1:i]), padded[i])].add(padded[i - k])
    tables = []
    for k in range(1, order):
        table = defaultdict(Counter)
        for (history, token), before in preceding[k].items():
            table[history][token] = len(before)
        tables.append(table)
    tables.append(raw)
    levels, discounts = [], []
    for table in tables:
        discounts.append(_discount(c for counter in table.values() for c in counter.values()))
        levels.append({h: (np.fromiter(c.keys(), dtype=np.int64), np.fromiter(c.values(), dtype=float),
                           float(sum(c.values())), len(c)) for h, c in table.items()})
    return NGramModel(order, len(token_to_id), token_to_id[P.PAD], bos, levels, discounts,
                      maqam, [p["performance_id"] for p in chosen])


# ---------------------------------------------------------------- evaluation

def evaluate(model, performances, token_to_id):
    """One row per next-event target (events + <EOS>; <BOS> is context only)."""
    id_to_token = {i: t for t, i in token_to_id.items()}
    bos, cache, rows = token_to_id[P.BOS], {}, []
    for p in performances:
        sequence = [bos] + target_sequence(p, token_to_id)
        for position in range(1, len(sequence)):
            history = model._history(sequence[max(0, position - model.order + 1):position])
            if history not in cache:
                dist = model.distribution(history)
                cache[history] = (dist, np.argsort(-dist, kind="stable")[:5])
            dist, top5 = cache[history]
            target = sequence[position]
            rows.append({"performance_id": p["performance_id"], "maqam": p["maqam"],
                         "dataset_group": p["dataset_group"], "position": position,
                         "target": id_to_token[target], "nll": -math.log(dist[target]),
                         "correct": bool(top5[0] == target), "top5": bool(target in top5),
                         "predicted": id_to_token[int(top5[0])],
                         "longest_seen_history": model.longest_seen_history(history),
                         "unsmoothed_zero": model.top_count(history, target) == 0})
    return rows


def summarize(rows):
    nll = np.array([r["nll"] for r in rows])
    return {"targets": len(rows), "cross_entropy_nats": float(nll.mean()),
            "cross_entropy_bits": float(nll.mean() / math.log(2)), "perplexity": float(math.exp(nll.mean())),
            "accuracy": float(np.mean([r["correct"] for r in rows])),
            "top5_accuracy": float(np.mean([r["top5"] for r in rows])),
            "unsmoothed_zero_rate": float(np.mean([r["unsmoothed_zero"] for r in rows]))}


# ---------------------------------------------------------------- generation

def generation_masks(token_to_id):
    """Boolean masks over IDs: tokens that may be emitted, silence tokens, and <EOS>.

    <PAD> and <BOS> are never emitted. UNK-pitch tokens are blocked because they
    cannot be rendered as a pitch.
    """
    allowed = np.ones(len(token_to_id), dtype=bool)
    for token, i in token_to_id.items():
        if token in (P.PAD, P.BOS) or token.startswith("N:UNK"):
            allowed[i] = False
    silence = np.zeros(len(token_to_id), dtype=bool)
    silence[[token_to_id[t] for t in SILENCE_TOKENS]] = True
    eos = np.zeros(len(token_to_id), dtype=bool)
    eos[token_to_id[P.EOS]] = True
    return allowed, silence, eos


def task_rng(seed, task_id):
    """Independent, reproducible stream per task (order of generation does not matter)."""
    return np.random.default_rng([seed, zlib.crc32(task_id.encode())])


def generate(model, prompt_ids, length, token_to_id, rng, temperature=TEMPERATURE, stop_at_eos=False):
    """Sample up to `length` events after a prompt, with grammar safeguards.

    - <PAD>, <BOS> and UNK-pitch tokens are masked.
    - A silence (rest or break) cannot follow a silence: Notebook 04's encoding
      always places a note between silences.
    - With stop_at_eos=False (fixed-length evaluation tasks), <EOS> is masked and
      the masked probability is recorded; with stop_at_eos=True, sampling <EOS>
      ends the continuation early.
    - temperature=0 means greedy decoding (argmax); otherwise p ** (1/T), renormalized.
    """
    if model.order > 1 and len(prompt_ids) < model.order - 1:
        raise ValueError("Prompt is shorter than the model's history")
    allowed, silence, eos = generation_masks(token_to_id)
    silence_ids = set(np.nonzero(silence)[0])
    history, output, eos_mass, ended = list(prompt_ids), [], [], False
    while len(output) < length:
        p = model.distribution(history)
        mask = allowed.copy()
        if history and history[-1] in silence_ids:
            mask &= ~silence
        if not stop_at_eos:
            eos_mass.append(float(p[eos].sum()))
            mask &= ~eos
        q = np.where(mask, p, 0.0)
        if q.sum() <= 0:
            raise RuntimeError("No permitted token has probability mass")
        if temperature == 0:
            choice = int(np.argmax(q))
        else:
            q = np.where(mask, q ** (1.0 / temperature), 0.0)
            choice = int(rng.choice(len(q), p=q / q.sum()))
        if eos[choice]:
            ended = True
            break
        output.append(choice)
        history.append(choice)
    return {"ids": output, "ended_with_eos": ended,
            "mean_masked_eos_probability": float(np.mean(eos_mass)) if eos_mass else 0.0}


def sequence_statistics(tokens):
    """Descriptive statistics of one event sequence (no quality judgement)."""
    notes = [t for t in tokens if t.startswith("N:")]
    grams = [tuple(tokens[i:i + 4]) for i in range(len(tokens) - 3)]
    return {"events": len(tokens), "notes": len(notes),
            "rests": sum(t.startswith("R:") for t in tokens), "breaks": tokens.count(P.BREAK),
            "distinct_pitches": len({t.split(":")[1] for t in notes}),
            "repeated_4gram_share": 1 - len(set(grams)) / len(grams) if grams else 0.0,
            "pitch_offsets": Counter(t.split(":")[1] for t in notes),
            "duration_bins": Counter(t.split(":")[2] for t in notes)}


def total_variation(a, b):
    """Total variation distance between two count distributions (0 = identical, 1 = disjoint)."""
    keys, sa, sb = set(a) | set(b), sum(a.values()), sum(b.values())
    return 0.5 * sum(abs(a.get(k, 0) / sa - b.get(k, 0) / sb) for k in keys)


# ---------------------------------------------------------------- persistence and listening files

def save(model, path, extra=None):
    """Gzipped JSON with every count table; small enough to keep out of Git."""
    payload = {"order": model.order, "vocab_size": model.vocab_size, "pad_id": model.pad_id,
               "bos_id": model.bos_id, "maqam": model.maqam, "training_ids": model.training_ids,
               "discounts": model.discounts, "extra": extra or {},
               "levels": [[[list(h), ids.tolist(), counts.tolist(), total, types]
                           for h, (ids, counts, total, types) in sorted(level.items())] for level in model.levels]}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.open(path, "wt", encoding="utf-8") as handle:
        json.dump(payload, handle)
    return path


def load(path):
    with gzip.open(path, "rt", encoding="utf-8") as handle:
        d = json.load(handle)
    levels = [{tuple(h): (np.array(ids, dtype=np.int64), np.array(counts, dtype=float), total, types)
               for h, ids, counts, total, types in level} for level in d["levels"]]
    return NGramModel(d["order"], d["vocab_size"], d["pad_id"], d["bos_id"], levels, d["discounts"],
                      d["maqam"], d["training_ids"])


def render_midi(tokens, maqam, edges, path, cut=None, *, speed=1.0, program=None,
                pause_s=0.0, velocity=80, legacy=True):
    """Render through src.playback; old calls retain their exact MIDI bytes.

    Explicit speed/program or legacy=False enables corrected trailing silence.
    Program 24 is zero-based GM nylon guitar, not an authentic oud preset.
    """
    from src.playback import render_tokens_midi
    return render_tokens_midi(tokens, maqam, edges, path, cut, speed=speed, program=program,
                              pause_s=pause_s, velocity=velocity, legacy=legacy)
