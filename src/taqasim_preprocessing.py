"""Deterministic Taqasim preprocessing for the taqasim_v1 experiment (Notebook 04).

Run from the repository root:
    python -m src.taqasim_preprocessing                # verify frozen manifests, then export
    python -m src.taqasim_preprocessing --init-freeze  # one-time; refuses to overwrite

A normal run writes only data/processed/taqasim_v1. The raw ZIP is read in
place and never extracted or changed. No model is trained and no BLEU is
computed. Initialization is the only code path that writes configs/taqasim_v1.
"""

import argparse
from bisect import bisect_right
from collections import Counter, defaultdict
from itertools import combinations
import json
import math
from pathlib import Path
import random
import zipfile

import numpy as np

from src import taqasim as T
from src.preprocessing import json_bytes

VERSION = "taqasim_v1"
MAQAMS = ("Bayati", "Rast")
MAQAM_TO_ID = {"Bayati": 0, "Rast": 1}
SPLITS = ("train", "validation", "test")
SEED = 42

# Tonic reference (MIDI 60 = C4). Pitch offsets are pitch - reference. The octave is
# a naming convention only; the pitch class is checked against the music in Notebook 04.
TONIC_REFERENCE = {"Rast": 60, "Bayati": 62}
FOLDER_TONIC_CLASS = {"do": 0, "re": 2}

CLUSTER_WINDOW_S = 0.010      # onsets within 10 ms of a cluster's first onset form one cluster
ANOMALY_NOTES_PER_S = 20.0    # NB03: normal files play 2.5-8.1 notes/s; Hijaz oud 28 plays 77
REST_THRESHOLD_S = 0.2        # silences longer than this become REST events
BREAK_THRESHOLD_S = 1.0       # silences longer than this become <BREAK> (phrase boundary)
REST_EDGES = (0.2, 0.45, 1.0)  # two rest bins: (0.2, 0.45) and [0.45, 1.0]
NOTE_BINS = 8
EDGE_PERCENTILES = (1, 99)    # log-spaced note-bin range, fitted on training performances only
BREAK_PLAYBACK_S = 1.5        # assumption used only when decoding <BREAK> for playback
MIN_PITCH_COUNT = 5           # training occurrences needed for a pitch offset to get its own token
MAX_CONTEXT = 64

RELATED_RUN = 32              # shared identical interval run length that flags two performances
MIN_DISTINCT_INTERVALS = 4    # runs with fewer distinct intervals are trills/repeated figures

PROMPT_EVENTS = 32
CONTINUATION_EVENTS = (16, 32)  # 16 is primary; 32 is the secondary, longer target
MAX_TASKS_PER_PERFORMANCE = 6

SPECIAL_TOKENS = ["<PAD>", "<BOS>", "<EOS>", "<BREAK>", "R:r1", "R:r2"]
PAD, BOS, EOS, BREAK = SPECIAL_TOKENS[:4]

CONFIG_DIR = Path("configs") / VERSION
OUTPUT_DIR = Path("data/processed") / VERSION
SPLIT_FREEZE = "split_freeze.json"
TASK_FREEZE = "continuation_tasks.json"
ZIP_PATH = Path("data/raw/taqasim/taqasim_midi.zip")
TIME_DECIMALS = 6

SPLIT_RULE = ("Units are retained performances grouped by verified duplicates and flagged related "
              "passages. For each maqam x dataset group x instrument cell (sorted), the cell's "
              "ungrouped performances are sorted, shuffled by one random.Random(seed) stream, and "
              "the first goes to test, the second to validation. Grouped performances go to train.")


# ---------------------------------------------------------------- loading and screening

def load_corpus(zip_path):
    """Inventory rows for every .mid member, and extracted notes for every parseable file."""
    rows = T.inventory(zip_path)
    notes = {}
    with zipfile.ZipFile(zip_path) as archive:
        for row in rows:
            if row["parse_error"] is None:
                notes[row["source_id"]] = T.extract_notes(T.read_midi(archive.read(row["archive_path"])))
    return rows, notes


def screen(rows, notes_by_id, maqams=MAQAMS):
    """Give every archive member exactly one status and reason.

    Checks run in order: unparseable, empty, anomalous density, duplicate copy,
    outside scope. Among copies the lowest source_id is kept. Rami and Johnny are
    folder-labelled dataset groups, not verified individual performers.
    """
    seen_bytes, seen_notes, audit = {}, {}, []
    for row in sorted(rows, key=lambda r: r["source_id"]):
        record = {k: v for k, v in row.items() if k != "performer_set"}
        record.update(dataset_group=row["performer_set"], status="retained", reason=None,
                      duplicate_of=None, notes=None, played_s=None, note_signature=None)
        notes = notes_by_id.get(row["source_id"])
        if row["parse_error"] is not None:
            record.update(status="excluded_unparseable", reason=row["parse_error"])
            audit.append(record)
            continue
        record["notes"] = len(notes)
        if not notes:
            record.update(status="excluded_empty", reason="no notes")
            audit.append(record)
            continue
        played = max(n["offset"] for n in notes) - notes[0]["onset"]
        signature = T.note_signature(notes)
        record.update(played_s=played, note_signature=signature)
        if len(notes) / played > ANOMALY_NOTES_PER_S:
            record.update(status="excluded_anomalous",
                          reason=f"{len(notes) / played:.1f} notes/s exceeds {ANOMALY_NOTES_PER_S}")
        elif row["sha256"] in seen_bytes:
            record.update(status="excluded_duplicate", reason="byte-identical copy",
                          duplicate_of=seen_bytes[row["sha256"]])
        elif signature in seen_notes:
            record.update(status="excluded_duplicate", reason="note-signature-identical copy",
                          duplicate_of=seen_notes[signature])
        elif row["maqam"] not in maqams:
            record.update(status="outside_scope", reason=f"maqam {row['maqam']} not in {VERSION}")
        if record["status"] in {"retained", "outside_scope"}:
            seen_bytes.setdefault(row["sha256"], row["source_id"])
            seen_notes.setdefault(signature, row["source_id"])
        audit.append(record)
    return audit


# ---------------------------------------------------------------- monophonic reduction

def _duration(note):
    return note["offset"] - note["onset"]


CLUSTER_RULES = {
    "longest": lambda n: (_duration(n), n["velocity"], n["pitch"], -n["source_note_index"]),
    "highest": lambda n: (n["pitch"], _duration(n), n["velocity"], -n["source_note_index"]),
    "loudest": lambda n: (n["velocity"], _duration(n), n["pitch"], -n["source_note_index"]),
}


def reduce_monophonic(notes, window=CLUSTER_WINDOW_S, rule="longest"):
    """Resolve onset clusters, then cut legato overlaps. Onsets and pitches never change.

    Zero-length source notes are dropped first. A cluster starts at the earliest
    remaining onset and holds every note starting within `window` seconds of that
    first onset (no chaining). The rule picks one winner per cluster; for
    "longest", ties go to higher velocity, then higher pitch, then lower source
    index. Each winner's offset is then cut at the next winner's onset.

    Winner onsets are strictly increasing (the next cluster starts more than
    `window` after the current cluster's start), so every kept note has a
    strictly positive duration. Returns kept notes and one audit row per source note.
    """
    choose = CLUSTER_RULES[rule]
    audit = [{"status": "kept", "kept_as": i, "truncated_by_s": 0.0} for i in range(len(notes))]
    playable = []
    for i, note in enumerate(notes):
        if _duration(note) <= 0:
            audit[i].update(status="dropped_zero_length", kept_as=None)
        else:
            playable.append(dict(note, source_note_index=i))
    playable.sort(key=lambda n: (n["onset"], n["pitch"], n["source_note_index"]))
    clusters = []
    for note in playable:
        if clusters and note["onset"] - clusters[-1][0]["onset"] <= window:
            clusters[-1].append(note)
        else:
            clusters.append([note])
    kept = []
    for cluster in clusters:
        winner = max(cluster, key=choose)
        for note in cluster:
            if note is not winner:
                audit[note["source_note_index"]].update(status="dropped_cluster",
                                                        kept_as=winner["source_note_index"])
        kept.append(dict(winner, offset_original=winner["offset"]))
    for current, following in zip(kept, kept[1:]):
        if current["offset"] > following["onset"]:
            audit[current["source_note_index"]]["truncated_by_s"] = current["offset"] - following["onset"]
            current["offset"] = following["onset"]
    if any(_duration(n) <= 0 for n in kept) or any(
            b["onset"] <= a["onset"] for a, b in zip(kept, kept[1:])):
        raise AssertionError("Monophonic reduction produced a non-positive duration")
    return kept, audit


# ---------------------------------------------------------------- events, durations, tokens

def encode_events(kept, maqam, rest_threshold=REST_THRESHOLD_S, break_threshold=BREAK_THRESHOLD_S):
    """Timeline events whose durations sum to the original onset-to-onset spacing.

    A note's duration is the time to the next onset when the following silence is
    at most `rest_threshold` (basis "ioi"); otherwise it is the sounding length and
    a rest (silence <= `break_threshold`) or break event follows. The last note keeps
    its sounding length. Original onset, offsets, pitch, velocity, and source note
    index are kept on every note event.
    """
    reference = TONIC_REFERENCE[maqam]
    empty = {"pitch": None, "pitch_offset": None, "offset_s": None, "offset_original_s": None,
             "source_note_index": None, "velocity": None}
    events = []
    for i, note in enumerate(kept):
        following = kept[i + 1] if i + 1 < len(kept) else None
        gap = following["onset"] - note["offset"] if following else None
        absorb = following is not None and gap <= rest_threshold
        events.append({"kind": "note", "pitch": note["pitch"], "pitch_offset": note["pitch"] - reference,
                       "onset_s": note["onset"], "offset_s": note["offset"],
                       "offset_original_s": note["offset_original"],
                       "duration_s": following["onset"] - note["onset"] if absorb else _duration(note),
                       "duration_basis": "ioi" if absorb else "sounding",
                       "source_note_index": note["source_note_index"], "velocity": note["velocity"]})
        if following is not None and not absorb:
            kind = "break" if gap > break_threshold else "rest"
            events.append({**empty, "kind": kind, "onset_s": note["offset"], "duration_s": gap,
                           "duration_basis": "silence"})
    return events


def fit_duration_edges(note_durations, bins=NOTE_BINS, percentiles=EDGE_PERCENTILES):
    """Log-spaced bin edges between two percentiles of training note durations."""
    low, high = np.percentile(np.asarray(note_durations, dtype=float), percentiles)
    if not 0 < low < high:
        raise ValueError("Duration range must be positive and non-empty")
    return [float(x) for x in np.geomspace(low, high, bins + 1)]


def duration_bin(seconds, edges):
    """1-based bin; values below the first edge go to bin 1, above the last to the last bin."""
    return bisect_right(edges[1:-1], seconds) + 1


def rest_bin(seconds):
    return 1 if seconds < REST_EDGES[1] else 2


def bin_centre(index, edges):
    return math.sqrt(edges[index - 1] * edges[index])


def precision_factor(edges):
    """Largest decoded/true ratio (either direction) for a value inside the fitted range."""
    return math.sqrt(edges[1] / edges[0])


def build_vocabulary(pitch_offsets, bins=NOTE_BINS):
    """Fixed Cartesian product of the pitch vocabulary and duration bins; 0 is padding."""
    pitches = [f"{o:+d}" for o in sorted(pitch_offsets)] + ["UNK"]
    tokens = SPECIAL_TOKENS + [f"N:{p}:d{b}" for p in pitches for b in range(1, bins + 1)]
    return {token: i for i, token in enumerate(tokens)}


def event_token(event, edges, pitch_offsets):
    if event["kind"] == "break":
        return BREAK
    if event["kind"] == "rest":
        return f"R:r{rest_bin(event['duration_s'])}"
    pitch = f"{event['pitch_offset']:+d}" if event["pitch_offset"] in pitch_offsets else "UNK"
    return f"N:{pitch}:d{duration_bin(event['duration_s'], edges)}"


def decode_duration(token, edges):
    """Approximate seconds for one token (bin centre); decoding is lossy by design."""
    if token == BREAK:
        return BREAK_PLAYBACK_S
    if token.startswith("R:r"):
        index = int(token[3:])
        return math.sqrt(REST_EDGES[index - 1] * REST_EDGES[index])
    return bin_centre(int(token.rsplit(":d", 1)[1]), edges)


def decode_onsets(tokens, edges, start=0.0):
    """Approximate onset of every token from cumulative decoded durations."""
    onsets, now = [], start
    for token in tokens:
        onsets.append(now)
        now += decode_duration(token, edges)
    return onsets


def segments(events):
    """[start, end) event ranges between <BREAK> events (breaks themselves excluded)."""
    ranges, start = [], 0
    for i, event in enumerate(events):
        if event["kind"] == "break":
            if i > start:
                ranges.append([start, i])
            start = i + 1
    if start < len(events):
        ranges.append([start, len(events)])
    return ranges


# ---------------------------------------------------------------- tonic evidence

def pitch_class_histogram(pitches):
    counts = np.bincount(np.asarray(pitches) % 12, minlength=12).astype(float)
    return counts / counts.sum()


def best_transposition(histogram, template):
    """Shift s (semitones up) maximising correlation of histogram with template shifted by s."""
    scores = [float(np.corrcoef(np.roll(template, s), histogram)[0, 1]) for s in range(12)]
    shift = int(np.argmax(scores))
    return shift, scores[shift]


FOURTH_FIFTH_SHIFTS = {5, 7}


def tonic_evidence(final_matches, shift):
    """Grade agreement of two independent cues with the reference tonic pitch class.

    Profile matching cannot reliably separate a collection from its transposition
    by a fourth or fifth (most pitch classes are shared), so shifts of 5 or 7 are
    reported as ambiguous rather than as contradictions.
    """
    if final_matches:
        return ("final_and_profile" if shift == 0 else
                "final_with_fourth_fifth_ambiguity" if shift in FOURTH_FIFTH_SHIFTS else "final_only")
    return "profile_only" if shift == 0 else "conflict"


def tonic_checks(performances, kept_by_id):
    """Evidence for the fixed tonic pitch class; nothing is transposed.

    Johnny folders name the tonic (do/re). The template for each maqam is the mean
    pitch-class profile of those labelled files, leaving the checked file out. A
    best shift of 0 means the profile matches the labelled tonic best; the final
    note is a second, independent cue (taqasim usually end on the tonic).
    """
    histograms = {pid: pitch_class_histogram([n["pitch"] for n in kept]) for pid, kept in kept_by_id.items()}
    checks = {}
    for p in performances:
        labelled = [q["performance_id"] for q in performances
                    if q["maqam"] == p["maqam"] and q["tonic_label"] is not None
                    and q["performance_id"] != p["performance_id"]]
        template = np.mean([histograms[q] for q in labelled], axis=0)
        shift, score = best_transposition(histograms[p["performance_id"]], template)
        reference_score = float(np.corrcoef(template, histograms[p["performance_id"]])[0, 1])
        final = kept_by_id[p["performance_id"]][-1]["pitch"]
        final_matches = final % 12 == TONIC_REFERENCE[p["maqam"]] % 12
        checks[p["performance_id"]] = {
            "folder_tonic_label": p["tonic_label"], "final_pitch": final,
            "final_pitch_class": T.PITCH_NAMES[final % 12], "final_is_reference_class": final_matches,
            "profile_shift": shift, "profile_correlation": round(score, 4),
            "reference_correlation": round(reference_score, 4),
            "evidence": tonic_evidence(final_matches, shift)}
    return checks


# ---------------------------------------------------------------- relatedness, grouping, splits

def related_pairs(pitch_sequences, run=RELATED_RUN, min_distinct=MIN_DISTINCT_INTERVALS):
    """Pairs sharing an identical run of `run` pitch intervals, ignoring trill-like runs.

    Intervals make the check transposition-invariant. A flag means "possibly
    related"; it is not proof of copying, and no flag is not proof of independence.
    Returns {(a, b): number of distinct shared runs}.
    """
    owners = defaultdict(set)
    for pid, pitches in pitch_sequences.items():
        intervals = tuple(b - a for a, b in zip(pitches, pitches[1:]))
        for i in range(len(intervals) - run + 1):
            gram = intervals[i:i + run]
            if len(set(gram)) >= min_distinct:
                owners[gram].add(pid)
    shared = Counter()
    for ids in owners.values():
        shared.update(combinations(sorted(ids), 2))
    return dict(sorted(shared.items()))


def group_related(ids, pairs):
    """Connected components; each group is named by its lowest member ID."""
    parent = {i: i for i in ids}

    def find(x):
        while parent[x] != x:
            parent[x] = parent[parent[x]]
            x = parent[x]
        return x
    for a, b in pairs:
        ra, rb = find(a), find(b)
        parent[max(ra, rb)] = min(ra, rb)
    return {i: find(i) for i in ids}


def cell_key(performance):
    return (performance["maqam"], performance["dataset_group"], performance["instrument"])


def assign_splits(performances, groups, seed=SEED):
    """One test and one validation performance per cell, drawn from ungrouped performances.

    Grouped (possibly related) performances always go to train, so no flagged
    relation can cross splits. Input order does not matter.
    """
    sizes = Counter(groups.values())
    cells = {cell_key(p): [] for p in performances}
    for p in performances:
        if sizes[groups[p["performance_id"]]] == 1:
            cells[cell_key(p)].append(p["performance_id"])
    rng = random.Random(seed)
    assignment = {p["performance_id"]: "train" for p in performances}
    for key in sorted(cells):
        candidates = sorted(cells[key])
        if len(candidates) < 2:
            raise ValueError(f"Cell {key} has fewer than two ungrouped performances")
        rng.shuffle(candidates)
        assignment[candidates[0]] = "test"
        assignment[candidates[1]] = "validation"
    return assignment


# ---------------------------------------------------------------- continuation tasks and examples

def continuation_tasks(performance, seed=SEED, prompt=PROMPT_EVENTS, horizon=max(CONTINUATION_EVENTS),
                       limit=MAX_TASKS_PER_PERFORMANCE):
    """Up to `limit` prompt/continuation cuts with non-overlapping continuation targets.

    Positions index the event/token list (no <BOS>). "phrase_start" cuts directly
    after a <BREAK>; "mid_phrase" cuts between two notes. Types alternate while both
    have candidates. The random stream depends only on the seed and performance ID.
    """
    tokens, kinds = performance["tokens"], [e["kind"] for e in performance["events"]]
    cuts = range(prompt, len(tokens) - horizon + 1)
    candidates = {"phrase_start": [c for c in cuts if kinds[c - 1] == "break" and kinds[c] == "note"],
                  "mid_phrase": [c for c in cuts if kinds[c - 1] == "note" and kinds[c] == "note"]}
    rng = random.Random(f"{seed}:{performance['performance_id']}")
    for values in candidates.values():
        rng.shuffle(values)
    chosen, order = [], ["phrase_start", "mid_phrase"]
    while len(chosen) < limit and any(candidates.values()):
        for task_type in order:
            pool = candidates[task_type]
            while pool and len(chosen) < limit:
                cut = pool.pop()
                if all(cut + horizon <= c or c + horizon <= cut for c, _ in chosen):
                    chosen.append((cut, task_type))
                    break
    tasks = []
    for cut, task_type in sorted(chosen):
        task = {"task_id": f"{performance['performance_id']}:cut{cut:05d}",
                "performance_id": performance["performance_id"], "split": performance["split"],
                "maqam": performance["maqam"], "dataset_group": performance["dataset_group"],
                "instrument": performance["instrument"], "task_type": task_type,
                "prompt_start": cut - prompt, "cut": cut,
                "cut_onset_s": round(performance["events"][cut]["onset_s"], TIME_DECIMALS),
                "prompt_sha256": T.sha256(" ".join(tokens[cut - prompt:cut]).encode())}
        for length in CONTINUATION_EVENTS:
            task[f"end_{length}"] = cut + length
            task[f"continuation_{length}_sha256"] = T.sha256(" ".join(tokens[cut:cut + length]).encode())
        tasks.append(task)
    return tasks


def listening_subset(tasks, seed=SEED):
    """One task per test performance, chosen by a per-performance random stream."""
    by_performance = defaultdict(list)
    for task in tasks:
        if task["split"] == "test":
            by_performance[task["performance_id"]].append(task["task_id"])
    return sorted(random.Random(f"{seed}:listening:{pid}").choice(sorted(ids))
                  for pid, ids in by_performance.items())


def sequence_ids(performance, token_to_id):
    return [token_to_id[BOS]] + performance["token_ids"] + [token_to_id[EOS]]


def iter_examples(performances, token_to_id, max_context=MAX_CONTEXT):
    """Next-token example references; contexts never cross a performance.

    Each sequence is <BOS> + events + <EOS>, giving len(events) + 1 targets.
    Contexts are referenced by index (see `materialize`) instead of copied.
    """
    for p in performances:
        sequence = sequence_ids(p, token_to_id)
        for position in range(1, len(sequence)):
            yield {"example_id": f"{p['performance_id']}:{position:05d}",
                   "performance_id": p["performance_id"], "maqam": p["maqam"],
                   "maqam_id": MAQAM_TO_ID[p["maqam"]], "split": p["split"],
                   "context_start": max(0, position - max_context), "target_position": position,
                   "target_id": sequence[position]}


def materialize(example, performance, token_to_id):
    """Return (context IDs, target ID) for one example reference."""
    sequence = sequence_ids(performance, token_to_id)
    return sequence[example["context_start"]:example["target_position"]], sequence[example["target_position"]]


# ---------------------------------------------------------------- pipeline

def prepare(root, seed=SEED):
    """Build every derived object in memory; writes nothing."""
    root = Path(root).resolve()
    zip_path = root / ZIP_PATH
    if not zip_path.is_file():
        raise FileNotFoundError(f"{zip_path} not found; run Notebook 03 first to download it")
    archive_sha256 = T.sha256(zip_path.read_bytes())
    if archive_sha256 != T.ARCHIVE_SHA256:
        raise RuntimeError(f"Archive hash changed: {archive_sha256}")
    rows, notes_by_id = load_corpus(zip_path)
    audit = screen(rows, notes_by_id)
    retained = [r for r in audit if r["status"] == "retained"]
    performances, kept_by_id, reduction = [], {}, {}
    for record in retained:
        pid = record["source_id"]
        kept, note_audit = reduce_monophonic(notes_by_id[pid])
        kept_by_id[pid], reduction[pid] = kept, note_audit
        performances.append({"performance_id": pid,
                             **{k: record[k] for k in ("archive_path", "sha256", "note_signature", "maqam",
                                                       "dataset_group", "instrument", "tonic_label",
                                                       "maqam_folder", "instrument_folder", "subfolder",
                                                       "file_name", "played_s")},
                             "tonic_reference_midi": TONIC_REFERENCE[record["maqam"]],
                             "source_notes": len(notes_by_id[pid]), "kept_notes": len(kept),
                             "events": encode_events(kept, record["maqam"])})
    pairs = related_pairs({pid: [n["pitch"] for n in kept] for pid, kept in kept_by_id.items()})
    ids = [p["performance_id"] for p in performances]
    groups = group_related(ids, pairs)
    assignment = assign_splits(performances, groups, seed)
    if assignment != assign_splits(list(reversed(performances)), groups, seed):
        raise AssertionError("Split assignment depends on input order")
    checks = tonic_checks(performances, kept_by_id)
    for p in performances:
        p.update(split=assignment[p["performance_id"]], group_id=groups[p["performance_id"]],
                 tonic_check=checks[p["performance_id"]])
    train = [p for p in performances if p["split"] == "train"]
    edges = fit_duration_edges([e["duration_s"] for p in train for e in p["events"] if e["kind"] == "note"])
    offset_counts = Counter(e["pitch_offset"] for p in train for e in p["events"] if e["kind"] == "note")
    pitch_offsets = {o for o, c in offset_counts.items() if c >= MIN_PITCH_COUNT}
    token_to_id = build_vocabulary(pitch_offsets)
    for p in performances:
        p["tokens"] = [event_token(e, edges, pitch_offsets) for e in p["events"]]
        p["token_ids"] = [token_to_id[t] for t in p["tokens"]]
        for e in p["events"]:
            e["duration_bin"] = (duration_bin(e["duration_s"], edges) if e["kind"] == "note"
                                 else rest_bin(e["duration_s"]) if e["kind"] == "rest" else None)
        p["segments"] = segments(p["events"])
    tasks = [t for p in sorted(performances, key=lambda q: q["performance_id"])
             if p["split"] != "train" for t in continuation_tasks(p, seed)]
    listening = set(listening_subset(tasks, seed))
    for task in tasks:
        task["listening_subset"] = task["task_id"] in listening
    return {"root": root, "seed": seed, "archive_sha256": archive_sha256, "rows": rows,
            "notes_by_id": notes_by_id, "audit": audit, "performances": performances,
            "kept_by_id": kept_by_id, "reduction": reduction, "related_pairs": pairs,
            "groups": groups, "edges": edges, "pitch_offsets": sorted(pitch_offsets),
            "offset_counts": dict(sorted(offset_counts.items())), "token_to_id": token_to_id,
            "tasks": tasks}


def freeze_manifests(state):
    """The two version-controlled manifests, built from the in-memory state."""
    keys = ("performance_id", "archive_path", "sha256", "note_signature", "maqam", "dataset_group", "instrument")
    by_split = {s: [{k: p[k] for k in keys} for p in sorted(state["performances"], key=lambda q: q["performance_id"])
                    if p["split"] == s] for s in SPLITS}
    source = {"repository": T.SOURCE_REPO, "commit": T.SOURCE_COMMIT, "archive": T.ARCHIVE_NAME,
              "archive_sha256": state["archive_sha256"]}
    split_freeze = {"version": VERSION, "seed": state["seed"], "source": source, "split_rule": SPLIT_RULE,
                    "train_count": len(by_split["train"]),
                    "validation": by_split["validation"], "test": by_split["test"]}
    task_freeze = {"version": VERSION, "seed": state["seed"], "prompt_events": PROMPT_EVENTS,
                   "continuation_events": list(CONTINUATION_EVENTS),
                   "max_tasks_per_performance": MAX_TASKS_PER_PERFORMANCE,
                   "position_convention": "Indices into each performance's event/token list (no <BOS>).",
                   "tasks": state["tasks"]}
    return split_freeze, task_freeze


def verify_frozen(root, state):
    """Fail closed unless both tracked manifests exist and match the recomputed state."""
    for name, computed in zip((SPLIT_FREEZE, TASK_FREEZE), freeze_manifests(state)):
        path = Path(root) / CONFIG_DIR / name
        try:
            expected = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError) as exc:
            raise RuntimeError(f"Cannot read frozen manifest {path}. After review, initialize once with "
                               "`python -m src.taqasim_preprocessing --init-freeze`.") from exc
        if expected != computed:
            raise RuntimeError(f"{path} differs from the recomputed result. Splits and tasks are never "
                               f"regenerated silently; use a new version directory for a reviewed revision.")


def init_freeze(root, seed=SEED):
    """One-time initialization of configs/taqasim_v1; refuses to overwrite either manifest."""
    root = Path(root).resolve()
    paths = [root / CONFIG_DIR / name for name in (SPLIT_FREEZE, TASK_FREEZE)]
    existing = [str(p) for p in paths if p.exists()]
    if existing:
        raise RuntimeError(f"Refusing to overwrite frozen manifests: {existing}")
    state = prepare(root, seed)
    validate(state)
    (root / CONFIG_DIR).mkdir(parents=True, exist_ok=True)
    for path, manifest in zip(paths, freeze_manifests(state)):
        path.write_bytes(json_bytes(manifest))
    return [str(p) for p in paths]


def validate(state):
    """Fail loudly on corpus drift, provenance loss, invalid durations, or leakage."""
    audit, performances = state["audit"], state["performances"]
    assert len(state["rows"]) == 719 and len(state["notes_by_id"]) == 718
    assert len({r["source_id"] for r in audit}) == 719
    assert Counter(p["maqam"] for p in performances) == {"Rast": 90, "Bayati": 89}
    lookup = {r["source_id"]: r for r in audit}
    for record in audit:
        if record["duplicate_of"]:
            assert lookup[record["duplicate_of"]]["status"] in {"retained", "outside_scope"}
    token_to_id = state["token_to_id"]
    for p in performances:
        source = state["notes_by_id"][p["performance_id"]]
        notes = [e for e in p["events"] if e["kind"] == "note"]
        assert len(notes) == p["kept_notes"] and len(p["tokens"]) == len(p["events"]) == len(p["token_ids"])
        for event in notes:
            original = source[event["source_note_index"]]
            assert (event["onset_s"], event["pitch"], event["offset_original_s"]) == (
                original["onset"], original["pitch"], original["offset"])
            assert event["onset_s"] < event["offset_s"] <= event["offset_original_s"]
        assert all(e["duration_s"] > 0 for e in p["events"])
        assert all(b["onset_s"] > a["onset_s"] for a, b in zip(notes, notes[1:]))
        assert all(t in token_to_id for t in p["tokens"])
        statuses = Counter(a["status"] for a in state["reduction"][p["performance_id"]])
        assert statuses["kept"] == p["kept_notes"] and sum(statuses.values()) == p["source_notes"]
    group_splits = defaultdict(set)
    for p in performances:
        group_splits[p["group_id"]].add(p["split"])
    assert all(len(s) == 1 for s in group_splits.values()), "A related group crosses splits"
    for a, b in state["related_pairs"]:
        assert state["groups"][a] == state["groups"][b]
    cells = Counter((cell_key(p), p["split"]) for p in performances)
    for key in {cell_key(p) for p in performances}:
        assert cells[(key, "test")] == 1 and cells[(key, "validation")] == 1
    by_id = {p["performance_id"]: p for p in performances}
    targets = defaultdict(list)
    for task in state["tasks"]:
        p = by_id[task["performance_id"]]
        assert p["split"] in {"validation", "test"} and task["split"] == p["split"]
        assert task["prompt_start"] >= 0 and task["end_32"] <= len(p["tokens"])
        targets[p["performance_id"]].append((task["cut"], task["end_32"]))
    for spans in targets.values():
        spans.sort()
        assert len(spans) <= MAX_TASKS_PER_PERFORMANCE
        assert all(a[1] <= b[0] for a, b in zip(spans, spans[1:])), "Continuation targets overlap"


def _rounded(value):
    return round(value, TIME_DECIMALS) if isinstance(value, float) else value


def _columns(rows):
    keys = list(rows[0]) if rows else []
    return {k: [_rounded(r[k]) for r in rows] for k in keys}


def summarize(state):
    performances, token_to_id = state["performances"], state["token_to_id"]
    by_split = {s: [p for p in performances if p["split"] == s] for s in SPLITS}
    examples = {s: Counter() for s in SPLITS}
    for example in iter_examples(performances, token_to_id):
        examples[example["split"]][example["maqam"]] += 1
    reduction = Counter(a["status"] for rows in state["reduction"].values() for a in rows)
    truncated = sum(a["truncated_by_s"] > 0 for rows in state["reduction"].values() for a in rows)
    events = Counter(e["kind"] for p in performances for e in p["events"])
    unk = {s: sum(t.startswith("N:UNK") for p in by_split[s] for t in p["tokens"]) for s in SPLITS}
    group_sizes = Counter(state["groups"].values())
    return {
        "schema_version": 1, "version": VERSION, "seed": state["seed"], "maqams": list(MAQAMS),
        "archive_sha256": state["archive_sha256"],
        "inventory_status": dict(sorted(Counter(r["status"] for r in state["audit"]).items())),
        "retained_performances": dict(sorted(Counter(f"{p['maqam']}/{p['dataset_group']}" for p in performances).items())),
        "monophonic_reduction": {"source_notes": sum(reduction.values()), **dict(sorted(reduction.items())),
                                 "truncated": truncated, "cluster_window_s": CLUSTER_WINDOW_S, "rule": "longest"},
        "events": dict(sorted(events.items())),
        "duration_edges_s": state["edges"], "precision_factor": precision_factor(state["edges"]),
        "rest_edges_s": list(REST_EDGES), "rest_threshold_s": REST_THRESHOLD_S,
        "break_threshold_s": BREAK_THRESHOLD_S,
        "pitch_offsets_in_vocabulary": state["pitch_offsets"], "vocabulary_size": len(token_to_id),
        "unknown_pitch_tokens": unk,
        "related_pairs": len(state["related_pairs"]),
        "related_groups": sum(n > 1 for n in group_sizes.values()),
        "grouped_performances": sum(n for n in group_sizes.values() if n > 1),
        "splits": {s: {"performances": len(by_split[s]),
                       "by_maqam": dict(sorted(Counter(p["maqam"] for p in by_split[s]).items())),
                       "by_dataset_group": dict(sorted(Counter(p["dataset_group"] for p in by_split[s]).items())),
                       "events": sum(len(p["tokens"]) for p in by_split[s]),
                       "examples": sum(examples[s].values()),
                       "examples_by_maqam": dict(sorted(examples[s].items()))} for s in SPLITS},
        "max_context": MAX_CONTEXT,
        "continuation_tasks": {s: dict(sorted(Counter(t["task_type"] for t in state["tasks"] if t["split"] == s).items()))
                               for s in ("validation", "test")},
        "listening_subset_tasks": sum(t["listening_subset"] for t in state["tasks"]),
        "tonic_evidence": dict(sorted(Counter(p["tonic_check"]["evidence"] for p in performances).items())),
        "tonic_conflicts": sorted(p["performance_id"] for p in performances
                                  if p["tonic_check"]["evidence"] == "conflict"),
        "limitations": [
            "Rami and Johnny are folder-labelled dataset groups, not verified individual performers.",
            "Half-flat pitches are written as 12-tone MIDI keys; the maqam label alone disambiguates them.",
            "Duration decoding returns bin centres and is approximate; <BREAK> length is not modelled.",
            "Related-passage flags are a heuristic; absence of a flag does not prove independence.",
            "No model has been trained and no BLEU has been computed."]}


def export(state, output):
    """Write processed artifacts. Call only after verify_frozen and validate."""
    output = Path(output)
    output.mkdir(parents=True, exist_ok=True)

    def write_json(name, value):
        (output / name).write_bytes(json_bytes(value))

    def write_jsonl(name, values):
        with (output / name).open("w", encoding="utf-8", newline="\n") as handle:
            for value in values:
                handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
    lookup = {p["performance_id"]: p for p in state["performances"]}
    audit_rows = []
    for record in state["audit"]:
        p = lookup.get(record["source_id"])
        audit_rows.append({**{k: _rounded(v) for k, v in record.items()},
                           "split": p["split"] if p else None, "group_id": p["group_id"] if p else None})
    write_jsonl("inventory_audit.jsonl", audit_rows)
    write_jsonl("performances.jsonl", ({**{k: _rounded(v) for k, v in p.items() if k != "events"},
                                        "events": _columns(p["events"])}
                                       for p in sorted(state["performances"], key=lambda q: q["performance_id"])))
    write_jsonl("reduction_audit.jsonl", (
        {"performance_id": pid, "source_note_convention": "Index into src.taqasim.extract_notes output order.",
         "source_notes": _columns([{"onset_s": n["onset"], "offset_s": n["offset"], "pitch": n["pitch"],
                                    "velocity": n["velocity"], "channel": n["channel"], **a}
                                   for n, a in zip(state["notes_by_id"][pid], state["reduction"][pid])])}
        for pid in sorted(state["reduction"])))
    write_json("related_pairs.json", [{"a": a, "b": b, "shared_runs": n, "group_id": state["groups"][a]}
                                      for (a, b), n in state["related_pairs"].items()])
    performances = sorted(state["performances"], key=lambda q: q["performance_id"])
    for split in SPLITS:
        write_jsonl(f"{split}_examples.jsonl", iter_examples([p for p in performances if p["split"] == split],
                                                             state["token_to_id"]))
    write_json("vocabulary.json", {
        "token_to_id": state["token_to_id"], "maqam_to_id": MAQAM_TO_ID,
        "duration_edges_s": state["edges"], "rest_edges_s": list(REST_EDGES),
        "precision_factor": precision_factor(state["edges"]), "break_playback_s": BREAK_PLAYBACK_S,
        "tonic_reference_midi": TONIC_REFERENCE, "pitch_offsets": state["pitch_offsets"],
        "min_pitch_count": MIN_PITCH_COUNT, "training_offset_counts": state["offset_counts"],
        "fitted_on": "train split performances only (see split_freeze.json)",
        "definition": ("Specials, then N:<offset>:d<bin> for every vocabulary offset and UNK in ascending "
                       "offset order, bins 1-8. Fixed Cartesian product; 0 reserved for padding.")})
    split_freeze, task_freeze = freeze_manifests(state)
    write_json(SPLIT_FREEZE, split_freeze)
    write_json(TASK_FREEZE, task_freeze)
    write_json("metadata.json", {
        "source": T.SOURCE_REPO, "commit": T.SOURCE_COMMIT, "archive_sha256": state["archive_sha256"],
        "attribution": "Al-Ghawanmeh, Jensenius & Smaili, EAMT 2023. No explicit license; academic use to confirm.",
        "performance_id_scheme": "taqasim:NNNN = index of the sorted .mid member list in the pinned archive",
        "monophony": f"Longest note per {CLUSTER_WINDOW_S * 1000:.0f} ms onset cluster; overlaps cut at next onset.",
        "time": "Seconds from the MIDI tempo map, rounded to 6 decimals in exports; no bars or beats.",
        "pitch": "MIDI pitch minus tonic reference (Rast C4=60, Bayati D4=62).",
        "split_rule": SPLIT_RULE,
        "examples": "References into performances.jsonl; use src.taqasim_preprocessing.materialize.",
        "dataset_groups": "Rami and Johnny are archive folder labels, not verified individual performers.",
        "test_policy": "Frozen validation/test membership and continuation tasks; test reserved for final evaluation."})
    write_json("summary.json", summarize(state))
    artifacts = {p.name: T.sha256(p.read_bytes()) for p in sorted(output.iterdir())
                 if p.is_file() and p.name != "artifact_manifest.json"}
    write_json("artifact_manifest.json", artifacts)


def run_pipeline(root, seed=SEED, export_outputs=True):
    root = Path(root).resolve()
    state = prepare(root, seed)
    verify_frozen(root, state)
    validate(state)
    repeated = prepare(root, seed)
    assert [p["tokens"] for p in repeated["performances"]] == [p["tokens"] for p in state["performances"]]
    assert repeated["tasks"] == state["tasks"], "Pipeline is not reproducible"
    if export_outputs:
        export(state, root / OUTPUT_DIR)
    if T.sha256((root / ZIP_PATH).read_bytes()) != T.ARCHIVE_SHA256:
        raise RuntimeError("Raw archive changed during preprocessing")
    return state


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    parser.add_argument("--init-freeze", action="store_true",
                        help="write configs/taqasim_v1 manifests once (refuses to overwrite)")
    args = parser.parse_args()
    if args.init_freeze:
        print("Wrote:", *init_freeze(args.root), sep="\n  ")
    else:
        print(json.dumps(summarize(run_pipeline(args.root)), indent=2))
