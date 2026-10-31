"""Deterministic AMICOR preprocessing; no model, pitch, or timing assumptions.

Run from the repository root: python -m src.preprocessing
Only data/processed/maqam_v1 is written. Raw bytes are never changed.
"""

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
import statistics

MAQAMS = ("Bayati", "Rast")
ALL_MAQAMS = {"Ajam", "Bayati", "Hijaz", "Huzam", "Kurd", "Nahawand", "Rast", "Saba"}
SPLITS = ("train", "validation", "test")
RATIOS = (0.8, 0.1, 0.1)
SEED = 42
MIN_CONTEXT = 1
MAX_CONTEXT = 16
VOCABULARY = ["<PAD>"] + [f"{d}:{t}" for d in "abcdefg" for t in range(1, 9)]
TOKEN_TO_ID = {token: i for i, token in enumerate(VOCABULARY)}


def digest(value):
    return hashlib.sha256(value).hexdigest()


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2) + "\n").encode("utf-8")


def raw_manifest(root):
    """Fingerprint AMICOR archives and the corpus files used by read_slots.

    Other datasets in data/raw must not alter AMICOR provenance metadata.
    All maqams/instruments remain covered, including material outside v1 scope.
    """
    root = Path(root)
    raw = root / "data/raw"
    paths = [raw / "amicor_by_maqam.rar", raw / "amicor_clean_corpus.zip"]
    paths.extend((raw / "amicor_maqam_extracted").rglob("*_FullCorpus_*.txt"))
    return {p.relative_to(root).as_posix(): digest(p.read_bytes())
            for p in sorted(paths) if p.is_file()}


def structural_issues(text):
    tokens = text.split()
    issues = []
    if not tokens:
        return ["empty slot"]
    if len(tokens) % 2:
        issues.append("odd token count")
    if set(tokens[::2]) - set("abcdefg"):
        issues.append("unexpected token at degree position")
    if set(tokens[1::2]) - set("12345678"):
        issues.append("unexpected token at duration position")
    return issues


def events(text):
    if structural_issues(text):
        raise ValueError("Cannot tokenize a structurally irregular or empty phrase")
    tokens = text.split()
    return [f"{degree}:{duration}" for degree, duration in zip(tokens[::2], tokens[1::2])]


def read_slots(root):
    """Keep blank slots and 1-based physical lines; ignore separators only.

    pair_id refers to the original maqam-local slot, shared by vocal and oud.
    It does not assert a verified mapping to clean ZIP line numbers.
    """
    paths = sorted((root / "data/raw/amicor_maqam_extracted").rglob("*_FullCorpus_*.txt"))
    assert len(paths) == 16, f"Expected 16 maqam files, found {len(paths)}"
    records, seen = [], set()
    for path in paths:
        maqam, instrument = path.stem.split("_FullCorpus_")
        assert maqam in ALL_MAQAMS and instrument in {"Oud", "Vocal"}
        assert (maqam, instrument) not in seen, "Ambiguous source files"
        seen.add((maqam, instrument))
        lines = path.read_text(encoding="utf-8-sig").splitlines()
        assert len(lines) % 2 == 0
        assert all(line.strip() == "[NewSentence]" for line in lines[1::2]), "Unexpected separator layout"
        for slot, text in enumerate(lines[::2], 1):
            assert text.strip() != "[NewSentence]"
            issues = structural_issues(text)
            selected = maqam in MAQAMS and instrument == "Oud"
            status = ("excluded_irregular" if issues else "candidate") if selected else "outside_scope"
            records.append({
                "source_id": f"{maqam}:{instrument}:{slot:05d}",
                "pair_id": f"{maqam}:{slot:05d}", "maqam": maqam,
                "instrument": instrument, "source_path": path.relative_to(root).as_posix(),
                "source_line": 2 * slot - 1, "phrase_slot": slot,
                "raw_sequence": text, "normalized": " ".join(text.split()),
                "issues": issues, "status": status,
            })
    assert seen == {(m, i) for m in ALL_MAQAMS for i in ("Oud", "Vocal")}
    return records


def describe_lengths(lengths):
    return {"min": min(lengths), "max": max(lengths), "mean": statistics.mean(lengths),
            "median": statistics.median(lengths)}


def prepare(records):
    """One retained phrase per (maqam, normalized string), with all source IDs."""
    candidates = [r for r in records if r["status"] == "candidate"]
    grouped = defaultdict(list)
    for record in candidates:
        grouped[(record["maqam"], record["normalized"])].append(record)
    phrases = []
    for (maqam, normalized), sources in sorted(grouped.items()):
        sequence = events(normalized)
        representative = sources[0]["source_id"]
        for index, source in enumerate(sources):
            source["status"] = "retained" if index == 0 else "duplicate_within_maqam"
            source["retained_phrase_id"] = representative
        phrases.append({"phrase_id": representative, "maqam": maqam,
                        "normalized": normalized, "content_sha256": digest(normalized.encode()),
                        "source_ids": [s["source_id"] for s in sources],
                        "events": [{"degree": e[0], "duration_category": int(e[2])} for e in sequence],
                        "event_tokens": sequence, "token_ids": [TOKEN_TO_ID[e] for e in sequence]})
    analysis = {}
    for maqam in MAQAMS:
        valid = [r for r in candidates if r["maqam"] == maqam]
        unique = [p for p in phrases if p["maqam"] == maqam]
        frequencies = Counter(r["normalized"] for r in valid)
        all_selected = [r for r in records if r["maqam"] == maqam and r["instrument"] == "Oud"]
        analysis[maqam] = {
            "total_slots": len(all_selected), "valid_before_deduplication": len(valid),
            "unique_phrases": len(unique), "duplicate_groups": sum(n > 1 for n in frequencies.values()),
            "duplicate_extra_occurrences": len(valid) - len(unique),
            "lengths_before_deduplication": describe_lengths([len(events(r["normalized"])) for r in valid]),
            "lengths_after_deduplication": describe_lengths([len(p["event_tokens"]) for p in unique]),
        }
        for name, sequences in (("before_deduplication", [events(r["normalized"]) for r in valid]),
                                ("after_deduplication", [p["event_tokens"] for p in unique])):
            flat = [event for sequence in sequences for event in sequence]
            analysis[maqam][name] = {"events": dict(sorted(Counter(flat).items())),
                                    "degrees": dict(sorted(Counter(e[0] for e in flat).items())),
                                    "duration_categories": dict(sorted(Counter(e[2] for e in flat).items()))}
    by_content = defaultdict(list)
    for phrase in phrases:
        by_content[phrase["normalized"]].append(phrase)
    conflicts = [{"content_sha256": group[0]["content_sha256"], "normalized": text,
                  "phrase_ids": [p["phrase_id"] for p in group],
                  "maqams": [p["maqam"] for p in group]}
                 for text, group in sorted(by_content.items()) if len(group) > 1]
    return phrases, analysis, conflicts


def assign_splits(phrases, seed=SEED):
    """Shuffle exact-content groups, then greedily balance per-maqam targets.

    Each group stays intact across labels. Choose the split minimizing the
    change in squared per-maqam count error, scaled by target count. This is
    approximate stratification, not an exact optimizer. No phrase length or
    outcome metric influences assignment.
    """
    groups = defaultdict(list)
    for phrase in phrases:
        groups[phrase["normalized"]].append(phrase)
    items = sorted(groups.items())
    random.Random(seed).shuffle(items)
    totals = Counter(p["maqam"] for p in phrases)
    targets = {s: {m: totals[m] * ratio for m in MAQAMS} for s, ratio in zip(SPLITS, RATIOS)}
    counts = {s: Counter() for s in SPLITS}
    assignments = {}
    for _, group in items:
        additions = Counter(p["maqam"] for p in group)
        def cost(split):
            return sum(((counts[split][m] + additions[m] - targets[split][m]) ** 2
                        - (counts[split][m] - targets[split][m]) ** 2)
                       / max(targets[split][m], 1) for m in MAQAMS)
        split = min(SPLITS, key=cost)
        counts[split].update(additions)
        for phrase in group:
            assignments[phrase["phrase_id"]] = split
    return assignments


def iter_examples(phrases, min_context=MIN_CONTEXT, max_context=MAX_CONTEXT):
    """One example per next-event position; no BOS/EOS or padding is added.

    Minimum 1 event keeps short phrases usable; a 16-event cap limits LSTM
    input size on this small corpus. These are preset prototype choices, not
    tuned on held-out data. One-event phrases remain in splits but yield zero
    examples. Later models may select a suffix of the stored context.
    """
    if not 1 <= min_context <= max_context:
        raise ValueError("Require 1 <= minimum context <= maximum context")
    for phrase in phrases:
        for position in range(min_context, len(phrase["token_ids"])):
            start = max(0, position - max_context)
            yield {"example_id": f"{phrase['phrase_id']}:{position:04d}",
                   "phrase_id": phrase["phrase_id"], "maqam": phrase["maqam"],
                   "split": phrase["split"], "context_start": start,
                   "target_position": position, "input_context": phrase["token_ids"][start:position],
                   "target_next_event": phrase["token_ids"][position]}


def validate(records, phrases, assignments):
    """Fail loudly on corpus drift, ID loss, invalid events, or leakage."""
    assert len(records) == 13952
    assert len({r["source_id"] for r in records}) == len(records)
    assert sum(bool(r["normalized"]) for r in records) == 13935
    irregular = [r for r in records if r["normalized"] and r["issues"]]
    assert Counter((r["maqam"], r["instrument"]) for r in irregular) == {
        ("Nahawand", "Oud"): 112, ("Nahawand", "Vocal"): 84, ("Rast", "Oud"): 2}
    assert all(set(r["normalized"].split()) <= set("abcdefg12345678") for r in irregular)
    empty = [r for r in records if not r["normalized"]]
    assert len(empty) == 17 and all(r["maqam"] == "Ajam" and r["instrument"] == "Vocal" for r in empty)
    pair_counts = Counter(r["pair_id"] for r in records)
    assert len(pair_counts) == 6976 and set(pair_counts.values()) == {2}
    selected_valid = Counter(r["maqam"] for r in records if r["status"] in {"retained", "duplicate_within_maqam"})
    assert selected_valid == {"Rast": 1002, "Bayati": 988}
    assert len(assignments) == len(phrases)
    source_lookup = {r["source_id"]: r for r in records}
    referenced = []
    content_splits = defaultdict(set)
    for phrase in phrases:
        assert phrase["maqam"] in MAQAMS
        assert phrase["event_tokens"] == events(phrase["normalized"])
        assert phrase["token_ids"] == [TOKEN_TO_ID[e] for e in events(phrase["normalized"])]
        assert phrase["phrase_id"] == phrase["source_ids"][0]
        for source_id in phrase["source_ids"]:
            source = source_lookup[source_id]
            assert source["normalized"] == phrase["normalized"] and source["maqam"] == phrase["maqam"]
            assert source["retained_phrase_id"] == phrase["phrase_id"]
            referenced.append(source_id)
        assert phrase["split"] == assignments[phrase["phrase_id"]] in SPLITS
        content_splits[phrase["normalized"]].add(phrase["split"])
    assert len(referenced) == len(set(referenced)) == 1990
    assert all(len(splits) == 1 for splits in content_splits.values())



def validate_test_freeze(root, phrases, seed):
    """Require the reviewed, version-controlled test identity before any export."""
    path = root / "configs/maqam_v1/test_freeze.json"
    try:
        expected = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise RuntimeError(f"Cannot read frozen test manifest: {path}") from exc
    freeze = {"seed": seed, "test_phrases": [
        {"phrase_id": p["phrase_id"], "maqam": p["maqam"],
         "content_sha256": digest(p["normalized"].encode("utf-8"))}
        for p in phrases if p["split"] == "test"]}
    if expected != freeze:
        raise RuntimeError("Frozen test set differs. Use a new version directory for a reviewed dataset revision.")
    if Counter(p["split"] for p in phrases) != {"train": 1584, "validation": 198, "test": 198}:
        raise RuntimeError("Frozen maqam_v1 split counts differ; expected 1584/198/198.")
    return freeze


def run_pipeline(root, seed=SEED, export=True):
    root = Path(root).resolve()
    before = raw_manifest(root)
    assert before, "Raw data not found; execute Notebook 01 first"
    records = read_slots(root)
    phrases, analysis, conflicts = prepare(records)
    assignments = assign_splits(phrases, seed)
    assert assignments == assign_splits(list(reversed(phrases)), seed), "Unstable split ordering"
    for phrase in phrases:
        phrase["split"] = assignments[phrase["phrase_id"]]
    freeze = validate_test_freeze(root, phrases, seed)
    validate(records, phrases, assignments)
    # Independently reconstruct parsing, deduplication, and assignment.
    repeated, repeated_analysis, repeated_conflicts = prepare(read_slots(root))
    repeated_assignments = assign_splits(repeated, seed)
    for phrase in repeated:
        phrase["split"] = repeated_assignments[phrase["phrase_id"]]
    assert phrases == repeated and analysis == repeated_analysis and conflicts == repeated_conflicts
    lookup = {p["phrase_id"]: p for p in phrases}
    example_counts = {split: Counter() for split in SPLITS}
    example_hash = hashlib.sha256()
    example_count = 0
    for example in iter_examples(phrases):
        phrase = lookup[example["phrase_id"]]
        start, position = example["context_start"], example["target_position"]
        assert 0 <= start < position < len(phrase["token_ids"])
        assert example["input_context"] == phrase["token_ids"][start:position]
        assert 1 <= len(example["input_context"]) <= MAX_CONTEXT
        assert example["target_next_event"] == phrase["token_ids"][position]
        assert example["maqam"] == phrase["maqam"] and example["split"] == phrase["split"]
        assert all(1 <= token <= 56 for token in example["input_context"] + [example["target_next_event"]])
        example_counts[example["split"]][example["maqam"]] += 1
        example_hash.update(json_bytes(example))
        example_count += 1
    assert example_count == sum(max(0, len(p["token_ids"]) - MIN_CONTEXT) for p in phrases)
    repeated_hash = hashlib.sha256()
    for example in iter_examples(repeated):
        repeated_hash.update(json_bytes(example))
    assert example_hash.hexdigest() == repeated_hash.hexdigest()
    summary = {"schema_version": 1, "seed": seed, "instrument": "Oud", "maqams": list(MAQAMS),
               "split_ratios": dict(zip(SPLITS, RATIOS)), "min_context": MIN_CONTEXT,
               "max_context": MAX_CONTEXT, "analysis": analysis,
               "cross_maqam_shared_unique_phrases": len(conflicts),
               "global_unique_symbolic_phrases": len({p["normalized"] for p in phrases}),
               "clean_labelled_phrases": len(phrases),
               "excluded_selected_irregular": 2, "outside_scope_irregular_untouched": 196,
               "empty_slots_preserved": 17,
               "single_event_phrases_without_examples": sum(len(p["token_ids"]) == 1 for p in phrases),
               "splits": {s: {"phrases": sum(p["split"] == s for p in phrases),
                              "by_maqam": dict(Counter(p["maqam"] for p in phrases if p["split"] == s)),
                              "examples": sum(example_counts[s].values()),
                              "examples_by_maqam": dict(example_counts[s])} for s in SPLITS},
               "validation": {"corpus_counts": True, "symbolic_validity": True,
                              "source_tracking": True, "pair_slots_preserved": True,
                              "no_exact_phrase_leakage": True, "example_boundaries": True,
                              "reproducible_pipeline": True, "raw_unchanged": True},
               "limitations": ["Exact matching does not detect transposed or near-duplicate phrases.",
                               "Maqam labels on shared strings are retained, not resolved as errors.",
                               "Phrase splits do not guarantee performer or recording independence.",
                               "Context length is a preset prototype choice; no model has been evaluated."]}
    if export:
        output = root / "data/processed/maqam_v1"
        output.mkdir(parents=True, exist_ok=True)
        def write_json(name, value):
            (output / name).write_bytes(json_bytes(value))
        def write_jsonl(name, values):
            with (output / name).open("w", encoding="utf-8", newline="\n") as handle:
                for value in values:
                    handle.write(json.dumps(value, ensure_ascii=False, sort_keys=True) + "\n")
        # Refuse to silently change the frozen test membership or its content.
        freeze_path = output / "test_freeze.json"
        if freeze_path.exists() and json.loads(freeze_path.read_text(encoding="utf-8")) != freeze:
            raise RuntimeError("Frozen test set differs. Use a new version directory for a reviewed dataset revision.")
        write_json("test_freeze.json", freeze)
        write_jsonl("source_slots.jsonl", records)
        write_jsonl("cleaned_sequences.jsonl", phrases)
        audit = [r for r in records if r["issues"] or r["status"] == "duplicate_within_maqam"]
        write_jsonl("cleaning_audit.jsonl", audit)
        write_json("cross_maqam_conflicts.json", conflicts)
        for split in SPLITS:
            write_jsonl(f"{split}_phrases.jsonl", (p for p in phrases if p["split"] == split))
            write_jsonl(f"{split}_examples.jsonl", (e for e in iter_examples(phrases) if e["split"] == split))
        write_json("vocabulary.json", {"token_to_id": TOKEN_TO_ID, "maqam_to_id": {"Bayati": 0, "Rast": 1},
                   "definition": "Fixed Cartesian product a-g x 1-8, degree-major order; 0 reserved for padding.",
                   "fitted_on_data": False, "padding_in_exported_examples": False})
        write_json("metadata.json", {"source": "https://github.com/FadiGhawanmeh/AMICOR",
                   "raw_sha256": before, "source_id_scheme": "maqam:instrument:1-based original phrase slot",
                   "normalization": "Whitespace splitting/joining only; musical tokens unchanged.",
                   "split_method": "Seeded exact-content group shuffle and greedy per-maqam target balancing.",
                   "deduplication": "Within maqam only; retain all source IDs. Shared strings across labels stay in one split.",
                   "example_generator": "src.preprocessing.iter_examples; one target per position after first event",
                   "events": "Relative scale degree and ordinal duration category; no absolute pitch or beat mapping.",
                   "test_policy": "Frozen test membership and content; reserve for final model evaluation."})
        write_json("summary.json", summary)
        artifacts = {p.name: digest(p.read_bytes()) for p in sorted(output.iterdir())
                     if p.is_file() and p.name != "artifact_manifest.json"}
        write_json("artifact_manifest.json", artifacts)
    assert before == raw_manifest(root), "Raw dataset changed during preprocessing"
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    print(json.dumps(run_pipeline(args.root), indent=2))
