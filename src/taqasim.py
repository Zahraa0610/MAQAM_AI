"""Read-only exploration helpers for the Taqasim MIDI dataset (Notebook 03).

Nothing here trains a model or writes processed data. Functions read the
original ZIP archive directly, so raw bytes are never extracted or changed.

Source: https://github.com/FadiGhawanmeh/TaqasimDataset (pinned commit below).
"""

from collections import Counter, defaultdict
import hashlib
import io
from pathlib import PurePosixPath
import statistics
import zipfile

import mido

SOURCE_REPO = "https://github.com/FadiGhawanmeh/TaqasimDataset"
SOURCE_COMMIT = "95877b9"
ARCHIVE_NAME = "All taqasim MIDI files.zip"
ARCHIVE_URL = ("https://raw.githubusercontent.com/FadiGhawanmeh/TaqasimDataset/"
               f"{SOURCE_COMMIT}/All%20taqasim%20MIDI%20files.zip")
ARCHIVE_SHA256 = "1fbe826a5e3c01407b997645e7901adae4c753e444a922815fa9f50598d989c6"

# Folder spellings in the archive -> one canonical name. Every spelling must be
# listed explicitly so an unexpected folder fails loudly instead of being guessed.
PERFORMER_SETS = {"Taqasim Rami MIDI": "Rami", "Taqasim johnny MIDI": "Johnny"}
MAQAM_FOLDERS = {
    "Ajjam": ("Ajam", None), "ajam do": ("Ajam", "do"),
    "Bayati": ("Bayati", None), "bayati re": ("Bayati", "re"),
    "HIJAAZ": ("Hijaz", None), "hijaz re": ("Hijaz", "re"),
    "huzam mi nos bemol": ("Huzam", "mi half-flat"),
    "Kord": ("Kurd", None), "kurd re": ("Kurd", "re"),
    "nahawand": ("Nahawand", None), "nahawand sol": ("Nahawand", "sol"),
    "Raaast": ("Rast", None), "rast do": ("Rast", "do"),
    "saba": ("Saba", None), "saba re": ("Saba", "re"),
    "sika": ("Sikah", None),
}
INSTRUMENT_FOLDERS = {
    "acc": "accordion", "accordion": "accordion",
    "kanoun": "qanun", "kanoon": "qanun", "knoun": "qanun", "knon": "qanun", "qanun": "qanun",
    "kaman": "violin", "violin": "violin",   # kaman is the Arabic name for violin
    "nay": "nay", "naay": "nay", "ny": "nay",
    "oud": "oud",
}
PITCH_NAMES = ("C", "C#", "D", "Eb", "E", "F", "F#", "G", "Ab", "A", "Bb", "B")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def parse_path(name):
    """Split an archive member path into labelled metadata.

    Expected layout: <root>/<performer set>/<maqam>/<instrument>/[subfolder/]<file>.mid
    """
    parts = PurePosixPath(name).parts
    if len(parts) < 5:
        raise ValueError(f"Unexpected archive layout: {name}")
    performer = PERFORMER_SETS[parts[1]]
    maqam, tonic_label = MAQAM_FOLDERS[parts[2]]
    instrument = INSTRUMENT_FOLDERS[parts[3].lower()]
    return {"performer_set": performer, "maqam": maqam, "tonic_label": tonic_label,
            "instrument": instrument, "maqam_folder": parts[2], "instrument_folder": parts[3],
            "subfolder": "/".join(parts[4:-1]) or None, "file_name": parts[-1]}


def inventory(zip_path):
    """One row per .mid member: provenance, byte hash, and whether it parses."""
    rows = []
    with zipfile.ZipFile(zip_path) as archive:
        members = sorted(n for n in archive.namelist() if n.lower().endswith((".mid", ".midi")))
        for index, name in enumerate(members):
            data = archive.read(name)
            row = {"source_id": f"taqasim:{index:04d}", "archive_path": name,
                   "bytes": len(data), "sha256": sha256(data), **parse_path(name)}
            try:
                mido.MidiFile(file=io.BytesIO(data))
                row["parse_error"] = None
            except Exception as exc:  # report, never crash on one bad file
                row["parse_error"] = f"{type(exc).__name__}: {exc}"
            rows.append(row)
    return rows


def read_midi(data):
    """Return a MidiFile from bytes."""
    return mido.MidiFile(file=io.BytesIO(data))


def structure(midi):
    """Header- and message-level facts about one file (no musical interpretation)."""
    types = Counter(msg.type for track in midi.tracks for msg in track)
    note_tracks = [i for i, t in enumerate(midi.tracks)
                   if any(m.type == "note_on" and m.velocity > 0 for m in t)]
    channels = sorted({m.channel for t in midi.tracks for m in t
                       if m.type == "note_on" and m.velocity > 0})
    tempos = [m.tempo for t in midi.tracks for m in t if m.type == "set_tempo"]
    signatures = sorted({(m.numerator, m.denominator) for t in midi.tracks for m in t
                         if m.type == "time_signature"})
    bend_range = sorted({m.value for t in midi.tracks for m in t
                         if m.type == "control_change" and m.control == 6})
    return {"midi_type": midi.type, "ticks_per_beat": midi.ticks_per_beat,
            "tracks": len(midi.tracks), "tracks_with_notes": len(note_tracks),
            "note_channels": channels, "tempo_events": len(tempos),
            "bpm_values": sorted({round(mido.tempo2bpm(t), 2) for t in tempos}),
            "time_signatures": signatures, "pitchwheel_messages": types["pitchwheel"],
            "nonzero_pitchwheel_messages": sum(1 for t in midi.tracks for m in t
                                               if m.type == "pitchwheel" and m.pitch != 0),
            "rpn_data_entry_values": bend_range, "program_changes": types["program_change"],
            "control_changes": types["control_change"]}


def extract_notes(midi):
    """Pair note-on/off messages into notes with times in seconds.

    mido's merged iteration applies the file's tempo map, so `time` is seconds.
    A note-on with velocity 0 counts as a note-off. Repeated note-ons of the
    same pitch and channel close the earlier note first (no stacking). The
    pitch-bend value active on that channel at onset is stored with each note.
    """
    now, active, notes, bend = 0.0, {}, [], defaultdict(int)
    for msg in midi:
        now += msg.time
        if msg.type == "pitchwheel":
            bend[msg.channel] = msg.pitch
        elif msg.type in ("note_on", "note_off"):
            key = (msg.channel, msg.note)
            is_on = msg.type == "note_on" and msg.velocity > 0
            if key in active:
                start, velocity, onset_bend = active.pop(key)
                notes.append({"onset": start, "offset": now, "pitch": msg.note,
                              "velocity": velocity, "channel": msg.channel,
                              "onset_bend": onset_bend})
            if is_on:
                active[key] = (now, msg.velocity, bend[msg.channel])
    for (channel, pitch), (start, velocity, onset_bend) in active.items():
        notes.append({"onset": start, "offset": now, "pitch": pitch, "velocity": velocity,
                      "channel": channel, "onset_bend": onset_bend, "unterminated": True})
    notes.sort(key=lambda n: (n["onset"], n["pitch"]))
    return notes


def polyphony(notes, tolerance=0.0):
    """Max simultaneous notes, and how many notes overlap the next note.

    Overlap of up to `tolerance` seconds is ignored (legato playing on a keyboard
    usually leaves a few milliseconds of overlap that is not a chord).
    """
    points = []
    for n in notes:
        points.append((n["onset"], 1))
        points.append((max(n["onset"], n["offset"] - tolerance), -1))
    points.sort(key=lambda p: (p[0], p[1]))  # offsets before onsets at equal time
    level = peak = 0
    for _, step in points:
        level += step
        peak = max(peak, level)
    overlaps = [max(0.0, a["offset"] - b["onset"]) for a, b in zip(notes, notes[1:])]
    simultaneous_onsets = sum(1 for a, b in zip(notes, notes[1:]) if b["onset"] - a["onset"] <= 0.01)
    return {"max_simultaneous": peak,
            "overlapping_pairs": sum(o > tolerance for o in overlaps),
            "simultaneous_onsets_10ms": simultaneous_onsets,
            "median_overlap_s": statistics.median([o for o in overlaps if o > 0]) if any(overlaps) else 0.0}


def interval_fingerprint(notes):
    """Transposition-invariant melody signature: successive pitch intervals."""
    pitches = [n["pitch"] for n in notes]
    return tuple(b - a for a, b in zip(pitches, pitches[1:]))


def ngram_set(sequence, n=8):
    return {sequence[i:i + n] for i in range(len(sequence) - n + 1)}


def jaccard(a, b):
    return len(a & b) / len(a | b) if a or b else 0.0


def summarize_file(row, data):
    """All per-file measurements used in Notebook 03, from the raw bytes."""
    midi = read_midi(data)
    notes = extract_notes(midi)
    poly = polyphony(notes)
    poly_50ms = polyphony(notes, tolerance=0.05)
    played = (max(n["offset"] for n in notes) - notes[0]["onset"]) if notes else 0.0
    return {**row, **structure(midi), "notes": len(notes),
            "file_length_s": midi.length, "played_s": played,
            "max_simultaneous": poly["max_simultaneous"],
            "max_simultaneous_50ms": poly_50ms["max_simultaneous"],
            "overlapping_pairs": poly["overlapping_pairs"],
            "overlapping_pairs_50ms": poly_50ms["overlapping_pairs"],
            "simultaneous_onsets_10ms": poly["simultaneous_onsets_10ms"],
            "notes_bent_at_onset": sum(n["onset_bend"] != 0 for n in notes),
            "unterminated_notes": sum(bool(n.get("unterminated")) for n in notes),
            "lowest_pitch": min((n["pitch"] for n in notes), default=None),
            "highest_pitch": max((n["pitch"] for n in notes), default=None),
            "final_pitch_class": PITCH_NAMES[notes[-1]["pitch"] % 12] if notes else None}


def note_signature(notes):
    """Hash of (rounded onset, pitch) pairs: same music even if bytes differ."""
    text = ";".join(f"{n['onset']:.3f}:{n['pitch']}" for n in notes)
    return sha256(text.encode())


def near_duplicate_pairs(note_lists, n=8, threshold=0.2):
    """All file pairs whose interval n-gram sets overlap above `threshold`.

    Interval n-grams ignore transposition, so a copied passage played in a
    different register is still found. This is O(files^2) but only ~700 files.
    """
    keys = sorted(k for k, v in note_lists.items() if len(v) > n)
    grams = {k: ngram_set(interval_fingerprint(note_lists[k]), n) for k in keys}
    pairs = []
    for i, a in enumerate(keys):
        for b in keys[i + 1:]:
            score = jaccard(grams[a], grams[b])
            if score >= threshold:
                pairs.append((a, b, score))
    return sorted(pairs, key=lambda p: -p[2])


def monophonic_reduction_effect(notes, onset_window=0.01):
    """Count what the simplest monophonic rule would change, without applying it.

    Rule previewed: notes starting within `onset_window` of the previous onset are
    a 'cluster' (only one would be kept); any other overlap is cut at the next onset.
    """
    clustered = sum(1 for a, b in zip(notes, notes[1:]) if b["onset"] - a["onset"] <= onset_window)
    truncated = sum(1 for a, b in zip(notes, notes[1:])
                    if b["onset"] - a["onset"] > onset_window and a["offset"] > b["onset"])
    return {"notes": len(notes), "would_drop_in_clusters": clustered,
            "would_truncate": truncated}
