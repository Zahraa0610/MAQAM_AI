"""Matched audio <-> MIDI pipeline: cached f0 extraction, alignment, note-level intonation, gates G1-G3.

Manifest CSV columns (private, never committed):
    audio_path, midi_source, midi_member, performance_id, maqam, tonic_midi, group, instrument
  midi_source = path to a ZIP (e.g. data/raw/taqasim/taqasim_midi.zip) or a .mid file
  midi_member = member name inside the ZIP (empty for a plain .mid)
Taqasim test performances are refused (sources.assert_not_test) before anything is decoded.

Run:  python -m src.audio_microtonality.matched --manifest <csv> [--methods pyin crepe_full]
      python -m src.audio_microtonality.matched --stimulus      (the TaqasimMocap stimulus pair)
Out:  models/audio_microtonality/matched/<performance_id>/{notes.csv, gates.json, contour figure}
      cache: models/audio_microtonality/cache/<audio sha256>_<method>.npz (resume-safe)
"""

import argparse
import csv
import hashlib
import io
import json
import zipfile
from collections import defaultdict
from pathlib import Path

import numpy as np

from src.audio_microtonality import align as A
from src.audio_microtonality import pitch as P
from src.audio_microtonality import sources as S

CACHE = S.OUT / 'cache'
OUT = S.OUT / 'matched'
STIMULUS_MARKER_PITCH = 96   # sync clicks at 0 s and 389.5 s in FullStimulusMIDI.mid


def _bytes(path_or_zip, member=None):
    if member:
        with zipfile.ZipFile(path_or_zip) as z:
            return z.read(member)
    return Path(path_or_zip).read_bytes()


def cached_contour(audio_bytes, method, sr=22050):
    """f0 contour for `method` in {'pyin', 'crepe_full', 'crepe_tiny'}, cached by audio SHA-256."""
    CACHE.mkdir(parents=True, exist_ok=True)
    key = hashlib.sha256(audio_bytes).hexdigest()[:16]
    path = CACHE / f'{key}_{method}.npz'
    if path.exists():
        return P.Contour.from_arrays(method, np.load(path)), True
    y, sr = P.load_audio(io.BytesIO(audio_bytes), sr)
    c = P.track_pyin(y, sr) if method == 'pyin' else P.track_crepe(y, sr, model=method.split('_', 1)[1])
    np.savez_compressed(path, **c.to_arrays())
    return c, False


def note_measurements(notes, contour, warp, min_conf):
    m = P.fix_octave_jumps(contour.midi())
    rows = []
    for i, n in enumerate(notes):
        a, b = float(warp(n['onset'])), float(warp(n['offset']))
        r = P.stable_note_pitch(contour.times, m, contour.confidence, a, b, n['pitch'], min_conf=min_conf)
        rows.append({'index': i, 'pitch': n['pitch'], 'onset_midi': n['onset'], 'offset_midi': n['offset'],
                     'onset_audio': a, 'offset_audio': b, 'dur': n['offset'] - n['onset'],
                     'stable_cents': None if r is None else r['stable_cents'],
                     'iqr_cents': None if r is None else r['iqr_cents'],
                     'frames': 0 if r is None else r['frames']})
    return rows


def gates(rows, notes, contour, warp, min_conf, tonic_pc=None, half_flat_pcs=()):
    """Gates G1-G3 for one recording (definitions in configs/audio_microtonality/go_no_go_v1.json)."""
    m = P.fix_octave_jumps(contour.midi())
    long_rows = [r for r in rows if r['dur'] >= 0.15]
    measured = [r for r in long_rows if r['stable_cents'] is not None]
    coverage = len(measured) / max(1, len(long_rows))
    agree, n_agree = A.pitch_class_agreement(notes, contour.times, m, contour.confidence, warp=warp, min_conf=min_conf)
    rng = np.random.default_rng(0)
    chance = float(np.nanmean([A.pitch_class_agreement(notes, contour.times, m, contour.confidence, warp=warp,
                                                       offset_s=s, min_conf=min_conf)[0]
                               for s in rng.uniform(20, 100, 5)]))
    by_pc = defaultdict(list)
    for r in measured:
        if abs(r['stable_cents']) <= 100:
            by_pc[r['pitch'] % 12].append(r['stable_cents'])
    pcs = {pc: {'n': len(v), 'median': float(np.median(v)), 'iqr': float(np.subtract(*np.percentile(v, [75, 25]))),
                'sd': float(np.std(v))} for pc, v in sorted(by_pc.items()) if len(v) >= 5}
    ref = float(np.median([d['median'] for d in pcs.values()])) if pcs else float('nan')
    all_near_ref = bool(pcs) and all(abs(d['median'] - ref) <= 10 for d in pcs.values())
    spreads = [d['iqr'] for d in pcs.values()]
    g1 = bool(pcs) and not all_near_ref and (np.median(spreads) > 3 if spreads else False)
    return {'G1_acoustic_like': g1, 'G1_detail': {'per_pitch_class': pcs, 'reference_median_cents': ref,
                                                  'all_within_10c_of_reference': all_near_ref,
                                                  'median_within_pc_iqr': float(np.median(spreads)) if spreads else None},
            'G2_coverage': coverage, 'G2_pass': coverage >= 0.60,
            'G3_agreement': agree, 'G3_chance': chance, 'G3_notes': n_agree,
            'G3_pass': bool(agree >= 0.75 and agree >= 3 * chance)}


def process(audio_bytes, midi_bytes, pid, methods=('pyin',), min_conf=0.5, drop_pitch=None, figure=True):
    import mido
    from src import taqasim as T
    S.assert_not_test([pid, hashlib.sha256(midi_bytes).hexdigest()])
    notes = [n for n in T.extract_notes(mido.MidiFile(file=io.BytesIO(midi_bytes))) if n['pitch'] != drop_pitch]
    y, sr = P.load_audio(io.BytesIO(audio_bytes), 22050)
    warp, path = A.dtw_align(notes, y, sr)
    out_dir = OUT / pid.replace(':', '_')
    out_dir.mkdir(parents=True, exist_ok=True)
    report = {'performance_id': pid, 'notes': len(notes), 'audio_seconds': len(y) / sr, 'methods': {}}
    for method in methods:
        contour, cached = cached_contour(audio_bytes, method)
        for thr in sorted({min_conf, 0.1}):
            rows = note_measurements(notes, contour, warp, thr)
            g = gates(rows, notes, contour, warp, thr)
            report['methods'][f'{method}@conf{thr}'] = {'cached': cached, 'voiced_share': float(contour.voiced.mean()),
                                                         'reliable_frame_share': float((contour.voiced & (contour.confidence >= thr)).mean()),
                                                         **g}
            with open(out_dir / f'notes_{method}_conf{thr}.csv', 'w', newline='', encoding='utf-8') as fh:
                w = csv.DictWriter(fh, fieldnames=list(rows[0]))
                w.writeheader()
                w.writerows(rows)
        if figure:
            contour_figure(contour, notes, warp, out_dir / f'contour_{method}.png', pid)
    (out_dir / 'gates.json').write_text(json.dumps(report, indent=1, ensure_ascii=False), encoding='utf-8')
    return report


def contour_figure(contour, notes, warp, path, title, span=None):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    m = P.fix_octave_jumps(contour.midi())
    if span is None:   # densest 12-second window of written E/B notes (pitch classes 4 and 11)
        starts = [float(warp(n['onset'])) for n in notes if n['pitch'] % 12 in (4, 11)] or [float(warp(notes[0]['onset']))]
        best = max(starts, key=lambda s: sum(s <= t < s + 12 for t in starts))
        span = (best - 1, best + 11)
    sel = (contour.times >= span[0]) & (contour.times <= span[1])
    fig, ax = plt.subplots(figsize=(11, 4))
    for n in notes:
        a, b = float(warp(n['onset'])), float(warp(n['offset']))
        if b < span[0] or a > span[1]:
            continue
        ax.hlines(n['pitch'], a, b, color='tab:blue' if n['pitch'] % 12 not in (4, 11) else 'tab:red', lw=5, alpha=0.35)
    ok = sel & (contour.confidence >= 0.1)
    folded = m.copy()
    ax.scatter(contour.times[ok], folded[ok], s=3, c=contour.confidence[ok], cmap='Greys', vmin=0, vmax=1)
    ax.set_xlim(*span)
    ax.set_xlabel('audio time (s)')
    ax.set_ylabel('MIDI pitch (continuous)')
    ax.set_title(f'{title} [{contour.method}]: tracked f0 (dots, darker = more confident) vs aligned MIDI notes '
                 '(bars; red = written E/B)', fontsize=9)
    ax.grid(axis='y', alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=130)
    plt.close(fig)


def run_stimulus(methods):
    z = S.MOCAP_ZIP
    if S.sha256_file(z) != S.MOCAP_ZIP_SHA256:
        raise ValueError('stimulus archive hash mismatch')
    audio = _bytes(z, 'stimuli mp3 midi and nmat/FullStimulus.mp3')
    midi = _bytes(z, 'stimuli mp3 midi and nmat/FullStimulusMIDI.mid')
    return process(audio, midi, 'mocap_full_stimulus', methods=methods, drop_pitch=STIMULUS_MARKER_PITCH)


def run_manifest(manifest, methods):
    reports = []
    with open(manifest, encoding='utf-8') as fh:
        rows = list(csv.DictReader(fh))
    S.assert_not_test([r['performance_id'] for r in rows])
    for r in rows:
        reports.append(process(Path(r['audio_path']).read_bytes(), _bytes(r['midi_source'], r.get('midi_member') or None),
                               r['performance_id'], methods=methods))
    return reports


def main(argv=None):
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    g = ap.add_mutually_exclusive_group(required=True)
    g.add_argument('--manifest')
    g.add_argument('--stimulus', action='store_true')
    ap.add_argument('--methods', nargs='+', default=['pyin', 'crepe_full'])
    args = ap.parse_args(argv)
    rep = run_stimulus(args.methods) if args.stimulus else run_manifest(args.manifest, args.methods)
    print(json.dumps(rep, indent=1, ensure_ascii=False)[:6000])


if __name__ == '__main__':
    main()
