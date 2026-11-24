"""Read-only audit of microtonal information in the original Taqasim MIDI archive.

Reads data/raw/taqasim/taqasim_midi.zip directly (nothing is extracted or written
back) and reports, for every .mid member:
  * pitch-wheel messages (count, non-zero count, value range),
  * RPN 0 (pitch-bend sensitivity) set-ups via CC101/CC100 + CC6/CC38,
  * SysEx messages, including MIDI Tuning Standard (F0 7E/7F .. 08 ..),
  * text/marker/track-name meta events that might name a tuning,
  * the pitch-bend active at each note onset and the extreme bend during each note,
    grouped by pitch class relative to the maqam tonic reference
    (Rast C, Bayati D) so we can test whether bends mark half-flat degrees.

Usage:  python -m src.microtonal.dataset_audit [--out models/microtonal_prototype/dataset_audit.json]
"""

import argparse
from collections import Counter, defaultdict
import io
import json
from pathlib import Path
import statistics
import zipfile

import mido

from src import taqasim as T

ARCHIVE = Path('data/raw/taqasim/taqasim_midi.zip')
TONIC_PC = {'Rast': 0, 'Bayati': 2}   # same fixed references as taqasim_v1 / v3


def scan_file(midi):
    info = Counter()
    bend_values, sysex, texts, rpn = [], [], [], []
    cc_state = defaultdict(dict)
    for track in midi.tracks:
        for msg in track:
            if msg.type == 'pitchwheel':
                info['pitchwheel'] += 1
                if msg.pitch:
                    info['pitchwheel_nonzero'] += 1
                    bend_values.append(msg.pitch)
            elif msg.type == 'sysex':
                data = list(msg.data)
                sysex.append(data[:8])
                # Universal real-time/non-real-time, sub-ID #1 = 0x08 is MIDI Tuning Standard.
                if len(data) >= 3 and data[0] in (0x7E, 0x7F) and data[2] == 0x08:
                    info['mts_sysex'] += 1
            elif msg.type == 'control_change':
                state = cc_state[msg.channel]
                if msg.control in (101, 100):
                    state[msg.control] = msg.value
                elif msg.control in (6, 38) and state.get(101) == 0 and state.get(100) == 0:
                    rpn.append((msg.channel, msg.control, msg.value))
            elif msg.is_meta and msg.type in ('text', 'track_name', 'marker', 'instrument_name', 'lyrics', 'copyright'):
                texts.append(getattr(msg, 'text', getattr(msg, 'name', '')))
    return info, bend_values, sysex, texts, rpn


def bends_during_notes(midi):
    """For each note: bend at onset and the largest |bend| while it sounds (same channel)."""
    now, bend, active, out = 0.0, defaultdict(int), {}, []
    for msg in midi:
        now += msg.time
        if msg.type == 'pitchwheel':
            bend[msg.channel] = msg.pitch
            for (ch, _), rec in active.items():
                if ch == msg.channel and abs(msg.pitch) > abs(rec['extreme']):
                    rec['extreme'] = msg.pitch
        elif msg.type in ('note_on', 'note_off'):
            key = (msg.channel, msg.note)
            if key in active:
                out.append(active.pop(key))
            if msg.type == 'note_on' and msg.velocity > 0:
                active[key] = {'pitch': msg.note, 'onset_bend': bend[msg.channel], 'extreme': bend[msg.channel]}
    out.extend(active.values())
    return out


def audit(archive=ARCHIVE):
    files, by_maqam_pc = [], defaultdict(lambda: defaultdict(list))
    totals = Counter()
    all_bends = []
    with zipfile.ZipFile(archive) as z:
        for name in sorted(n for n in z.namelist() if n.lower().endswith(('.mid', '.midi'))):
            meta = T.parse_path(name)
            try:
                midi = mido.MidiFile(file=io.BytesIO(z.read(name)))
            except Exception as error:  # report, don't crash
                files.append({**meta, 'parse_error': str(error)})
                continue
            info, bends, sysex, texts, rpn = scan_file(midi)
            totals['files'] += 1
            for key in ('pitchwheel', 'pitchwheel_nonzero', 'mts_sysex'):
                totals[key] += info[key]
            totals['files_with_nonzero_bend'] += bool(info['pitchwheel_nonzero'])
            totals['files_with_sysex'] += bool(sysex)
            totals['files_with_rpn0'] += bool(rpn)
            all_bends += bends
            notes = bends_during_notes(midi)
            bent_notes = [n for n in notes if n['onset_bend'] or n['extreme']]
            if meta['maqam'] in TONIC_PC:
                for n in notes:
                    pc = (n['pitch'] - TONIC_PC[meta['maqam']]) % 12
                    by_maqam_pc[meta['maqam']][pc].append(n['extreme'])
            row = {'archive_path': name, 'performer_set': meta['performer_set'], 'maqam': meta['maqam'],
                   'instrument': meta['instrument'], 'notes': len(notes), 'pitchwheel': info['pitchwheel'],
                   'pitchwheel_nonzero': info['pitchwheel_nonzero'], 'mts_sysex': info['mts_sysex'],
                   'sysex': len(sysex), 'rpn0': rpn[:4], 'texts': sorted(set(texts))[:6],
                   'notes_with_any_bend': len(bent_notes)}
            if bends:
                row['bend_min'], row['bend_max'] = min(bends), max(bends)
            files.append(row)

    def cents(value, bend_range=200):
        return value / 8192 * bend_range

    bent_files = [f for f in files if f.get('pitchwheel_nonzero')]
    pc_table = {}
    for maqam, pcs in by_maqam_pc.items():
        pc_table[maqam] = {}
        for pc in range(12):
            values = pcs.get(pc, [])
            nonzero = [v for v in values if v]
            pc_table[maqam][pc] = {'notes': len(values), 'notes_with_bend': len(nonzero),
                                   'share_bent': round(len(nonzero) / len(values), 4) if values else None,
                                   'median_bend_cents_if_bent': round(cents(statistics.median(nonzero)), 1) if nonzero else None}
    abs_cents = sorted(abs(cents(v)) for v in all_bends)
    return {
        'archive': str(archive), 'archive_sha256': T.sha256(Path(archive).read_bytes()),
        'totals': dict(totals),
        'bent_files': [{k: f[k] for k in ('archive_path', 'maqam', 'instrument', 'performer_set', 'notes',
                                          'pitchwheel_nonzero', 'notes_with_any_bend', 'bend_min', 'bend_max')}
                       for f in bent_files],
        'bent_files_by_maqam': dict(Counter(f['maqam'] for f in bent_files)),
        'bent_files_by_instrument': dict(Counter(f['instrument'] for f in bent_files)),
        'nonzero_bend_abs_cents_at_pm2_semitones': {
            'count': len(abs_cents),
            'median': round(statistics.median(abs_cents), 2) if abs_cents else None,
            'p90': round(abs_cents[int(0.9 * len(abs_cents))], 2) if abs_cents else None,
            'max': round(abs_cents[-1], 2) if abs_cents else None,
            'share_between_30_and_70_cents': round(sum(30 <= c <= 70 for c in abs_cents) / len(abs_cents), 4) if abs_cents else None},
        'most_common_bend_values': Counter(all_bends).most_common(12),
        'rast_bayati_pitch_class_bends': pc_table,
        'distinct_texts': sorted({t for f in files for t in f.get('texts', [])})[:60],
        'rpn0_examples': [f['rpn0'] for f in files if f.get('rpn0')][:10],
    }


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--out', default='models/microtonal_prototype/dataset_audit.json')
    args = parser.parse_args()
    result = audit()
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(result, indent=1), encoding='utf-8')
    print(json.dumps({k: result[k] for k in ('totals', 'bent_files_by_maqam', 'bent_files_by_instrument',
                                             'nonzero_bend_abs_cents_at_pm2_semitones', 'most_common_bend_values',
                                             'rpn0_examples', 'distinct_texts')}, indent=1))
    for maqam in ('Rast', 'Bayati'):
        print(maqam, {pc: (v['notes'], v['notes_with_bend'], v['median_bend_cents_if_bent'])
                      for pc, v in result['rast_bayati_pitch_class_bends'][maqam].items()})


if __name__ == '__main__':
    main()
