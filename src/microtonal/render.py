"""PROTOTYPE microtonal renderers: pitch-bend MIDI export, verification, and offline audio.

MIDI mechanism (verified by ``read_microtonal_midi``):
  * every channel used gets RPN 0 (pitch-bend sensitivity) = +/-2 semitones explicitly
    (CC101=0, CC100=0, CC6=2, CC38=0, then RPN null), so players do not have to assume the GM default;
  * notes rotate over ``channels`` (default 0-3), and each note_on is preceded on the same tick by a
    pitchwheel message on its own channel. Rotation keeps a decaying note from being re-bent by the
    next note (the "multi-channel pitch bend" technique; MPE uses the same idea with a zone header);
  * 14-bit resolution: 200 cents / 8192 = 0.024 cents per step.
Any General MIDI player or DAW that honours pitch bend reproduces the tuning; players that ignore
pitch bend play the written 12-TET keys, so the file degrades gracefully.

Audio: the same note list is rendered twice (12-TET and tuned) with the SAME instrument, SAME
per-note excitation noise and the SAME gain, so the only difference is pitch.
"""

import io
import math
from pathlib import Path

import mido
import numpy as np

from src import playback as R

TICKS_PER_BEAT, TEMPO = R.TICKS_PER_BEAT, R.TEMPO
BEND_RANGE_SEMITONES = 2
SAMPLE_RATE = R.SAMPLE_RATE
GUITAR_SFZ = Path('models/playback_diagnostics/sound_library/SpanishClassicalGuitar-SFZ-20190618/'
                  'SpanishClassicalGuitar-20190618.sfz')


# ------------------------------------------------------------------ MIDI

def bend_value(cents, semitones=BEND_RANGE_SEMITONES):
    value = round(cents / (semitones * 100) * 8192)
    if not -8192 <= value <= 8191:
        raise ValueError(f'{cents} cents exceeds the +/-{semitones} semitone bend range')
    return value


def build_microtonal_midi(notes, program=24, channels=(0, 1, 2, 3), marker_s=None, use_cents=True):
    """In-memory MidiFile. notes: dicts with onset, offset (seconds), pitch, velocity and optional cents."""
    if 9 in channels:
        raise ValueError('Channel 10 (index 9) is percussion')
    midi = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=TEMPO, time=0))
    track.append(mido.MetaMessage('text', text='MAQAM AI microtonal prototype: pitch bend, RPN0 = +/-2 semitones'
                                  if use_cents else 'MAQAM AI 12-TET reference', time=0))
    for ch in channels:
        track += [mido.Message('program_change', channel=ch, program=program, time=0),
                  mido.Message('control_change', channel=ch, control=101, value=0, time=0),
                  mido.Message('control_change', channel=ch, control=100, value=0, time=0),
                  mido.Message('control_change', channel=ch, control=6, value=BEND_RANGE_SEMITONES, time=0),
                  mido.Message('control_change', channel=ch, control=38, value=0, time=0),
                  mido.Message('control_change', channel=ch, control=101, value=127, time=0),
                  mido.Message('control_change', channel=ch, control=100, value=127, time=0),
                  mido.Message('pitchwheel', channel=ch, pitch=0, time=0)]
    events = []
    for i, n in enumerate(sorted(notes, key=lambda n: n['onset'])):
        ch = channels[i % len(channels)]
        on = R.seconds_to_ticks(n['onset'])
        off = max(on + 1, R.seconds_to_ticks(n['offset']))
        cents = float(n.get('cents', 0.0)) if use_cents else 0.0
        # order at equal ticks: note_off (0) < bend reset (0.5) < marker (1) < pitchwheel (2) < note_on (3) < ornament (4)
        events += [(on, 2, mido.Message('pitchwheel', channel=ch, pitch=bend_value(cents))),
                   (on, 3, mido.Message('note_on', channel=ch, note=int(n['pitch']), velocity=int(n['velocity']))),
                   (off, 0, mido.Message('note_off', channel=ch, note=int(n['pitch']), velocity=0))]
        ornament = bend_events(n, on, off, cents)
        events += [(tick, 4, mido.Message('pitchwheel', channel=ch, pitch=bend_value(value))) for tick, value in ornament]
        if ornament:   # back to the note's static value at note-off: no carry-over into the release or the next note
            events.append((off, 0.5, mido.Message('pitchwheel', channel=ch, pitch=bend_value(cents))))
    if marker_s is not None:
        events.append((R.seconds_to_ticks(marker_s), 1, mido.MetaMessage('marker', text='continuation')))
    previous = 0
    for tick, _, msg in sorted(events, key=lambda e: (e[0], e[1])):
        track.append(msg.copy(time=tick - previous))
        previous = tick
    for ch in channels:
        track.append(mido.Message('pitchwheel', channel=ch, pitch=0, time=0))
    track.append(mido.MetaMessage('end_of_track', time=0))
    return midi


def bend_events(note, on_tick, off_tick, static_cents):
    """Dynamic bend points of one note as (tick, total cents), strictly inside the note, one per tick.

    note['bend'] = [(seconds from onset, cents relative to the static value)] from src.expression.
    """
    points = {}
    for t, c in note.get('bend') or []:
        tick = R.seconds_to_ticks(note['onset'] + t)
        if on_tick < tick < off_tick:
            points[tick] = static_cents + c
    return sorted(points.items())


def verify_trajectories(source, annotated, tolerance_cents=0.05):
    """Re-read a tuned/expressive MIDI: keys, onset values and every in-note bend vs the annotation."""
    midi = mido.MidiFile(file=io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else mido.MidiFile(source)
    tick, bend, sounding, decoded = 0, {}, {}, []
    for msg in mido.merge_tracks(midi.tracks):
        tick += msg.time
        if msg.type == 'pitchwheel':
            bend[msg.channel] = msg.pitch / 8192 * BEND_RANGE_SEMITONES * 100
            if msg.channel in sounding:
                decoded[sounding[msg.channel]]['points'].append((tick, bend[msg.channel]))
        elif msg.type == 'note_on' and msg.velocity > 0:
            sounding[msg.channel] = len(decoded)
            decoded.append({'pitch': msg.note, 'onset_cents': bend.get(msg.channel, 0.0), 'points': []})
        elif msg.type in ('note_off', 'note_on') and msg.channel in sounding:
            sounding.pop(msg.channel)
    expected = sorted(annotated, key=lambda n: n['onset'])
    if len(decoded) != len(expected):
        raise AssertionError(f'{len(decoded)} notes decoded, {len(expected)} expected')
    errors, onset_ok = [0.0], True
    for d, n in zip(decoded, expected):
        static = float(n.get('cents', 0.0))
        onset_ok &= abs(d['onset_cents'] - static) <= tolerance_cents
        on, off = R.seconds_to_ticks(n['onset']), max(R.seconds_to_ticks(n['onset']) + 1, R.seconds_to_ticks(n['offset']))
        want = bend_events(n, on, off, static)
        got = [p for p in d['points']]
        if [t for t, _ in want] != [t for t, _ in got]:
            raise AssertionError(f'bend timing differs for note at {n["onset"]:.3f}s')
        errors += [abs(a - b) for (_, a), (_, b) in zip(want, got)]
    return {'notes': len(decoded), 'keys_identical': all(d['pitch'] == n['pitch'] for d, n in zip(decoded, expected)),
            'onset_static_ok': bool(onset_ok), 'max_error_cents': max(errors),
            'ok': bool(onset_ok) and max(errors) <= tolerance_cents}


def microtonal_midi_bytes(notes, **options):
    buffer = io.BytesIO()
    build_microtonal_midi(notes, **options).save(file=buffer)
    return buffer.getvalue()


def write_microtonal_midi(notes, path, **options):
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    build_microtonal_midi(notes, **options).save(path)
    return path


def read_microtonal_midi(source):
    """Independent re-reading of a path or raw bytes: returns [(onset_s, pitch, cents)] using each
    channel's RPN 0 setting. Raises if a note sounds on a channel whose bend range was never set."""
    midi = mido.MidiFile(file=io.BytesIO(source)) if isinstance(source, (bytes, bytearray)) else mido.MidiFile(source)
    rpn, coarse, fine, bend, now, out = {}, {}, {}, {}, 0.0, []
    bend_range = {}
    for msg in midi:
        now += msg.time
        if msg.type == 'control_change':
            state = rpn.setdefault(msg.channel, {})
            if msg.control in (101, 100):
                state[msg.control] = msg.value
            elif msg.control in (6, 38) and state.get(101) == 0 and state.get(100) == 0:
                (coarse if msg.control == 6 else fine)[msg.channel] = msg.value
                if msg.channel in coarse:   # semitones (CC6) + cents (CC38)
                    bend_range[msg.channel] = coarse[msg.channel] + fine.get(msg.channel, 0) / 100
        elif msg.type == 'pitchwheel':
            bend[msg.channel] = msg.pitch
        elif msg.type == 'note_on' and msg.velocity > 0:
            if msg.channel not in bend_range:
                raise ValueError(f'Channel {msg.channel} has no explicit pitch-bend range')
            cents = bend.get(msg.channel, 0) / 8192 * bend_range[msg.channel] * 100
            out.append((now, msg.note, cents))
    return out


def verify_midi(source, annotated, tolerance_cents=0.05):
    """Check every note's key and decoded cents against the annotation (same order by onset)."""
    decoded = read_microtonal_midi(source)
    expected = sorted(annotated, key=lambda n: n['onset'])
    if len(decoded) != len(expected):
        raise AssertionError(f'{len(decoded)} notes in MIDI, {len(expected)} expected')
    errors = [abs(c - float(n.get('cents', 0))) for (_, p, c), n in zip(decoded, expected)]
    keys_ok = all(p == n['pitch'] for (_, p, _), n in zip(decoded, expected))
    result = {'notes': len(decoded), 'keys_identical': keys_ok, 'max_cents_error': max(errors),
              'bent_notes': sum(abs(c) > 0.01 for _, _, c in decoded),
              'distinct_cents': sorted({round(c, 2) for _, _, c in decoded})}
    result['ok'] = keys_ok and result['max_cents_error'] <= tolerance_cents
    return result


# ------------------------------------------------------------------ audio

def fractional_pitch(n, use_cents):
    return n['pitch'] + (float(n.get('cents', 0.0)) / 100 if use_cents else 0.0)


def guitar_voice(bank, key, cents, seconds, velocity):
    """Same maths as src.playback.SampleBank.voice, but the sample region is chosen from the WRITTEN
    key, so the 12-TET and tuned versions use the identical recording and differ only by cents.
    (Choosing the region from a fractional pitch can switch to a neighbouring recording.)"""
    region = min(bank.regions, key=lambda r: (0 if r['low'] <= key <= r['high'] else
                                              min(abs(key - r['low']), abs(key - r['high'])), abs(key - r['root'])))
    path = region['sample_path']
    if path not in bank.samples:
        bank.samples[path] = R.read_pcm(path)
    source, source_rate = bank.samples[path]
    gate = max(1, round(seconds * SAMPLE_RATE))
    release = round(bank.release_s * SAMPLE_RATE)
    ratio = source_rate / SAMPLE_RATE * 2 ** ((key + cents / 100 - region['root']) / 12)
    voice = np.interp(np.arange(gate + release) * ratio, np.arange(len(source)), source, left=0, right=0)
    if release:
        voice[gate:] *= np.linspace(1, 0, release)
    return voice * (velocity / 127)


def render_guitar(notes, use_cents, bank=None, release_s=0.03):
    """CC0 FreePats nylon guitar (the repo's existing sound bank). Transposition 2**(semitones/12)
    of the written key's own sample gives exact cents."""
    bank = bank or R.SampleBank(GUITAR_SFZ, release_s=release_s)
    end = max(n['offset'] for n in notes) + 0.3
    audio = np.zeros(round(end * SAMPLE_RATE))
    for n in notes:
        start = round(n['onset'] * SAMPLE_RATE)
        cents = float(n.get('cents', 0.0)) if use_cents else 0.0
        voice = guitar_voice(bank, int(n['pitch']), cents, n['offset'] - n['onset'], n['velocity'])
        count = min(len(voice), len(audio) - start)
        audio[start:start + count] += voice[:count]
    return audio


def _pluck(freq, seconds, rng, brightness=0.55, decay_s=1.1):
    """Karplus-Strong string at an integer period, then resampled to the exact (fractional) frequency."""
    from scipy import signal as sps   # offline renderer only; the API server does not need scipy
    period = max(2, int(SAMPLE_RATE / (freq * 1.02)))           # slightly higher, resampled down below
    native = SAMPLE_RATE / (period + 0.5)                         # 2-tap average adds half a sample of delay
    out_len = int(seconds * SAMPLE_RATE) + 2
    need = int(out_len * freq / native) + period + 4
    excitation = rng.uniform(-1, 1, period)
    excitation = sps.lfilter([1 - brightness], [1, -brightness], excitation)   # plectrum softness
    pick = max(1, int(period * 0.13))                                          # pluck position comb
    excitation = excitation - np.roll(excitation, pick)
    loss = 10 ** (-3 / (decay_s * native))                                      # -60 dB after decay_s
    y = np.zeros(need)
    y[:period] = excitation
    for start in range(period, need, period):
        stop = min(start + period, need)
        prev = y[start - period:stop - period]
        prev2 = y[start - period - 1:stop - period - 1] if start - period - 1 >= 0 else np.concatenate(([0], prev[:-1]))
        y[start:stop] = loss * 0.5 * (prev + prev2[:len(prev)])
    positions = np.arange(out_len) * freq / native
    return np.interp(positions, np.arange(need), y)


def render_oudlike(notes, use_cents, seed=7, course_detune_cents=1.5):
    """Synthetic plucked double-course string with a simple body resonance.

    NOT an oud recording or a validated oud model; used only because no legally reusable oud
    multisample was found. Two strings per course (+/- course_detune_cents) as on an oud; the same
    random excitation per note index is used for the 12-TET and tuned renders."""
    end = max(n['offset'] for n in notes) + 0.6
    audio = np.zeros(round(end * SAMPLE_RATE))
    for i, n in enumerate(notes):
        f = 440 * 2 ** ((fractional_pitch(n, use_cents) - 69) / 12)
        rng = np.random.default_rng([seed, i])
        length = (n['offset'] - n['onset']) + 0.45
        voice = sum(_pluck(f * 2 ** (d / 1200), length, rng) for d in (-course_detune_cents, course_detune_cents))
        gate = round((n['offset'] - n['onset']) * SAMPLE_RATE)
        env = np.ones(len(voice))
        tail = len(voice) - gate
        if tail > 0:
            env[gate:] = np.exp(-np.arange(tail) / (0.06 * SAMPLE_RATE))   # damping after release
        voice *= env * (n['velocity'] / 127)
        start = round(n['onset'] * SAMPLE_RATE)
        count = min(len(voice), len(audio) - start)
        audio[start:start + count] += voice[:count]
    # Body: broad resonances (low air mode, wooden top) mixed with the dry string.
    from scipy import signal as sps
    body = audio.copy()
    for centre, q, gain in ((140, 1.2, 0.8), (420, 1.5, 0.5), (2600, 1.0, 0.25)):
        b, a = sps.iirpeak(centre, q, fs=SAMPLE_RATE)
        body += gain * sps.lfilter(b, a, audio)
    return body


def write_pair(path_a, path_b, a, b, target_active_dbfs=-20.0):
    """Write two renders with ONE shared gain (from the 12-TET render), so loudness differs only
    by what the pitch change itself causes."""
    n = max(len(a), len(b))
    a, b = np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b)))
    peak = max(np.max(np.abs(a)), np.max(np.abs(b)))
    active = np.abs(a) > peak * 0.001
    rms = float(np.sqrt(np.mean(a[active] ** 2)))
    gain = min(10 ** (target_active_dbfs / 20) / rms, 10 ** (-1 / 20) / peak)
    stats = []
    for path, x in ((path_a, a), (path_b, b)):
        _write_raw(path, x * gain)
        act = np.abs(x) > peak * 0.001
        stats.append(round(20 * math.log10(float(np.sqrt(np.mean((x[act] * gain) ** 2)))), 2))
    return {'gain': gain, 'active_rms_dbfs': stats}


def _write_raw(path, x):
    import wave
    Path(path).parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, SAMPLE_RATE, 0, 'NONE', 'not compressed'))
        f.writeframes(np.round(np.clip(x, -1, 1) * 32767).astype('<i2').tobytes())


def write_ab(path, a, b, pause_s=1.5):
    """One file: 12-TET version, pause, maqam version (same shared gain)."""
    n = max(len(a), len(b))
    a, b = np.pad(a, (0, n - len(a))), np.pad(b, (0, n - len(b)))
    peak = max(np.max(np.abs(a)), np.max(np.abs(b)))
    gain = 10 ** (-1 / 20) / peak * 0.5
    _write_raw(path, np.concatenate((a, np.zeros(round(pause_s * SAMPLE_RATE)), b)) * gain)


# ------------------------------------------------------------------ measurement

def measure_f0(audio, onset_s, offset_s, nominal_hz, skip_s=0.03, max_s=0.35):
    """Fundamental near nominal_hz (+/-120 c) from a zero-padded Hann FFT with parabolic interpolation."""
    a = round((onset_s + skip_s) * SAMPLE_RATE)
    b = round(min(offset_s, onset_s + max_s) * SAMPLE_RATE)
    seg = audio[a:b]
    if len(seg) < 1024:
        return None
    seg = seg * np.hanning(len(seg))
    nfft = 1 << 18
    spec = np.abs(np.fft.rfft(seg, nfft))
    freqs = np.fft.rfftfreq(nfft, 1 / SAMPLE_RATE)
    lo, hi = np.searchsorted(freqs, [nominal_hz * 2 ** (-120 / 1200), nominal_hz * 2 ** (120 / 1200)])
    k = lo + int(np.argmax(spec[lo:hi]))
    y0, y1, y2 = np.log(spec[k - 1:k + 2] + 1e-12)
    delta = 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2)
    return float((k + delta) * SAMPLE_RATE / nfft)


def audible_check(annotated, audio_12tet, audio_tuned, min_note_s=0.12):
    """Measured pitch difference (tuned minus 12-TET) per note vs the annotated cents."""
    rows = []
    for n in annotated:
        if n['offset'] - n['onset'] < min_note_s:
            continue
        nominal = 440 * 2 ** ((n['pitch'] - 69) / 12)
        f_a = measure_f0(audio_12tet, n['onset'], n['offset'], nominal)
        f_b = measure_f0(audio_tuned, n['onset'], n['offset'], nominal)
        if f_a and f_b:
            rows.append({'onset': round(n['onset'], 3), 'pitch': n['pitch'], 'degree': n['degree'],
                         'expected_cents': n['cents'], 'measured_cents': round(1200 * math.log2(f_b / f_a), 2)})
    errors = [abs(r['measured_cents'] - r['expected_cents']) for r in rows]
    return {'measured_notes': len(rows), 'max_abs_error_cents': round(max(errors), 2) if errors else None,
            'median_abs_error_cents': round(float(np.median(errors)), 2) if errors else None, 'rows': rows}
