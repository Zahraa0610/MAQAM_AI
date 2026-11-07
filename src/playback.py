"""Seconds-based MIDI and offline sampled-audio rendering, with explicit playback choices.

No model or preprocessing parameters are changed. The legacy MIDI path is kept
byte-for-byte compatible; corrected timelines and instrument selection are opt-in.
The small WAV sampler supports the no-loop PCM subset used by the CC0 FreePats
Spanish Classical Guitar bank. It is not a general SFZ engine or an oud model.
"""

from dataclasses import dataclass, replace
import math
from pathlib import Path
import re
import wave

import mido
import numpy as np

from src import taqasim_preprocessing as P

SAMPLE_RATE = 44100
TEMPO = 500000
TICKS_PER_BEAT = 480


@dataclass(frozen=True)
class Timeline:
    notes: tuple
    duration_s: float
    silences: tuple = ()


def check_speed(speed):
    if not math.isfinite(speed) or speed <= 0:
        raise ValueError("Playback speed must be finite and greater than zero")


def seconds_to_ticks(seconds, tempo=TEMPO, ticks_per_beat=TICKS_PER_BEAT):
    if not math.isfinite(seconds) or seconds < 0:
        raise ValueError("Time must be finite and nonnegative")
    return round(mido.second2tick(seconds, ticks_per_beat, tempo))


def token_timeline(tokens, maqam, edges, velocity=80, *, duration_decoder=None):
    """Lossy token decoding only: no invented rubato, dynamics, or tuning."""
    if maqam not in P.TONIC_REFERENCE or not 1 <= velocity <= 127:
        raise ValueError("Invalid maqam or velocity")
    now, notes, silences = 0.0, [], []
    for token in tokens:
        if token in (P.PAD, P.BOS, P.EOS) or token.startswith('N:UNK'):
            raise ValueError(f"Unrenderable token: {token}")
        duration = (P.decode_duration(token, edges) if duration_decoder is None
                    else duration_decoder(token, maqam))
        if not math.isfinite(duration) or duration <= 0:
            raise ValueError("Decoded durations must be finite and positive")
        if token.startswith('N:'):
            pitch = P.TONIC_REFERENCE[maqam] + int(token.split(':')[1])
            if not 0 <= pitch <= 127:
                raise ValueError("Pitch outside MIDI range")
            notes.append({'onset': now, 'offset': now + duration, 'pitch': pitch, 'velocity': velocity})
        elif token == P.BREAK or token.startswith('R:r'):
            silences.append({'kind': 'break' if token == P.BREAK else 'rest',
                             'onset': now, 'duration_s': duration})
        else:
            raise ValueError(f"Unknown event: {token}")
        now += duration
    return Timeline(tuple(notes), now, tuple(silences))


def source_timeline(notes, start, end):
    """Excerpt all original source notes, including dropped clusters and overlaps.

    Boundaries come from six-decimal exports. Compare rounded onset times to
    avoid dropping a boundary note due to sub-microsecond export rounding.
    Notes at the end belong to the next excerpt. Only boundary crossings clip;
    all interior note onsets, offsets, pitches and velocities are retained.
    """
    if end <= start:
        raise ValueError("Empty or reversed excerpt")
    selected = []
    for n in notes:
        if round(n['onset'], 6) < round(end, 6) and n['offset'] > start:
            selected.append({**n, 'onset': max(0.0, n['onset'] - start),
                             'offset': min(end - start, n['offset'] - start)})
    selected = [n for n in selected if n['offset'] > n['onset']]
    return Timeline(tuple(selected), end - start)


def scale_timeline(timeline, speed=1.0):
    check_speed(speed)
    return Timeline(tuple({**n, 'onset': n['onset'] / speed, 'offset': n['offset'] / speed}
                          for n in timeline.notes), timeline.duration_s / speed,
                    tuple({**s, 'onset': s['onset'] / speed, 'duration_s': s['duration_s'] / speed}
                          for s in timeline.silences))


def join_timelines(prompt, continuation, pause_s=0.0):
    if not math.isfinite(pause_s) or pause_s < 0:
        raise ValueError("Pause must be finite and nonnegative")
    shift = prompt.duration_s + pause_s
    notes = prompt.notes + tuple({**n, 'onset': n['onset'] + shift, 'offset': n['offset'] + shift}
                                  for n in continuation.notes)
    silences = prompt.silences + (({'kind': 'presentation_pause', 'onset': prompt.duration_s,
                                   'duration_s': pause_s},) if pause_s else ())
    silences += tuple({**s, 'onset': s['onset'] + shift} for s in continuation.silences)
    return Timeline(notes, shift + continuation.duration_s, silences)


def render_timeline_midi(timeline, path, program=None, marker_s=None):
    """Use absolute ticks, offsets before onsets at ties, and an explicit EOT.

    A trailing silence remains in the file even when there is no later note.
    Program numbers are zero-based MIDI values; program 24 is nylon guitar,
    never labelled oud. No pitch bends or tuning adjustments are introduced.
    """
    if program is not None and not 0 <= program <= 127:
        raise ValueError("Program must be a zero-based MIDI number")
    midi = mido.MidiFile(ticks_per_beat=TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=TEMPO, time=0))
    if program is not None:
        track.append(mido.Message('program_change', channel=0, program=program, time=0))
    messages = []
    for n in timeline.notes:
        if not 0 <= n['onset'] < n['offset'] <= timeline.duration_s + 1e-8:
            raise ValueError("Note outside timeline")
        on = seconds_to_ticks(n['onset'])
        off = max(on + 1, seconds_to_ticks(n['offset']))
        messages.extend([(on, 2, mido.Message('note_on', note=n['pitch'], velocity=n['velocity'])),
                         (off, 0, mido.Message('note_off', note=n['pitch'], velocity=0))])
    if marker_s is not None:
        messages.append((seconds_to_ticks(marker_s), 1, mido.MetaMessage('marker', text='continuation')))
    previous = 0
    for tick, _, msg in sorted(messages, key=lambda item: (item[0], item[1])):
        track.append(msg.copy(time=tick - previous))
        previous = tick
    end_tick = max(previous, seconds_to_ticks(timeline.duration_s))
    track.append(mido.MetaMessage('end_of_track', time=end_tick - previous))
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(path)
    return path


def _legacy_midi(tokens, maqam, edges, path, cut):
    """Notebook 05/06 bytes, including the original unflushed trailing silence."""
    midi = mido.MidiFile(ticks_per_beat=480)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=500000, time=0))
    pending = 0
    for i, token in enumerate(tokens):
        if i == cut:
            track.append(mido.MetaMessage('marker', text='continuation', time=pending))
            pending = 0
        ticks = max(1, round(mido.second2tick(P.decode_duration(token, edges), 480, 500000)))
        if token.startswith('N:') and not token.startswith('N:UNK'):
            pitch = P.TONIC_REFERENCE[maqam] + int(token.split(':')[1])
            track.append(mido.Message('note_on', note=pitch, velocity=80, time=pending))
            track.append(mido.Message('note_off', note=pitch, velocity=0, time=ticks))
            pending = 0
        else:
            pending += ticks
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    midi.save(path)
    return path


def render_tokens_midi(tokens, maqam, edges, path, cut=None, *, speed=1.0,
                       program=None, pause_s=0.0, velocity=80, legacy=True):
    check_speed(speed)
    if legacy and speed == 1.0 and program is None and pause_s == 0 and velocity == 80:
        return _legacy_midi(tokens, maqam, edges, path, cut)
    if cut is not None and not 0 <= cut <= len(tokens):
        raise ValueError("Cut outside token list")
    cut = len(tokens) if cut is None else cut
    prompt = scale_timeline(token_timeline(tokens[:cut], maqam, edges, velocity), speed)
    continuation = scale_timeline(token_timeline(tokens[cut:], maqam, edges, velocity), speed)
    joined = join_timelines(prompt, continuation, pause_s if cut < len(tokens) else 0)
    return render_timeline_midi(joined, path, program, prompt.duration_s + pause_s if cut < len(tokens) else None)


def timing_statistics(timeline):
    """Musical timeline only, excluding sampler release and presentation pause."""
    ordered = sorted(timeline.notes, key=lambda n: n['onset'])
    iois = [b['onset'] - a['onset'] for a, b in zip(ordered, ordered[1:])]
    gaps, occupied_end = [], 0.0
    for n in ordered:
        if n['onset'] > occupied_end + 1e-6:
            gaps.append(n['onset'] - occupied_end)
        occupied_end = max(occupied_end, n['offset'])
    if timeline.duration_s > occupied_end + 1e-6:
        gaps.append(timeline.duration_s - occupied_end)
    return {'duration_s': timeline.duration_s, 'notes': len(ordered),
            'notes_per_s': len(ordered) / timeline.duration_s if timeline.duration_s else 0,
            'median_ioi_s': float(np.median(iois)) if iois else None,
            'silence_lengths_s': gaps, 'silence_total_s': sum(gaps),
            'rest_lengths_s': [s['duration_s'] for s in timeline.silences if s['kind'] == 'rest'],
            'break_lengths_s': [s['duration_s'] for s in timeline.silences if s['kind'] == 'break'],
            'source_gaps_over_1s': [gap for gap in gaps if gap > 1.0],
            'velocities': sorted({n['velocity'] for n in ordered})}


def read_pcm(path):
    with wave.open(str(path), 'rb') as f:
        width, channels, rate = f.getsampwidth(), f.getnchannels(), f.getframerate()
        raw = f.readframes(f.getnframes())
    if width == 2:
        values = np.frombuffer(raw, '<i2').astype(float) / 32768
    elif width == 3:
        triplets = np.frombuffer(raw, np.uint8).reshape(-1, 3).astype(np.int32)
        values = triplets[:, 0] | (triplets[:, 1] << 8) | (triplets[:, 2] << 16)
        values = ((values ^ 0x800000) - 0x800000) / 8388608
    elif width == 4:
        values = np.frombuffer(raw, '<i4').astype(float) / 2147483648
    else:
        raise ValueError("Sampler supports PCM16, PCM24 or PCM32 only")
    return values.reshape(-1, channels).mean(axis=1), rate


class SampleBank:
    """Strict no-loop, no-filter SFZ subset; fail on unsupported sound opcodes.

    Region key mapping and pitch_keycenter drive sample transposition. Speed
    changes scheduling/gates, not sample pitch. Recorded samples naturally decay;
    durations beyond sample length are not artificially stretched or looped.
    """

    def __init__(self, sfz_path, release_s=0.03):
        if not math.isfinite(release_s) or not 0 <= release_s <= 5:
            raise ValueError("Diagnostic release must be finite, between 0 and 5 seconds")
        self.path, self.release_s = Path(sfz_path), release_s
        self.regions, self.samples = [], {}
        text = re.sub(r'//[^\n]*', '', self.path.read_text(encoding='utf-8-sig'))
        parts = re.split(r'<(global|group|region)>', text)
        global_ops, group_ops = {}, {}
        supported = {'ampeg_release', 'loop_mode', 'lokey', 'hikey', 'pitch_keycenter', 'key', 'sample'}
        for tag, body in zip(parts[1::2], parts[2::2]):
            ops = dict(re.findall(r'(\w+)=(.*?)(?=\s+\w+=|$)', body.strip(), re.S))
            ops = {k: v.strip() for k, v in ops.items()}
            if set(ops) - supported:
                raise ValueError(f"Unsupported SFZ opcodes: {set(ops) - supported}")
            if tag == 'global':
                global_ops = ops
            elif tag == 'group':
                group_ops = ops
            else:
                region = {**global_ops, **group_ops, **ops}
                if region.get('loop_mode', 'no_loop') != 'no_loop':
                    raise ValueError("Only no-loop banks are supported")
                key = region.get('key')
                region.update(low=int(key or region.get('lokey', 0)), high=int(key or region.get('hikey', 127)),
                              root=int(key or region['pitch_keycenter']))
                sample = (self.path.parent / region['sample'].replace('\\', '/')).resolve()
                if not sample.is_relative_to(self.path.parent.resolve()):
                    raise ValueError("Sample escapes the sound-bank directory")
                region['sample_path'] = sample
                self.regions.append(region)
        if not self.regions:
            raise ValueError("No supported SFZ regions")

    def voice(self, pitch, seconds, velocity, sample_rate=SAMPLE_RATE):
        region = min(self.regions, key=lambda r: (0 if r['low'] <= pitch <= r['high'] else
                                                  min(abs(pitch - r['low']), abs(pitch - r['high'])),
                                                  abs(pitch - r['root'])))
        path = region['sample_path']
        if path not in self.samples:
            self.samples[path] = read_pcm(path)
        source, source_rate = self.samples[path]
        gate_frames = max(1, round(seconds * sample_rate))
        release_frames = round(self.release_s * sample_rate)
        frames = gate_frames + release_frames
        positions = np.arange(frames) * source_rate / sample_rate * 2 ** ((pitch - region['root']) / 12)
        signal = np.interp(positions, np.arange(len(source)), source, left=0, right=0)
        if release_frames:
            signal[gate_frames:] *= np.linspace(1, 0, release_frames, endpoint=True)
        # Preserve relative source dynamics without adding random humanization.
        return signal * (velocity / 127)

    def synthesize(self, timeline, sample_rate=SAMPLE_RATE, tail_s=None):
        # A longer diagnostic release must not itself be clipped by a 100 ms
        # file tail. The original 30 ms renderer still uses exactly 100 ms.
        tail_s = max(0.1, self.release_s) if tail_s is None else tail_s
        if not math.isfinite(tail_s) or tail_s < self.release_s:
            raise ValueError('Audio tail must contain the full sample release')
        audio = np.zeros(round((timeline.duration_s + tail_s) * sample_rate), dtype=float)
        for n in timeline.notes:
            start = round(n['onset'] * sample_rate)
            voice = self.voice(n['pitch'], n['offset'] - n['onset'], n['velocity'], sample_rate)
            count = min(len(voice), len(audio) - start)
            audio[start:start + count] += voice[:count]
        return audio


def write_wav(path, signal, sample_rate=SAMPLE_RATE, target_active_dbfs=-20.0):
    """Match active-sample RMS, preserving relative velocities; cap peaks at -1 dBFS.

    'Active' means > -60 dB relative to the pre-gain peak. Silence does not boost
    gain. This is documented RMS normalization, not perceptual LUFS matching.
    """
    signal = np.asarray(signal, dtype=float)
    if not np.isfinite(signal).all():
        raise ValueError("Non-finite audio")
    peak = float(np.max(np.abs(signal))) if len(signal) else 0.0
    active = np.abs(signal) > peak * 0.001
    rms = float(np.sqrt(np.mean(signal[active] ** 2))) if active.any() else 0.0
    gain = min(10 ** (target_active_dbfs / 20) / rms, 10 ** (-1 / 20) / peak) if rms and peak else 1.0
    output = signal * gain
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), 'wb') as f:
        f.setparams((1, 2, sample_rate, 0, 'NONE', 'not compressed'))
        f.writeframes(np.round(np.clip(output, -1, 1) * 32767).astype('<i2').tobytes())
    return {'gain': gain, 'active_rms_dbfs': 20 * math.log10(rms * gain) if rms else None,
            'peak_dbfs': 20 * math.log10(peak * gain) if peak else None,
            'audio_duration_s': len(signal) / sample_rate, 'sample_rate': sample_rate}


def render_pair_wav(prompt, continuation, bank, path, speed=1.0, pause_s=1.0):
    """100 ms sample tail + exactly 1 s digital pause separates the two excerpts.

    The fixed presentation pause is not part of music and is not speed-scaled.
    Musical notes, rests and breaks all scale by 1/speed before synthesis.
    """
    prompt, continuation = scale_timeline(prompt, speed), scale_timeline(continuation, speed)
    a, b = bank.synthesize(prompt), bank.synthesize(continuation)
    audio = np.concatenate((a, np.zeros(round(pause_s * SAMPLE_RATE)), b))
    stats = write_wav(path, audio)
    stats.update(continuation_start_s=(len(a) + round(pause_s * SAMPLE_RATE)) / SAMPLE_RATE,
                 presentation_pause_s=pause_s, sampler_tail_s=max(0.1, bank.release_s), speed=speed)
    return stats
