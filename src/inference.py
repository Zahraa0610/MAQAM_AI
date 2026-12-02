"""MIDI-in, MIDI-out continuation service for the frozen taqasim_v1 models.

Uploaded MIDI is converted with the SAME functions that built the training data
(src.taqasim.extract_notes, taqasim_preprocessing.reduce_monophonic,
encode_events, event_token) and the frozen duration edges / pitch vocabulary.
Nothing is re-fitted on uploads. Every lossy step is reported as a warning.

The service returns real model output: tokens, decoded note events (seconds),
and Standard MIDI Files (base64) for the continuation alone and for the original
prompt followed by the continuation.
"""

import base64
from dataclasses import dataclass
import io
import json
from pathlib import Path

import mido
import numpy as np

from src import generation as G
from src import musical_metrics as M
from src import ngram as N
from src import playback as R
from src import rhythm as H
from src import taqasim as T
from src import taqasim_preprocessing as P
from src import tuning
from src.microtonal import maqam_tuning as MT
from src.microtonal import render as MX
from src import expression as X
from src.v3 import serve as V3
from src.duration_decoder import DurationDecoder
from src.lstm_model import load_checkpoint

MAX_BYTES = 5 * 1024 * 1024
MIN_PROMPT_NOTES = 8
MAX_POLYPHONY_DROP = 0.30      # reject if more than 30% of notes are removed by monophonic reduction
MAX_UNKNOWN_PITCH = 0.20       # reject if more than 20% of prompt notes fall outside the frozen pitch vocabulary
MAX_LENGTH = 64
MAX_CANDIDATES = 4
PROGRAM = 24                   # GM nylon guitar (zero-based); NOT an oud model
NAMES = ('C', 'C#', 'D', 'Eb', 'E', 'F', 'F#', 'G', 'Ab', 'A', 'Bb', 'B')


class InferenceError(ValueError):
    """A client-facing problem with the request, with a stable machine code."""

    def __init__(self, code, message):
        super().__init__(message)
        self.code = code


@dataclass(frozen=True)
class ModelSpec:
    id: str
    label: str
    kind: str              # 'lstm', 'lstm_v3', 'ngram' or 'motion_product'
    path: str = ''         # LSTM checkpoint, relative to the repository root


def _midi_b64(timeline, marker_s=None):
    buffer = io.BytesIO()
    _timeline_to_midi(timeline, marker_s).save(file=buffer)
    return base64.b64encode(buffer.getvalue()).decode('ascii')


def _timeline_to_midi(timeline, marker_s=None):
    """Same message layout as src.playback.render_timeline_midi, but in memory."""
    midi = mido.MidiFile(ticks_per_beat=R.TICKS_PER_BEAT)
    track = mido.MidiTrack()
    midi.tracks.append(track)
    track.append(mido.MetaMessage('set_tempo', tempo=R.TEMPO, time=0))
    track.append(mido.Message('program_change', channel=0, program=PROGRAM, time=0))
    messages = []
    for n in timeline.notes:
        on = R.seconds_to_ticks(n['onset'])
        off = max(on + 1, R.seconds_to_ticks(n['offset']))
        messages += [(on, 2, mido.Message('note_on', note=n['pitch'], velocity=n['velocity'])),
                     (off, 0, mido.Message('note_off', note=n['pitch'], velocity=0))]
    if marker_s is not None:
        messages.append((R.seconds_to_ticks(marker_s), 1, mido.MetaMessage('marker', text='continuation')))
    previous = 0
    for tick, _, msg in sorted(messages, key=lambda item: (item[0], item[1])):
        track.append(msg.copy(time=tick - previous))
        previous = tick
    end = max(previous, R.seconds_to_ticks(timeline.duration_s))
    track.append(mido.MetaMessage('end_of_track', time=end - previous))
    return midi


def tuning_profile(maqam, tonic_midi, profile=MT.PROVISIONAL_DIARMAQAR):
    """Describes the OPTIONAL experimental tuning returned next to the default 12-TET output."""
    return {'name': profile.name, 'status': 'experimental', 'reviewed_by_expert': profile.reviewed_by_expert,
            'source': profile.source, 'maqam': maqam, 'tonic': NAMES[tonic_midi % 12],
            'cents': {str(k): v for k, v in profile.cents[maqam].items()}, 'context_window': profile.window,
            'midi_bend_range_semitones': MX.BEND_RANGE_SEMITONES,
            'note': ('Provisional offsets from 20th-century theoretical tuning systems (DiArMaqAr); not measured from '
                     'these performers and not reviewed by an Arabic music expert. Pitches and timing are unchanged.')}


def _maqam_tuning(joined, prompt_count, prompt_end, maqam, tonic_midi, profile=MT.PROVISIONAL_DIARMAQAR):
    """Experimental tuning for one timing view, computed over prompt + continuation together so the
    context guard sees across the boundary. Keys, onsets, offsets and velocities are never changed."""
    annotated = MT.annotate(joined.notes, maqam, tonic_midi, profile)
    if [(a['onset'], a['pitch']) for a in annotated] != [(n['onset'], n['pitch']) for n in joined.notes]:
        raise RuntimeError('Tuning annotation changed the note order')
    prompt, continuation = annotated[:prompt_count], annotated[prompt_count:]
    # join_timelines shifted the continuation by the prompt length; the continuation-only file starts at 0 like the 12-TET one.
    local = [{**n, 'onset': n['onset'] - prompt_end, 'offset': n['offset'] - prompt_end} for n in continuation]
    short = lambda n: (f"{n['degree']}: {n['cents']:+.0f} cents (provisional)" if n['cents'] else
                       n['reason'] if n['guarded'] else '')
    return {'prompt_cents': [n['cents'] for n in prompt], 'cents': [n['cents'] for n in continuation],
            'prompt_labels': [short(n) for n in prompt], 'labels': [short(n) for n in continuation],
            'retuned': sum(n['cents'] != 0 for n in annotated), 'guarded': sum(n['guarded'] for n in annotated),
            'midi_base64': base64.b64encode(MX.microtonal_midi_bytes(local, program=PROGRAM))
            .decode('ascii'),
            'combined_midi_base64': base64.b64encode(MX.microtonal_midi_bytes(annotated, program=PROGRAM,
                                                                             marker_s=prompt_end)).decode('ascii')}


def _expression(joined, prompt_count, prompt_end, maqam, tonic_midi, profile, tuning_profile=MT.PROVISIONAL_DIARMAQAR):
    """OPTIONAL experimental vibrato on the continuation (src/expression.py). Keys and timing never change;
    the prompt is played as uploaded. Returns MIDI with ornaments alone and with ornaments + static tuning."""
    if profile is None:
        return None
    static = [n['cents'] for n in MT.annotate(joined.notes, maqam, tonic_midi, tuning_profile)]
    continuation = list(joined.notes[prompt_count:])
    ornaments = X.plan(continuation, profile, seed=X.seed_for(continuation), static_cents=static[prompt_count:])
    bends = [[] for _ in range(prompt_count)] + [o['bend'] for o in ornaments]
    def files(cents):
        full = [{**n, 'cents': c, 'bend': b} for n, c, b in zip(joined.notes, cents, bends)]
        local = [{**n, 'onset': n['onset'] - prompt_end, 'offset': n['offset'] - prompt_end} for n in full[prompt_count:]]
        enc = lambda notes, **o: base64.b64encode(MX.microtonal_midi_bytes(notes, program=PROGRAM, **o)).decode('ascii')
        return enc(local), enc(full, marker_s=prompt_end)
    plain = files([0.0] * len(joined.notes))
    tuned = files(static)
    return {'status': 'experimental', 'bends': [o['bend'] for o in ornaments], 'types': [o['type'] for o in ornaments],
            'ornamented': sum(bool(o['bend']) for o in ornaments),
            'midi_base64': plain[0], 'combined_midi_base64': plain[1],
            'tuned_midi_base64': tuned[0], 'tuned_combined_midi_base64': tuned[1]}


def tonic_status(grade, profile_shift):
    """What the studio tells the user about one candidate tonic, from its Notebook 04 evidence grade.

    'supported': the profile and the final note both point to it. 'conflict': neither does, and it is not a
    fourth/fifth from the profile's best fit. Everything else is 'uncertain', including fourth/fifth cases,
    which pitch-class profiles cannot separate.
    """
    if grade == 'final_and_profile':
        return 'supported'
    if grade == 'conflict' and profile_shift not in P.FOURTH_FIFTH_SHIFTS:
        return 'conflict'
    return 'uncertain'


def assess_tonic(pitches, maqam, profiles):
    """Tonic evidence for a melody, reusing the Notebook 04 cues (training pitch-class profile + final note).

    This is a statistical hint, not a tonic detector. On validation phrases the profile's best fit is the true
    tonic only about half the time; when the final note agrees with it, about 70-85% of the time, and nearly all
    remaining errors are fourth/fifth confusions. So a tonic other than the reference is recommended only when
    both cues agree on it AND both contradict the reference (C for Rast, D for Bayati).
    """
    reference = P.TONIC_REFERENCE[maqam] % 12
    template = np.roll(np.array([profiles[maqam][pc] for pc in range(12)]), reference)
    shift, score = P.best_transposition(P.pitch_class_histogram(pitches), template)
    profile_tonic, final = (reference + shift) % 12, int(pitches[-1]) % 12
    candidates = []
    for tonic in range(12):
        offset = (profile_tonic - tonic) % 12
        grade = P.tonic_evidence(final == tonic, offset)
        candidates.append({'pitch_class': tonic, 'name': NAMES[tonic], 'evidence': grade,
                           'status': tonic_status(grade, offset)})
    agree = final == profile_tonic
    recommended = profile_tonic if agree and candidates[reference]['status'] == 'conflict' else reference
    return {'maqam': maqam, 'reference_tonic': reference, 'profile_tonic': profile_tonic,
            'profile_correlation': round(float(score), 3), 'final_tonic': final,
            'cues': 'agree' if agree else 'fourth_fifth' if (final - profile_tonic) % 12 in P.FOURTH_FIFTH_SHIFTS else 'disagree',
            'fourth_fifth_of_profile_tonic': sorted({(profile_tonic + 5) % 12, (profile_tonic + 7) % 12}),
            'recommended_tonic': recommended, 'changed_from_reference': recommended != reference,
            'note_count': len(pitches), 'candidates': candidates}


def tonic_message(assessment, tonic):
    """Warning text for generation (None when the chosen tonic is supported or only weakly uncertain)."""
    status = assessment['candidates'][tonic]['status']
    profile, final = assessment['profile_tonic'], assessment['final_tonic']
    maqam = assessment['maqam']
    effect = ('A wrong tonic changes the scale degrees the model continues from and, with maqam tuning on, '
              'which notes are lowered.')
    if status == 'conflict':
        hint = NAMES[profile] if final == profile else f'{NAMES[profile]} (or {NAMES[final]})'
        return (f'Tonic check: the melody\'s notes point to {maqam} on {hint}, not the chosen {NAMES[tonic]}. '
                f'{effect} This is a statistical hint from the notes, not a certainty.')
    related = {(tonic + 5) % 12, (tonic + 7) % 12} & {profile, final}
    if status == 'uncertain' and related:
        return (f'Tonic uncertain: {NAMES[tonic]} and {", ".join(NAMES[r] for r in sorted(related))} are a fourth/fifth '
                f'apart and share most notes, which pitch analysis cannot tell apart. Check the tonic by ear. {effect}')
    return None


class ContinuationService:
    def __init__(self, root, models, default_model, presets, default_preset, rhythm_match=True,
                 rhythm_strength=H.DEFAULT_STRENGTH, rhythm_max_factor=H.DEFAULT_MAX_FACTOR):
        self.root = Path(root).resolve()
        out = self.root / P.OUTPUT_DIR
        vocab_bytes = (out / 'vocabulary.json').read_bytes()
        manifest = json.loads((out / 'artifact_manifest.json').read_text(encoding='utf-8'))
        if T.sha256(vocab_bytes) != manifest['vocabulary.json']:
            raise RuntimeError('Frozen vocabulary differs from its export manifest')
        self.vocab_sha = T.sha256(vocab_bytes)
        self.vocabulary = json.loads(vocab_bytes)
        self.token_to_id = self.vocabulary['token_to_id']
        if len(self.token_to_id) != 374:
            raise RuntimeError('Expected the frozen 374-token vocabulary')
        self.id_to_token = {i: t for t, i in self.token_to_id.items()}
        self.edges = self.vocabulary['duration_edges_s']
        self.pitch_offsets = set(self.vocabulary['pitch_offsets'])
        self.decoder = DurationDecoder.load(self.root / 'models/playback_duration_v1/decoder_profile.json', self.vocab_sha)
        self.specs = {m.id: m for m in models}
        self.default_model, self.presets, self.default_preset = default_model, presets, default_preset
        H.match_factor(1.0, 1.0, rhythm_strength, rhythm_max_factor)  # validates the settings
        self.rhythm_match, self.rhythm_strength, self.rhythm_max_factor = rhythm_match, rhythm_strength, rhythm_max_factor
        self._lstm, self._ngram, self._v3, self._motion = {}, {}, {}, {}
        # Training pitch-class profile per maqam, from the frozen training performances only.
        performances = [json.loads(line) for line in (out / 'performances.jsonl').read_text(encoding='utf-8').splitlines()]
        self.profiles = M.pitch_class_profiles([p for p in performances if p['split'] == 'train'])
        # Optional experimental vibrato profile (training-only statistics); absent -> feature off.
        self.expression_profile = X.load_profile(self.root / X.PROFILE_PATH)

    # ------------------------------------------------------------ models

    def model(self, model_id, maqam):
        spec = self.specs.get(model_id)
        if spec is None:
            raise InferenceError('unknown_model', f'Unknown model "{model_id}".')
        if spec.kind == 'lstm_v3':
            if model_id not in self._v3:
                from src.v3.serve import V3Generator
                self._v3[model_id] = V3Generator(self.root, spec.path)
            return self._v3[model_id]
        if spec.kind == 'lstm':
            if model_id not in self._lstm:
                model, metadata = load_checkpoint(self.root / spec.path, expected_vocabulary_sha256=self.vocab_sha)
                if metadata.get('test_set_used'):
                    raise RuntimeError('Checkpoint reports test-set use')
                self._lstm[model_id] = model
            return G.LSTMScorer(self._lstm[model_id], maqam)
        if spec.kind == 'motion_product':
            from src import motion_ngram as MN
            cache = self._motion.setdefault(model_id, {})
            return MN.product_scorer(self.root / spec.path, self.vocabulary, maqam, cache=cache)
        if maqam not in self._ngram:
            self._ngram[maqam] = N.load(self.root / N.MODEL_DIR / f'{maqam.lower()}_order4.json.gz')
        return G.NGramScorer(self._ngram[maqam])

    def describe(self):
        return {'models': [{'id': s.id, 'label': s.label, 'kind': s.kind} for s in self.specs.values()],
                'default_model': self.default_model,
                'presets': {k: v.as_dict() for k, v in self.presets.items()}, 'default_preset': self.default_preset,
                'rhythm_match': {'default': self.rhythm_match, 'strength': self.rhythm_strength,
                                 'max_factor': self.rhythm_max_factor},
                'maqams': list(P.MAQAMS), 'tonic_reference': {m: NAMES[v % 12] + str(v // 12 - 1)
                                                             for m, v in P.TONIC_REFERENCE.items()},
                'limits': {'max_bytes': MAX_BYTES, 'min_prompt_notes': MIN_PROMPT_NOTES, 'max_length': MAX_LENGTH,
                           'max_candidates': MAX_CANDIDATES}}

    # ------------------------------------------------------------ input conversion

    def read_midi(self, data):
        if not data:
            raise InferenceError('empty_file', 'The MIDI file is empty.')
        if len(data) > MAX_BYTES:
            raise InferenceError('file_too_large', 'MIDI files must be 5 MB or smaller.')
        if data[:4] != b'MThd':
            raise InferenceError('not_midi', 'This file does not have a Standard MIDI header.')
        try:
            midi = T.read_midi(data)
            notes = T.extract_notes(midi)
        except Exception as error:  # mido raises several exception types for malformed files
            raise InferenceError('unreadable_midi', f'The MIDI file could not be parsed ({type(error).__name__}).') from error
        drums = [n for n in notes if n['channel'] == 9]
        notes = [n for n in notes if n['channel'] != 9]
        if not notes:
            raise InferenceError('no_notes', 'The MIDI file contains no pitched notes.')
        return midi, notes, len(drums)

    def _melody_line(self, notes):
        """Training-rule monophonic reduction with the studio's rejection limits."""
        kept, audit = P.reduce_monophonic(notes)
        dropped = sum(a['status'] != 'kept' for a in audit)
        truncated = sum(a['truncated_by_s'] > 0 for a in audit)
        if dropped / len(notes) > MAX_POLYPHONY_DROP:
            raise InferenceError('not_monophonic', f'This file looks polyphonic: {dropped} of {len(notes)} notes would be '
                                 'removed. Upload a single melodic line.')
        if len(kept) < MIN_PROMPT_NOTES:
            raise InferenceError('too_few_notes', f'At least {MIN_PROMPT_NOTES} notes are needed; this melody has {len(kept)}.')
        return kept, dropped, truncated

    def analyze_tonic(self, data, maqam):
        """Tonic evidence for an upload before generation (same reading rules as convert)."""
        if maqam not in P.MAQAMS:
            raise InferenceError('maqam_required', 'Choose Rast or Bayati explicitly.')
        _, notes, _ = self.read_midi(data)
        kept, _, _ = self._melody_line(notes)
        return assess_tonic([n['pitch'] for n in kept], maqam, self.profiles)

    def convert(self, data, maqam, tonic_pitch_class=None):
        """Uploaded bytes -> monophonic notes, frozen tokens, and warnings."""
        if maqam not in P.MAQAMS:
            raise InferenceError('maqam_required', 'Choose Rast or Bayati explicitly.')
        midi, notes, drums = self.read_midi(data)
        warnings, facts = [], {}
        structure = T.structure(midi)
        if drums:
            warnings.append(f'{drums} percussion-channel notes were ignored.')
        if structure['nonzero_pitchwheel_messages']:
            warnings.append('Pitch-bend messages were ignored: the model only reads 12-tone MIDI keys.')
        if len(structure['note_channels']) > 1:
            warnings.append(f"Notes on {len(structure['note_channels'])} channels were merged into one melody.")
        kept, dropped, truncated = self._melody_line(notes)
        facts.update(source_notes=len(notes), kept_notes=len(kept), dropped_notes=dropped, truncated_notes=truncated)
        if dropped:
            warnings.append(f'{dropped} simultaneous notes were removed (the longest note of each chord was kept).')
        if truncated:
            warnings.append(f'{truncated} overlapping notes were shortened to make one melodic line.')

        # Tonic: the model assumes Rast on C and Bayati on D (pitch-class relative).
        reference = P.TONIC_REFERENCE[maqam]
        if tonic_pitch_class is None:
            tonic_pitch_class = reference % 12
        if not 0 <= int(tonic_pitch_class) <= 11:
            raise InferenceError('invalid_tonic', 'Tonic must be a pitch class from 0 (C) to 11 (B).')
        tonic_pitch_class = int(tonic_pitch_class)
        shift = (tonic_pitch_class - reference) % 12
        shift = shift - 12 if shift > 6 else shift
        assessment = assess_tonic([n['pitch'] for n in kept], maqam, self.profiles)
        status = assessment['candidates'][tonic_pitch_class]['status']
        facts.update(tonic=NAMES[tonic_pitch_class], transposition_semitones=shift,
                     profile_best_tonic=NAMES[assessment['profile_tonic']],
                     profile_correlation=assessment['profile_correlation'],
                     final_note=NAMES[assessment['final_tonic']], tonic_status=status)
        message = tonic_message(assessment, tonic_pitch_class)
        if message:
            warnings.append(message)
        elif status == 'uncertain':
            facts['tonic_note'] = ('Only one cue (pitch-class profile or final note) supports this tonic; '
                                   'pitch analysis is a hint, not a reliable tonic detector.')
        if shift:
            warnings.append(f'The melody was transposed by {-shift:+d} semitones to the model\'s {maqam} tonic '
                            f'({NAMES[reference % 12]}) and the continuation transposed back.')
        transposed = [{**n, 'pitch': n['pitch'] - shift, 'offset_original': n['offset_original']} for n in kept]
        events = P.encode_events(transposed, maqam)
        tokens = [P.event_token(e, self.edges, self.pitch_offsets) for e in events]
        notes_tokens = [t for t in tokens if t.startswith('N:')]
        unknown = sum(t.startswith('N:UNK') for t in notes_tokens)
        if unknown / len(notes_tokens) > MAX_UNKNOWN_PITCH:
            raise InferenceError('pitch_range', f'{unknown} of {len(notes_tokens)} notes are outside the pitch range seen in '
                                 f'training ({min(self.pitch_offsets):+d} to {max(self.pitch_offsets):+d} semitones '
                                 f'around {NAMES[reference % 12]}4). Check the octave and tonic.')
        if unknown:
            warnings.append(f'{unknown} notes are outside the trained pitch range and enter the model as "unknown pitch".')
        long_notes = sum(e['kind'] == 'note' and e['duration_s'] > self.edges[-1] for e in events)
        short_notes = sum(e['kind'] == 'note' and e['duration_s'] < self.edges[0] for e in events)
        if long_notes:
            warnings.append(f'{long_notes} notes are longer than {self.edges[-1]:.2f} s and share the longest duration class.')
        if short_notes:
            warnings.append(f'{short_notes} notes are shorter than {self.edges[0] * 1000:.0f} ms and share the shortest class.')
        facts.update(events=len(tokens), rests=sum(t.startswith('R:') for t in tokens), breaks=tokens.count(P.BREAK),
                     context_events_used=min(len(tokens), 64))
        prompt_notes = [{'onset': n['onset'] - kept[0]['onset'], 'offset': n['offset'] - kept[0]['onset'],
                         'pitch': n['pitch'], 'velocity': n['velocity']} for n in kept]
        return {'tokens': tokens, 'token_ids': [self.token_to_id[t] for t in tokens], 'shift': shift,
                'notes': prompt_notes, 'source_notes': notes, 'warnings': warnings, 'facts': facts,
                'tonic_midi': reference + shift, 'events': events}

    # ------------------------------------------------------------ generation

    def _timing(self, timeline, shift, prompt_timeline, prompt_end, maqam, tonic_midi):
        notes = [{**n, 'pitch': n['pitch'] + shift} for n in timeline.notes]
        if any(not 0 <= n['pitch'] <= 127 for n in notes):
            raise InferenceError('pitch_range', 'The transposed continuation left the MIDI range.')
        continuation = R.Timeline(tuple(notes), timeline.duration_s, timeline.silences)
        joined = R.join_timelines(prompt_timeline, continuation)
        return {'duration_s': timeline.duration_s, 'notes': notes, 'silences': list(timeline.silences),
                'midi_base64': _midi_b64(continuation), 'combined_midi_base64': _midi_b64(joined, marker_s=prompt_end),
                'maqam_tuning': _maqam_tuning(joined, len(prompt_timeline.notes), prompt_end, maqam, tonic_midi),
                'expression': _expression(joined, len(prompt_timeline.notes), prompt_end, maqam, tonic_midi,
                                          self.expression_profile)}

    def continue_midi(self, data, maqam, model_id=None, preset=None, temperature=None, length=32,
                      candidates=1, seed=0, tonic_pitch_class=None, rhythm_match=None):
        model_id = model_id or self.default_model
        preset = preset or self.default_preset
        rhythm_match = self.rhythm_match if rhythm_match is None else bool(rhythm_match)
        if preset not in self.presets:
            raise InferenceError('unknown_preset', f'Unknown generation preset "{preset}".')
        if not 4 <= int(length) <= MAX_LENGTH:
            raise InferenceError('invalid_length', f'Continuation length must be between 4 and {MAX_LENGTH} events.')
        if not 1 <= int(candidates) <= MAX_CANDIDATES:
            raise InferenceError('invalid_candidates', f'Request between 1 and {MAX_CANDIDATES} candidates.')
        config = self.presets[preset]
        if temperature is not None:
            if not 0.1 <= float(temperature) <= 2.0:
                raise InferenceError('invalid_temperature', 'Temperature must be between 0.1 and 2.0.')
            config = G.DecodingConfig(**{**config.as_dict(), 'temperature': float(temperature)})
        converted = self.convert(data, maqam, tonic_pitch_class)
        scorer = self.model(model_id, maqam)
        prompt_ids = converted['token_ids'][-64:]
        prompt_tokens = converted['tokens'][-64:]
        warnings = list(converted['warnings'])
        if self.specs[model_id].kind == 'lstm_v3':
            warnings.append('Note lengths come from 16 learned duration classes (with legato/detached articulation) decoded '
                            'with training medians; dynamics are not reproduced. Velocity is fixed at 80.')
        else:
            warnings.append('Durations come from 8 duration classes decoded with training medians; expressive timing, '
                            'dynamics and exact long-note lengths are not reproduced. Velocity is fixed at 80.')
        _, tuning_warnings = tuning.apply(converted['notes'], maqam, converted['tonic_midi'])
        warnings += tuning_warnings
        prompt_end = max(n['offset'] for n in converted['notes'])
        prompt_timeline = R.Timeline(tuple({k: n[k] for k in ('onset', 'offset', 'pitch', 'velocity')}
                                           for n in converted['notes']), prompt_end)
        # Pace is measured on the notes the model actually sees (the last 64 events).
        context_notes = sum(t.startswith('N:') for t in prompt_tokens)
        context = converted['notes'][-context_notes:]
        prompt_onsets = [n['onset'] for n in context]
        prompt_offsets = [n['offset'] for n in context]
        prompt_ioi = H.phrase_ioi(prompt_onsets, offsets=prompt_offsets)
        prompt_rate = len(context) / (prompt_end - context[0]['onset'])
        if self.specs[model_id].kind == 'lstm_v3' and config.repetition_penalty > 1:
            warnings.append('The v3 model does not use the repetition penalty of this preset.')
        results = []
        for index in range(int(candidates)):
            rng = np.random.default_rng([int(seed), index])
            if self.specs[model_id].kind == 'lstm_v3':
                tokens, original, ended = scorer.continue_events(
                    converted['events'], maqam, int(length), rng, config.temperature, config.top_p, config.register_margin)
                metric_tokens = V3.pseudo_v1_tokens(tokens)
            else:
                g = G.generate(scorer, prompt_ids, int(length), self.token_to_id, rng, config)
                tokens, ended = [self.id_to_token[i] for i in g['ids']], g['ended_with_eos']
                original = H.scaled_timeline(tokens, maqam, self.edges, self.decoder, 1.0)
                metric_tokens = tokens
            matched, info = H.match_timeline(prompt_onsets, original, self.rhythm_strength, self.rhythm_max_factor,
                                             prompt_offsets=prompt_offsets)
            timings = {k: self._timing(t, converted['shift'], prompt_timeline, prompt_end, maqam, converted['tonic_midi'])
                       for k, t in (('original', original), ('matched', matched))}
            active, other = ('matched', 'original') if rhythm_match else ('original', 'matched')
            results.append({'index': index, 'seed': [int(seed), index], 'tokens': tokens,
                            'ended_with_eos': ended, **timings[active], 'timing': active,
                            'alternate': {'timing': other, **timings[other]}, 'rhythm': info.as_dict(),
                            'statistics': {k: v for k, v in M.continuation_metrics(prompt_tokens, metric_tokens, maqam,
                                                                                    self.profiles).items()
                                           if k != 'duration_bins'}})
        if rhythm_match and not all(r['rhythm']['applied'] for r in results):
            warnings.append('Pace matching could not measure the pace of your melody or of a thread (too few notes '
                            "within phrases), so those threads keep the model's own timing.")
        if rhythm_match and any(r['rhythm']['clamped'] for r in results):
            warnings.append(f'Pace matching reached its limit (x{self.rhythm_max_factor:g}) for at least one thread, '
                            'so it may still move faster or slower than your melody.')
        return {'maqam': maqam, 'model': model_id, 'preset': preset, 'decoding': config.as_dict(), 'length': int(length),
                'prompt': {'notes': converted['notes'], 'duration_s': prompt_end, 'tokens': converted['tokens'],
                           'facts': {**converted['facts'], 'pace_ioi_s': prompt_ioi, 'notes_per_s': round(prompt_rate, 3)}},
                'rhythm_match': {'enabled': rhythm_match, 'strength': self.rhythm_strength,
                                 'max_factor': self.rhythm_max_factor},
                'candidates': results, 'warnings': warnings, 'tuning': tuning.EQUAL_TEMPERAMENT.name,
                'maqam_tuning_profile': tuning_profile(maqam, converted['tonic_midi']),
                'vocabulary_sha256': self.vocab_sha}
