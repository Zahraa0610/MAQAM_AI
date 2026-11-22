"""Isolated, explicit tuning layer for PLAYBACK ONLY. Training data are never reinterpreted.

What the data contain: taqasim_v1 stores 12-tone MIDI keys. Half-flat maqam
degrees were written as ordinary keys (training counts, relative to the tonic
reference):
  Rast on C:  +4 (E) carries 14.3% of notes and +3 (E-flat) 1.3%, so the half-flat
              third is written as E. The seventh appears as both +11 (B, 6.4%) and
              +10 (B-flat, 5.3%): ascending/descending practice cannot be separated
              from keys alone.
  Bayati on D: +2 (E) carries 12.6% and +1 (E-flat) 1.7%, so the half-flat second
              is written as E.
Pitch-bend messages exist in 26 Johnny-group files, but their values are small and
irregular (expressive bends, not a consistent quarter-tone code); tokenization
ignores them.

Therefore the only shipped profile is 12-tone equal temperament, which is what the
MIDI literally encodes. A cents profile for half-flat degrees must come from an
Arabic music expert; this module validates such a profile, refuses unreviewed
profiles unless explicitly allowed, and always reports what was applied.
"""

from dataclasses import dataclass, field
import json
from pathlib import Path

AMBIGUOUS_DEGREES = {
    'Rast': {4: 'third degree: E half-flat in Rast, written as E natural (+4)',
             11: 'seventh degree: B half-flat ascending vs B-flat (+10) descending; both keys occur'},
    'Bayati': {2: 'second degree: E half-flat in Bayati, written as E natural (+2)'},
}
EXPERT_QUESTIONS = [
    'For these recordings, which MIDI keys stand for half-flat degrees (Rast +4, +11; Bayati +2), and are any '
    'E-flat/E (Rast +3/+4) or B-flat/B (+10/+11) occurrences genuinely distinct pitches?',
    'What cents deviations should playback use for each half-flat degree, and do they differ by register or '
    'melodic direction in these performers\' practice?',
    'Is a fixed tonic (Rast C4, Bayati D4) appropriate for all Rami and Johnny files, including the three '
    'profile/final-note conflicts recorded in Notebook 04?',
    'Do the small pitch-bend values in 26 Johnny files carry intended microtonal information?',
]
BEND_RANGE_CENTS = 200  # General MIDI default pitch-bend range (+/- 2 semitones)


@dataclass(frozen=True)
class TuningProfile:
    name: str
    cents: dict = field(default_factory=dict)   # {maqam: {pitch_class_offset (0-11): cents}}
    reviewed_by_expert: bool = False
    source: str = ''

    def validate(self):
        for maqam, degrees in self.cents.items():
            if maqam not in AMBIGUOUS_DEGREES:
                raise ValueError(f'Unknown maqam in tuning profile: {maqam}')
            for degree, cents in degrees.items():
                if not 0 <= int(degree) <= 11:
                    raise ValueError('Tuning degrees are pitch-class offsets 0-11 from the tonic')
                if not -100 < float(cents) < 100:
                    raise ValueError('Cents deviations must be strictly within +/-100')
        return self

    def deviation(self, maqam, pitch_offset):
        return float(self.cents.get(maqam, {}).get(pitch_offset % 12, self.cents.get(maqam, {}).get(str(pitch_offset % 12), 0.0)))


EQUAL_TEMPERAMENT = TuningProfile('12-TET (as encoded in the MIDI)', {}, True,
                                  'No deviation: plays exactly the keys stored in the data.')


def load_profile(path):
    data = json.loads(Path(path).read_text(encoding='utf-8'))
    return TuningProfile(data['name'], data.get('cents', {}), bool(data.get('reviewed_by_expert')),
                         data.get('source', '')).validate()


def apply(notes, maqam, tonic_midi, profile=EQUAL_TEMPERAMENT, allow_unreviewed=False):
    """Return (notes with a 'cents' field, warnings). Pitches are never changed."""
    profile.validate()
    warnings = []
    if not profile.reviewed_by_expert and not allow_unreviewed:
        raise ValueError('Refusing an unreviewed tuning profile; pass allow_unreviewed=True for experiments')
    if not profile.reviewed_by_expert:
        warnings.append(f"Tuning profile '{profile.name}' has not been reviewed by an Arabic music expert.")
    tuned = [{**n, 'cents': profile.deviation(maqam, n['pitch'] - tonic_midi)} for n in notes]
    if profile is EQUAL_TEMPERAMENT or not any(n['cents'] for n in tuned):
        degrees = ', '.join(f'{d:+d}' for d in AMBIGUOUS_DEGREES[maqam])
        warnings.append(f'Playback uses 12-tone keys; half-flat degrees of {maqam} (offsets {degrees}) sound as '
                        f'the nearest written key, not authentic maqam intonation.')
    return tuned, warnings


def bend_value(cents):
    """MIDI pitchwheel value for a deviation, assuming the default +/-2 semitone range."""
    return max(-8192, min(8191, round(cents / BEND_RANGE_CENTS * 8192)))
