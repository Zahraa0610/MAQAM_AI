"""PROTOTYPE context-aware maqam tuning layer (playback/export only; never used in training).

Isolated from production: src/tuning.py, the API and the website still ship 12-TET.

What it does
------------
Notes keep their MIDI key. Each note gets an extra ``cents`` deviation, chosen by a small,
explicit rule set, plus a ``reason`` and ``confidence`` so every decision can be audited:

1. Only the half-flat degrees that the Taqasim transcriptions write as ordinary keys are
   candidates (see docs/MICROTONAL_SOLUTION_STUDY.md section 1):
       Rast   (tonic C): +4 E  -> segah (E half-flat), +11 B -> awj (B half-flat)
       Bayati (tonic D): +2 E  -> segah (E half-flat)
   Every other key (including B-flat +10 in Rast, E-flat +3, F-sharp, ...) is left at 12-TET.
   Rast's descending B-flat (ajam) is therefore never lowered: the transcribers already wrote
   it as +10, and in the training split +11 is followed by a higher note 66% of the time and
   +10 by a lower note 61% of the time.
2. Guard: if a note from the maqam's "foreign accidental" set occurs within ``window`` notes
   in the same phrase, a candidate is left at 12-TET and marked low confidence, because a
   modulation (e.g. jins Ajam/Rast on D, Hijaz on D, Kurd on D) may make the written key the
   intended pitch. This cannot detect modulations that use no foreign key (e.g. Rast -> Ajam
   on C uses the same keys); that limitation is documented, not hidden.

The cents values are PROVISIONAL. They are the median of the 20th-century tuning systems in
the Digital Arabic Maqam Archive (DiArMaqAr, queried 2026-11-24), not a measurement of these
performers and not reviewed by an Arabic music expert.
"""

from dataclasses import dataclass, field

from src import tuning as production_tuning   # reuse its validator; production profile is untouched

TONIC_PC = {'Rast': 0, 'Bayati': 2}           # same fixed references as taqasim_v1 / v3
PHRASE_GAP_S = 1.0                            # same phrase-break threshold as taqasim_v1 / v3

DEGREE_NAMES = {
    'Rast': {0: 'rast (I)', 2: 'dugah (II)', 3: 'E-flat (foreign)', 4: 'segah (III)', 5: 'chahargah (IV)',
             6: 'F-sharp (foreign)', 7: 'nawa (V)', 8: 'A-flat (foreign)', 9: 'husayni (VI)',
             10: 'ajam (VII desc.)', 11: 'awj (VII asc.)', 1: 'D-flat (foreign)'},
    'Bayati': {0: 'dugah (I)', 1: 'E-flat / kurdi (foreign)', 2: 'segah (II)', 3: 'chahargah (III)',
               4: 'F-sharp (foreign)', 5: 'nawa (IV)', 6: 'G-sharp (foreign)', 7: 'husayni (V)',
               8: 'ajam (VI)', 9: 'B natural (ambiguous)', 10: 'kurdan (VII)', 11: 'C-sharp (foreign)'},
}
# Keys whose nearby presence suggests a modulation in which a candidate key may be meant literally.
FOREIGN = {'Rast': {1, 3, 6, 8}, 'Bayati': {1, 4, 6, 11}}


@dataclass(frozen=True)
class ContextProfile:
    name: str
    cents: dict                              # {maqam: {pitch-class offset from tonic: cents}}
    source: str
    window: int = 4                          # notes before/after, within one phrase
    guard: bool = True
    reviewed_by_expert: bool = False
    notes: tuple = field(default_factory=tuple)

    def validate(self):
        production_tuning.TuningProfile(self.name, self.cents, self.reviewed_by_expert, self.source).validate()
        if not 0 <= self.window <= 16:
            raise ValueError('window must be 0-16 notes')
        return self


PROVISIONAL_DIARMAQAR = ContextProfile(
    name='Provisional maqam tuning (DiArMaqAr 20th-century median)',
    cents={'Rast': {4: -46.0, 11: -50.0}, 'Bayati': {2: -50.0}},
    source=('Median deviation from the written 12-TET key across 10 twentieth-century tuning systems in DiArMaqAr '
            '(Meshshaqa 1899, Ronzevalle 1904, al-Khulai & Ragheb 1904, al-Dik 1926a, Cairo 1929, Cairo 1932b, '
            'Mukhtar & Musharrafa 1944, al-Sabbagh 1954, 24-EDO, Allami 2025). Range: Rast III -27..-50, '
            'Rast VII -29..-53, Bayati II -32..-51 cents. Not expert-reviewed.'))
QUARTER_TONE_24EDO = ContextProfile(
    name='24-EDO quarter tones (theoretical)', cents={'Rast': {4: -50.0, 11: -50.0}, 'Bayati': {2: -50.0}},
    source='Anglo-European 24-EDO: every half-flat exactly -50 cents.')
NO_GUARD = ContextProfile(name='Provisional, pitch-class only (no context guard)',
                          cents=PROVISIONAL_DIARMAQAR.cents, source=PROVISIONAL_DIARMAQAR.source, guard=False)


def phrases(notes, gap_s=PHRASE_GAP_S):
    """Phrase index per note: a silence longer than gap_s starts a new phrase."""
    out, phrase, previous_end = [], 0, None
    for n in notes:
        if previous_end is not None and n['onset'] - previous_end > gap_s:
            phrase += 1
        out.append(phrase)
        previous_end = n['offset'] if previous_end is None else max(previous_end, n['offset'])
    return out


def annotate(notes, maqam, tonic_midi, profile=PROVISIONAL_DIARMAQAR):
    """Return a copy of ``notes`` (time-ordered dicts with onset/offset/pitch) with tuning fields.

    Added fields: cents, degree, candidate (bool), guarded (bool), reason, confidence.
    Pitch, onset, offset and velocity are never changed."""
    profile.validate()
    if maqam not in TONIC_PC:
        raise ValueError(f'Unsupported maqam: {maqam}')
    notes = sorted(notes, key=lambda n: n['onset'])
    tonic_pc = tonic_midi % 12
    pcs = [(n['pitch'] - tonic_pc) % 12 for n in notes]
    phrase_ids = phrases(notes)
    table = {int(k): float(v) for k, v in profile.cents.get(maqam, {}).items()}
    out = []
    for i, (n, pc) in enumerate(zip(notes, pcs)):
        degree = DEGREE_NAMES[maqam][pc]
        record = {**n, 'degree': degree, 'pitch_class_offset': pc, 'candidate': pc in table,
                  'guarded': False, 'cents': 0.0}
        if pc not in table:
            record.update(reason='not a half-flat degree: kept at 12-TET',
                          confidence='foreign' if pc in FOREIGN[maqam] else 'high')
        else:
            lo, hi = max(0, i - profile.window), min(len(notes), i + profile.window + 1)
            nearby = sorted({pcs[j] for j in range(lo, hi) if j != i and phrase_ids[j] == phrase_ids[i]
                             and pcs[j] in FOREIGN[maqam]})
            if profile.guard and nearby:
                names = ', '.join(f'+{q} {DEGREE_NAMES[maqam][q]}' for q in nearby)
                record.update(guarded=True, confidence='low',
                              reason=f'possible modulation ({names} within {profile.window} notes): kept at 12-TET')
            else:
                record.update(cents=table[pc], confidence='medium',
                              reason=f'{degree}: half-flat written as 12-TET key, lowered {table[pc]:+.0f} c (provisional)')
        out.append(record)
    return out


def summary(annotated):
    candidates = [n for n in annotated if n['candidate']]
    return {'notes': len(annotated), 'candidates': len(candidates),
            'retuned': sum(n['cents'] != 0 for n in annotated),
            'guarded': sum(n['guarded'] for n in annotated),
            'unchanged': sum(n['cents'] == 0 for n in annotated)}
