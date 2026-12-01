"""Public API contracts. No filesystem paths or checkpoint contents are exposed."""

from typing import Literal

from pydantic import BaseModel, Field


class HealthResponse(BaseModel):
    status: Literal['ok'] = 'ok'
    service: Literal['maqam-studio'] = 'maqam-studio'
    phase: Literal[2] = 2


class ArtifactStatus(BaseModel):
    key: str
    label: str
    present: bool
    readable: bool
    integrity: Literal['not_checked', 'verified', 'mismatch', 'unavailable'] = 'not_checked'


class ModelStatus(BaseModel):
    id: str
    label: str
    artifacts_available: bool
    inference_enabled: bool = False
    artifacts: list[ArtifactStatus]


class Capabilities(BaseModel):
    midi_upload: bool = False
    generation: bool = False
    playback: bool = False
    midi_export: bool = False
    wav_export: bool = False


class StudioStatus(BaseModel):
    dataset: Literal['taqasim_v1'] = 'taqasim_v1'
    maqams: list[Literal['Rast', 'Bayati']] = ['Rast', 'Bayati']
    vocabulary_size: int | None
    capabilities: Capabilities
    models: list[ModelStatus]
    blockers: list[str]


class UnavailableDetail(BaseModel):
    code: Literal['inference_not_enabled'] = 'inference_not_enabled'
    message: str


class ErrorDetail(BaseModel):
    code: str
    message: str


class ContinuationRequest(BaseModel):
    midi_base64: str = Field(min_length=1, max_length=7_000_000)  # 5 MB file after base64 expansion
    maqam: Literal['Rast', 'Bayati']
    model: str | None = None
    preset: str | None = None
    temperature: float | None = Field(default=None, ge=0.1, le=2.0)
    length: int = Field(default=32, ge=4, le=64)
    candidates: int = Field(default=1, ge=1, le=4)
    seed: int = Field(default=0, ge=0, le=2**31 - 1)
    tonic_pitch_class: int | None = Field(default=None, ge=0, le=11)
    rhythm_match: bool | None = None  # None = server default from inference_config.json


class TonicRequest(BaseModel):
    midi_base64: str = Field(min_length=1, max_length=7_000_000)
    maqam: Literal['Rast', 'Bayati']


class TonicCandidate(BaseModel):
    pitch_class: int
    name: str
    evidence: Literal['final_and_profile', 'final_with_fourth_fifth_ambiguity', 'final_only', 'profile_only', 'conflict']
    status: Literal['supported', 'uncertain', 'conflict']


class TonicAnalysis(BaseModel):
    """A statistical hint from the training pitch-class profile and the final note; not a tonic detector."""
    maqam: Literal['Rast', 'Bayati']
    reference_tonic: int
    profile_tonic: int
    profile_correlation: float
    final_tonic: int
    cues: Literal['agree', 'fourth_fifth', 'disagree']
    fourth_fifth_of_profile_tonic: list[int]
    recommended_tonic: int
    changed_from_reference: bool
    note_count: int
    candidates: list[TonicCandidate]


class Note(BaseModel):
    onset: float
    offset: float
    pitch: int
    velocity: int


class MaqamTuning(BaseModel):
    """OPTIONAL experimental tuning for one timing view; the 12-TET fields stay the default."""
    prompt_cents: list[float]
    cents: list[float]
    prompt_labels: list[str]
    labels: list[str]
    retuned: int
    guarded: int
    midi_base64: str             # continuation only, pitch bends + explicit RPN 0 bend range
    combined_midi_base64: str    # prompt then continuation, pitch bends + explicit RPN 0 bend range


class Expression(BaseModel):
    """OPTIONAL experimental vibrato (src/expression.py); continuation only, keys and timing unchanged."""
    status: str
    bends: list[list[tuple[float, float]]]   # per continuation note: (seconds from onset, cents)
    types: list[str]
    ornamented: int
    midi_base64: str                 # continuation, 12-TET + vibrato
    combined_midi_base64: str        # prompt then continuation, 12-TET + vibrato
    tuned_midi_base64: str           # continuation, maqam tuning + vibrato
    tuned_combined_midi_base64: str


class Timing(BaseModel):
    timing: Literal['original', 'matched']
    duration_s: float
    notes: list[Note]
    midi_base64: str
    combined_midi_base64: str
    maqam_tuning: MaqamTuning
    expression: Expression | None = None


class RhythmInfo(BaseModel):
    factor: float
    prompt_ioi_s: float | None
    continuation_ioi_s: float | None
    clamped: bool
    applied: bool


class Candidate(BaseModel):
    index: int
    seed: list[int]
    tokens: list[str]
    ended_with_eos: bool
    timing: Literal['original', 'matched']
    duration_s: float
    notes: list[Note]
    midi_base64: str
    combined_midi_base64: str
    maqam_tuning: MaqamTuning
    expression: Expression | None = None
    alternate: Timing
    rhythm: RhythmInfo
    statistics: dict


class Prompt(BaseModel):
    notes: list[Note]
    duration_s: float
    tokens: list[str]
    facts: dict


class ContinuationResponse(BaseModel):
    maqam: str
    model: str
    preset: str
    decoding: dict
    length: int
    prompt: Prompt
    rhythm_match: dict
    candidates: list[Candidate]
    warnings: list[str]
    tuning: str                    # what the default playback/export uses (12-TET)
    maqam_tuning_profile: dict     # the optional experimental profile (provisional, not expert-reviewed)
