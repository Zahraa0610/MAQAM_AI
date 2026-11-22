"""Public Phase 1 API contracts. No filesystem paths or checkpoint contents."""

from typing import Literal

from pydantic import BaseModel


class HealthResponse(BaseModel):
    status: Literal['ok'] = 'ok'
    service: Literal['maqam-studio'] = 'maqam-studio'
    phase: Literal[1] = 1


class ArtifactStatus(BaseModel):
    key: str
    label: str
    present: bool
    readable: bool
    integrity: Literal['not_checked', 'verified', 'mismatch', 'unavailable'] = 'not_checked'


class ModelStatus(BaseModel):
    id: Literal['lstm', 'ngram']
    label: str
    artifacts_available: bool
    inference_enabled: Literal[False] = False
    artifacts: list[ArtifactStatus]


class Capabilities(BaseModel):
    midi_upload: Literal[False] = False
    generation: Literal[False] = False
    playback: Literal[False] = False
    midi_export: Literal[False] = False
    wav_export: Literal[False] = False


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
