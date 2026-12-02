export interface ArtifactStatus {
  key: string
  label: string
  present: boolean
  readable: boolean
  integrity: 'not_checked' | 'verified' | 'mismatch' | 'unavailable'
}

export interface ModelStatus {
  id: string
  label: string
  artifacts_available: boolean
  inference_enabled: boolean
  artifacts: ArtifactStatus[]
}

export type Capability = 'midi_upload' | 'generation' | 'playback' | 'midi_export' | 'wav_export'

export interface StudioStatus {
  dataset: 'taqasim_v1'
  maqams: ('Rast' | 'Bayati')[]
  vocabulary_size: number | null
  capabilities: Record<Capability, boolean>
  models: ModelStatus[]
  blockers: string[]
}

export interface StudioOptions {
  models: { id: string; label: string; kind: 'lstm' | 'lstm_v3' | 'ngram' | 'motion_product'; description?: string; rhythm_match_default?: boolean }[]
  default_model: string
  presets: Record<string, { temperature: number; top_p: number; repetition_penalty: number; register_margin: number | null }>
  default_preset: string
  maqams: ('Rast' | 'Bayati')[]
  tonic_reference: Record<'Rast' | 'Bayati', string>
  rhythm_match: { default: boolean; strength: number; max_factor: number }
}

export interface Note { onset: number; offset: number; pitch: number; velocity: number }

export type TimingMode = 'original' | 'matched'

/** Optional experimental tuning for one timing view. The 12-TET fields above it stay the default. */
export interface MaqamTuning {
  prompt_cents: number[]
  cents: number[]
  prompt_labels: string[]
  labels: string[]
  retuned: number
  guarded: number
  /** Pitch-bend MIDI with an explicit RPN 0 bend range (continuation only / prompt + continuation). */
  midi_base64: string
  combined_midi_base64: string
}

/** Optional experimental vibrato (training-derived, continuation only); keys and timing never change. */
export interface Expression {
  status: string
  /** Per continuation note: [seconds from onset, cents relative to the note's static tuning]. */
  bends: [number, number][][]
  types: string[]
  ornamented: number
  midi_base64: string
  combined_midi_base64: string
  tuned_midi_base64: string
  tuned_combined_midi_base64: string
}

export interface Timing {
  timing: TimingMode
  duration_s: number
  notes: Note[]
  midi_base64: string
  combined_midi_base64: string
  /** Missing when the studio service predates the experimental tuning. */
  maqam_tuning?: MaqamTuning
  /** Missing (or null) when the service predates the expression layer or its profile is absent. */
  expression?: Expression | null
}

export interface MaqamTuningProfile {
  name: string
  status: 'experimental'
  reviewed_by_expert: boolean
  source: string
  maqam: 'Rast' | 'Bayati'
  tonic: string
  cents: Record<string, number>
  context_window: number
  midi_bend_range_semitones: number
  note: string
}

export interface Candidate extends Timing {
  index: number
  seed: number[]
  tokens: string[]
  ended_with_eos: boolean
  alternate: Timing
  rhythm: { factor: number; prompt_ioi_s: number | null; continuation_ioi_s: number | null; clamped: boolean; applied: boolean }
  statistics: Record<string, number | boolean | null>
}

export interface ContinuationResult {
  maqam: 'Rast' | 'Bayati'
  model: string
  preset: string
  decoding: Record<string, number | boolean | null>
  length: number
  prompt: { notes: Note[]; duration_s: number; tokens: string[]; facts: Record<string, number | string> }
  rhythm_match: { enabled: boolean; strength: number; max_factor: number }
  candidates: Candidate[]
  warnings: string[]
  tuning: string
  maqam_tuning_profile?: MaqamTuningProfile
}

export interface TonicCandidate {
  pitch_class: number
  name: string
  evidence: 'final_and_profile' | 'final_with_fourth_fifth_ambiguity' | 'final_only' | 'profile_only' | 'conflict'
  status: 'supported' | 'uncertain' | 'conflict'
}

/** Tonic evidence from POST /api/tonic: a statistical hint, not a tonic detector. */
export interface TonicAnalysis {
  maqam: 'Rast' | 'Bayati'
  reference_tonic: number
  profile_tonic: number
  profile_correlation: number
  final_tonic: number
  cues: 'agree' | 'fourth_fifth' | 'disagree'
  fourth_fifth_of_profile_tonic: number[]
  recommended_tonic: number
  changed_from_reference: boolean
  note_count: number
  candidates: TonicCandidate[]
}

export interface ContinuationRequest {
  midi_base64: string
  maqam: 'Rast' | 'Bayati'
  model?: string
  preset?: string
  temperature?: number
  length: number
  candidates: number
  seed: number
  tonic_pitch_class?: number
  rhythm_match?: boolean
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number, public readonly code?: string) { super(message) }
}

async function readJson<T>(response: Response): Promise<T> {
  const type = response.headers.get('content-type') ?? ''
  if (!type.includes('application/json')) throw new ApiError('The studio API is not reachable.', response.status)
  const body = await response.json()
  if (!response.ok) {
    const detail = body?.detail
    if (detail && typeof detail.message === 'string') throw new ApiError(detail.message, response.status, detail.code)
    throw new ApiError('The studio service could not complete this request.', response.status)
  }
  return body as T
}

const UNREACHABLE = 'The studio service is not reachable. Start the local API and try again.'

// fetch() rejects with a bare TypeError ("Failed to fetch") when the API is down; say what happened instead.
// Aborts are re-thrown unchanged so callers can ignore them.
async function request(path: string, init: RequestInit): Promise<Response> {
  try {
    return await fetch(path, init)
  } catch (error) {
    if (init.signal?.aborted || (error instanceof DOMException && error.name === 'AbortError')) throw error
    throw new ApiError(UNREACHABLE, 0, 'unreachable')
  }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  return readJson<T>(await request(path, { signal, headers: { Accept: 'application/json' } }))
}

// Same-origin /api requests use Vite's local proxy; no credentials or model paths.
export const api = {
  health: (signal?: AbortSignal) => getJson<{ status: 'ok'; service: 'maqam-studio'; phase: number }>('/api/health', signal),
  studioStatus: (signal?: AbortSignal) => getJson<StudioStatus>('/api/studio/status', signal),
  options: (signal?: AbortSignal) => getJson<StudioOptions>('/api/studio/options', signal),
  tonic: async (body: { midi_base64: string; maqam: 'Rast' | 'Bayati' }, signal?: AbortSignal) => readJson<TonicAnalysis>(
    await request('/api/tonic', { method: 'POST', signal, body: JSON.stringify(body),
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' } })),
  continue: async (body: ContinuationRequest, signal?: AbortSignal) => readJson<ContinuationResult>(
    await request('/api/continuations', { method: 'POST', signal, body: JSON.stringify(body),
      headers: { Accept: 'application/json', 'Content-Type': 'application/json' } })),
}
