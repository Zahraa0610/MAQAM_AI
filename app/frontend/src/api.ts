export interface ArtifactStatus {
  key: string
  label: string
  present: boolean
  readable: boolean
  integrity: 'not_checked' | 'verified' | 'mismatch' | 'unavailable'
}

export interface ModelStatus {
  id: 'lstm' | 'ngram'
  label: string
  artifacts_available: boolean
  inference_enabled: false
  artifacts: ArtifactStatus[]
}

export interface StudioStatus {
  dataset: 'taqasim_v1'
  maqams: ('Rast' | 'Bayati')[]
  vocabulary_size: number | null
  capabilities: Record<'midi_upload' | 'generation' | 'playback' | 'midi_export' | 'wav_export', false>
  models: ModelStatus[]
  blockers: string[]
}

export class ApiError extends Error {
  constructor(message: string, public readonly status: number) { super(message) }
}

async function getJson<T>(path: string, signal?: AbortSignal): Promise<T> {
  const response = await fetch(path, { signal, headers: { Accept: 'application/json' } })
  if (!response.ok) throw new ApiError('The studio service could not complete this request.', response.status)
  const type = response.headers.get('content-type') ?? ''
  if (!type.includes('application/json')) throw new ApiError('The studio API is not reachable.', response.status)
  return response.json() as Promise<T>
}

// Same-origin /api requests use Vite's local proxy; no credentials or model paths.
export const api = {
  health: (signal?: AbortSignal) => getJson<{ status: 'ok'; service: 'maqam-studio'; phase: 1 }>('/api/health', signal),
  studioStatus: (signal?: AbortSignal) => getJson<StudioStatus>('/api/studio/status', signal),
}
