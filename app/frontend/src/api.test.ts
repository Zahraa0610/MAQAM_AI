import { afterEach, describe, expect, it, vi } from 'vitest'
import { api, ApiError } from './api'

afterEach(() => vi.unstubAllGlobals())

describe('API client errors', () => {
  it('turns a network failure into a clear message instead of "Failed to fetch"', async () => {
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new TypeError('Failed to fetch')))
    const error = await api.continue({ midi_base64: 'TVRoZA==', maqam: 'Rast', length: 16, candidates: 1, seed: 1 }).catch(e => e)
    expect(error).toBeInstanceOf(ApiError)
    expect(error.message).toMatch(/not reachable/)
    expect(error.code).toBe('unreachable')
  })
  it('keeps aborts as aborts so a cancelled request is ignored', async () => {
    const controller = new AbortController()
    controller.abort()
    vi.stubGlobal('fetch', vi.fn().mockRejectedValue(new DOMException('aborted', 'AbortError')))
    const error = await api.health(controller.signal).catch(e => e)
    expect(error).not.toBeInstanceOf(ApiError)
  })
  it('shows the server message for a rejected MIDI file', async () => {
    vi.stubGlobal('fetch', vi.fn().mockResolvedValue(new Response(JSON.stringify({ detail: { code: 'too_few_notes', message: 'At least 8 notes are needed.' } }),
      { status: 422, headers: { 'content-type': 'application/json' } })))
    const error = await api.continue({ midi_base64: 'TVRoZA==', maqam: 'Rast', length: 16, candidates: 1, seed: 1 }).catch(e => e)
    expect(error.message).toBe('At least 8 notes are needed.')
    expect(error.code).toBe('too_few_notes')
  })
})
