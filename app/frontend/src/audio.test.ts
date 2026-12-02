import { describe, expect, it } from 'vitest'
import { bufferToBase64, encodeWav, frequency } from './audio'

describe('browser audio helpers', () => {
  it('writes a valid 16-bit mono PCM WAV header and normalises the peak', async () => {
    const blob = encodeWav(new Float32Array([0, 0.5, -0.25, 0]), 8000)
    const view = new DataView(await blob.arrayBuffer())
    const text = (o: number) => String.fromCharCode(...new Uint8Array(view.buffer, o, 4))
    expect([text(0), text(8), text(12), text(36)]).toEqual(['RIFF', 'WAVE', 'fmt ', 'data'])
    expect(view.getUint16(22, true)).toBe(1)
    expect(view.getUint32(24, true)).toBe(8000)
    expect(view.getUint32(40, true)).toBe(8)
    expect(view.getInt16(46, true)).toBe(Math.round(0.891 * 32767))
  })
  it('uses 12-tone equal temperament with A4 = 440 Hz', () => {
    expect(frequency(69)).toBe(440)
    expect(frequency(81)).toBeCloseTo(880)
  })
  it('base64-encodes file bytes exactly', () => {
    expect(bufferToBase64(new Uint8Array([77, 84, 104, 100]).buffer)).toBe('TVRoZA==')
  })
})

describe('experimental vibrato on the synth', () => {
  function mockContext() {
    const calls: [string, number, number][] = []
    const param = () => ({ value: 0, setValueAtTime: (v: number, t: number) => calls.push(['set', v, t]),
      linearRampToValueAtTime: (v: number, t: number) => calls.push(['ramp', v, t]), exponentialRampToValueAtTime: () => undefined })
    const node = () => ({ gain: param(), connect: (x: unknown) => x })
    const context = { createGain: node, createOscillator: () => ({ type: '', frequency: { value: 0 }, detune: param(),
      connect: (x: unknown) => x, start: () => undefined, stop: () => undefined }) }
    return { context: context as unknown as BaseAudioContext, calls }
  }
  it('automates detune around the static cents and returns to it at note end', async () => {
    const { scheduleVoice } = await import('./audio')
    const { context, calls } = mockContext()
    scheduleVoice(context, { connect: () => undefined } as unknown as AudioNode,
      { pitch: 64, onset: 1, offset: 1.6, velocity: 80, cents: -46, bend: [[0.2, 30], [0.3, -30], [0.9, 10]] }, 0)
    const detune = calls.filter(([, v]) => v <= 0 && v >= -100 || v === -16 || v === -76)
    expect(calls).toContainEqual(['set', -46, 1])
    expect(calls).toContainEqual(['ramp', -16, 1.2])
    expect(calls).toContainEqual(['ramp', -76, 1.3])
    expect(calls.some(([k, , t]) => k === 'ramp' && t === 1.9)).toBe(false)   // points after note end are dropped
    expect(calls).toContainEqual(['ramp', -46, 1.6])
    expect(detune.length).toBeGreaterThan(0)
  })
})

describe('seekable player', () => {
  it('clips notes at the seek point: drops finished notes, trims sounding ones and their vibrato', async () => {
    const { clipFrom } = await import('./audio')
    const notes = [
      { pitch: 60, onset: 0, offset: 1, velocity: 80 },
      { pitch: 62, onset: 1, offset: 2, velocity: 80, bend: [[0.2, 10], [0.6, -10]] as [number, number][] },
      { pitch: 64, onset: 2, offset: 3, velocity: 80 },
    ]
    expect(clipFrom(notes, 0)).toEqual(notes)
    const at = clipFrom(notes, 1.5)
    expect(at.map(n => n.pitch)).toEqual([62, 64])
    expect(at[0]).toMatchObject({ onset: 0, offset: 0.5 })
    expect(at[0].bend?.length).toBe(1)
    expect(at[0].bend?.[0][0]).toBeCloseTo(0.1)
    expect(at[0].bend?.[0][1]).toBe(-10)
    expect(at[1]).toMatchObject({ onset: 0.5, offset: 1.5 })
    expect(clipFrom(notes, 3)).toEqual([])
  })
})
