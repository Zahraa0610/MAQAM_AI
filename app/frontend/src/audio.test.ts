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
