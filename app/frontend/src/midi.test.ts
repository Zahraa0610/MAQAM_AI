import { describe, expect, it } from 'vitest'
import { MAX_MIDI_BYTES, parseMidiPreview, validateFileInfo } from './midi'

function fixture(channel = 0) {
  return new Uint8Array([
    0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, 0, 96,
    0x4d, 0x54, 0x72, 0x6b, 0, 0, 0, 12,
    0, 0x90 + channel, 60, 90, 96, 0x80 + channel, 60, 0, 0, 0xff, 0x2f, 0,
  ]).buffer
}

describe('local MIDI preview', () => {
  it('reads real note pitches and tempo-based seconds without inference', () => {
    const preview = parseMidiPreview('phrase.MID', fixture())
    expect(preview.notes).toEqual([{ midi: 60, time: 0, duration: .5 }])
    expect(preview.duration).toBe(.5)
    expect(preview.trackCount).toBe(1)
  })
  it('rejects non-MIDI extensions and oversized files before reading', () => {
    expect(() => validateFileInfo('audio.wav', 300)).toThrow(/ending/)
    expect(() => validateFileInfo('melody.mid', MAX_MIDI_BYTES + 1)).toThrow(/too large/)
    expect(() => validateFileInfo('empty.mid', 0)).toThrow(/empty/)
  })
  it('rejects renamed non-MIDI data', () => {
    expect(() => parseMidiPreview('fake.mid', new ArrayBuffer(40))).toThrow(/header/)
  })
  it('rejects truncated track contents', () => {
    expect(() => parseMidiPreview('broken.mid', fixture().slice(0, -2))).toThrow(/truncated/)
  })
  it('rejects asynchronous format 2 and SMPTE timing', () => {
    const format = fixture()
    new DataView(format).setUint16(8, 2)
    expect(() => parseMidiPreview('format2.mid', format)).toThrow(/format 0 or format 1/)
    const smpte = fixture()
    new DataView(smpte).setUint16(12, 0xe728)
    expect(() => parseMidiPreview('smpte.mid', smpte)).toThrow(/SMPTE/)
  })
  it('rejects percussion-only files instead of showing an invented melody', () => {
    expect(() => parseMidiPreview('drums.mid', fixture(9))).toThrow(/No pitched notes/)
  })
})
