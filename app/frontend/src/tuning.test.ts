import { describe, expect, it } from 'vitest'
import type { Expression, MaqamTuning, Note } from './api'
import { scheduleVoice } from './audio'
import { fullSynthNotes, midiChoice, offsetSummary, previewNotes, synthNotes } from './tuning'

const notes: Note[] = [{ onset: 0, offset: 0.4, pitch: 64, velocity: 80 }, { onset: 0.5, offset: 0.9, pitch: 65, velocity: 80 }]
const tuning: MaqamTuning = { prompt_cents: [-46, 0], cents: [0, -50], prompt_labels: ['segah (III): -46 cents (provisional)', ''],
  labels: ['', 'awj'], retuned: 2, guarded: 0, midi_base64: '', combined_midi_base64: '' }

describe('experimental maqam tuning helpers', () => {
  it('leaves notes untouched in 12-TET and only adds cents when tuning is on', () => {
    expect(synthNotes(notes)).toEqual(notes)
    expect(synthNotes(notes, 0, [-46, 0]).map(n => [n.pitch, n.cents])).toEqual([[64, -46], [65, 0]])
    expect(() => synthNotes(notes, 0, [-46])).toThrow()
  })
  it('joins prompt and continuation with identical timing in both versions', () => {
    const plain = fullSynthNotes(notes, 1, notes, null)
    const tuned = fullSynthNotes(notes, 1, notes, tuning)
    expect(tuned.map(({ cents, ...rest }) => rest)).toEqual(plain)
    expect(tuned.map(n => n.cents)).toEqual([-46, 0, 0, -50])
    expect(plain.every(n => n.cents === undefined)).toBe(true)
    expect(plain[2].onset).toBe(1)
  })
  it('marks only adjusted notes for the piano roll', () => {
    const preview = previewNotes(notes, [-46, 0], ['segah', ''])
    expect(preview[0]).toMatchObject({ midi: 64, cents: -46, label: 'segah' })
    expect(preview[1].cents).toBeUndefined()
  })
  it('names the offsets relative to the tonic', () => {
    expect(offsetSummary({ 4: -46, 11: -50 }, 'C')).toBe('E −46¢, B −50¢')
    expect(offsetSummary({ 2: -50 }, 'D')).toBe('E −50¢')
    expect(offsetSummary({ 4: -46, 11: -50 }, 'D')).toBe('F♯ −46¢, C♯ −50¢')
  })
})

describe('browser synth detune', () => {
  function fakeContext() {
    const oscillators: { frequency: { value: number }; detune: { value: number } }[] = []
    const param = () => ({ value: 0, setValueAtTime() {}, linearRampToValueAtTime() {}, exponentialRampToValueAtTime() {} })
    const node = () => ({ gain: param(), connect(target: unknown) { return target } })
    const context = {
      createGain: node,
      createOscillator: () => { const o = { type: '', frequency: { value: 0 }, detune: { value: 0 }, connect(t: unknown) { return t }, start() {}, stop() {} }; oscillators.push(o); return o },
    }
    return { context: context as unknown as BaseAudioContext, oscillators }
  }
  it('applies cents to both partials and keeps the 12-TET frequency', () => {
    const { context, oscillators } = fakeContext()
    scheduleVoice(context, { connect() {} } as unknown as AudioNode, { ...notes[0], cents: -46 }, 0)
    expect(oscillators.map(o => o.detune.value)).toEqual([-46, -46])
    expect(oscillators[0].frequency.value).toBeCloseTo(329.63, 2)
  })
  it('uses no detune for standard 12-TET notes', () => {
    const { context, oscillators } = fakeContext()
    scheduleVoice(context, { connect() {} } as unknown as AudioNode, notes[1], 0)
    expect(oscillators.map(o => o.detune.value)).toEqual([0, 0])
  })
})

const expression: Expression = { status: 'experimental', bends: [[], [[0.1, 20], [0.2, -20]]], types: ['none', 'vibrato'], ornamented: 1,
  midi_base64: 'e', combined_midi_base64: 'E', tuned_midi_base64: 't', tuned_combined_midi_base64: 'T' }

describe('experimental vibrato helpers', () => {
  it('attaches bends only to ornamented continuation notes and never changes keys or timing', () => {
    const plain = fullSynthNotes(notes, 1, notes, null)
    const vib = fullSynthNotes(notes, 1, notes, null, expression)
    expect(vib.map(({ bend, ...rest }) => rest)).toEqual(plain)
    expect(vib.map(n => n.bend)).toEqual([undefined, undefined, undefined, [[0.1, 20], [0.2, -20]]])
    const both = fullSynthNotes(notes, 1, notes, tuning, expression)
    expect(both[3]).toMatchObject({ cents: -50, bend: [[0.1, 20], [0.2, -20]] })
    expect(() => synthNotes(notes, 0, undefined, [[]])).toThrow()
  })
  it('picks the MIDI file for each of the four renderings', () => {
    expect(midiChoice('P', null, null)).toBe('P')
    expect(midiChoice('P', tuning, null)).toBe(tuning.combined_midi_base64)
    expect(midiChoice('P', null, expression)).toBe('E')
    expect(midiChoice('P', tuning, expression)).toBe('T')
  })
})
