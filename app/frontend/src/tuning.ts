// Experimental maqam tuning helpers (pure functions). The default studio output is 12-TET; these only
// attach the backend's per-note cents when the user switches the optional tuning on.
import type { Expression, MaqamTuning, Note } from './api'
import type { PreviewNote } from './midi'
import type { SynthNote } from './audio'

/** Synth notes, shifted in time, with cents attached only when `cents` is given. Pitches never change. */
export function synthNotes(notes: Note[], shift = 0, cents?: number[], bends?: [number, number][][]): SynthNote[] {
  if (cents && cents.length !== notes.length) throw new Error('Tuning data does not match the notes')
  if (bends && bends.length !== notes.length) throw new Error('Expression data does not match the notes')
  return notes.map((n, i) => ({ ...n, onset: n.onset + shift, offset: n.offset + shift, ...(cents ? { cents: cents[i] } : {}),
    ...(bends && bends[i].length ? { bend: bends[i] } : {}) }))
}

export function previewNotes(notes: Note[], cents?: number[], labels?: string[]): PreviewNote[] {
  return notes.map((n, i) => ({ midi: n.pitch, time: n.onset, duration: n.offset - n.onset,
    ...(cents && cents[i] ? { cents: cents[i], label: labels?.[i] } : {}) }))
}

/** Prompt followed by continuation, in 12-TET or with the experimental tuning. */
export function fullSynthNotes(prompt: Note[], promptDuration: number, continuation: Note[], tuning: MaqamTuning | null,
  expression: Expression | null = null) {
  return [...synthNotes(prompt, 0, tuning?.prompt_cents),
    ...synthNotes(continuation, promptDuration, tuning?.cents, expression?.bends)]
}

/** The MIDI file for the chosen rendering: 12-TET, tuning, vibrato, or tuning + vibrato. */
export function midiChoice(plain: string, tuning: MaqamTuning | null, expression: Expression | null) {
  if (expression) return tuning ? expression.tuned_combined_midi_base64 : expression.combined_midi_base64
  return tuning?.combined_midi_base64 ?? plain
}

/** e.g. "E −46¢, B −50¢" for Rast on C. */
export function offsetSummary(cents: Record<string, number>, tonic: string) {
  const names = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B']
  const root = names.indexOf(tonic.replace('#', '♯').replace('b', '♭'))
  return Object.entries(cents).map(([pc, c]) => `${names[(root + Number(pc)) % 12]} ${c < 0 ? '−' : '+'}${Math.abs(c)}¢`).join(', ')
}
