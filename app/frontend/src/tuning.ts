// Experimental maqam tuning helpers (pure functions). The default studio output is 12-TET; these only
// attach the backend's per-note cents when the user switches the optional tuning on.
import type { MaqamTuning, Note } from './api'
import type { PreviewNote } from './midi'
import type { SynthNote } from './audio'

/** Synth notes, shifted in time, with cents attached only when `cents` is given. Pitches never change. */
export function synthNotes(notes: Note[], shift = 0, cents?: number[]): SynthNote[] {
  if (cents && cents.length !== notes.length) throw new Error('Tuning data does not match the notes')
  return notes.map((n, i) => ({ ...n, onset: n.onset + shift, offset: n.offset + shift, ...(cents ? { cents: cents[i] } : {}) }))
}

export function previewNotes(notes: Note[], cents?: number[], labels?: string[]): PreviewNote[] {
  return notes.map((n, i) => ({ midi: n.pitch, time: n.onset, duration: n.offset - n.onset,
    ...(cents && cents[i] ? { cents: cents[i], label: labels?.[i] } : {}) }))
}

/** Prompt followed by continuation, in 12-TET or with the experimental tuning. */
export function fullSynthNotes(prompt: Note[], promptDuration: number, continuation: Note[], tuning: MaqamTuning | null) {
  return [...synthNotes(prompt, 0, tuning?.prompt_cents), ...synthNotes(continuation, promptDuration, tuning?.cents)]
}

/** e.g. "E −46¢, B −50¢" for Rast on C. */
export function offsetSummary(cents: Record<string, number>, tonic: string) {
  const names = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B']
  const root = names.indexOf(tonic.replace('#', '♯').replace('b', '♭'))
  return Object.entries(cents).map(([pc, c]) => `${names[(root + Number(pc)) % 12]} ${c < 0 ? '−' : '+'}${Math.abs(c)}¢`).join(', ')
}
