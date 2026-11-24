import type { TonicAnalysis } from './api'

// Turns the server's tonic evidence into what the studio says under the tonic menu.
// The evidence is a statistical hint (training pitch-class profile + final note), not a tonic detector.

export type TonicLevel = 'supported' | 'uncertain' | 'conflict'

export interface TonicGuidance {
  level: TonicLevel
  title: string
  message: string
  /** The tonic the evidence points to, offered as a one-click fix when the choice conflicts with it. */
  suggestion: number | null
}

export const WRONG_TONIC_EFFECT = 'A wrong tonic shifts the scale degrees the model continues from and, with maqam tuning on, lowers the wrong notes.'

const related = (a: number, b: number) => [5, 7].includes(((a - b) % 12 + 12) % 12)

export function tonicGuidance(analysis: TonicAnalysis, chosen: number, names: readonly string[]): TonicGuidance {
  const status = analysis.candidates[chosen]?.status ?? 'conflict'
  const { profile_tonic: profile, final_tonic: final, reference_tonic: reference } = analysis
  const name = (pc: number) => names[pc]
  if (status === 'supported') {
    const relatives = analysis.fourth_fifth_of_profile_tonic.map(name).join(' or ')
    return { level: 'supported', suggestion: null, title: `Your melody's notes support ${name(chosen)}`,
      message: `Its overall note profile and its final note both point to ${name(chosen)}${analysis.changed_from_reference && chosen === analysis.recommended_tonic ? ', so it was selected for you' : ''}. `
        + `Pitch analysis can still mistake a tonic for its fourth or fifth (${relatives}), so check by ear.` }
  }
  if (status === 'uncertain') {
    const pair = [profile, final].filter((pc, i, all) => related(pc, chosen) && all.indexOf(pc) === i)
    const kept = chosen === reference && !analysis.changed_from_reference ? ` ${name(reference)} is kept because it is the tonic the models learned.` : ''
    const reason = pair.length
      ? `${name(chosen)} and ${pair.map(name).join(' and ')} are a fourth/fifth apart and share most notes, so the analysis cannot tell them apart.`
      : `Only one clue supports ${name(chosen)}: the melody's note profile fits ${name(profile)} best, and it ends on ${name(final)}.`
    return { level: 'uncertain', suggestion: null, title: 'Tonic uncertain', message: `${reason}${kept} Check the tonic by ear before generating. ${WRONG_TONIC_EFFECT}` }
  }
  const hint = analysis.cues === 'fourth_fifth' ? `${name(profile)} or ${name(final)}` : name(profile)
  return { level: 'conflict', suggestion: profile, title: 'Check the tonic',
    message: `Your melody's notes point to ${hint}, not ${name(chosen)}. ${WRONG_TONIC_EFFECT} This is a statistical hint from the notes, not a certainty: keep ${name(chosen)} if you know it is right.` }
}
