import { describe, expect, it } from 'vitest'
import type { TonicAnalysis } from './api'
import { tonicGuidance } from './tonic'

const NAMES = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B']

// Same grading as the backend (Notebook 04 tonic_evidence + studio status), used only to build fixtures.
function analysis(maqam: 'Rast' | 'Bayati', profile: number, final: number): TonicAnalysis {
  const reference = maqam === 'Rast' ? 0 : 2
  const ff = (x: number) => x === 5 || x === 7
  const candidates = NAMES.map((name, tonic) => {
    const offset = ((profile - tonic) % 12 + 12) % 12
    const evidence = final === tonic
      ? (offset === 0 ? 'final_and_profile' : ff(offset) ? 'final_with_fourth_fifth_ambiguity' : 'final_only')
      : (offset === 0 ? 'profile_only' : 'conflict')
    const status = evidence === 'final_and_profile' ? 'supported' : evidence === 'conflict' && !ff(offset) ? 'conflict' : 'uncertain'
    return { pitch_class: tonic, name, evidence, status } as TonicAnalysis['candidates'][number]
  })
  const agree = profile === final
  const recommended = agree && candidates[reference].status === 'conflict' ? profile : reference
  return { maqam, reference_tonic: reference, profile_tonic: profile, profile_correlation: 0.9, final_tonic: final,
    cues: agree ? 'agree' : ff(((final - profile) % 12 + 12) % 12) ? 'fourth_fifth' : 'disagree',
    fourth_fifth_of_profile_tonic: [(profile + 5) % 12, (profile + 7) % 12].sort((a, b) => a - b),
    recommended_tonic: recommended, changed_from_reference: recommended !== reference, note_count: 20, candidates }
}

describe('tonic guidance', () => {
  it('supports the correct tonic for Rast and Bayati but still names the fourth/fifth', () => {
    const rast = tonicGuidance(analysis('Rast', 0, 0), 0, NAMES)
    expect(rast.level).toBe('supported')
    expect(rast.message).toContain('F or G')
    expect(rast.message).toContain('check by ear')
    const bayati = tonicGuidance(analysis('Bayati', 2, 2), 2, NAMES)
    expect(bayati.level).toBe('supported')
    expect(bayati.message).toContain('G or A')
  })

  it('pre-selects a transposed tonic only when both clues agree and say so', () => {
    const onE = analysis('Bayati', 4, 4)
    expect(onE.recommended_tonic).toBe(4)
    expect(tonicGuidance(onE, 4, NAMES).message).toContain('selected for you')
  })

  it('warns prominently about a wrong tonic a step away, explaining generation and tuning', () => {
    const g = tonicGuidance(analysis('Rast', 0, 0), 2, NAMES)
    expect(g.level).toBe('conflict')
    expect(g.suggestion).toBe(0)
    expect(g.message).toContain('point to C, not D')
    expect(g.message).toContain('scale degrees the model continues from')
    expect(g.message).toContain('maqam tuning')
    expect(g.message).toContain('not a certainty')
  })

  it('treats fourth/fifth cases as uncertain, never as confirmed', () => {
    const ambiguous = analysis('Rast', 0, 7)          // profile C, ends on G
    expect(ambiguous.changed_from_reference).toBe(false)
    for (const chosen of [0, 7]) {
      const g = tonicGuidance(ambiguous, chosen, NAMES)
      expect(g.level).toBe('uncertain')
      expect(g.message).toContain('fourth/fifth')
      expect(g.message).toContain('maqam tuning')
    }
    expect(tonicGuidance(ambiguous, 0, NAMES).message).toContain('tonic the models learned')
    // Bayati: profile D, ends on A.
    expect(tonicGuidance(analysis('Bayati', 2, 9), 2, NAMES).level).toBe('uncertain')
    // A choice outside both readings is a conflict that names both.
    expect(tonicGuidance(ambiguous, 4, NAMES).message).toContain('C or G')
  })

  it('follows a manual override: the guidance is about the tonic the user chose', () => {
    const onE = analysis('Rast', 4, 4)                 // evidence for E; the user overrides with C
    const g = tonicGuidance(onE, 0, NAMES)
    expect(g.level).toBe('conflict')
    expect(g.suggestion).toBe(4)
    expect(g.message).toContain('keep C if you know it is right')
  })

  it('describes single-clue uncertainty without claiming detection', () => {
    const g = tonicGuidance(analysis('Bayati', 0, 2), 2, NAMES)   // profile C, ends on D
    expect(g.level).toBe('uncertain')
    expect(g.message).toContain('Only one clue supports D')
  })
})
