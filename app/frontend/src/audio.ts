// A deliberately simple browser synth for previewing continuations; not an oud model.
// Default: 12-tone equal temperament (the keys stored in the data). With the optional experimental
// maqam tuning, a note may carry `cents`, applied through the oscillators' detune parameter.

// Optional `bend`: [seconds from onset, cents relative to `cents`] (experimental vibrato), automated on detune.
export interface SynthNote { pitch: number; onset: number; offset: number; velocity: number; cents?: number; bend?: [number, number][] }

export const SAMPLE_RATE = 44100
const RELEASE_S = 0.12

export const frequency = (pitch: number) => 440 * 2 ** ((pitch - 69) / 12)

// One plucked voice: two detuned partials with a fast attack and exponential decay.
export function scheduleVoice(context: BaseAudioContext, destination: AudioNode, note: SynthNote, start: number) {
  const gain = context.createGain()
  const level = 0.22 * (note.velocity / 127)
  const t0 = start + note.onset
  const t1 = start + Math.max(note.offset, note.onset + 0.03)
  gain.gain.setValueAtTime(0, t0)
  gain.gain.linearRampToValueAtTime(level, t0 + 0.008)
  gain.gain.exponentialRampToValueAtTime(level * 0.35, Math.max(t0 + 0.02, t1))
  gain.gain.exponentialRampToValueAtTime(0.0001, t1 + RELEASE_S)
  gain.connect(destination)
  for (const [type, ratio, mix] of [['triangle', 1, 1], ['sine', 2, 0.3]] as const) {
    const oscillator = context.createOscillator()
    const partial = context.createGain()
    oscillator.type = type
    oscillator.frequency.value = frequency(note.pitch) * ratio
    oscillator.detune.value = note.cents ?? 0   // 0 = 12-TET; both partials move together
    if (note.bend?.length) {
      const base = note.cents ?? 0
      oscillator.detune.setValueAtTime(base, t0)
      for (const [t, c] of note.bend) if (t0 + t < t1) oscillator.detune.linearRampToValueAtTime(base + c, t0 + t)
      oscillator.detune.linearRampToValueAtTime(base, t1)   // back to the static pitch: no carry-over into the release
    }
    partial.gain.value = mix
    oscillator.connect(partial).connect(gain)
    oscillator.start(t0)
    oscillator.stop(t1 + RELEASE_S + 0.02)
  }
}

export function totalDuration(notes: SynthNote[]) {
  return notes.reduce((end, n) => Math.max(end, n.offset), 0) + RELEASE_S
}

export interface Playback { stop: () => void; ended: Promise<void> }

export function play(notes: SynthNote[]): Playback {
  const context = new AudioContext()
  const master = context.createGain()
  master.gain.value = 0.9
  master.connect(context.destination)
  const start = context.currentTime + 0.05
  notes.forEach(note => scheduleVoice(context, master, note, start))
  let finish: () => void = () => undefined
  const ended = new Promise<void>(resolve => { finish = resolve })
  const timer = window.setTimeout(() => { void context.close(); finish() }, (totalDuration(notes) + 0.1) * 1000)
  return { stop: () => { window.clearTimeout(timer); void context.close(); finish() }, ended }
}

export async function renderWav(notes: SynthNote[]): Promise<Blob> {
  const length = Math.ceil((totalDuration(notes) + 0.1) * SAMPLE_RATE)
  const context = new OfflineAudioContext(1, length, SAMPLE_RATE)
  notes.forEach(note => scheduleVoice(context, context.destination, note, 0))
  const buffer = await context.startRendering()
  return encodeWav(buffer.getChannelData(0), SAMPLE_RATE)
}

/** 16-bit mono PCM WAV with peak normalisation to -1 dBFS. */
export function encodeWav(samples: Float32Array, sampleRate = SAMPLE_RATE): Blob {
  let peak = 0
  for (const s of samples) peak = Math.max(peak, Math.abs(s))
  const gain = peak > 0 ? 0.891 / peak : 1
  const data = new DataView(new ArrayBuffer(44 + samples.length * 2))
  const text = (offset: number, value: string) => [...value].forEach((c, i) => data.setUint8(offset + i, c.charCodeAt(0)))
  text(0, 'RIFF'); data.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE')
  text(12, 'fmt '); data.setUint32(16, 16, true); data.setUint16(20, 1, true); data.setUint16(22, 1, true)
  data.setUint32(24, sampleRate, true); data.setUint32(28, sampleRate * 2, true); data.setUint16(32, 2, true)
  data.setUint16(34, 16, true); text(36, 'data'); data.setUint32(40, samples.length * 2, true)
  samples.forEach((s, i) => data.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, s * gain)) * 32767), true))
  return new Blob([data.buffer], { type: 'audio/wav' })
}

export function download(blob: Blob, name: string) {
  const url = URL.createObjectURL(blob)
  const link = document.createElement('a')
  link.href = url
  link.download = name
  link.click()
  window.setTimeout(() => URL.revokeObjectURL(url), 1000)
}

export function base64ToBlob(value: string, type = 'audio/midi') {
  const bytes = Uint8Array.from(atob(value), c => c.charCodeAt(0))
  return new Blob([bytes], { type })
}

export function bufferToBase64(buffer: ArrayBuffer) {
  const bytes = new Uint8Array(buffer)
  let binary = ''
  for (let i = 0; i < bytes.length; i += 0x8000) binary += String.fromCharCode(...bytes.subarray(i, i + 0x8000))
  return btoa(binary)
}

/** Notes as heard from `offset` seconds on: finished notes dropped, sounding notes trimmed (their vibrato too), times shifted. */
export function clipFrom(notes: SynthNote[], offset: number): SynthNote[] {
  if (offset <= 0) return notes
  return notes.filter(n => n.offset > offset).map(n => {
    if (n.onset >= offset) return { ...n, onset: n.onset - offset, offset: n.offset - offset }
    const cut = offset - n.onset
    const bend = n.bend?.filter(([t]) => t > cut).map(([t, c]) => [t - cut, c] as [number, number])
    return { ...n, onset: 0, offset: n.offset - offset, ...(bend ? { bend } : {}) }
  })
}

/** A seekable transport over one note list: play / pause / seek, with the current position in seconds. */
export interface Player {
  readonly duration: number
  play: () => void
  pause: () => void
  seek: (seconds: number) => void
  position: () => number
  playing: () => boolean
  destroy: () => void
}

export function createPlayer(notes: SynthNote[], onEnd: () => void = () => undefined): Player {
  const duration = notes.reduce((end, n) => Math.max(end, n.offset), 0)
  let context: AudioContext | null = null
  let startedAt = 0
  let from = 0
  let timer: number | undefined
  const clamp = (t: number) => Math.min(duration, Math.max(0, t))
  const position = () => (context ? clamp(from + context.currentTime - startedAt) : from)
  function halt() {
    window.clearTimeout(timer)
    if (context) { from = position(); void context.close(); context = null }
  }
  function play() {
    if (context) return
    if (from >= duration - 0.01) from = 0               // at the end: start again from the beginning
    const ctx = new AudioContext()
    const master = ctx.createGain()
    master.gain.value = 0.9
    master.connect(ctx.destination)
    startedAt = ctx.currentTime + 0.05
    clipFrom(notes, from).forEach(note => scheduleVoice(ctx, master, note, startedAt))
    context = ctx
    // End check: the audio device can take ~1 s to wake up, so the sound may lag this timer. If the sound has not
    // reached the end yet, wait for the remaining time and check again, instead of cutting off the last notes.
    const finishWhenDone = () => {
      if (context !== ctx) return
      const remaining = duration - position()
      if (remaining > 0.01) { timer = window.setTimeout(finishWhenDone, (remaining + RELEASE_S) * 1000); return }
      halt(); from = duration; onEnd()
    }
    timer = window.setTimeout(finishWhenDone, (duration - from + 0.05) * 1000 + RELEASE_S * 1000)
  }
  return {
    duration,
    play,
    pause: halt,
    seek(seconds: number) {
      const wasPlaying = Boolean(context)
      halt()
      from = clamp(seconds)
      if (wasPlaying) play()
    },
    position,
    playing: () => Boolean(context),
    destroy: halt,
  }
}
