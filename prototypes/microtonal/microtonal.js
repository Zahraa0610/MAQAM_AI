// MAQAM AI microtonal PROTOTYPE (browser). Not used by the production website.
// Pure functions are exposed on window.Microtonal so they can be tested headlessly.
(function () {
  'use strict'
  const SAMPLE_RATE = 44100
  const RELEASE_S = 0.12
  const frequency = pitch => 440 * 2 ** ((pitch - 69) / 12)

  /** Cents for one note, given slider values {"Rast:4": -46, ...} and the guard switch. */
  function centsFor(note, maqam, sliders, guardOn) {
    if (!note.candidate) return 0
    if (note.guarded && guardOn) return 0
    return Number(sliders[`${maqam}:${note.pitch_class_offset}`] ?? 0)
  }

  function tuned(example, sliders, guardOn, useCents) {
    return example.notes.map(n => ({ ...n, cents: useCents ? centsFor(n, example.maqam, sliders, guardOn) : 0 }))
  }

  // Identical to app/frontend/src/audio.ts scheduleVoice, plus oscillator.detune (cents).
  function scheduleVoice(context, destination, note, start) {
    const gain = context.createGain()
    const level = 0.22 * (note.velocity / 127)
    const t0 = start + note.onset
    const t1 = start + Math.max(note.offset, note.onset + 0.03)
    gain.gain.setValueAtTime(0, t0)
    gain.gain.linearRampToValueAtTime(level, t0 + 0.008)
    gain.gain.exponentialRampToValueAtTime(level * 0.35, Math.max(t0 + 0.02, t1))
    gain.gain.exponentialRampToValueAtTime(0.0001, t1 + RELEASE_S)
    gain.connect(destination)
    for (const [type, ratio, mix] of [['triangle', 1, 1], ['sine', 2, 0.3]]) {
      const oscillator = context.createOscillator()
      const partial = context.createGain()
      oscillator.type = type
      oscillator.frequency.value = frequency(note.pitch) * ratio
      oscillator.detune.value = note.cents || 0          // the only change needed for microtonal playback
      partial.gain.value = mix
      oscillator.connect(partial).connect(gain)
      oscillator.start(t0)
      oscillator.stop(t1 + RELEASE_S + 0.02)
    }
  }

  const totalDuration = notes => notes.reduce((end, n) => Math.max(end, n.offset), 0) + RELEASE_S

  let current = null
  function stop() { if (current) { clearTimeout(current.timer); current.context.close(); current = null } }

  function play(notes, onEnd) {
    stop()
    const context = new AudioContext()
    const master = context.createGain()
    master.gain.value = 0.9
    master.connect(context.destination)
    const start = context.currentTime + 0.05
    notes.forEach(n => scheduleVoice(context, master, n, start))
    const timer = setTimeout(() => { stop(); onEnd && onEnd() }, (totalDuration(notes) + 0.15) * 1000)
    current = { context, timer, start }
    return current
  }

  async function renderBuffer(notes) {
    const length = Math.ceil((totalDuration(notes) + 0.1) * SAMPLE_RATE)
    const context = new OfflineAudioContext(1, length, SAMPLE_RATE)
    notes.forEach(n => scheduleVoice(context, context.destination, n, 0))
    return (await context.startRendering()).getChannelData(0)
  }

  function encodeWav(samples) {
    let peak = 0
    for (const s of samples) peak = Math.max(peak, Math.abs(s))
    const gain = peak > 0 ? 0.891 / peak : 1
    const data = new DataView(new ArrayBuffer(44 + samples.length * 2))
    const text = (o, v) => [...v].forEach((c, i) => data.setUint8(o + i, c.charCodeAt(0)))
    text(0, 'RIFF'); data.setUint32(4, 36 + samples.length * 2, true); text(8, 'WAVE')
    text(12, 'fmt '); data.setUint32(16, 16, true); data.setUint16(20, 1, true); data.setUint16(22, 1, true)
    data.setUint32(24, SAMPLE_RATE, true); data.setUint32(28, SAMPLE_RATE * 2, true); data.setUint16(32, 2, true)
    data.setUint16(34, 16, true); text(36, 'data'); data.setUint32(40, samples.length * 2, true)
    samples.forEach((s, i) => data.setInt16(44 + i * 2, Math.round(Math.max(-1, Math.min(1, s * gain)) * 32767), true))
    return new Blob([data.buffer], { type: 'audio/wav' })
  }

  // ---------------------------------------------------------------- MIDI with pitch bends
  // Format 0, 480 ticks/beat, 120 bpm. Channels 0-3 rotate; each gets RPN0 = +/-2 semitones;
  // every note_on is preceded by a pitch bend on its own channel. Same layout as src/microtonal/render.py.
  const TPB = 480, TEMPO = 500000
  const ticks = s => Math.round(s * TPB * 1e6 / TEMPO)
  function varLen(value) {
    const bytes = [value & 0x7f]
    while ((value >>= 7)) bytes.unshift((value & 0x7f) | 0x80)
    return bytes
  }
  function bendValue(cents) {
    const v = Math.round(cents / 200 * 8192)
    if (v < -8192 || v > 8191) throw new Error('cents outside +/-200')
    return v + 8192
  }
  function buildMidi(notes, programNumber = 24, channels = [0, 1, 2, 3]) {
    const events = []   // [tick, order, bytes]
    channels.forEach(ch => {
      events.push([0, 0, [0xc0 | ch, programNumber]])
      for (const [cc, v] of [[101, 0], [100, 0], [6, 2], [38, 0], [101, 127], [100, 127]]) events.push([0, 0, [0xb0 | ch, cc, v]])
    })
    const sorted = [...notes].sort((a, b) => a.onset - b.onset)
    sorted.forEach((n, i) => {
      const ch = channels[i % channels.length]
      const on = ticks(n.onset), off = Math.max(on + 1, ticks(n.offset))
      const b = bendValue(n.cents || 0)
      events.push([on, 2, [0xe0 | ch, b & 0x7f, b >> 7]])
      events.push([on, 3, [0x90 | ch, n.pitch, n.velocity]])
      events.push([off, 1, [0x80 | ch, n.pitch, 0]])
    })
    events.sort((a, b) => a[0] - b[0] || a[1] - b[1])
    const body = [0x00, 0xff, 0x51, 0x03, (TEMPO >> 16) & 0xff, (TEMPO >> 8) & 0xff, TEMPO & 0xff]
    let previous = 0
    for (const [tick, , bytes] of events) { body.push(...varLen(tick - previous), ...bytes); previous = tick }
    body.push(0x00, 0xff, 0x2f, 0x00)
    const header = [0x4d, 0x54, 0x68, 0x64, 0, 0, 0, 6, 0, 0, 0, 1, (TPB >> 8) & 0xff, TPB & 0xff]
    const len = body.length
    const track = [0x4d, 0x54, 0x72, 0x6b, (len >>> 24) & 0xff, (len >> 16) & 0xff, (len >> 8) & 0xff, len & 0xff]
    return new Uint8Array([...header, ...track, ...body])
  }

  // ---------------------------------------------------------------- self-test
  /** Render one sustained note at 12-TET and with `cents` detune; return the measured difference. */
  async function measureDetune(pitch = 64, cents = -46) {
    const note = c => [{ onset: 0, offset: 1.2, pitch, velocity: 100, cents: c }]
    const f0 = samples => {   // autocorrelation peak with parabolic interpolation, 0.2-1.0 s
      const seg = samples.subarray(Math.round(0.2 * SAMPLE_RATE), Math.round(1.0 * SAMPLE_RATE))
      const expected = SAMPLE_RATE / frequency(pitch)
      let best = 0, bestLag = 0
      const r = lag => { let s = 0; for (let i = 0; i + lag < seg.length; i++) s += seg[i] * seg[i + lag]; return s }
      for (let lag = Math.floor(expected * 0.9); lag <= Math.ceil(expected * 1.1); lag++) {
        const v = r(lag); if (v > best) { best = v; bestLag = lag }
      }
      const y0 = r(bestLag - 1), y1 = best, y2 = r(bestLag + 1)
      return SAMPLE_RATE / (bestLag + 0.5 * (y0 - y2) / (y0 - 2 * y1 + y2))
    }
    const a = f0(await renderBuffer(note(0))), b = f0(await renderBuffer(note(cents)))
    return 1200 * Math.log2(b / a)
  }

  window.Microtonal = { centsFor, tuned, play, stop, renderBuffer, encodeWav, buildMidi, bendValue, measureDetune,
    totalDuration, frequency }
})()
