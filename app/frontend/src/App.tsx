import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { api, ApiError, type Candidate, type ContinuationResult, type StudioOptions, type StudioStatus, type Timing, type TonicAnalysis } from './api'
import { base64ToBlob, createPlayer, download, play, renderWav, type Playback, type Player } from './audio'
import { Icon, Motif, PianoRoll, TextileStrip, WovenArtwork } from './components'
import { readMidiFile, type MelodyPreview } from './midi'
import { tonicGuidance } from './tonic'
import { fullSynthNotes, midiChoice, offsetSummary, previewNotes, synthNotes } from './tuning'

function subscribeRoute(onChange: () => void) {
  window.addEventListener('hashchange', onChange)
  return () => window.removeEventListener('hashchange', onChange)
}
const routeSnapshot = () => window.location.hash.startsWith('#/studio')

function Wordmark() {
  return <a className="wordmark" href="#/" aria-label="MAQAM AI home"><Motif /><span className="wordmark-latin">MAQAM<span className="wordmark-ai">AI</span></span><span className="wordmark-divider" /><span className="wordmark-arabic" lang="ar" dir="rtl">مقام</span></a>
}

function Header({ studio }: { studio: boolean }) {
  return <><TextileStrip /><header className="header page-width"><Wordmark /><nav aria-label="Main navigation">
    <a href="#approach" className="about-link">The approach</a>
    <a className={`header-studio ${studio ? 'active' : ''}`} href="#/studio" aria-current={studio ? 'page' : undefined}>{studio && <span className="tiny-diamond" />}The Studio</a>
  </nav></header></>
}

function Footer() {
  return <footer className="footer"><div className="page-width footer-inner"><Wordmark /><p>Rooted in tradition. Open to possibility.</p><p className="footer-note">Academic demo · EECE 490, American University of Beirut · Zahraa Jouny &amp; Aya Al Daouk. Models trained on the Taqāsīm MIDI dataset (Al-Ghawanmeh, Jensenius &amp; Smaïli, EAMT 2023). Generated melodies are suggestions, not authoritative examples of a maqam. Uploaded files are processed in memory and not stored.</p></div><TextileStrip dark /></footer>
}

function Landing() {
  return <main id="main-content" tabIndex={-1}>
    <section className="hero page-width" aria-labelledby="hero-title">
      <div className="hero-copy"><p className="eyebrow"><span /> A space for the unfinished melody</p>
        <h1 id="hero-title">Every melody<br />has a little<br /><em>more to say.</em></h1>
        <p className="hero-description">Stay with an idea a little longer. Explore new directions for your Arabic melodies, with Rast and Bayati at the heart.</p>
        <a className="button button-primary" href="#/studio">Enter the Studio <Motif /></a>
        <p className="hero-footnote">Your melody. A new thread to follow.</p>
      </div>
      <figure className="hero-art"><WovenArtwork /><figcaption><span>A study in rhythm & repetition</span><span>Woven into every phrase</span></figcaption></figure>
    </section>
    <section className="invitation page-width"><p className="arabic-invitation" lang="ar" dir="rtl">مساحة للّحن، <span>وما بعده</span></p><div><p>Some ideas arrive complete.<br />Others ask for a conversation.</p><span>MAQAM AI is a co-composition project exploring what might come next.</span></div></section>
    <section className="approach" id="approach" aria-labelledby="approach-title"><div className="page-width">
      <div className="section-heading"><p className="eyebrow"><Motif /> The approach</p><h2 id="approach-title">Bring a phrase.<br /><em>Leave room for possibility.</em></h2><p>A simple space to work with a melody,<br />without losing your own voice.</p></div>
      <div className="process-grid">
        <article><Icon name="upload" size={27} /><h3>Begin with your melody</h3><p>Choose an unfinished MIDI phrase. See its shape, its pauses, its movement.</p></article>
        <article><Motif /><h3>Set a direction</h3><p>Choose Rast or Bayati, a model and how adventurous the continuation may be.</p></article>
        <article><Icon name="sound" size={28} /><h3>Follow what resonates</h3><p>Listen to a few continuations side by side, then keep the one you like as MIDI or WAV.</p></article>
      </div>
      <div className="approach-note"><span className="phase-label">How it works</span><p>A neural model trained on Taqāsīm performances continues your phrase note by note, with its own phrasing, note lengths and articulation, and follows your tempo. Playback uses a simple 12-tone synth by default; an experimental maqam tuning and vibrato can be switched on in the Studio.</p></div>
    </div></section>
    <section className="closing page-width"><Motif /><p>A familiar language.<br /><em>An unwritten next phrase.</em></p></section>
  </main>
}

function useStudioStatus() {
  const [status, setStatus] = useState<StudioStatus | null>(null)
  const [loading, setLoading] = useState(true)
  const [error, setError] = useState(false)
  const [attempt, setAttempt] = useState(0)
  useEffect(() => {
    const controller = new AbortController()
    let active = true
    const timeout = window.setTimeout(() => controller.abort(), 8000)
    setLoading(true)
    setError(false)
    setStatus(null)
    Promise.all([api.health(controller.signal), api.studioStatus(controller.signal)]).then(([health, result]) => {
      if (health.service !== 'maqam-studio' || !Array.isArray(result.models)) throw new Error('Unexpected API response')
      if (active) setStatus(result)
    }).catch(() => { if (active) setError(true) }).finally(() => {
      window.clearTimeout(timeout)
      if (active) setLoading(false)
    })
    return () => { active = false; window.clearTimeout(timeout); controller.abort() }
  }, [attempt])
  return { status, loading, error, retry: () => setAttempt(value => value + 1) }
}

type Maqam = 'Rast' | 'Bayati'
const TONIC_NAMES = ['C', 'C♯', 'D', 'E♭', 'E', 'F', 'F♯', 'G', 'A♭', 'A', 'B♭', 'B']
const DEFAULT_TONIC: Record<Maqam, number> = { Rast: 0, Bayati: 2 }


function paceDefault(options: StudioOptions, id: string) {
  return options.models.find(m => m.id === id)?.rhythm_match_default ?? options.rhythm_match?.default ?? true
}

function useStudioOptions(enabled: boolean) {
  const [options, setOptions] = useState<StudioOptions | null>(null)
  useEffect(() => {
    if (!enabled) return
    const controller = new AbortController()
    api.options(controller.signal).then(setOptions).catch(() => setOptions(null))
    return () => controller.abort()
  }, [enabled])
  return options
}

function Studio() {
  const [maqam, setMaqam] = useState<Maqam>('Rast')
  const [tonic, setTonic] = useState<number>(DEFAULT_TONIC.Rast)
  const [model, setModel] = useState('')
  const [temperature, setTemperature] = useState(1)
  const [length, setLength] = useState(32)
  const [count, setCount] = useState(3)
  const [melody, setMelody] = useState<MelodyPreview | null>(null)
  const [fileError, setFileError] = useState('')
  const [reading, setReading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const [result, setResult] = useState<ContinuationResult | null>(null)
  const [selected, setSelected] = useState(0)
  const [generating, setGenerating] = useState(false)
  const [generationError, setGenerationError] = useState('')
  const [playing, setPlaying] = useState<string | null>(null)
  const [paceMatch, setPaceMatch] = useState(true)
  // Optional experimental maqam tuning. Off by default: 12-TET stays the studio's standard output.
  const [maqamTuning, setMaqamTuning] = useState(false)
  const [abPhase, setAbPhase] = useState<'12-tone' | 'maqam' | null>(null)
  // Optional experimental vibrato (data-derived ornaments). Off by default; independent of the tuning.
  const [expressive, setExpressive] = useState(false)
  // Tonic evidence for the uploaded melody (a hint, not a detector). A tonic the user picked is never overwritten.
  const [tonicAnalysis, setTonicAnalysis] = useState<TonicAnalysis | null>(null)
  const tonicTouched = useRef(false)
  const playback = useRef<Playback | null>(null)
  // Seekable player for "your phrase + this continuation": play/pause, scrub, jump back/forward.
  const player = useRef<Player | null>(null)
  const [position, setPosition] = useState(0)
  const [transportOn, setTransportOn] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const revision = useRef(0)
  const request = useRef<AbortController | null>(null)
  const service = useStudioStatus()
  const canGenerate = Boolean(service.status?.capabilities.generation)
  const options = useStudioOptions(canGenerate)

  useEffect(() => () => { revision.current++; request.current?.abort(); playback.current?.stop() }, [])
  useEffect(() => {
    if (!options) return
    setModel(options.default_model)
    setTemperature(options.presets[options.default_preset]?.temperature ?? 1)
    setPaceMatch(paceDefault(options, options.default_model))
  }, [options])
  useEffect(() => {
    setTonicAnalysis(null)
    if (!melody || !canGenerate) return
    const controller = new AbortController()
    api.tonic({ midi_base64: melody.base64, maqam }, controller.signal).then(analysis => {
      setTonicAnalysis(analysis)
      if (!tonicTouched.current) setTonic(analysis.recommended_tonic)
    }).catch(() => { if (!controller.signal.aborted) setTonicAnalysis(null) })
    return () => controller.abort()
  }, [melody, maqam, canGenerate])

  function stopPlayback() { playback.current?.stop(); playback.current = null; setPlaying(null); setAbPhase(null); player.current?.pause(); setTransportOn(false) }

  function resetResult() { request.current?.abort(); stopPlayback(); setResult(null); setSelected(0); setGenerationError('') }

  async function selectFile(file?: File) {
    if (!file) return
    const current = ++revision.current
    resetResult()
    setReading(true); setFileError(''); setMelody(null); tonicTouched.current = false
    try {
      const preview = await readMidiFile(file)
      if (revision.current === current) setMelody(preview)
    } catch (error) {
      if (revision.current === current) setFileError(error instanceof Error ? error.message : 'This MIDI file could not be read.')
    } finally {
      if (revision.current === current) setReading(false)
      if (fileInput.current) fileInput.current.value = ''
    }
  }

  function clearFile() {
    revision.current++; resetResult(); setMelody(null); setFileError(''); setReading(false)
    if (fileInput.current) { fileInput.current.value = ''; fileInput.current.focus() }
  }

  // Each model has its own pace default: the LSTM follows your tempo itself; the n-gram is pace-matched afterwards.
  function chooseModel(value: string) { stopPlayback(); setModel(value); if (options) setPaceMatch(paceDefault(options, value)) }

  function chooseMaqam(value: Maqam) { tonicTouched.current = false; setMaqam(value); setTonic(DEFAULT_TONIC[value]) }
  function chooseTonic(value: number) { tonicTouched.current = true; setTonic(value) }

  async function generate() {
    if (!melody || generating) return
    request.current?.abort()
    const controller = new AbortController()
    request.current = controller
    stopPlayback(); setGenerating(true); setGenerationError('')
    try {
      const response = await api.continue({ midi_base64: melody.base64, maqam, model, preset: options?.default_preset,
        temperature, length, candidates: count, seed: Math.floor(Math.random() * 2 ** 31), tonic_pitch_class: tonic, rhythm_match: paceMatch }, controller.signal)
      setResult(response); setSelected(0)
    } catch (error) {
      if (controller.signal.aborted) return
      setGenerationError(error instanceof ApiError || error instanceof Error ? error.message : 'Generation failed.')
    } finally {
      if (request.current === controller) { setGenerating(false); request.current = null }
    }
  }

  const candidate = result?.candidates[selected] ?? null
  // Same notes and pitches; only the seconds differ between the two timings.
  const view = (c: Candidate): Timing => (c.timing === (paceMatch ? 'matched' : 'original') ? c : c.alternate)
  const rate = (t: Timing) => (t.duration_s ? t.notes.length / t.duration_s : 0)
  const promptRate = result ? Number(result.prompt.facts.notes_per_s ?? 0) : 0
  // An older studio service sends no tuning data; the toggle is then disabled instead of failing.
  const tuningAvailable = Boolean(candidate && view(candidate).maqam_tuning)
  const tuningOn = maqamTuning && tuningAvailable
  const tuningFor = (c: Candidate, tuned = tuningOn) => (tuned ? view(c).maqam_tuning ?? null : null)
  const shownTuning = candidate ? tuningFor(candidate) : null
  const expressionAvailable = Boolean(candidate && view(candidate).expression)
  const expressionOn = expressive && expressionAvailable
  const expressionFor = (c: Candidate, on = expressionOn) => (on ? view(c).expression ?? null : null)
  const shownExpression = candidate ? expressionFor(candidate) : null
  const rollMelody: MelodyPreview | null = result && melody ? { ...melody, notes: previewNotes(result.prompt.notes, shownTuning?.prompt_cents, shownTuning?.prompt_labels), duration: result.prompt.duration_s } : melody
  const continuation = result && candidate ? { notes: previewNotes(view(candidate).notes, shownTuning?.cents, shownTuning?.labels), start: result.prompt.duration_s, duration: view(candidate).duration_s } : null

  // The transport plays exactly what is selected (thread, pace, tuning, vibrato); any change resets it to the start.
  const transportKey = result && candidate ? `${result.candidates.indexOf(candidate)}|${selected}|${paceMatch}|${tuningOn}|${expressionOn}|${result.prompt.duration_s}|${view(candidate).duration_s}` : ''
  useEffect(() => {
    player.current?.destroy(); player.current = null
    setPosition(0); setTransportOn(false)
  }, [transportKey, result])
  useEffect(() => () => player.current?.destroy(), [])
  useEffect(() => {
    if (!transportOn) return
    let frame = 0
    const tick = () => { if (player.current) setPosition(player.current.position()); frame = requestAnimationFrame(tick) }
    frame = requestAnimationFrame(tick)
    return () => cancelAnimationFrame(frame)
  }, [transportOn])
  const fullDuration = result && candidate ? result.prompt.duration_s + view(candidate).duration_s : 0
  const continuationStart = result ? result.prompt.duration_s : 0
  function ensurePlayer() {
    if (!player.current && candidate) {
      player.current = createPlayer(fullNotes(candidate), () => { setTransportOn(false); setPosition(fullDuration) })
    }
    return player.current
  }
  function togglePlay() {
    const p = ensurePlayer()
    if (!p) return
    if (p.playing()) { p.pause(); setPosition(p.position()); setTransportOn(false); return }
    playback.current?.stop(); playback.current = null; setPlaying(null); setAbPhase(null)
    if (position >= fullDuration - 0.01) { p.seek(0); setPosition(0) }
    p.play(); setTransportOn(true)
  }
  function seekTo(seconds: number) {
    const p = ensurePlayer()
    if (!p) return
    const t = Math.min(fullDuration, Math.max(0, seconds))
    p.seek(t); setPosition(t)
  }
  const clock = (t: number) => `${Math.floor(t / 60)}:${(t % 60).toFixed(1).padStart(4, '0')}`

  function listen(key: string, notes: Parameters<typeof play>[0]) {
    if (playing === key) { stopPlayback(); return }
    stopPlayback()
    const current = play(notes)
    playback.current = current; setPlaying(key)
    void current.ended.then(() => { if (playback.current === current) { playback.current = null; setPlaying(null) } })
  }

  // Same notes, timing and synth voice in both versions; the tuned one only adds per-note cents.
  const fullNotes = (c: Candidate, tuned = tuningOn, ornamented = expressionOn) =>
    fullSynthNotes(result!.prompt.notes, result!.prompt.duration_s, view(c).notes, tuningFor(c, tuned), expressionFor(c, ornamented))
  const fileSuffix = `${paceMatch ? '_paced' : ''}${tuningOn ? '_maqam-tuning' : ''}${expressionOn ? '_vibrato' : ''}`
  function choosePace(value: boolean) { stopPlayback(); setPaceMatch(value) }
  function chooseTuning(value: boolean) { stopPlayback(); setMaqamTuning(value) }
  function chooseExpressive(value: boolean) { stopPlayback(); setExpressive(value) }
  const baseName = melody ? melody.name.replace(/\.midi?$/i, '') : 'melody'
  async function exportWav(c: Candidate) { download(await renderWav(fullNotes(c)), `${baseName}_maqam-ai_${c.index + 1}${fileSuffix}.wav`) }
  const midiFor = (c: Candidate) => midiChoice(view(c).combined_midi_base64, tuningFor(c), expressionFor(c))

  // A/B: the identical melody, timing and synth, first in 12-TET, then with the experimental tuning.
  function listenAB(c: Candidate) {
    if (playing === 'ab') { stopPlayback(); return }
    stopPlayback()
    const first = play(fullNotes(c, false, false))
    playback.current = first; setPlaying('ab'); setAbPhase('12-tone')
    void first.ended.then(() => window.setTimeout(() => {
      if (playback.current !== first) return
      const second = play(fullNotes(c, tuningAvailable && (maqamTuning || !expressionOn), expressionOn))
      playback.current = second; setAbPhase('maqam')
      void second.ended.then(() => { if (playback.current === second) { playback.current = null; setPlaying(null); setAbPhase(null) } })
    }, 700))
  }
  const profile = result?.maqam_tuning_profile
  const offsets = profile ? offsetSummary(profile.cents, profile.tonic) : ''
  const selectedArtifact = service.status?.models.find(item => item.id === model)
  const guidance = melody && tonicAnalysis?.maqam === maqam ? tonicGuidance(tonicAnalysis, tonic, TONIC_NAMES) : null
  const modelLabel = (id: string) => options?.models.find(m => m.id === id)?.label ?? id
  const modelChoices = options?.models ?? []
  const chosenModel = modelChoices.find(m => m.id === model)

  return <main id="main-content" tabIndex={-1} className="studio page-width">
    <div className="studio-heading"><div><p className="eyebrow"><Motif /> The composition studio</p><h1>A phrase. <em>A possibility.</em></h1><p>Start with what you have. Make space for what comes next.</p></div>{/* U+200D keeps the lāms joined but stops Amiri's automatic shadda ligature on الل. */}<span className="studio-arabic" lang="ar" dir="rtl">{'نكمل ال‍لحن'}</span></div>
    {tuningOn
      ? <div className="studio-banner tuning-on" role="status"><span className="phase-label">Experimental tuning on</span><p>Half-flat maqam degrees are lowered with provisional offsets{offsets ? ` (${offsets})` : ''}. They come from historical tuning theory and have not been reviewed by an Arabic music expert. Notes and timing are unchanged.</p></div>
      : <div className="studio-banner"><span className="phase-label">Student research project</span><p>Continuations are generated on this computer by models trained on Taqāsīm performances. Playback uses a simple 12-tone synth; switch on the experimental maqam tuning to hear half-flat notes.</p></div>}
    <div className="studio-workspace">
      <aside className="studio-input" aria-label="Composition settings">
        <div className="panel-heading"><h2>Your starting point</h2><Motif /></div>
        <div className={`file-drop ${dragging ? 'dragging' : ''} ${melody ? 'selected' : ''}`}
          onDragOver={event => { event.preventDefault(); setDragging(true) }}
          onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false) }}
          onDrop={event => { event.preventDefault(); setDragging(false); if (event.dataTransfer.files.length > 1) { setFileError('Choose one MIDI file at a time.'); return }; void selectFile(event.dataTransfer.files[0]) }}>
          <input ref={fileInput} type="file" id="melody-file" accept=".mid,.midi,audio/midi,audio/x-midi" aria-describedby="file-help file-feedback" onChange={event => void selectFile(event.target.files?.[0])} />
          <label htmlFor="melody-file"><Icon name={melody ? 'check' : 'upload'} size={25} /><strong>{reading ? 'Reading your melody…' : melody ? melody.name : 'Bring your melody'}</strong><span>{melody ? `${(melody.size / 1024).toFixed(1)} KB · ${melody.trackCount} ${melody.trackCount === 1 ? 'track' : 'tracks'}` : 'Drop a MIDI file here, or browse'}</span><span className="file-type">.MID / .MIDI · UP TO 5 MB · ONE MELODIC LINE</span></label>
        </div>
        <p id="file-help" className="field-note">Your file is sent only to the studio service running on this computer.</p>
        <div id="file-feedback" aria-live="polite" aria-atomic="true">{fileError && <p className="field-error" role="alert">{fileError}</p>}{melody && <div className="file-ready"><span>Ready to continue</span><button type="button" onClick={clearFile} aria-label="Remove selected MIDI file"><Icon name="close" size={16} /> Remove</button></div>}</div>
        <fieldset className="control-group"><legend>Choose your Maqam</legend><div className="maqam-options">{(['Rast', 'Bayati'] as const).map(value => <label className={maqam === value ? 'chosen' : ''} key={value}><input type="radio" name="maqam" value={value} checked={maqam === value} onChange={() => chooseMaqam(value)} /><span lang="ar" dir="rtl">{value === 'Rast' ? 'راست' : 'بياتي'}</span><span>{value}</span></label>)}</div></fieldset>
        <div className="control-group"><label htmlFor="tonic">Tonic of your melody</label><div className="select-wrap"><select id="tonic" value={tonic} aria-describedby="tonic-guidance" onChange={event => chooseTonic(Number(event.target.value))}>{TONIC_NAMES.map((name, i) => <option key={name} value={i}>{name}{i === DEFAULT_TONIC[maqam] ? ' (as in the training data)' : ''}</option>)}</select></div><p className="field-note">The models learned {maqam} on {maqam === 'Rast' ? 'C' : 'D'}. Other tonics are transposed in and back out.</p><div id="tonic-guidance" aria-live="polite">{guidance && (guidance.level === 'conflict'
          ? <div className="field-error tonic-warning" role="alert"><strong>{guidance.title}.</strong> {guidance.message}{guidance.suggestion !== null && <button type="button" className="text-link tonic-use" onClick={() => chooseTonic(guidance.suggestion!)}>Use {TONIC_NAMES[guidance.suggestion]}</button>}</div>
          : <p className={guidance.level === 'uncertain' ? 'tonic-notice' : 'field-note tonic-supported'}><strong>{guidance.title}.</strong> {guidance.message}</p>)}</div></div>
        <div className="control-group"><label htmlFor="model">Composition model</label><div className="select-wrap"><select id="model" value={model} disabled={!modelChoices.length} onChange={event => chooseModel(event.target.value)}>{modelChoices.length ? modelChoices.map(m => <option key={m.id} value={m.id}>{m.label}</option>) : <option value="">{service.loading ? 'Loading models…' : 'Models unavailable'}</option>}</select></div><p className="field-note">{chosenModel?.description ?? (chosenModel ? (chosenModel.kind === 'ngram' || chosenModel.kind === 'motion_product' ? 'A statistical baseline shaped by local note patterns.' : 'A neural model with a longer view of your melodic phrase.') : 'The models load when the studio service is running.')}</p></div>
        <div className="control-group"><label className="temperature-label" htmlFor="temperature">Temperature <output htmlFor="temperature">{temperature.toFixed(1)}</output></label><input id="temperature" type="range" min="0.5" max="1.3" step="0.1" value={temperature} onChange={event => setTemperature(Number(event.target.value))} aria-valuetext={`${temperature.toFixed(1)}, higher values allow more variation`} /><div className="range-labels"><span>More familiar</span><span>More exploratory</span></div></div>
        <div className="control-pair">
          <div className="control-group"><label htmlFor="length">Length</label><div className="select-wrap"><select id="length" value={length} onChange={event => setLength(Number(event.target.value))}>{[16, 32, 48, 64].map(n => <option key={n} value={n}>{n} events</option>)}</select></div></div>
          <div className="control-group"><label htmlFor="count">Threads</label><div className="select-wrap"><select id="count" value={count} onChange={event => setCount(Number(event.target.value))}>{[1, 2, 3, 4].map(n => <option key={n} value={n}>{n}</option>)}</select></div></div>
        </div>
        <button type="button" className="button button-primary generate-button" disabled={!melody || !canGenerate || generating} aria-describedby="generation-note" onClick={() => void generate()}><Motif /> {generating ? 'Listening to your phrase…' : 'Generate continuations'}</button>
        <p id="generation-note" className="generation-note" aria-live="polite">{!canGenerate ? (service.loading ? 'Checking the studio service…' : 'The studio service is offline, so generation is unavailable.') : !melody ? 'Choose a MIDI melody to begin.' : generating ? 'Generating on this computer. This takes a few seconds.' : guidance?.level === 'conflict' ? 'Check the tonic warning above before generating.' : 'Each run uses a new random seed.'}</p>
        {generationError && <p className="field-error" role="alert">{generationError}</p>}
      </aside>
      <div className="studio-output">
        <section className="melody-panel" aria-labelledby="melody-title"><div className="panel-heading"><div><p className="eyebrow">The shape of your melody</p><h2 id="melody-title">{result ? `Thread ${selected + 1} of ${result.candidates.length}` : 'A place to begin'}</h2></div><div className="roll-legend"><span><i className="original-key" />Original</span><span><i className="generated-key" />Continuation</span>{tuningOn && result && <span><i className="tuned-key" />Adjusted pitch</span>}</div></div><PianoRoll melody={rollMelody} continuation={continuation} tuned={tuningOn && Boolean(result)} playhead={candidate && (transportOn || position > 0) ? position : null} onSeek={candidate ? seekTo : undefined} /><div className="playback-bar"><button type="button" className="play-button" disabled={!candidate} aria-label={transportOn ? 'Pause playback' : 'Play melody and continuation'} onClick={togglePlay}><Icon name={transportOn ? 'pause' : 'play'} size={16} /></button>{candidate && <div className="transport">
            <button type="button" className="skip-button" aria-label="Back 2 seconds" onClick={() => seekTo(position - 2)}>−2s</button>
            <div className="scrubber">
              <input type="range" aria-label="Playback position" min={0} max={fullDuration} step={0.05} value={Math.min(position, fullDuration)}
                aria-valuetext={`${clock(position)} of ${clock(fullDuration)}, ${position < continuationStart ? 'your phrase' : 'continuation'}`}
                onChange={event => seekTo(Number(event.target.value))}
                style={{ '--progress': `${fullDuration ? Math.min(position, fullDuration) / fullDuration * 100 : 0}%`, '--split': `${fullDuration ? continuationStart / fullDuration * 100 : 0}%` } as React.CSSProperties} />
              <span className="continuation-marker" style={{ left: `${fullDuration ? continuationStart / fullDuration * 100 : 0}%` }} title={`Continuation starts at ${clock(continuationStart)}`} />
            </div>
            <button type="button" className="skip-button" aria-label="Forward 2 seconds" onClick={() => seekTo(position + 2)}>+2s</button>
            <button type="button" className="skip-button" aria-label="Jump to the start of the continuation" onClick={() => seekTo(continuationStart)}>⇥ continuation</button>
            <span className="transport-time">{clock(position)} / {clock(fullDuration)}</span>
          </div>}<span className="transport-status">{candidate ? (transportOn ? (position < continuationStart ? `Your phrase · continuation starts at ${clock(continuationStart)}` : 'Continuation (generated)') : playing === 'ab' ? (abPhase === 'maqam' ? `Comparison: now with ${expressionOn ? (tuningOn ? 'maqam tuning + vibrato' : 'vibrato') : 'maqam tuning'} (experimental)` : 'Comparison: 12-tone first') : position > 0 ? `Paused at ${clock(position)}${position >= continuationStart ? ' · in the continuation' : ` · continuation starts at ${clock(continuationStart)}`}` : `Play your phrase and this continuation · continuation starts at ${clock(continuationStart)}`) : 'Playback starts after generation'}</span><span className="preview-label">{result ? `${modelLabel(result.model)} · ${result.maqam}${tuningOn ? ' · maqam tuning (experimental)' : ' · 12-tone'}${expressionOn ? ' · vibrato (experimental)' : ''}` : melody ? 'Local note preview' : 'Waiting for your melody'}</span></div>{result && candidate && <div className="pace-bar"><label className="pace-toggle"><input type="checkbox" checked={paceMatch} onChange={event => choosePace(event.target.checked)} /><span>Match my melody’s pace</span></label><span className="pace-readout">Your melody {promptRate.toFixed(1)} notes/s · this thread {rate(view(candidate)).toFixed(1)} notes/s{paceMatch && candidate.rhythm.applied ? ` · timing ×${candidate.rhythm.factor.toFixed(2)}${candidate.rhythm.clamped ? ' (limit)' : ''}` : ' · model’s own timing'}</span></div>}{result && candidate && <div className="pace-bar tuning-bar"><label className="pace-toggle"><input type="checkbox" checked={tuningOn} disabled={!tuningAvailable} onChange={event => chooseTuning(event.target.checked)} /><span>Maqam tuning <em className="experimental-tag">experimental</em></span></label><span className="tuning-readout">{!tuningAvailable ? 'Unavailable: restart the studio service to load maqam tuning' : shownTuning ? `${shownTuning.retuned} adjusted pitches${shownTuning.guarded ? ` · ${shownTuning.guarded} kept at 12-tone (possible modulation)` : ''} · provisional offsets` : 'Off: standard 12-tone playback and export'}</span><button type="button" className="compare-button" disabled={!tuningAvailable} onClick={() => listenAB(candidate)} aria-label={playing === 'ab' ? 'Stop comparison' : 'Compare 12-tone and maqam tuning'}><Icon name={playing === 'ab' ? 'close' : 'play'} size={13} /> {playing === 'ab' ? 'Stop' : expressionOn ? (tuningOn ? 'Compare 12-tone → tuning + vibrato' : 'Compare 12-tone → vibrato') : 'Compare 12-tone → maqam'}</button></div>}{result && candidate && <div className="pace-bar tuning-bar expression-bar"><label className="pace-toggle"><input type="checkbox" checked={expressionOn} disabled={!expressionAvailable} onChange={event => chooseExpressive(event.target.checked)} /><span>Expressive vibrato <em className="experimental-tag">experimental</em></span></label><span className="expression-readout">{!expressionAvailable ? 'Unavailable: the expression profile is not installed on the studio service' : shownExpression ? `${shownExpression.ornamented} of ${view(candidate).notes.length} continuation notes get vibrato, at rates measured in the training recordings that contain pitch bends. Not reviewed by a musician.` : 'Off: no pitch movement within notes'}</span></div>}</section>
        <section className="suggestions" aria-labelledby="suggestions-title"><div className="panel-heading"><h2 id="suggestions-title">Threads to follow</h2><span className="secondary-label">Your continuations</span></div>
          {!result ? <div className="suggestion-empty"><div className="thread-mark"><Motif /></div><div><h3>The next phrase is still unwritten.</h3><p>Choose a melody and generate. Your continuations will live here: listen, compare, and keep the one that feels like you.</p></div></div>
            : <ol className="thread-list">{result.candidates.map(c => <li key={c.index} className={c.index === selected ? 'chosen' : ''}>
              <button type="button" className="thread-select" aria-pressed={c.index === selected} onClick={() => setSelected(c.index)}><span className="thread-number">{c.index + 1}</span><span><strong>Thread {c.index + 1}</strong><span>{view(c).notes.length} notes · {view(c).duration_s.toFixed(1)} s · {rate(view(c)).toFixed(1)} notes/s{c.ended_with_eos ? ' · ended early' : ''}</span></span></button>
              <div className="thread-actions">
                <button type="button" onClick={() => listen(`c${c.index}`, synthNotes(view(c).notes, 0, tuningFor(c)?.cents, expressionFor(c)?.bends))} aria-label={playing === `c${c.index}` ? `Stop thread ${c.index + 1}` : `Play thread ${c.index + 1} alone`}><Icon name={playing === `c${c.index}` ? 'close' : 'play'} size={14} /> {playing === `c${c.index}` ? 'Stop' : 'Listen'}</button>
                <button type="button" onClick={() => download(base64ToBlob(midiFor(c)), `${baseName}_maqam-ai_${c.index + 1}${fileSuffix}.mid`)} aria-label={`Download thread ${c.index + 1} as MIDI`}><Icon name="download" size={14} /> MIDI</button>
                <button type="button" onClick={() => void exportWav(c)} aria-label={`Download thread ${c.index + 1} as WAV`}><Icon name="download" size={14} /> WAV</button>
              </div></li>)}</ol>}
          <div className="export-bar"><span>{result ? `MIDI and WAV include your phrase, then the continuation. WAV uses the simple browser synth.${tuningOn ? ' Experimental maqam tuning is included (MIDI: pitch bends, bend range ±2 semitones).' : ' Standard 12-tone tuning.'}${expressionOn ? ' Experimental vibrato is included (MIDI pitch-bend automation).' : ''}` : 'No continuations generated'}</span></div>
          {result && result.warnings.length > 0 && <details className="result-notes"><summary>What changed when your MIDI was read ({result.warnings.length})</summary><ul>{result.warnings.map(w => <li key={w}>{w}</li>)}</ul></details>}
        </section>
        <details className="readiness"><summary>Studio readiness <span>{service.loading ? 'Checking local service…' : service.error ? 'Service offline' : canGenerate ? 'Generation available' : 'Generation unavailable'}</span></summary><div aria-live="polite"><p>{service.loading ? 'Checking the API and saved artifact availability.' : service.error ? 'The local API is not reachable. MIDI selection and note preview still work. Start the backend and try again.' : selectedArtifact?.inference_enabled ? `${selectedArtifact.label} artifacts and vocabulary metadata are available, and the model runs on this computer.` : 'Some selected-model artifacts are missing, unreadable, or have mismatched vocabulary metadata.'}</p>{service.status && <><ul>{selectedArtifact?.artifacts.map(artifact => <li key={artifact.key}><span>{artifact.label}</span><span>{!artifact.readable ? 'Unavailable' : artifact.integrity === 'mismatch' ? 'Metadata mismatch' : artifact.integrity === 'unavailable' ? 'Could not verify' : artifact.integrity === 'verified' ? 'Metadata checked' : 'File present'}</span></li>)}</ul><p className="field-note">Dataset: Taqāsīm · {service.status.vocabulary_size ?? 'Unavailable'} vocabulary tokens.</p>{service.status.blockers.length > 0 && <ul className="limitations">{service.status.blockers.map(b => <li key={b}>{b}</li>)}</ul>}</>}<button type="button" className="text-link" disabled={service.loading} onClick={service.retry}>Check connection again</button></div></details>
      </div>
    </div>
    <div className="studio-note"><Motif /><p>The melody stays yours.<span>MAQAM AI offers directions to explore. Your ear makes the decisions.</span></p></div>
  </main>
}

export default function App() {
  const studio = useSyncExternalStore(subscribeRoute, routeSnapshot)
  useEffect(() => {
    document.title = studio ? 'The Studio — MAQAM AI' : 'MAQAM AI — A space for the unfinished melody'
    if (window.location.hash === '#approach') document.getElementById('approach')?.scrollIntoView()
    else window.scrollTo(0, 0)
  }, [studio])
  return <><a className="skip-link" href="#main-content" onClick={event => { event.preventDefault(); document.getElementById('main-content')?.focus() }}>Skip to content</a><Header studio={studio} />{studio ? <Studio /> : <Landing />}<Footer /></>
}
