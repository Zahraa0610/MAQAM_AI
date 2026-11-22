import { useEffect, useRef, useState, useSyncExternalStore } from 'react'
import { api, type StudioStatus } from './api'
import { Icon, Motif, PianoRoll, TextileStrip, WovenArtwork } from './components'
import { readMidiFile, type MelodyPreview } from './midi'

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
  return <footer className="footer"><div className="page-width footer-inner"><Wordmark /><p>Rooted in tradition. Open to possibility.</p></div><TextileStrip dark /></footer>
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
        <article><Motif /><h3>Set a direction</h3><p>Choose Rast or Bayati and a model. Live continuation is the next part of the studio.</p></article>
        <article><Icon name="sound" size={28} /><h3>Follow what resonates</h3><p>Listening, comparing, and MIDI export will come with the generation integration.</p></article>
      </div>
      <div className="approach-note"><span className="phase-label">The studio, in progress</span><p>Come in and preview your melody. Generation and listening are still being connected.</p></div>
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

function Studio() {
  const [maqam, setMaqam] = useState<'Rast' | 'Bayati'>('Rast')
  const [model, setModel] = useState<'lstm' | 'ngram'>('lstm')
  const [temperature, setTemperature] = useState(1)
  const [melody, setMelody] = useState<MelodyPreview | null>(null)
  const [fileError, setFileError] = useState('')
  const [reading, setReading] = useState(false)
  const [dragging, setDragging] = useState(false)
  const fileInput = useRef<HTMLInputElement>(null)
  const revision = useRef(0)
  const service = useStudioStatus()

  useEffect(() => () => { revision.current++ }, [])

  async function selectFile(file?: File) {
    if (!file) return
    const current = ++revision.current
    setReading(true); setFileError(''); setMelody(null)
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
    revision.current++; setMelody(null); setFileError(''); setReading(false)
    if (fileInput.current) { fileInput.current.value = ''; fileInput.current.focus() }
  }

  const selectedArtifact = service.status?.models.find(item => item.id === model)
  return <main id="main-content" tabIndex={-1} className="studio page-width">
    <div className="studio-heading"><div><p className="eyebrow"><Motif /> The composition studio</p><h1>A phrase. <em>A possibility.</em></h1><p>Start with what you have. Make space for what comes next.</p></div>{/* U+200D keeps the lāms joined but stops Amiri's automatic shadda ligature on الل. */}<span className="studio-arabic" lang="ar" dir="rtl">{'نكمل ال\u200Dلحن'}</span></div>
    <div className="studio-banner"><span className="phase-label">A work in progress</span><p>MIDI preview is ready. Generation, playback, and export are in development.</p></div>
    <div className="studio-workspace">
      <aside className="studio-input" aria-label="Composition settings">
        <div className="panel-heading"><h2>Your starting point</h2><Motif /></div>
        <div className={`file-drop ${dragging ? 'dragging' : ''} ${melody ? 'selected' : ''}`}
          onDragOver={event => { event.preventDefault(); setDragging(true) }}
          onDragLeave={event => { if (!event.currentTarget.contains(event.relatedTarget as Node | null)) setDragging(false) }}
          onDrop={event => { event.preventDefault(); setDragging(false); if (event.dataTransfer.files.length > 1) { setFileError('Choose one MIDI file at a time.'); return }; void selectFile(event.dataTransfer.files[0]) }}>
          <input ref={fileInput} type="file" id="melody-file" accept=".mid,.midi,audio/midi,audio/x-midi" aria-describedby="file-help file-feedback" onChange={event => void selectFile(event.target.files?.[0])} />
          <label htmlFor="melody-file"><Icon name={melody ? 'check' : 'upload'} size={25} /><strong>{reading ? 'Reading your melody…' : melody ? melody.name : 'Bring your melody'}</strong><span>{melody ? `${(melody.size / 1024).toFixed(1)} KB · ${melody.trackCount} ${melody.trackCount === 1 ? 'track' : 'tracks'}` : 'Drop a MIDI file here, or browse'}</span><span className="file-type">.MID / .MIDI · UP TO 5 MB</span></label>
        </div>
        <p id="file-help" className="field-note">Your file stays in this browser. Nothing is uploaded.</p>
        <div id="file-feedback" aria-live="polite" aria-atomic="true">{fileError && <p className="field-error" role="alert">{fileError}</p>}{melody && <div className="file-ready"><span>Ready for local preview</span><button type="button" onClick={clearFile} aria-label="Remove selected MIDI file"><Icon name="close" size={16} /> Remove</button></div>}</div>
        <fieldset className="control-group"><legend>Choose your Maqam</legend><div className="maqam-options">{(['Rast', 'Bayati'] as const).map(value => <label className={maqam === value ? 'chosen' : ''} key={value}><input type="radio" name="maqam" value={value} checked={maqam === value} onChange={() => setMaqam(value)} /><span lang="ar" dir="rtl">{value === 'Rast' ? 'راست' : 'بياتي'}</span><span>{value}</span></label>)}</div></fieldset>
        <div className="control-group"><label htmlFor="model">Composition model</label><div className="select-wrap"><select id="model" value={model} onChange={event => setModel(event.target.value as 'lstm' | 'ngram')}><option value="lstm">LSTM</option><option value="ngram">n-gram</option></select></div><p className="field-note">{model === 'lstm' ? 'A longer view of your melodic phrase.' : 'A direction shaped by local note patterns.'}</p></div>
        <div className="control-group"><label className="temperature-label" htmlFor="temperature">Temperature <output htmlFor="temperature">{temperature.toFixed(1)}</output></label><input id="temperature" type="range" min="0.5" max="1.3" step="0.1" value={temperature} onChange={event => setTemperature(Number(event.target.value))} aria-valuetext={`${temperature.toFixed(1)}, higher values allow more variation`} /><div className="range-labels"><span>More familiar</span><span>More exploratory</span></div><p className="field-note">Setting prepared for future generation.</p></div>
        <button type="button" className="button button-primary generate-button" disabled aria-describedby="generation-note"><Motif /> Generate continuations</button><p id="generation-note" className="generation-note">In development · Your MIDI needs a reviewed path into the models first.</p>
      </aside>
      <div className="studio-output">
        <section className="melody-panel" aria-labelledby="melody-title"><div className="panel-heading"><div><p className="eyebrow">The shape of your melody</p><h2 id="melody-title">A place to begin</h2></div><div className="roll-legend"><span><i className="original-key" />Original</span><span><i className="generated-key" />Continuation</span></div></div><PianoRoll melody={melody} /><div className="playback-bar"><button type="button" className="play-button" disabled aria-label="Playback unavailable"><Icon name="play" size={16} /></button><span>Playback is being connected</span><span className="preview-label">{melody ? 'Local note preview' : 'Waiting for your melody'}</span></div></section>
        <section className="suggestions" aria-labelledby="suggestions-title"><div className="panel-heading"><h2 id="suggestions-title">Threads to follow</h2><span className="secondary-label">Your continuations</span></div><div className="suggestion-empty"><div className="thread-mark"><Motif /></div><div><h3>The next phrase is still unwritten.</h3><p>Once generation is connected, your suggestions will live here. Listen, compare, and keep the one that feels like you.</p></div></div><div className="export-bar"><span>No continuations generated</span><div><button type="button" disabled><Icon name="download" size={16} /> MIDI</button><button type="button" disabled><Icon name="download" size={16} /> WAV</button></div></div></section>
        <details className="readiness"><summary>Studio readiness <span>{service.loading ? 'Checking local service…' : service.error ? 'Service offline' : 'Local service connected'}</span></summary><div aria-live="polite"><p>{service.loading ? 'Checking the API and saved artifact availability.' : service.error ? 'The local API is not reachable. MIDI selection and note preview still work. Start the backend and try again.' : selectedArtifact?.artifacts_available ? `${selectedArtifact.label} artifacts and vocabulary metadata are available. Live inference remains disabled.` : 'Some selected-model artifacts are missing, unreadable, or have mismatched vocabulary metadata. Live inference remains disabled.'}</p>{service.status && <><ul>{selectedArtifact?.artifacts.map(artifact => <li key={artifact.key}><span>{artifact.label}</span><span>{!artifact.readable ? 'Unavailable' : artifact.integrity === 'mismatch' ? 'Metadata mismatch' : artifact.integrity === 'unavailable' ? 'Could not verify' : artifact.integrity === 'verified' ? 'Metadata checked' : 'File present'}</span></li>)}</ul><p className="field-note">File checks do not load weights or prove model compatibility. Dataset: Taqāsīm · {service.status.vocabulary_size ?? 'Unavailable'} vocabulary tokens.</p></>}<button type="button" className="text-link" disabled={service.loading} onClick={service.retry}>Check connection again</button></div></details>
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
