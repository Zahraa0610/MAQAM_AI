import { useEffect, useId, useRef, useState } from 'react'
import type React from 'react'
import type { MelodyPreview, PreviewNote } from './midi'
import { CX, CY, HEIGHT, LOOM_LINES, MOTIF_CELLS, MOTIF_LINES, PALETTE, STAIRCASE, UNIT, WEAVE_REACH, WEAVE_STEPS, WIDTH, cellPath, linePath } from './textile'

export function Motif({ className = '' }: { className?: string }) {
  return <svg className={className} viewBox="0 0 40 40" fill="none" aria-hidden="true">
    <path d="M20 2 28 11H24V16H32L38 20 32 24H24V29H28L20 38 12 29H16V24H8L2 20 8 16H16V11H12Z" fill="currentColor" />
    <path d="m20 14 6 6-6 6-6-6Z" fill="var(--linen)" />
  </svg>
}

export function TextileStrip({ dark = false }: { dark?: boolean }) {
  const id = useId().replaceAll(':', '')
  return <div className={`textile-strip ${dark ? 'dark' : ''}`} aria-hidden="true">
    <svg width="100%" height="18"><defs><pattern id={id} width="64" height="18" patternUnits="userSpaceOnUse">
      <path d="M0 2H64M0 16H64" stroke="currentColor" strokeWidth="2" />
      <path d="m8 4 6 5-6 5-6-5Zm24 0 6 5-6 5-6-5Zm24 0 6 5-6 5-6-5Z" fill="currentColor" />
      <path d="M18 9h4m20 0h4" stroke="currentColor" strokeWidth="2" />
    </pattern></defs><rect width="100%" height="18" fill={`url(#${id})`} /></svg>
  </div>
}

function usePauseOffscreen<T extends Element>() {
  const ref = useRef<T>(null)
  const [visible, setVisible] = useState(true)
  useEffect(() => {
    if (!ref.current || typeof IntersectionObserver === 'undefined') return
    const observer = new IntersectionObserver(([entry]) => setVisible(entry.isIntersecting))
    observer.observe(ref.current)
    return () => observer.disconnect()
  }, [])
  return { ref, visible }
}

/** Places cell-unit geometry (centred on the middle cell) into SVG units. */
function OnGrid({ name, className, children }: { name: string; className?: string; children: React.ReactNode }) {
  return <g className={className} transform={`translate(${CX} ${CY}) scale(${UNIT})`} data-grid={name}>{children}</g>
}

export function WovenArtwork() {
  const id = useId().replaceAll(':', '')
  const { ref, visible } = usePauseOffscreen<HTMLDivElement>()
  const reach = { '--weave-reach': `${WEAVE_REACH}px`, '--weave-steps': `steps(${WEAVE_STEPS}, end)` } as React.CSSProperties
  return <div className={`woven-artwork ${visible ? '' : 'is-paused'}`} ref={ref} style={reach}>
    <svg viewBox={`0 0 ${WIDTH} ${HEIGHT}`} role="img" aria-labelledby={`${id}-title`} data-textile="">
      <title id={`${id}-title`}>An original woven study: a stepped medallion in copper, sand, redwood and blue on indigo, framed by running-diamond borders.</title>
      <defs>
        <pattern id={`${id}-weave`} width={UNIT / 2} height={UNIT / 2} patternUnits="userSpaceOnUse">
          <path d={`M0 .5h${UNIT / 2}M.5 0v${UNIT / 2}`} stroke={PALETTE.sand} strokeOpacity=".09" strokeWidth=".6" />
        </pattern>
        <pattern id={`${id}-weft`} width={UNIT / 2} height={UNIT / 2} patternUnits="userSpaceOnUse">
          <rect width={UNIT / 2} height={UNIT / 2} fill={PALETTE.copper} fillOpacity=".12" />
          <path d={`M0 .5h${UNIT / 2}`} stroke={PALETTE.sand} strokeOpacity=".7" strokeWidth="1" />
        </pattern>
        <path id={`${id}-stair`} d={STAIRCASE} />
        <mask id={`${id}-woven`} maskUnits="userSpaceOnUse" x="0" y="0" width={WIDTH} height={HEIGHT}>
          <use href={`#${id}-stair`} className="weave-edge" fill="white" />
        </mask>
        <mask id={`${id}-front`} maskUnits="userSpaceOnUse" x="0" y="0" width={WIDTH} height={HEIGHT}>
          <g transform={`translate(${UNIT * 3} 0)`}><use href={`#${id}-stair`} className="weave-edge" fill="white" /></g>
          <use href={`#${id}-stair`} className="weave-edge" fill="black" />
        </mask>
      </defs>
      {/* The loom: indigo ground and frame, present before any weaving. */}
      <rect width={WIDTH} height={HEIGHT} fill={PALETTE.martinique} />
      <OnGrid name="loom">{LOOM_LINES.map(layer => <path key={layer.name} d={linePath(layer)} fill={layer.color} />)}</OnGrid>
      <g mask={`url(#${id}-woven)`}>
        <OnGrid name="motif">
          {MOTIF_CELLS.map(layer => <path key={layer.name} data-layer={layer.name} d={cellPath(layer)} fill={layer.color} />)}
          {MOTIF_LINES.map(layer => <path key={layer.name} data-layer={layer.name} d={linePath(layer)} fill={layer.color} />)}
        </OnGrid>
      </g>
      {/* Pale weft threads laid just ahead of the colour while it is woven. */}
      <rect className="weave-front" width={WIDTH} height={HEIGHT} fill={`url(#${id}-weft)`} mask={`url(#${id}-front)`} />
      <rect width={WIDTH} height={HEIGHT} fill={`url(#${id}-weave)`} />
    </svg>
  </div>
}

export function Icon({ name, size = 20 }: { name: 'upload' | 'play' | 'pause' | 'download' | 'close' | 'music' | 'check' | 'sound'; size?: number }) {
  const paths = {
    upload: <><path d="M12 16V3m-5 5 5-5 5 5" /><path d="M4 15v6h16v-6" /></>,
    play: <path d="m8 4 12 8-12 8Z" />,
    download: <><path d="M12 3v13m-5-5 5 5 5-5" /><path d="M4 17v4h16v-4" /></>,
    close: <path d="m6 6 12 12M6 18 18 6" />,
    music: <><path d="M9 17V5l11-2v12M9 8l11-2" /><ellipse cx="6" cy="18" rx="3" ry="2" /><ellipse cx="17" cy="16" rx="3" ry="2" /></>,
    check: <path d="m5 12 4 4L19 6" />,
    pause: <path d="M8 5v14M16 5v14" />,
    sound: <><path d="M11 4 5 9H2v6h3l6 5ZM15 8a6 6 0 0 1 0 8m3-11a10 10 0 0 1 0 14" /></>,
  }
  return <svg width={size} height={size} viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="1.5" strokeLinecap="round" strokeLinejoin="round" aria-hidden="true">{paths[name]}</svg>
}

const pitchName = (pitch: number) => `${['C', 'C♯', 'D', 'D♯', 'E', 'F', 'F♯', 'G', 'G♯', 'A', 'A♯', 'B'][pitch % 12]}${Math.floor(pitch / 12) - 1}`

export interface RollContinuation { notes: PreviewNote[]; start: number; duration: number }

const centsText = (cents?: number) => (cents ? ` ${cents < 0 ? '−' : '+'}${Math.abs(cents)} cents (experimental tuning)` : '')

export function PianoRoll({ melody, continuation = null, tuned = false, playhead = null, onSeek }: { melody: MelodyPreview | null; continuation?: RollContinuation | null; tuned?: boolean; playhead?: number | null; onSeek?: (seconds: number) => void }) {
  const notes = melody?.notes ?? []
  const added = continuation?.notes ?? []
  const low = Math.min(60, ...notes.map(n => n.midi), ...added.map(n => n.midi)) - 2
  const high = Math.max(72, ...notes.map(n => n.midi), ...added.map(n => n.midi)) + 2
  const rows = high - low + 1
  const end = continuation ? continuation.start + continuation.duration : melody?.duration ?? 8
  const total = Math.max(8, continuation ? end * 1.08 : end * 1.35)
  const boundaryTime = continuation ? continuation.start : melody?.duration
  const boundary = boundaryTime !== undefined ? 52 + boundaryTime / total * 864 : 638
  const scroller = useRef<HTMLDivElement>(null)
  // On narrow screens the roll scrolls sideways: bring a new continuation into view.
  const continuationKey = continuation ? `${continuation.start}|${continuation.duration}|${continuation.notes.length}` : ''
  useEffect(() => {
    const el = scroller.current
    if (!el || !continuationKey || el.scrollWidth <= el.clientWidth) return
    el.scrollLeft = Math.max(0, boundary / 960 * el.scrollWidth - el.clientWidth * 0.35)
  }, [continuationKey, boundary])
  const rowHeight = 222 / rows
  return <div className={`piano-roll ${melody ? 'has-melody' : ''}`}>
    <div className="roll-scroll" ref={scroller} tabIndex={0} role="region" aria-label="Piano roll, scroll horizontally on small screens">
      <svg viewBox="0 0 960 280" role="img" className={onSeek ? 'seekable' : undefined}
        onClick={onSeek ? event => {
          const box = event.currentTarget.getBoundingClientRect()
          const x = (event.clientX - box.left) / box.width * 960
          if (x >= 52 && x <= 916) onSeek((x - 52) / 864 * total)
        } : undefined} aria-label={melody ? `Original melody: ${notes.length} notes over ${melody.duration.toFixed(1)} seconds. ${continuation ? `Continuation: ${added.length} generated notes over ${continuation.duration.toFixed(1)} seconds.` : 'No generated notes.'}` : 'Empty piano roll. Select a MIDI file to preview its notes.'}>
        <rect x="52" y="32" width="864" height="222" fill="var(--paper)" />
        {Array.from({ length: rows }, (_, i) => {
          const pitch = high - i
          const y = 32 + i * rowHeight
          const black = [1, 3, 6, 8, 10].includes(pitch % 12)
          return <g key={pitch}>
            <rect x="0" y={y} width="52" height={rowHeight} fill={black ? 'var(--indigo)' : 'var(--linen)'} opacity={black ? .8 : 1} />
            {pitch % 12 === 0 && <text x="12" y={y + rowHeight * .75} fontSize="11" fill="var(--muted)">{pitchName(pitch)}</text>}
            <path d={`M52 ${y}H916`} stroke="var(--line)" strokeWidth={pitch % 12 === 0 ? .8 : .4} />
          </g>
        })}
        {Array.from({ length: 7 }, (_, i) => {
          const x = 52 + i * 144
          return <g key={i}><text x={x + 5} y="19" fontSize="12" fill="var(--muted)">{(total * i / 6).toFixed(1)}s</text><path d={`M${x} 32V254`} stroke="var(--line)" /></g>
        })}
        <rect x={boundary} y="32" width={916 - boundary} height="222" fill="var(--copper)" opacity=".045" />
        <path d={`M${boundary} 32V254`} stroke="var(--copper)" strokeDasharray="4 5" opacity=".6" />
        {/* With the experimental tuning, an adjusted note is drawn at its tuned height (cents / 100 of a row)
            and its written 12-tone key stays visible as a dashed outline. */}
        {[...notes.slice(0, 2000).map(note => ({ note, start: 0, kind: 'original' as const })),
          ...(continuation ? added.map(note => ({ note, start: continuation.start, kind: 'continuation' as const })) : [])].map(({ note, start, kind }, i) => {
          const x = 52 + (start + note.time) / total * 864
          const width = Math.max(2, note.duration / total * 864)
          const height = Math.max(1, rowHeight - 1)
          const written = 32 + (high - note.midi) * rowHeight + .5
          const adjusted = tuned && note.cents ? note.cents : 0
          const fill = kind === 'original' ? 'var(--blue)' : 'var(--copper)'
          const title = `${kind === 'continuation' ? 'Continuation: ' : ''}${pitchName(note.midi)}${centsText(adjusted)}, ${(start + note.time).toFixed(2)} seconds`
          return <g key={`${kind}${i}`}>
            {adjusted !== 0 && <rect className="written-key-ghost" x={x} y={written} width={width} height={height} fill="none" stroke={fill} strokeWidth=".8" strokeDasharray="2 2" opacity=".55" />}
            <rect className={`${kind === 'continuation' ? 'continuation-note' : 'original-note'}${adjusted ? ' tuned-note' : ''}`} x={x} y={written - adjusted / 100 * rowHeight}
              width={width} height={height} fill={fill} stroke={adjusted ? 'var(--redwood)' : undefined} strokeWidth={adjusted ? 1.2 : undefined}><title>{title}</title></rect>
          </g>
        })}
        {playhead !== null && playhead !== undefined && <g className="playhead" pointerEvents="none">
          <path d={`M${52 + Math.min(playhead, total) / total * 864} 28V258`} stroke="var(--ink, #2b2118)" strokeWidth="1.6" />
          <circle cx={52 + Math.min(playhead, total) / total * 864} cy="28" r="3.5" fill="var(--ink, #2b2118)" />
        </g>}
      </svg>
    </div>
    {!melody && <div className="roll-empty"><Icon name="music" size={27} /><p>Your melody begins here.</p><span>Select a MIDI file to see the notes.</span></div>}
    <div className="roll-caption"><span>{melody ? `${notes.length.toLocaleString()} pitched notes · ${melody.duration.toFixed(1)} seconds${continuation ? ` · ${added.length} continuation notes · ${continuation.duration.toFixed(1)} seconds` : ''}${notes.length > 2000 ? ' · First 2,000 notes shown' : ''}` : 'A little space for your next idea.'}</span><span>{tuned ? 'Seconds · experimental maqam tuning' : 'Seconds · 12-tone preview'}</span></div>
  </div>
}
