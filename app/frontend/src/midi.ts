import { Midi } from '@tonejs/midi'
import { bufferToBase64 } from './audio'

export const MAX_MIDI_BYTES = 5 * 1024 * 1024
export interface PreviewNote {
  midi: number; time: number; duration: number
  /** Experimental maqam tuning only: deviation from the written key in cents, and why. */
  cents?: number; label?: string
}
export interface MelodyPreview {
  name: string
  size: number
  duration: number
  trackCount: number
  notes: PreviewNote[]
  /** The original file bytes, base64-encoded, for sending to the local API. */
  base64: string
}

export function validateFileInfo(name: string, size: number): void {
  if (!/\.midi?$/i.test(name)) throw new Error('Choose a MIDI file ending in .mid or .midi.')
  if (size > MAX_MIDI_BYTES) throw new Error('This file is too large. Choose a MIDI file under 5 MB.')
  if (size < 14) throw new Error('This file is empty or does not contain a complete MIDI header.')
}

export function parseMidiPreview(name: string, buffer: ArrayBuffer): MelodyPreview {
  validateFileInfo(name, buffer.byteLength)
  const view = new DataView(buffer)
  if (view.getUint32(0) !== 0x4d546864 || view.getUint32(4) !== 6) {
    throw new Error('This file does not have a valid Standard MIDI header.')
  }
  const format = view.getUint16(8)
  const tracks = view.getUint16(10)
  const division = view.getUint16(12)
  if (format > 1) throw new Error('Use a format 0 or format 1 MIDI file for the local preview.')
  if (!tracks || (format === 0 && tracks !== 1)) throw new Error('The MIDI track count is invalid.')
  if (!division || division & 0x8000) throw new Error('Use a MIDI file with beat-based timing; SMPTE timing is not supported here.')
  // Check declared track boundaries before passing bytes to the preview parser.
  let position = 14
  for (let i = 0; i < tracks; i++) {
    if (position + 8 > buffer.byteLength || view.getUint32(position) !== 0x4d54726b) {
      throw new Error('A MIDI track is missing or truncated.')
    }
    position += 8 + view.getUint32(position + 4)
    if (position > buffer.byteLength) throw new Error('A MIDI track is truncated.')
  }
  let midi: Midi
  try { midi = new Midi(buffer) }
  catch { throw new Error('The MIDI events could not be read. Try exporting this melody again.') }
  const notes = midi.tracks.filter(track => !track.instrument.percussion)
    .flatMap(track => track.notes.map(note => ({ midi: note.midi, time: note.time, duration: note.duration })))
    .filter(note => Number.isFinite(note.time) && Number.isFinite(note.duration) && note.duration > 0)
    .sort((a, b) => a.time - b.time)
  if (!notes.length) throw new Error('No pitched notes were found. Choose a melody rather than a percussion-only MIDI.')
  if (notes.length > 20000) throw new Error('This melody has too many notes for the preview. Choose an excerpt under 20,000 notes.')
  return { name, size: buffer.byteLength, duration: Math.max(...notes.map(n => n.time + n.duration)),
    trackCount: midi.tracks.filter(track => track.notes.length).length, notes, base64: bufferToBase64(buffer) }
}

export async function readMidiFile(file: File): Promise<MelodyPreview> {
  validateFileInfo(file.name, file.size)
  return parseMidiPreview(file.name, await file.arrayBuffer())
}
