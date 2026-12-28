/** Standard MIDI File parsing, playback timing and piano-roll layout. */

import { type MidiControls, PerformanceMap } from './midi-controls'

export const MAX_MIDI_PREVIEW_BYTES = 16 * 1024 * 1024
export const MAX_MIDI_PREVIEW_NOTES = 100_000
const MAX_MIDI_TRACKS = 256
const MAX_META_EVENTS = 4_096
const MAX_BAR_LINES = 4096
const MAX_ACTIVE_PER_KEY = 128
const MAX_ACTIVE_TOTAL = 8_192

const NOTE_NAMES = ['C', 'C#', 'D', 'D#', 'E', 'F', 'F#', 'G', 'G#', 'A', 'A#', 'B'] as const

const MAJOR_KEYS: Record<number, string> = {
  [-7]: 'Cb major',
  [-6]: 'Gb major',
  [-5]: 'Db major',
  [-4]: 'Ab major',
  [-3]: 'Eb major',
  [-2]: 'Bb major',
  [-1]: 'F major',
  0: 'C major',
  1: 'G major',
  2: 'D major',
  3: 'A major',
  4: 'E major',
  5: 'B major',
  6: 'F# major',
  7: 'C# major'
}

const MINOR_KEYS: Record<number, string> = {
  [-7]: 'Ab minor',
  [-6]: 'Eb minor',
  [-5]: 'Bb minor',
  [-4]: 'F minor',
  [-3]: 'C minor',
  [-2]: 'G minor',
  [-1]: 'D minor',
  0: 'A minor',
  1: 'E minor',
  2: 'B minor',
  3: 'F# minor',
  4: 'C# minor',
  5: 'G# minor',
  6: 'D# minor',
  7: 'A# minor'
}

const GM_INSTRUMENTS: readonly string[] = [
  'Acoustic Grand Piano', 'Bright Acoustic Piano', 'Electric Grand Piano', 'Honky-tonk Piano',
  'Electric Piano 1', 'Electric Piano 2', 'Harpsichord', 'Clavinet',
  'Celesta', 'Glockenspiel', 'Music Box', 'Vibraphone',
  'Marimba', 'Xylophone', 'Tubular Bells', 'Dulcimer',
  'Drawbar Organ', 'Percussive Organ', 'Rock Organ', 'Church Organ',
  'Reed Organ', 'Accordion', 'Harmonica', 'Tango Accordion',
  'Acoustic Guitar (nylon)', 'Acoustic Guitar (steel)', 'Electric Guitar (jazz)', 'Electric Guitar (clean)',
  'Electric Guitar (muted)', 'Overdriven Guitar', 'Distortion Guitar', 'Guitar Harmonics',
  'Acoustic Bass', 'Electric Bass (finger)', 'Electric Bass (pick)', 'Fretless Bass',
  'Slap Bass 1', 'Slap Bass 2', 'Synth Bass 1', 'Synth Bass 2',
  'Violin', 'Viola', 'Cello', 'Contrabass',
  'Tremolo Strings', 'Pizzicato Strings', 'Orchestral Harp', 'Timpani',
  'String Ensemble 1', 'String Ensemble 2', 'Synth Strings 1', 'Synth Strings 2',
  'Choir Aahs', 'Voice Oohs', 'Synth Choir', 'Orchestra Hit',
  'Trumpet', 'Trombone', 'Tuba', 'Muted Trumpet',
  'French Horn', 'Brass Section', 'Synth Brass 1', 'Synth Brass 2',
  'Soprano Sax', 'Alto Sax', 'Tenor Sax', 'Baritone Sax',
  'Oboe', 'English Horn', 'Bassoon', 'Clarinet',
  'Piccolo', 'Flute', 'Recorder', 'Pan Flute',
  'Blown Bottle', 'Shakuhachi', 'Whistle', 'Ocarina',
  'Lead 1 (square)', 'Lead 2 (sawtooth)', 'Lead 3 (calliope)', 'Lead 4 (chiff)',
  'Lead 5 (charang)', 'Lead 6 (voice)', 'Lead 7 (fifths)', 'Lead 8 (bass + lead)',
  'Pad 1 (new age)', 'Pad 2 (warm)', 'Pad 3 (polysynth)', 'Pad 4 (choir)',
  'Pad 5 (bowed)', 'Pad 6 (metallic)', 'Pad 7 (halo)', 'Pad 8 (sweep)',
  'FX 1 (rain)', 'FX 2 (soundtrack)', 'FX 3 (crystal)', 'FX 4 (atmosphere)',
  'FX 5 (brightness)', 'FX 6 (goblins)', 'FX 7 (echoes)', 'FX 8 (sci-fi)',
  'Sitar', 'Banjo', 'Shamisen', 'Koto',
  'Kalimba', 'Bagpipe', 'Fiddle', 'Shanai',
  'Tinkle Bell', 'Agogo', 'Steel Drums', 'Woodblock',
  'Taiko Drum', 'Melodic Tom', 'Synth Drum', 'Reverse Cymbal',
  'Guitar Fret Noise', 'Breath Noise', 'Seashore', 'Bird Tweet',
  'Telephone Ring', 'Helicopter', 'Applause', 'Gunshot'
]

const CHANNEL_DATA_LEN: Record<number, number> = {
  0x80: 2,
  0x90: 2,
  0xa0: 2,
  0xb0: 2,
  0xc0: 1,
  0xd0: 1,
  0xe0: 2
}

export interface ParsedMidiNote {
  channel: number
  controls?: MidiControls
  endSec: number
  endTick: number
  pitch: number
  program: number
  startSec: number
  startTick: number
  sustainEndSec?: number
  channelReleaseSec?: number
  soundOffSec?: number
  track: number
  velocity: number
}

export interface ParsedMidiTempo {
  bpm: number
  sec: number
  tick: number
  usPerQuarter: number
}

export interface ParsedMidiTrack {
  channels: number[]
  index: number
  instrument: string
  maxPitch: number | null
  minPitch: number | null
  name: string
  noteCount: number
}

export interface ParsedMidiBarLine {
  bar: number
  sec: number
  tick: number
}

export interface ParsedMidiFile {
  barLines: ParsedMidiBarLine[]
  durationSec: number
  format: number
  maxPitch: number
  maxTick: number
  minPitch: number
  notes: ParsedMidiNote[]
  ppqn: number | null
  smpteFps: number | null
  smpteTpf: number | null
  tempos: ParsedMidiTempo[]
  timingAt: (sec: number) => {
    bpm: number | null
    key: string | null
    meter: { numerator: number; denominator: number } | null
  }
  totalNotes: number
  tracks: ParsedMidiTrack[]
  warnings: string[]
}

interface ChannelChange {
  offset: number
  value: number
  tick: number
}

interface PendingNote extends ParsedMidiNote {
  destination: number
  unclosed: boolean
  channelReleaseTick?: number
  soundOffTick?: number
  offset: number
  offOffset: number
  sustainEndTick?: number
}

interface ActiveQueue {
  head: number
  items: Array<{ offset: number; startTick: number; velocity: number }>
}

export function soundingEnd(note: ParsedMidiNote): number {
  return Math.min(note.soundOffSec ?? Infinity, note.sustainEndSec ?? note.channelReleaseSec ?? note.endSec)
}

export function maxNoteDuration(notes: ParsedMidiNote[], endOf = (note: ParsedMidiNote) => note.endSec): number {
  return notes.reduce((max, n) => Math.max(max, endOf(n) - n.startSec), 0)
}

export function firstNoteIndexAfter(notes: ParsedMidiNote[], maxNoteDur: number, visibleStartSec: number): number {
  const cutoff = visibleStartSec - maxNoteDur
  let lo = 0
  let hi = notes.length

  while (lo < hi) {
    const mid = (lo + hi) >> 1

    if (notes[mid]!.startSec < cutoff) {
      lo = mid + 1
    } else {
      hi = mid
    }
  }

  return lo
}

export function pitchName(pitch: number): string {
  const octave = Math.floor(pitch / 12) - 1
  return `${NOTE_NAMES[((pitch % 12) + 12) % 12]}${octave}`
}

export function isBlackKey(pitch: number): boolean {
  const pc = ((pitch % 12) + 12) % 12
  return pc === 1 || pc === 3 || pc === 6 || pc === 8 || pc === 10
}

function decodePercentBinary(payload: string): Uint8Array {
  const out = new Uint8Array(Math.min(payload.length, MAX_MIDI_PREVIEW_BYTES))
  let length = 0
  for (let i = 0; i < payload.length; i += 1) {
    checkMidiSize(length + 1)
    const ch = payload.charCodeAt(i)

    if (ch === 0x25) {
      if (i + 2 >= payload.length) {
        throw new Error('Malformed percent-encoding in MIDI data URL')
      }

      const hex = payload.slice(i + 1, i + 3)

      if (!/^[0-9a-fA-F]{2}$/.test(hex)) {
        throw new Error('Malformed percent-encoding in MIDI data URL')
      }

      out[length++] = Number.parseInt(hex, 16)
      i += 2
    } else {
      out[length++] = ch & 0xff
    }
  }

  return out.subarray(0, length)
}

export function dataUrlToUint8Array(dataUrl: string): Uint8Array {
  const comma = dataUrl.indexOf(',')

  if (comma < 0 || !dataUrl.startsWith('data:')) {
    throw new Error('Invalid MIDI data URL')
  }

  const metadata = dataUrl.slice(5, comma).split(';').map(part => part.trim().toLowerCase())
  const payload = dataUrl.slice(comma + 1)

  if (metadata.includes('base64')) {
    const encoded = payload.replace(/[\t\n\f\r ]/g, '')
    const padding = encoded.endsWith('==') ? 2 : encoded.endsWith('=') ? 1 : 0
    checkMidiSize(Math.floor(((encoded.length - padding) * 3) / 4))
    const binary = atob(encoded)
    const bytes = new Uint8Array(binary.length)

    for (let i = 0; i < binary.length; i += 1) {
      bytes[i] = binary.charCodeAt(i)
    }

    return bytes
  }

  return decodePercentBinary(payload)
}

function readU16BE(data: Uint8Array, pos: number): number {
  return (data[pos]! << 8) | data[pos + 1]!
}

function readU32BE(data: Uint8Array, pos: number): number {
  return ((data[pos]! << 24) | (data[pos + 1]! << 16) | (data[pos + 2]! << 8) | data[pos + 3]!) >>> 0
}

function readTag(data: Uint8Array, pos: number): string {
  return String.fromCharCode(data[pos]!, data[pos + 1]!, data[pos + 2]!, data[pos + 3]!)
}

function readVlq(data: Uint8Array, pos: number, end: number): { next: number; value: number } {
  let value = 0
  let cur = pos

  for (let i = 0; i < 4; i += 1) {
    if (cur >= end) {
      throw new Error('Truncated variable-length quantity in MIDI track')
    }

    const byte = data[cur]!
    cur += 1
    value = (value << 7) | (byte & 0x7f)

    if ((byte & 0x80) === 0) {
      return { next: cur, value }
    }
  }

  throw new Error('Variable-length quantity exceeds 4-byte SMF limit')
}

function readChannelDataBytes(
  data: Uint8Array,
  pos: number,
  end: number,
  count: number
): { bytes: number[]; next: number } | null {
  const bytes: number[] = []
  let cur = pos

  while (bytes.length < count) {
    if (cur >= end) {
      return null
    }

    const b = data[cur]!
    cur += 1

    if (b >= 0xf8 && b <= 0xfe) {
      continue
    }
    if (b >= 0x80) {
      return null
    }

    bytes.push(b)
  }

  return { bytes, next: cur }
}

function decodeMetaText(payload: Uint8Array): string {
  // Only the track and instrument labels are displayed.
  const slice = payload.subarray(0, 1024)
  let raw: string

  try {
    raw = new TextDecoder('utf-8', { fatal: true }).decode(slice, { stream: slice.length < payload.length })
  } catch {
    let out = ''

    for (const byte of slice) {
      if (byte !== 0) {
        out += String.fromCharCode(byte)
      }
    }

    raw = out
  }

  let clean = ''

  for (let i = 0; i < raw.length; i += 1) {
    const code = raw.charCodeAt(i)
    clean += code < 0x20 || (code >= 0x7f && code <= 0x9f) ? ' ' : raw[i]!
  }

  const label = clean.replace(/\s+/g, ' ').trim()
  const chars = [...label]
  return chars.length > 200 || (chars.length > 0 && payload.length > slice.length) ? chars.slice(0, 199).join('') + '…' : label
}

// Parallel columns avoid an object per event on dense tempo maps.
class TimingChanges<T = number> {
  ticks: number[] = [0]
  values: T[]
  seconds = new Float64Array(0)

  constructor(initial: T) {
    this.values = [initial]
  }

  add(tick: number, value: T) {
    this.ticks.push(tick)
    this.values.push(value)
  }

  normalize() {
    // Format 1 can supply changes in several tracks. Stable ordering lets the last event at a tick win.
    if (this.ticks.some((tick, i) => i > 0 && tick < this.ticks[i - 1]!)) {
      const order = Uint32Array.from(this.ticks.keys()).sort((a, b) => this.ticks[a]! - this.ticks[b]!)
      this.ticks = Array.from(order, i => this.ticks[i]!)
      this.values = Array.from(order, i => this.values[i]!)
    }

    let count = 0
    for (let i = 0; i < this.ticks.length; i++) {
      if (this.ticks[i] === this.ticks[i + 1] || this.values[i] === this.values[count - 1]) {
        continue
      }
      this.ticks[count] = this.ticks[i]!
      this.values[count] = this.values[i]!
      count++
    }
    this.ticks.length = this.values.length = count
    this.seconds = new Float64Array(count)
  }

  resolve(tickToSec: (tick: number) => number) {
    this.normalize()
    for (let i = 0; i < this.ticks.length; i++) {
      this.seconds[i] = tickToSec(this.ticks[i]!)
    }
  }

  valueAt(sec: number): T {
    return this.values[lastChange(this.seconds, sec)]!
  }
}

function lastChange(times: ArrayLike<number>, position: number): number {
  let lo = 0
  let hi = times.length - 1
  while (lo < hi) {
    const mid = (lo + hi + 1) >> 1
    if (times[mid]! <= position) {
      lo = mid
    } else {
      hi = mid - 1
    }
  }
  return lo
}

function meterValue(numerator: number, power: number, thirtySeconds: number) {
  return (numerator << 16) | (power << 8) | thirtySeconds
}

function unpackMeter(value: number) {
  return { numerator: value >> 16, denominator: 1 << ((value >> 8) & 255), thirtySeconds: value & 255 }
}

function newPattern(ppqn: number | null) {
  return {
    tempos: new TimingChanges(500_000),
    meters: new TimingChanges(ppqn === null ? 0 : meterValue(4, 2, 8)),
    keys: new TimingChanges<string | null>(null),
    offset: 0
  }
}

function buildTickToSec(header: ReturnType<typeof readHeader>, changes: TimingChanges) {
  changes.normalize()
  const { ticks, seconds, values } = changes
  const { ppqn, smpteFps, smpteTpf } = header
  if (ppqn === null) {
    const tps = smpteFps! * smpteTpf!
    return (tick: number) => tick / tps
  }

  const unitsPerSec = ppqn * 1_000_000
  let elapsed = 0
  for (let i = 1; i < ticks.length; i++) {
    elapsed += (ticks[i]! - ticks[i - 1]!) * values[i - 1]!
    seconds[i] = elapsed / unitsPerSec
  }

  return (tick: number) => {
    const i = lastChange(ticks, tick)
    return seconds[i]! + (tick - ticks[i]!) * values[i]! / unitsPerSec
  }
}

function appendBarLines(
  lines: ParsedMidiBarLine[],
  ppqn: number | null,
  endTick: number,
  meters: TimingChanges,
  tickToSec: (tick: number) => number,
  offset: number
) {
  if (ppqn === null || endTick <= 0) {
    return
  }

  if (lines.at(-1)?.sec === offset) {
    lines.pop()
  }
  for (let i = 0; i < meters.ticks.length && lines.length < MAX_BAR_LINES; i++) {
    const start = meters.ticks[i]!
    const next = meters.ticks[i + 1] ?? Infinity
    const { numerator, denominator, thirtySeconds } = unpackMeter(meters.values[i]!)
    // Compute each boundary from the signature origin so fractional ticks never accumulate rounding error.
    const length = ppqn * 32 * numerator / (denominator * thirtySeconds)
    for (let n = 0; lines.length < MAX_BAR_LINES; n++) {
      const tick = start + n * length
      if (tick > endTick || tick >= next) {
        break
      }
      lines.push({ bar: lines.length + 1, sec: offset + tickToSec(tick), tick })
    }
  }
}

type ChannelPrograms = Map<number, Set<number>>

function rememberProgram(programs: ChannelPrograms, channel: number, program: number) {
  const values = programs.get(channel) ?? new Set<number>()
  values.add(program)
  programs.set(channel, values)
}

function trackInstrumentLabel(instrumentMeta: string, channels: number[], programs: ChannelPrograms): string {
  const parts: string[] = []

  if (instrumentMeta) {
    parts.push(instrumentMeta)
  }

  if (channels.includes(9)) {
    parts.push('Drums (Ch 10)')
  }

  let omitted = 0
  for (const [channel, values] of programs) {
    const shown = [...values].slice(0, 3)
    omitted += values.size - shown.length
    for (const program of shown) {
      const name = GM_INSTRUMENTS[program]!
      const label = channels.length > 1 ? `${name} (Ch ${channel + 1})` : name
      if (!parts.includes(label)) {
        parts.push(label)
      }
    }
  }
  if (omitted) {
    parts.push(`+${omitted} more`)
  }

  return parts.join(', ') || 'Piano / Default'
}

function popActive(queue: ActiveQueue): ActiveQueue['items'][number] | undefined {
  if (queue.head >= queue.items.length) {
    return undefined
  }

  const item = queue.items[queue.head]!
  queue.head += 1

  if (queue.head === queue.items.length) {
    queue.items.length = 0
    queue.head = 0
  } else if (queue.head > 64 && queue.head * 2 >= queue.items.length) {
    queue.items = queue.items.slice(queue.head)
    queue.head = 0
  }

  return item
}

function compareOnsets(a: ParsedMidiNote, b: ParsedMidiNote): number {
  return a.startTick - b.startTick || a.track - b.track || a.pitch - b.pitch
}

function comparePatternOnsets(a: ParsedMidiNote, b: ParsedMidiNote): number {
  return a.track - b.track || compareOnsets(a, b)
}

/** Once full, the max-heap keeps the latest retained onset at the root. */
function retainNote(
  notes: PendingNote[],
  note: PendingNote,
  compare: typeof compareOnsets
): void {
  if (notes.length < MAX_MIDI_PREVIEW_NOTES) {
    notes.push(note)
    return
  }

  if (compare(note, notes[0]!) >= 0) {
    return
  }

  let index = 0

  while (index * 2 + 1 < notes.length) {
    let child = index * 2 + 1

    if (child + 1 < notes.length && compare(notes[child + 1]!, notes[child]!) > 0) {
      child += 1
    }

    if (compare(note, notes[child]!) >= 0) {
      break
    }

    notes[index] = notes[child]!
    index = child
  }

  notes[index] = note
}

export function checkMidiSize(bytes: number) {
  if (bytes > MAX_MIDI_PREVIEW_BYTES) {
    throw new Error(`MIDI file is too large to preview (${(bytes / (1024 * 1024)).toFixed(1)} MB)`)
  }
}

export function hasMidiHeader(data: Uint8Array): boolean {
  return data.byteLength >= 4 && readTag(data, 0) === 'MThd'
}

function readHeader(data: Uint8Array) {
  checkMidiSize(data.byteLength)

  if (!hasMidiHeader(data)) {
    throw new Error('Not a valid Standard MIDI File (missing MThd header)')
  }

  if (data.byteLength < 14) {
    throw new Error('Truncated MThd header')
  }

  const headerLen = readU32BE(data, 4)

  if (headerLen < 6 || 8 + headerLen > data.byteLength) {
    throw new Error(`Invalid MThd header length (${headerLen})`)
  }

  const format = readU16BE(data, 8)
  const declaredTracks = readU16BE(data, 10)

  if (format > 2) {
    throw new Error(`Unsupported SMF format (${format})`)
  }

  const rawDiv = readU16BE(data, 12)
  let ppqn: number | null = null
  let smpteFps: number | null = null
  let smpteTpf: number | null = null

  if (rawDiv & 0x8000) {
    const rawFps = (rawDiv >> 8) & 0xff
    const signedFps = rawFps >= 128 ? rawFps - 256 : rawFps
    const fpsMag = -signedFps

    if (fpsMag !== 24 && fpsMag !== 25 && fpsMag !== 29 && fpsMag !== 30) {
      throw new Error(`Unsupported SMPTE frame rate (${fpsMag})`)
    }

    const tpf = rawDiv & 0xff

    if (tpf <= 0) {
      throw new Error('Invalid SMPTE ticks-per-frame (0)')
    }

    smpteFps = fpsMag === 29 ? 30_000 / 1001 : fpsMag
    smpteTpf = tpf
  } else {
    if (rawDiv <= 0) {
      throw new Error('Invalid PPQN division (0)')
    }

    ppqn = rawDiv
  }

  return { declaredTracks, format, headerLen, ppqn, smpteFps, smpteTpf }
}

/** Resolve simultaneous events in SMF byte order, including changes in another track. */
function changeIndex(changes: ChannelChange[], tick: number, offset: number): number {
  let lo = 0
  let hi = changes.length

  while (lo < hi) {
    const mid = (lo + hi) >> 1
    const event = changes[mid]!

    if (precedes(event, tick, offset)) {
      lo = mid + 1
    } else {
      hi = mid
    }
  }

  return lo - 1
}

function channelChanges(name: string, warnings: string[], limit = MAX_META_EVENTS) {
  const channels = new Map<number, ChannelChange[]>()
  const pedal = name === 'Sustain pedal' || name === 'Sostenuto pedal'
  const cutoffs = new Map<number, ChannelChange>()
  let count = 0

  function cap() {
    const warning = `${name} limit (${pedal ? MAX_META_EVENTS : limit}) reached`
    if (!warnings.includes(warning)) {
      warnings.push(warning)
    }
  }

  return {
    add(key: number, tick: number, offset: number, value = 0) {
      if (++count > limit) {
        if (count === limit + 1) {
          cap()
        }
        if (pedal && channels.has(key) && tick < (cutoffs.get(key)?.tick ?? Infinity)) {
          cutoffs.set(key, { tick, offset, value: 0 })
        }
        return
      }
      const events = channels.get(key) ?? []
      events.push({ tick, offset, value })
      channels.set(key, events)
    },
    sorted() {
      for (const [key, events] of channels) {
        events.sort((a, b) => a.tick - b.tick || a.offset - b.offset)
        if (pedal) {
          // A later track can insert a release between two identical pedal samples.
          const cutoff = cutoffs.get(key)
          const changes = events.filter((event, i) =>
            (!cutoff || event.tick < cutoff.tick) && (!i || event.value !== events[i - 1]!.value)
          )
          if (cutoff) {
            changes.push(cutoff)
          }
          if (changes.length > MAX_META_EVENTS) {
            cap()
            changes.length = MAX_META_EVENTS + 1
            changes[MAX_META_EVENTS]!.value = 0
          }
          channels.set(key, changes)
        }
      }
      return channels
    }
  }
}

function nextChange(events: ChannelChange[] | undefined, note: PendingNote) {
  return events?.[changeIndex(events, note.startTick, note.offset) + 1]
}

function precedes(a: ChannelChange, tick: number, offset: number) {
  return a.tick < tick || (a.tick === tick && a.offset < offset)
}

// A stop before a retrigger frees the next key-up for the new attack.
function pairStoppedKey(notes: PendingNote[], stops: ChannelChange[]) {
  const offs = notes.filter(note => !note.unclosed).map(note => ({ tick: note.endTick, offset: note.offOffset }))
  let release = 0
  let following = 0
  for (const note of notes) {
    while (release < offs.length && offs[release]!.offset < note.offset) {
      release++
    }
    const stop = nextChange(stops, note)
    if (stop) {
      while (following < notes.length && !precedes(stop, notes[following]!.startTick, notes[following]!.offset)) {
        following++
      }
      const next = notes[following]
      const off = offs[release]
      if (next && (!off || off.offset > next.offset)) {
        note.endTick = stop.tick
        note.offOffset = stop.offset
        note.unclosed = false
        continue
      }
    }
    const off = offs[release]
    if (off) {
      note.endTick = off.tick
      note.offOffset = off.offset
      note.unclosed = false
      release++
    }
  }
}

function matchRetriggers(notes: PendingNote[], stops: Map<number, ChannelChange[]>) {
  if (!stops.size) {
    return
  }
  const keys = new Map<number, PendingNote[]>()
  for (const note of notes) {
    if (stops.has(note.destination)) {
      const key = ((note.track * 2048 + note.destination) << 7) | note.pitch
      const group = keys.get(key) ?? []
      group.push(note)
      keys.set(key, group)
    }
  }
  for (const group of keys.values()) {
    if (group.length > 1) {
      pairStoppedKey(group, stops.get(group[0]!.destination)!)
    }
  }
}

function matchReleases(notes: PendingNote[], releases: Map<number, ChannelChange[]>) {
  for (const events of releases.values()) {
    events.reverse()
  }
  for (const note of notes) {
    if (!note.unclosed) {
      continue
    }
    const events = releases.get((note.destination << 7) | note.pitch)
    while (events?.length) {
      const release = events.pop()!
      if (release.tick > note.startTick || (release.tick === note.startTick && release.offset > note.offset)) {
        note.endTick = release.tick
        note.offOffset = release.offset
        break
      }
    }
  }
}

function pedalRelease(
  note: PendingNote,
  offset: number,
  end: number,
  sustain?: ChannelChange[],
  sostenuto?: ChannelChange[]
) {
  const tick = note.channelReleaseTick ?? note.endTick
  let release: ChannelChange | undefined
  if (sostenuto) {
    const i = changeIndex(sostenuto, tick, offset)
    const down = sostenuto[i]
    if (down?.value && !precedes(down, note.startTick, note.offset)) {
      release = sostenuto[i + 1]
      if (!release) {
        return end
      }
    }
  }
  if (sustain) {
    const i = changeIndex(sustain, release?.tick ?? tick, release?.offset ?? offset)
    if (sustain[i]?.value) {
      return sustain[i + 1]?.tick ?? end
    }
  }
  return release?.tick
}

function readTracks(data: Uint8Array, header: ReturnType<typeof readHeader>) {
  const { declaredTracks, format, headerLen } = header
  const patterns: ReturnType<typeof newPattern>[] = []
  const notes: PendingNote[] = []
  const warnings: string[] = []
  const performance = new PerformanceMap(warnings)
  const changes = channelChanges('Program change', warnings)
  const sustain = channelChanges('Sustain pedal', warnings, 32_768)
  const sostenuto = channelChanges('Sostenuto pedal', warnings, 32_768)
  const releases = channelChanges('Cross-track release', warnings, MAX_MIDI_PREVIEW_NOTES)
  const allOff = channelChanges('All notes off', warnings)
  const silence = channelChanges('All sound off', warnings)
  const channelKey = (track: number, destination: number) => format === 2 ? track * 2048 + destination : destination
  const compare = format === 2 ? comparePatternOnsets : compareOnsets
  const perTrackEndTick: number[] = []
  const tracks: ParsedMidiTrack[] = []
  const perTrackPrograms: ChannelPrograms[] = []
  let totalNotes = 0
  let maxTick = 0

  let keySigCount = 0
  let activeCapped = false

  function readTrack(chunkStart: number, chunkEnd: number) {
    const trackIndex = tracks.length
    let name = ''
    let instrumentMeta = ''
    const channelSet = new Set<number>()
    const programs: ChannelPrograms = new Map()
    let noteCount = 0
    let minPitch: number | null = null
    let maxPitch: number | null = null
    const active = new Map<number, ActiveQueue>()
    const lastStop = new Map<number, ChannelChange>()
    let activeTotal = 0

    const pattern = patterns[format === 2 ? trackIndex : 0] ??= newPattern(header.ppqn)

    let tick = 0
    let port = 0
    let inSysEx = false
    let runningStatus = 0
    let beforeMeta = 0
    let ended = false
    const reported = new Set<string>()
    function warnOnce(reason: string) {
      if (!reported.has(reason)) {
        reported.add(reason)
        warnings.push(`Track ${trackIndex} ${reason}`)
      }
    }
    let tpos = chunkStart

    function recordNote(
      destination: number,
      pitch: number,
      opened: ActiveQueue['items'][number],
      end?: ChannelChange | 'unclosed'
    ) {
      const stop = end === 'unclosed' ? undefined : end
      totalNotes += 1
      noteCount += 1
      minPitch = minPitch === null ? pitch : Math.min(minPitch, pitch)
      maxPitch = maxPitch === null ? pitch : Math.max(maxPitch, pitch)

      if (totalNotes === MAX_MIDI_PREVIEW_NOTES + 1) {
        warnings.push(`Preview notes capped at ${MAX_MIDI_PREVIEW_NOTES.toLocaleString()} earliest notes`)
        notes.sort((a, b) => compare(b, a))
      }

      retainNote(notes, {
        ...opened, channel: destination % 16, destination, endSec: 0, endTick: stop?.tick ?? tick, offOffset: stop?.offset ?? tpos,
        pitch, program: 0, startSec: 0, track: trackIndex, unclosed: end === 'unclosed' || (format === 1 && stop !== undefined)
      }, compare)
    }

    function readMeta(metaType: number, payload: Uint8Array) {
      if (metaType >= 128) {
        warnOnce('invalid meta type')
      } else if (metaType === 0x21 && payload.length && payload[0]! < 128) {
        port = payload[0]!
      } else if (metaType === 0x03 && !name) {
        name = decodeMetaText(payload)
      } else if (metaType === 0x04 && !instrumentMeta) {
        instrumentMeta = decodeMetaText(payload)
      } else if (metaType === 0x51) {
        const us = (payload[0]! << 16) | (payload[1]! << 8) | payload[2]!
        if (payload.length < 3 || !us) {
          warnOnce('invalid tempo')
        } else if (header.ppqn !== null) {
          pattern.tempos.add(tick, us)
        }
      } else if (metaType === 0x58) {
        if (payload.length < 4 || !payload[0] || payload[1]! > 8 || !payload[3]) {
          warnOnce('invalid time signature')
        } else {
          pattern.meters.add(tick, meterValue(payload[0], payload[1]!, payload[3]))
        }
      } else if (metaType === 0x59) {
        readKeySignature(payload)
      }
    }

    function readKeySignature(payload: Uint8Array) {
      const sf = payload[0]! >= 128 ? payload[0]! - 256 : payload[0]!
      if (payload.length < 2 || Math.abs(sf) > 7 || payload[1]! > 1) {
        warnOnce('invalid key signature')
      } else if (++keySigCount <= MAX_META_EVENTS) {
        pattern.keys.add(tick, (payload[1] === 1 ? MINOR_KEYS : MAJOR_KEYS)[sf]!)
      } else if (keySigCount === MAX_META_EVENTS + 1) {
        warnings.push(`Key-signature event limit (${MAX_META_EVENTS}) reached`)
      }
    }

    function noteOn(key: number, velocity: number) {
      const queue = active.get(key) ?? { head: 0, items: [] }
      const stop = lastStop.get(key >> 7)
      if (stop) {
        while (queue.head < queue.items.length && queue.items[queue.head]!.offset < stop.offset) {
          recordNote(key >> 7, key & 127, popActive(queue)!, stop)
          activeTotal--
        }
      }
      if (queue.items.length - queue.head >= MAX_ACTIVE_PER_KEY) {
        recordNote(key >> 7, key & 127, popActive(queue)!)
        if (!activeCapped) {
          activeCapped = true
          warnings.push(`Overlapping active notes capped at ${MAX_ACTIVE_PER_KEY} per pitch`)
        }
      } else if (activeTotal >= MAX_ACTIVE_TOTAL) {
        if (!activeCapped) {
          activeCapped = true
          warnings.push(`Simultaneous active notes capped at ${MAX_ACTIVE_TOTAL}`)
        }
        return
      } else {
        activeTotal++
      }
      queue.items.push({ offset: tpos, startTick: tick, velocity })
      active.set(key, queue)
    }

    function noteOff(destination: number, pitch: number) {
      const key = (destination << 7) | pitch
      const queue = active.get(key)
      if (queue) {
        const opened = popActive(queue)!
        activeTotal--
        if (!queue.items.length) {
          active.delete(key)
        }
        recordNote(destination, pitch, opened)
      } else if (format === 1) {
        releases.add(key, tick, tpos)
      }
    }

    function controller(key: number, destination: number, number: number, value: number) {
      if (destination % 16 !== 9) {
        if (number === 64 || number === 121) {
          sustain.add(key, tick, tpos, number === 64 && value >= 64 ? 1 : 0)
        }
        if (number === 66 || number === 121) {
          sostenuto.add(key, tick, tpos, number === 66 && value >= 64 ? 1 : 0)
        }
      }
      if (number === 120 || number >= 123) {
        lastStop.set(destination, { tick, offset: tpos, value: number })
        allOff.add(key, tick, tpos, number)
        if (number === 120) {
          silence.add(key, tick, tpos)
        }
      }
    }

    function channelEvent(msgType: number, channel: number, d1: number, d2: number) {
      channelSet.add(channel)
      const destination = port * 16 + channel
      const key = channelKey(trackIndex, destination)
      if (msgType === 0x90 && d2 > 0) {
        noteOn((destination << 7) | d1, d2)
      } else if (msgType === 0x80 || msgType === 0x90) {
        noteOff(destination, d1)
      } else if (msgType === 0xc0 && channel !== 9) {
        changes.add(key, tick, tpos, d1)
        rememberProgram(programs, channel, d1)
      } else if (msgType === 0xb0 || msgType === 0xe0) {
        if (msgType === 0xb0) {
          controller(key, destination, d1, d2)
        }
        performance.record(format === 2 ? trackIndex : 0, tick, destination, msgType, d1, d2)
      }
    }

    function readStatus(): number {
      const byte = data[tpos]!
      if (byte < 0x80) {
        if (beforeMeta) {
          warnOnce('recovered invalid running status after meta event')
          runningStatus = beforeMeta
          beforeMeta = 0
        }
        return runningStatus
      }

      tpos += 1
      if (byte === 0xff) {
        beforeMeta = runningStatus || beforeMeta
        runningStatus = 0
      } else if (byte < 0xf8) {
        runningStatus = byte < 0xf0 ? byte : 0
        beforeMeta = 0
      }
      return byte
    }

    function skipSystem(status: number): boolean {
      if (status === 0xf0 || status === 0xf7) {
        try {
          const vlq = readVlq(data, tpos, chunkEnd)
          if (vlq.next + vlq.value > chunkEnd) {
            warnOnce('truncated SysEx')
            return false
          }
          tpos = vlq.next + vlq.value
          if (status === 0xf0 || inSysEx) {
            inSysEx = vlq.value === 0 || data[tpos - 1] !== 0xf7
          }
        } catch {
          warnings.push(`Track ${trackIndex} truncated SysEx`)
          return false
        }

        return true
      }

      if (status < 0xf8) {
        const skip = status === 0xf2 ? 2 : status === 0xf1 || status === 0xf3 ? 1 : 0
        if (tpos + skip > chunkEnd) {
          warnOnce('truncated system event')
          return false
        }
        tpos += skip
      }

      return true
    }

    function metaEvent(delta: number) {
      if (tpos >= chunkEnd) {
        warnOnce('missing meta event type')
        return false
      }
      const metaType = data[tpos++]!
      let length
      try {
        length = readVlq(data, tpos, chunkEnd)
      } catch {
        warnOnce('truncated meta event')
        return false
      }
      const end = length.next + length.value
      if (end > chunkEnd) {
        warnOnce('truncated meta event')
        return false
      }
      tick += delta
      tpos = end
      if (metaType === 0x2f) {
        ended = true
        if (end !== chunkEnd) {
          warnOnce('data after End of Track ignored')
        }
        return false
      }
      readMeta(metaType, data.subarray(length.next, end))
      return true
    }

    function readEvent(delta: number) {
      if (tpos >= chunkEnd) {
        warnOnce('missing event after delta')
        return false
      }
      const status = readStatus()
      if (!status) {
        warnOnce('missing running status')
        return false
      }
      if (status === 0xff) {
        return metaEvent(delta)
      }
      if (inSysEx && status !== 0xf7) {
        warnOnce('unterminated SysEx')
        inSysEx = false
      }
      if (status >= 0xf0) {
        if (!skipSystem(status)) {
          return false
        }
        tick += delta
        return true
      }

      const msgType = status & 0xf0
      const event = readChannelDataBytes(data, tpos, chunkEnd, CHANNEL_DATA_LEN[msgType]!)
      if (!event) {
        warnOnce('invalid or truncated channel event')
        return false
      }
      tpos = event.next
      tick += delta
      channelEvent(msgType, status & 0x0f, event.bytes[0]!, event.bytes[1] ?? 0)
      return true
    }

    while (tpos < chunkEnd) {
      let delta
      try {
        delta = readVlq(data, tpos, chunkEnd)
      } catch {
        warnOnce('ended mid-VLQ')
        break
      }
      tpos = delta.next
      if (!readEvent(delta.value)) {
        break
      }
    }

    if (inSysEx) {
      warnOnce('unterminated SysEx')
    }
    if (!ended) {
      warnOnce('missing End of Track')
    }
    for (const [key, queue] of active.entries()) {
      const destination = key >> 7
      const pitch = key & 0x7f

      for (let i = queue.head; i < queue.items.length; i += 1) {
        recordNote(destination, pitch, queue.items[i]!, 'unclosed')
      }
    }

    const channels = [...channelSet].sort((a, b) => a - b)
    tracks.push({
      channels,
      index: trackIndex,
      instrument: instrumentMeta,
      maxPitch,
      minPitch,
      name: name || `Track ${trackIndex + 1}`,
      noteCount
    })
    perTrackPrograms.push(programs)
    perTrackEndTick.push(tick)
    maxTick = Math.max(maxTick, tick)
  }

  let pos = 8 + headerLen

  while (pos + 8 <= data.byteLength) {
    const tag = readTag(data, pos)
    const len = readU32BE(data, pos + 4)
    const chunkStart = pos + 8
    const chunkEnd = Math.min(chunkStart + len, data.byteLength)

    if (chunkStart + len > data.byteLength) {
      warnings.push(`Truncated ${tag} chunk clamped to EOF`)
    }

    pos = chunkEnd

    if (tag !== 'MTrk') {
      continue
    }

    if (tracks.length >= MAX_MIDI_TRACKS) {
      warnings.push(`Track limit (${MAX_MIDI_TRACKS}) reached`)
      break
    }

    readTrack(chunkStart, chunkEnd)
  }

  if (pos < data.byteLength && data.byteLength - pos < 8) {
    warnings.push('Truncated chunk header at EOF')
  }
  if (tracks.length === 0) {
    throw new Error('MIDI file contains no MTrk track chunks')
  }

  if (format === 0 && tracks.length > 1) {
    warnings.push(`SMF format 0 contains ${tracks.length} MTrk chunks`)
  } else if (declaredTracks !== tracks.length && tracks.length < MAX_MIDI_TRACKS) {
    warnings.push(`Header declared ${declaredTracks} track(s) but found ${tracks.length}`)
  }

  const programEvents = changes.sorted()
  const pedalEvents = sustain.sorted()
  const sostenutoEvents = sostenuto.sorted()
  const allOffEvents = allOff.sorted()
  const silenceEvents = silence.sorted()

  notes.sort(compare)
  if (format === 1) {
    matchRetriggers(notes, allOffEvents)
  }
  matchReleases(notes, releases.sorted())
  function resolveNote(note: PendingNote) {
    const key = channelKey(note.track, note.destination)
    const off = nextChange(allOffEvents.get(key), note)
    let releaseOffset = note.offOffset
    if (off && off.value !== 120 && precedes(off, note.endTick, note.offOffset)) {
      note.channelReleaseTick = off.tick
      releaseOffset = off.offset
    }
    note.soundOffTick = nextChange(silenceEvents.get(key), note)?.tick
    const events = programEvents.get(key)
    if (events) {
      note.program = events[changeIndex(events, note.startTick, note.offset)]?.value ?? 0
      rememberProgram(perTrackPrograms[note.track]!, note.channel, note.program)
    }
    const end = format === 2 ? perTrackEndTick[note.track]! : maxTick
    note.sustainEndTick = pedalRelease(note, releaseOffset, end, pedalEvents.get(key), sostenutoEvents.get(key))
  }

  notes.forEach(resolveNote)
  for (const track of tracks) {
    const programs = perTrackPrograms[track.index]!
    track.instrument = trackInstrumentLabel(track.instrument, track.channels, programs)
  }

  return {
    maxTick, notes, patterns, performance, perTrackEndTick, totalNotes, tracks, warnings
  }
}

function timeNote(note: PendingNote, tickToSec: (tick: number) => number, offset: number) {
  note.startSec = offset + tickToSec(note.startTick)
  note.endSec = offset + tickToSec(note.endTick)
  if (note.channelReleaseTick !== undefined) {
    note.channelReleaseSec = offset + tickToSec(note.channelReleaseTick)
  }
  if (note.soundOffTick !== undefined) {
    note.soundOffSec = offset + tickToSec(note.soundOffTick)
  }
  if (note.sustainEndTick !== undefined) {
    note.sustainEndSec = offset + tickToSec(note.sustainEndTick)
  }
}

function applyTiming(header: ReturnType<typeof readHeader>, parsed: ReturnType<typeof readTracks>) {
  const { patterns, notes, perTrackEndTick, maxTick } = parsed
  const tempos: ParsedMidiTempo[] = []
  const barLines: ParsedMidiBarLine[] = []
  let durationSec = 0
  let nextNote = 0

  for (const [index, pattern] of patterns.entries()) {
    const offset = durationSec
    pattern.offset = offset
    const tickToSec = buildTickToSec(header, pattern.tempos)
    const endTick = header.format === 2 ? perTrackEndTick[index]! : maxTick
    durationSec += tickToSec(endTick)
    const { tempos: rates, meters } = pattern
    if (header.ppqn !== null) {
      for (let i = 0; i < rates.ticks.length && tempos.length < MAX_META_EVENTS; i++) {
        const usPerQuarter = rates.values[i]!
        tempos.push({ bpm: 60_000_000 / usPerQuarter, usPerQuarter, tick: rates.ticks[i]!, sec: offset + rates.seconds[i]! })
      }
    }

    meters.resolve(tickToSec)
    pattern.keys.resolve(tickToSec)
    appendBarLines(barLines, header.ppqn, endTick, meters, tickToSec, offset)
    const lanes = parsed.performance.resolve(index, tickToSec, offset)
    while (nextNote < notes.length && (header.format !== 2 || notes[nextNote]!.track === index)) {
      const note = notes[nextNote++]!
      note.controls = lanes.get(note.destination)
      timeNote(note, tickToSec, offset)
    }
  }

  const offsets = patterns.map(pattern => pattern.offset)
  function timingAt(sec: number) {
    const pattern = patterns[lastChange(offsets, sec)]!
    const position = sec - pattern.offset
    const meter = pattern.meters.valueAt(position)
    const bpm = header.ppqn === null ? null : 60_000_000 / pattern.tempos.valueAt(position)
    return { bpm, key: pattern.keys.valueAt(position), meter: meter ? unpackMeter(meter) : null }
  }

  if (parsed.totalNotes > notes.length) {
    durationSec = notes.reduce((end, note) => Math.max(end, soundingEnd(note)), 0)
  }
  return { barLines, durationSec, tempos, timingAt }
}

export function parseMidiBytes(data: Uint8Array): ParsedMidiFile {
  const header = readHeader(data)
  const { format, ppqn, smpteFps, smpteTpf } = header
  const parsed = readTracks(data, header)
  const { maxTick, notes, totalNotes, tracks, warnings } = parsed
  const { barLines, durationSec, tempos, timingAt } = applyTiming(header, parsed)
  let globalMin = 60
  let globalMax = 72

  if (notes.length > 0) {
    globalMin = 127
    globalMax = 0

    for (const n of notes) {
      if (n.pitch < globalMin) {
        globalMin = n.pitch
      }

      if (n.pitch > globalMax) {
        globalMax = n.pitch
      }
    }
  }

  return {
    barLines,
    durationSec,
    format,
    maxPitch: globalMax,
    maxTick,
    minPitch: globalMin,
    notes,
    ppqn,
    smpteFps,
    smpteTpf,
    tempos,
    timingAt,
    totalNotes,
    tracks,
    warnings
  }
}
