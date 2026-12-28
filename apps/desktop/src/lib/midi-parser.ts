import { bytesFromBase64 } from './live-pcm'

/** Standard MIDI files store timed events, not samples that <audio> can decode. */
export interface ParsedMidiNote {
  startSec: number
  endSec: number
  pitch: number
  velocity: number
}

export interface ParsedMidiFile {
  durationSec: number
  notes: ParsedMidiNote[]
}

type MidiEvent = { tick: number } & ({ tempo: number } | { key: number; velocity: number } | { end: true })

export const MAX_MIDI_PREVIEW_BYTES = 16 * 1024 * 1024

function requireMidi(valid: boolean) {
  if (!valid) {
    throw new Error('Invalid or oversized MIDI file')
  }
}

export function dataUrlToUint8Array(url: string) {
  const comma = url.indexOf(',')
  requireMidi(url.startsWith('data:') && comma > 0 && url.slice(0, comma).endsWith(';base64'))
  requireMidi(url.length - comma - 1 <= 4 * Math.ceil(MAX_MIDI_PREVIEW_BYTES / 3))
  return bytesFromBase64(url.slice(comma + 1))
}

export function parseMidiBytes(data: Uint8Array): ParsedMidiFile {
  requireMidi(data.length <= MAX_MIDI_PREVIEW_BYTES)
  const view = new DataView(data.buffer, data.byteOffset, data.byteLength)
  const headerLength = view.getUint32(4)
  const format = view.getUint16(8)
  const tracks = view.getUint16(10)
  const division = view.getUint16(12)
  requireMidi(view.getUint32(0) === 0x4d546864 && headerLength >= 6 && format <= 2)
  requireMidi(tracks > 0 && tracks <= 256 && division > 0)

  const fps = -view.getInt8(12)
  const frames = fps === 29 ? 30000 / 1001 : fps
  const ticksPerFrame = division & 255
  const smpte = fps > 0
  requireMidi(!smpte || ([24, 25, 29, 30].includes(fps) && ticksPerFrame > 0))

  let pos = 8 + headerLength
  let end = pos
  let budget = 250_000
  const events: MidiEvent[] = []
  const notes: ParsedMidiNote[] = []
  let durationSec = 0

  function byte() {
    requireMidi(pos < end)
    return data[pos++]
  }

  function variableLength() {
    let n = 0
    for (let i = 0; i < 4; i++) {
      const b = byte()
      n = n * 128 + (b & 127)
      if (b < 128) {
        return n
      }
    }
    throw new Error('Invalid MIDI delta or length')
  }

  function readTrack() {
    requireMidi(view.getUint32(pos) === 0x4d54726b)
    end = pos + 8 + view.getUint32(pos + 4)
    requireMidi(end <= data.length)
    pos += 8
    let tick = 0
    let status = 0
    while (pos < end) {
      requireMidi(--budget >= 0)
      tick += variableLength()
      if (data[pos] >= 128) {
        status = byte()
      }
      requireMidi(status >= 128)
      if (status >= 240) {
        requireMidi(status === 255 || status === 240 || status === 247)
        const type = status === 255 ? byte() : -1
        const size = variableLength()
        requireMidi(pos + size <= end)
        if (type === 0x51 && size === 3) {
          const tempo = data[pos] * 65536 + view.getUint16(pos + 1)
          requireMidi(tempo > 0)
          events.push({ tick, tempo })
        }
        pos += size
        status = 0
        if (type === 0x2f) {
          pos = end
        }
        continue
      }
      const kind = status >> 4
      const pitch = byte()
      const velocity = kind === 12 || kind === 13 ? 0 : byte()
      requireMidi(pitch < 128 && velocity < 128)
      if (kind === 8 || kind === 9) {
        events.push({ tick, key: (status & 15) * 128 + pitch, velocity: kind === 8 ? 0 : velocity })
      }
    }
    events.push({ tick, end: true })
  }

  // Format 1 shares one tempo map. Format 2 plays independent patterns in sequence.
  for (let track = 0; track < tracks; track++) {
    readTrack()
    if (format !== 2 && track + 1 < tracks) {
      continue
    }
    const active = new Map<number, ParsedMidiNote>()
    let previous = 0
    let tempo = 500_000
    for (const event of events.sort((a, b) => a.tick - b.tick)) {
      const { tick } = event
      const secondsPerTick = smpte ? 1 / (frames * ticksPerFrame) : tempo / (division * 1e6)
      durationSec += (tick - previous) * secondsPerTick
      previous = tick
      if ('tempo' in event) {
        tempo = event.tempo
      } else if ('key' in event) {
        const { key, velocity } = event
        const last = active.get(key)
        if (last) {
          last.endSec = durationSec
          active.delete(key)
        }
        if (velocity) {
          const note = { pitch: key % 128, velocity, startSec: durationSec, endSec: durationSec }
          active.set(key, note)
          notes.push(note)
        }
      }
    }
    for (const note of active.values()) {
      note.endSec = durationSec
    }
    events.length = 0
  }
  return { durationSec, notes }
}
