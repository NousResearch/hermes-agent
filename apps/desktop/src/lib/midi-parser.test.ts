import { describe, expect, it } from 'vitest'

import smfCases from '../../../../tests/fixtures/midi-smf.json'

import { dataUrlToUint8Array } from './midi-data'
import { firstNoteIndexAfter, isBlackKey, maxNoteDuration, parseMidiBytes, pitchName, soundingEnd } from './midi-parser'

function vlq(n: number): number[] {
  const bytes: number[] = [n & 0x7f]
  let rem = n >> 7

  while (rem > 0) {
    bytes.push((rem & 0x7f) | 0x80)
    rem >>= 7
  }

  return bytes.reverse()
}

function u32be(n: number): number[] {
  return [(n >>> 24) & 0xff, (n >>> 16) & 0xff, (n >>> 8) & 0xff, n & 0xff]
}

function u16be(n: number): number[] {
  return [(n >>> 8) & 0xff, n & 0xff]
}

function ascii(str: string): number[] {
  return [...str].map(c => c.charCodeAt(0))
}

function meta(delta: number, type: number, payload: number[]): number[] {
  return [...vlq(delta), 0xff, type, ...vlq(payload.length), ...payload]
}

function chunk(tag: string, payload: number[]): number[] {
  return [...ascii(tag), ...u32be(payload.length), ...payload]
}

function buildSmf(tracks: number[][], format = 1, division = 480): Uint8Array {
  const header = chunk('MThd', [...u16be(format), ...u16be(tracks.length), ...u16be(division)])
  const body = tracks.flatMap(t => chunk('MTrk', t))
  return new Uint8Array([...header, ...body])
}

describe('midi-parser', () => {
  it.each(smfCases)('matches the shared SMF fixture: $name', fixture => {
    const tracks = fixture.tracks.map(parts =>
      parts.flatMap(({ hex, repeat = 1 }: { hex: string; repeat?: number }) =>
        [...Buffer.from(hex.replaceAll(' ', '').repeat(repeat), 'hex')]
      )
    )
    const midi = parseMidiBytes(buildSmf(tracks, fixture.format, fixture.division))

    if (fixture.duration !== undefined) {
      expect(midi.durationSec).toBeCloseTo(fixture.duration, 8)
    }
    expect(midi.notes).toHaveLength(fixture.notes.length)
    fixture.notes.forEach((expected, index) => {
      const note = midi.notes[index]!
      expect(note.startSec).toBeCloseTo(expected.start, 8)
      expect(note.endSec).toBeCloseTo(expected.end, 8)
      if ('bar' in expected) {
        expect(midi.barLines.findLast(line => line.tick <= note.startTick)?.bar).toBe(expected.bar)
      }
    })
    if (fixture.key) {
      expect(midi.timingAt(0).key).toBe(fixture.key)
    }
    if (fixture.instrument) {
      expect(midi.tracks[0]?.instrument).toContain(fixture.instrument)
    }
    if (fixture.warning) {
      expect(midi.warnings.join(' ')).toContain(fixture.warning)
    } else {
      expect(midi.warnings).toEqual([])
    }
  })

  it('shares only unmatched releases on the same port across simultaneous tracks', () => {
    const on = [0, 0x90, 60, 80]
    const off = [120, 0x80, 60, 0]
    const end = meta(480, 0x2f, [])
    const held = [...on, ...end]
    const release = [...off, ...end]
    const other = [...meta(0, 33, [1]), 0, 0xb0, 7, 0, 0, 0xc0, 40, ...release]
    const separate = parseMidiBytes(buildSmf([held, other]))
    expect(separate.notes[0]).toMatchObject({ endTick: 480, program: 0 })
    expect(separate.notes[0]?.controls).toBeUndefined()
    expect(parseMidiBytes(buildSmf([release, held])).notes[0]).toMatchObject({ track: 1, endTick: 120 })
    expect(parseMidiBytes(buildSmf([held, [...on, ...release]])).notes.map(n => n.endTick)).toEqual([480, 120])
    expect(parseMidiBytes(buildSmf([held, release], 2)).notes[0]?.endTick).toBe(480)
  })

  it('warns on a partial trailing chunk and keeps Unicode labels intact', () => {
    const bytes = buildSmf([[...meta(0, 3, [...new TextEncoder().encode('🚀'.repeat(260))]), ...meta(480, 47, [])]])
    const midi = parseMidiBytes(new Uint8Array([...bytes, ...ascii('MTrk'), 0, 0]))
    expect(midi.warnings.join(' ')).toContain('chunk header')
    expect(midi.tracks[0]?.name).toBe('🚀'.repeat(199) + '…')
    expect(midi.durationSec).toBe(0.5)
  })

  it('keeps the oldest active keys at the simultaneous-note limit', () => {
    const keys: number[] = []
    for (let pitch = 0; pitch < 82; pitch++) {
      for (let i = 0; i < 100; i++) {
        keys.push(0, 0x90, pitch, 80)
      }
    }
    const midi = parseMidiBytes(buildSmf([[...keys, 1, 0x90, 0, 99, ...meta(120, 47, [])]]))
    expect(midi.notes).toHaveLength(8192)
    expect(midi.notes.some(n => n.startTick > 0)).toBe(false)
    expect(midi.warnings[0]).toContain('Simultaneous')
  })

  it('captures only keys down at the first sostenuto press, in event order', () => {
    const track = [
      0, 0x90, 60, 90, 0, 0xb0, 66, 64, 0, 0x90, 64, 90, 0, 0xb0, 66, 127,
      120, 0x80, 60, 0, 0, 64, 0, ...vlq(360), 0xb0, 66, 63, ...meta(480, 47, [])
    ]
    const { notes } = parseMidiBytes(buildSmf([track], 0))
    expect(notes.map(n => n.endSec)).toEqual([0.125, 0.125])
    expect(notes.map(soundingEnd)).toEqual([0.5, 0.125])
  })

  it('isolates sostenuto across ports, channels, percussion and independent patterns', () => {
    const keys = [
      0, 0x90, 60, 90, 0, 0x91, 61, 90, 0, 0x99, 62, 90,
      120, 0x80, 60, 0, 0, 0x81, 61, 0, 0, 0x89, 62, 0, ...meta(360, 47, [])
    ]
    const pedal = [60, 0xb0, 66, 127, 0, 0xb9, 66, 127, ...meta(420, 47, [])]
    expect(parseMidiBytes(buildSmf([keys, pedal])).notes.map(soundingEnd)).toEqual([0.5, 0.125, 0.125])
    const remote = [...meta(0, 33, [1]), ...pedal]
    expect(parseMidiBytes(buildSmf([keys, remote])).notes[0]?.sustainEndSec).toBeUndefined()
    expect(parseMidiBytes(buildSmf([keys, pedal], 2)).notes[0]?.sustainEndSec).toBeUndefined()
  })

  it.each([[64, 66], [66, 64]])('holds until both pedals lift when CC%i lifts first', (first, second) => {
    const track = [
      0, 0x90, 60, 90, 60, 0xb0, 64, 127, 0, 66, 127, 60, 0x80, 60, 0,
      120, 0xb0, first, 0, ...vlq(240), second, 0, ...meta(480, 47, [])
    ]
    expect(parseMidiBytes(buildSmf([track])).notes[0]?.sustainEndSec).toBe(0.5)
  })

  it.each([120, 121, 123])('applies CC%i to a sostenuto-held key', command => {
    const track = [
      0, 0x90, 60, 90, 60, 0xb0, 66, 127, 60, 0x80, 60, 0,
      120, 0xb0, command, 0, ...vlq(240), 66, 0, ...meta(480, 47, [])
    ]
    expect(soundingEnd(parseMidiBytes(buildSmf([track])).notes[0]!)).toBe(command === 123 ? 0.5 : 0.25)
  })

  it('merges pedal changes in time order before dropping redundant values', () => {
    const pedal = [0, 0xb0, 64, 127, ...vlq(480), 0xb0, 64, 127]
    for (let i = 0; i < 4094; i++) {
      pedal.push(0, 0xb1, 64, 127)
    }
    const file = parseMidiBytes(buildSmf([
      [...pedal, 10, 0xb1, 64, 0, ...meta(1430, 47, [])],
      [...vlq(240), 0xb0, 64, 0, ...meta(0, 47, [])],
      [...vlq(500), 0x90, 60, 100, 100, 0x80, 60, 0, ...meta(0, 47, [])]
    ]))
    expect(file.notes[0]?.sustainEndSec).toBe(2)
    expect(file.warnings).toEqual([])
  })

  it('resets hold, expression and bend while preserving volume and pan', () => {
    const track = [
      0, 0x90, 60, 100, 0, 0xb0, 64, 127, 0, 7, 80, 0, 10, 0, 0, 11, 0,
      0, 0xe0, 0, 96, 60, 0x80, 60, 0, 60, 0xb0, 121, 0, ...meta(360, 47, [])
    ]
    const note = parseMidiBytes(buildSmf([track])).notes[0]!
    expect(note.sustainEndSec).toBe(0.125)
    expect(note.controls?.gain.at(-1)?.value).toBeCloseTo(80 / 127)
    expect(note.controls?.bend.at(-1)).toEqual({ sec: 0.125, value: 0 })
    expect(note.controls?.pan.at(-1)?.value).toBe(-1)
  })

  it.each([123, 124, 125, 126, 127])('releases keys on CC%i without cancelling sustain or later notes', cc => {
    const control = [0, 0xb0, 64, 127, 120, 0xb0, cc, 0, ...vlq(120), 64, 0, ...meta(0, 47, [])]
    const notes = [0, 0x90, 60, 100, ...vlq(120), 0x90, 64, 90, ...meta(360, 47, [])]
    const midi = parseMidiBytes(buildSmf([control, notes]))
    expect(midi.notes[0]?.endSec).toBe(0.5)
    expect(soundingEnd(midi.notes[0]!)).toBe(0.25)
    expect(soundingEnd(midi.notes[1]!)).toBe(0.5)
  })

  it('distinguishes channel release from the recorded key-up and from All Sound Off', () => {
    const track = [
      0, 0x90, 60, 100, 0, 0x91, 64, 100,
      120, 0xb0, 123, 0, 120, 0xb1, 120, 0,
      ...vlq(240), 0x80, 60, 0, 0, 0x81, 64, 0, ...meta(0, 47, [])
    ]
    const { notes } = parseMidiBytes(buildSmf([track], 0))
    expect(notes.map(note => note.endSec)).toEqual([0.5, 0.5])
    expect(notes.map(soundingEnd)).toEqual([0.125, 0.25])
    expect(notes[0]?.soundOffSec).toBeUndefined()
    expect(notes[1]?.soundOffSec).toBe(0.25)
    expect(firstNoteIndexAfter(notes, maxNoteDuration(notes), 0.4)).toBe(0)
  })

  it('tracks pitch bend sensitivity per destination and ignores unrelated data entry', () => {
    const track = [
      0, 0x90, 60, 80, 0, 0xe0, 0, 96,
      120, 0xb0, 101, 0, 0, 100, 0, 0, 6, 12, 0, 38, 50,
      120, 0xb0, 101, 127, 0, 100, 127, 0, 6, 5,
      120, 0xe0, 0, 0, ...meta(120, 47, [])
    ]
    const midi = parseMidiBytes(buildSmf([track]))
    expect(midi.notes[0]?.controls?.bend).toEqual([
      { sec: 0, value: 100 }, { sec: 0.125, value: 625 }, { sec: 0.375, value: -1250 }
    ])
  })

  it('keeps the playhead and controller clock on a 5,000-step tempo ramp', () => {
    const conductor = Array.from({ length: 5000 }, (_, i) =>
      meta(i ? 120 : 0, 0x51, u32be(500_000 + i * 100).slice(1))
    ).flat()
    const track = [
      ...vlq(600_000), 0x90, 60, 100,
      ...vlq(240), 0xb0, 64, 127,
      ...vlq(240), 0x80, 60, 0,
      ...vlq(480), 0xb0, 64, 0,
      ...meta(0, 0x2f, [])
    ]
    const midi = parseMidiBytes(buildSmf([[...conductor, ...meta(0, 0x2f, [])], track]))

    // 5,000 quarter-beat steps average 749,950 µs per beat, then each beat lasts 999,900 µs.
    expect(midi.notes[0]?.startSec).toBeCloseTo(937.4375, 8)
    expect(midi.notes[0]?.endSec).toBeCloseTo(938.4374, 8)
    expect(midi.notes[0]?.sustainEndSec).toBeCloseTo(939.4373, 8)
    expect(midi.timingAt(937.4375).bpm).toBeCloseTo(60_000_000 / 999_900, 8)
  })

  it('orders changes across tracks and uses the last tempo at a shared tick', () => {
    const first = [...meta(480, 0x51, [0x07, 0xa1, 0x20]), ...meta(0, 0x2f, [])]
    const second = [
      ...meta(0, 0x51, [0x0f, 0x42, 0x40]),
      ...meta(480, 0x51, [0x03, 0xd0, 0x90]),
      ...meta(480, 0x2f, [])
    ]
    const midi = parseMidiBytes(buildSmf([first, second]))
    expect(midi.timingAt(0).bpm).toBe(60)
    expect(midi.timingAt(1).bpm).toBe(240)
    expect(midi.durationSec).toBe(1.25)
  })

  it('parses Format 1 multi-track SMF with tempo/time/key signatures, running status, and drums', () => {
    const t0 = [
      ...meta(0, 0x03, ascii('Conductor')),
      ...meta(0, 0x51, [0x07, 0xa1, 0x20]), // 500000 us = 120 BPM
      ...meta(0, 0x58, [4, 2, 24, 8]), // 4/4
      ...meta(0, 0x59, [0xff, 1]), // -1 = D minor
      ...meta(960, 0x51, [0x0f, 0x42, 0x40]), // 1000000 us = 60 BPM at tick 960
      ...meta(960, 0x2f, [])
    ]

    const t1 = [
      ...meta(0, 0x03, ascii('Electric Piano')),
      ...vlq(0), 0xc0, 4, // Electric Piano 1
      ...vlq(0), 0x90, 60, 100, // C4 on at 0
      ...vlq(480), 60, 0, // running-status velocity-0 note-off at 480 (0.5s)
      ...vlq(480), 64, 90, // running-status E4 on at 960 (1.0s)
      ...vlq(480), 0x80, 64, 0, // E4 off at 1440 (2.0s because tempo changed to 60 BPM at 960)
      ...meta(0, 0x2f, [])
    ]

    const t2 = [
      ...meta(0, 0x03, ascii('Kit')),
      ...vlq(0), 0xc9, 0,
      ...vlq(0), 0x99, 36, 110,
      ...vlq(240), 0x89, 36, 0,
      ...meta(0, 0x2f, [])
    ]

    const parsed = parseMidiBytes(buildSmf([t0, t1, t2]))
    expect(parsed.format).toBe(1)
    expect(parsed.ppqn).toBe(480)
    expect(parsed.tracks).toHaveLength(3)
    expect(parsed.totalNotes).toBe(3)
    expect(parsed.durationSec).toBeCloseTo(3.0, 3)
    expect(parsed.timingAt(0).key).toBe('D minor')
    expect(parsed.tracks[1]?.instrument).toBe('Electric Piano 1')
    expect(parsed.tracks[2]?.instrument).toBe('Drums (Ch 10)')

    const e4 = parsed.notes.find(n => n.pitch === 64)
    expect(e4).toBeDefined()
    expect(e4!.startSec).toBeCloseTo(1.0, 3)
    expect(e4!.endSec).toBeCloseTo(2.0, 3)
    expect(parsed.barLines.length).toBeGreaterThanOrEqual(2)
  })

  it('times expression, pan and pitch bends on the channel across tracks and tempo changes', () => {
    const part = [0, 0x90, 69, 80, 0, 0x91, 60, 80, ...meta(960, 0x2f, [])]
    const control = [
      0, 0xb0, 7, 100, 0, 10, 0,
      ...meta(480, 0x51, [0x0f, 0x42, 0x40]),
      0, 0xe0, 0, 96, ...vlq(240), 0xb0, 11, 0,
      0, 10, 127, ...vlq(120), 0xe0, 0, 64, ...meta(0, 0x2f, [])
    ]

    const file = parseMidiBytes(buildSmf([part, control]))
    const performance = file.notes.find(n => n.channel === 0)!.controls!
    expect(file.notes.find(n => n.channel === 1)!.controls).toBeUndefined()
    expect(performance.bend.map(p => [p.sec, p.value])).toEqual([[0.5, 100], [1.25, 0]])
    expect(performance.pan.map(p => [p.sec, p.value])).toEqual([[0, -1], [1, 1]])
    expect(performance.gain[0]!.value).toBeCloseTo(100 / 127)
    expect(performance.gain.at(-1)).toEqual({ sec: 1, value: 0 })
    expect(parseMidiBytes(buildSmf([control, part], 2)).notes[0]!.controls).toBeUndefined()
  })

  it('holds released notes through the sustain pedal across tracks and tempo changes', () => {
    const pedal = [
      0, 0xb0, 64, 127,
      ...meta(480, 0x51, [0x0f, 0x42, 0x40]),
      ...vlq(120), 0xb0, 64, 110,
      ...vlq(360), 0xb0, 64, 0,
      ...meta(0, 0x2f, [])
    ]
    const keys = [0, 0x90, 60, 100, 0, 0x91, 62, 100, ...vlq(240), 0x80, 60, 0, 0, 0x81, 62, 0, ...meta(0, 0x2f, [])]
    const parsed = parseMidiBytes(buildSmf([pedal, keys]))
    expect(parsed.notes[0]?.endSec).toBeCloseTo(0.25)
    expect(parsed.notes[0]?.sustainEndSec).toBeCloseTo(1.5)
    expect(parsed.notes[1]?.sustainEndSec).toBeUndefined()
    expect(parseMidiBytes(buildSmf([pedal, keys], 2)).notes[0]?.sustainEndSec).toBeUndefined()
  })

  it('respects pedal order at the same tick and releases an open pedal at the pattern end', () => {
    const keys = [
      0, 0x90, 60, 100, 0, 0x90, 64, 100,
      ...vlq(240), 0x80, 60, 0, 0, 0xb0, 64, 64, 0, 0x80, 64, 0,
      ...meta(240, 0x2f, [])
    ]
    const parsed = parseMidiBytes(buildSmf([keys], 0))
    expect(parsed.notes[0]?.sustainEndSec).toBeUndefined()
    expect(parsed.notes[1]?.sustainEndSec).toBeCloseTo(0.5)
  })

  it('does not extend later notes when continuous pedal data crosses the event limit', () => {
    const track: number[] = []
    for (let i = 0; i < 4096; i++) {
      track.push(1, 0xb0, 64, 64 + (i % 64))
    }
    track.push(1, 0xb0, 64, 0, 1, 0x90, 60, 90, 96, 0x80, 60, 0,
      1, 0xb0, 64, 127, 1, 0x90, 62, 90, 96, 0x80, 62, 0, 96, 0xb0, 64, 0, ...meta(480, 0x2f, []))
    const parsed = parseMidiBytes(buildSmf([track]))
    expect(parsed.notes[0]!.sustainEndSec).toBeUndefined()
    expect(parsed.notes[1]!.sustainEndSec).toBeCloseTo(parsed.notes[1]!.endSec + 0.1)
  })

  it('retains the last pedal transition when redundant samples fill the raw event budget', () => {
    const track: number[] = []
    for (let i = 0; i < 4096; i++) {
      track.push(1, 0xb0, 64, i < 3000 && i % 2 ? 127 : 0)
    }
    track.push(1, 0xb0, 64, 127, 1, 0x90, 60, 90, 96, 0x80, 60, 0, 96, 0xb0, 64, 0, ...meta(0, 0x2f, []))
    const parsed = parseMidiBytes(buildSmf([track]))
    expect(parsed.notes[0]!.sustainEndSec).toBeCloseTo(parsed.notes[0]!.endSec + 0.1)
    expect(parsed.warnings).toEqual([])
  })

  it('releases the pedal when a stream of distinct transitions exceeds the cap', () => {
    const track: number[] = []
    for (let i = 0; i < 4096; i++) {
      track.push(1, 0xb0, 64, i % 2 ? 127 : 0)
    }
    track.push(1, 0xb0, 64, 0, 1, 0x90, 60, 90, 96, 0x80, 60, 0, ...meta(480, 0x2f, []))
    const parsed = parseMidiBytes(buildSmf([track]))
    expect(parsed.warnings).toHaveLength(1)
    expect(parsed.notes[0]!.sustainEndSec).toBeUndefined()
  })

  it('preserves gain restoration and other channels when a bend stream fills the budget', () => {
    const track: number[] = []
    for (let i = 0; i < 32767; i++) {
      track.push(1, 0xe0, 0, i % 128)
    }
    track.push(0, 0xb0, 7, 0, 96, 0xb0, 7, 127, 0, 0x90, 60, 100, ...meta(96, 0x2f, []))
    const other = [0, 0xb1, 10, 0, 0, 0x91, 64, 100, ...meta(96, 0x2f, [])]
    const { notes } = parseMidiBytes(buildSmf([track, other]))
    expect(notes[0]!.controls?.pan[0]?.value).toBe(-1)
    expect(notes[1]!.controls?.gain.at(-1)?.value).toBe(1)
  })

  it('times keys independently for sequential patterns', () => {
    const pattern = (key: number) => [...meta(240, 0x59, [key, 0]), ...meta(240, 0x2f, [])]
    const file = parseMidiBytes(buildSmf([pattern(0), pattern(1)], 2))
    expect(file.timingAt(0).key).toBeNull()
    expect(file.timingAt(0.25).key).toBe('C major')
    expect(file.timingAt(0.5).key).toBeNull()
    expect(file.timingAt(0.75).key).toBe('G major')
    expect(file.timingAt(file.durationSec).key).toBe('G major')
  })

  it('captures the program on note-on, including simultaneous changes and independent channels', () => {
    const track = [
      0, 0xc0, 32, 0, 0x90, 48, 90,
      0, 0xc0, 40, 0, 0x90, 60, 90,
      0, 0x91, 64, 90, 1, 0xc0, 73,
      1, 0x80, 48, 0, 0, 0x80, 60, 0,
      ...meta(1, 0x2f, [])
    ]
    const midi = parseMidiBytes(buildSmf([track], 0))

    expect(midi.notes.map(n => [n.pitch, n.program])).toEqual([[48, 32], [60, 40], [64, 0]])
  })

  it('shares channel programs between simultaneous tracks but resets them between patterns', () => {
    const changes = [0, 0xc0, 24, 20, 0xc0, 80, ...meta(0, 0x2f, [])]
    const notes = [10, 0x90, 60, 90, 20, 0x90, 64, 90, ...meta(40, 0x2f, [])]

    expect(parseMidiBytes(buildSmf([notes, changes])).notes.map(n => n.program)).toEqual([24, 80])
    expect(parseMidiBytes(buildSmf([changes, notes], 2)).notes.map(n => n.program)).toEqual([0, 0])
  })

  it('parses Format 2 tracks as independent sequential patterns with their own tempo maps', () => {
    const p0 = [
      ...meta(0, 0x51, [0x07, 0xa1, 0x20]), // 120 BPM -> 480 ticks = 0.5s
      ...vlq(0), 0x90, 60, 100,
      ...vlq(480), 0x80, 60, 0,
      ...meta(0, 0x2f, [])
    ]
    const p1 = [
      ...meta(0, 0x51, [0x0f, 0x42, 0x40]), // 60 BPM -> 480 ticks = 1.0s
      ...vlq(0), 0x90, 64, 90,
      ...vlq(480), 0x80, 64, 0,
      ...meta(0, 0x2f, [])
    ]

    const parsed = parseMidiBytes(buildSmf([p0, p1], 2, 480))
    expect(parsed.durationSec).toBeCloseTo(1.5, 3)
    expect(parsed.tempos.map(t => [t.sec, t.bpm])).toEqual([[0, 120], [0.5, 60]])
    expect(parsed.notes[0]!.startSec).toBeCloseTo(0.0, 3)
    expect(parsed.notes[0]!.endSec).toBeCloseTo(0.5, 3)
    expect(parsed.notes[1]!.startSec).toBeCloseTo(0.5, 3)
    expect(parsed.notes[1]!.endSec).toBeCloseTo(1.5, 3)
  })

  it('uses a single bar line at each Format 2 pattern boundary', () => {
    const bar = meta(1920, 0x2f, [])
    const halfBar = meta(960, 0x2f, [])
    const parsed = parseMidiBytes(buildSmf([bar, halfBar, bar], 2))

    expect(parsed.barLines.map(line => [line.bar, line.sec])).toEqual([[1, 0], [2, 2], [3, 3], [4, 5]])
  })

  it('keeps the earliest onsets across tracks even when a held note ends after the cap', () => {
    const first = [0, 0x90, 48, 100]

    for (let i = 0; i < 100_000; i += 1) {
      first.push(1, 60, 100, 1, 60, 0)
    }

    first.push(1, 48, 0, ...meta(0, 0x2f, []))
    const second = [0, 0x90, 52, 100, ...meta(480, 0x2f, [])]
    const parsed = parseMidiBytes(buildSmf([first, second]))

    expect(parsed.totalNotes).toBe(100_002)
    expect(parsed.tracks.map(t => t.noteCount)).toEqual([100_001, 1])
    expect(parsed.notes).toHaveLength(100_000)
    expect(parsed.notes.slice(0, 2).map(n => [n.track, n.pitch, n.endTick])).toEqual([[0, 48, 200_001], [1, 52, 480]])
    expect(parsed.notes.at(-1)?.startTick).toBe(199_995)

    const sequential = parseMidiBytes(buildSmf([first, second], 2))
    expect(sequential.notes[0]?.pitch).toBe(48)
    expect(sequential.notes.at(-1)?.startTick).toBe(199_997)
    expect(sequential.notes.every(n => n.track === 0)).toBe(true)
  })

  it('uses default 4/4 until the second bar switches to 6/8', () => {
    const trk = [
      ...meta(1920, 0x58, [6, 3, 24, 8]), // 6/8 starting at bar 2 (tick 1920)
      ...meta(1440, 0x2f, []) // +1 bar of 6/8 -> tick 3360
    ]
    const parsed = parseMidiBytes(buildSmf([trk], 0, 480))
    expect(parsed.timingAt(0).meter).toMatchObject({ denominator: 4, numerator: 4 })
    expect(parsed.timingAt(2).meter).toMatchObject({ denominator: 8, numerator: 6 })
    expect(parsed.barLines.map(b => b.tick)).toEqual([0, 1920, 3360])
  })

  it('supports SMPTE division without fabricating a fake 120 BPM tempo and skips unknown chunks', () => {
    const smpteDiv = (0xe7 << 8) | 40 // -25 fps × 40 tpf = 1000 ticks/sec
    const trk = [
      ...vlq(0), 0x90, 69, 100,
      ...vlq(1000), 0x80, 69, 0,
      ...meta(0, 0x2f, [])
    ]
    const bytes = new Uint8Array([
      ...chunk('MThd', [...u16be(0), ...u16be(1), ...u16be(smpteDiv)]),
      ...chunk('XTRA', ascii('vendor')),
      ...chunk('MTrk', trk)
    ])

    const parsed = parseMidiBytes(bytes)
    expect(parsed.ppqn).toBeNull()
    expect(parsed.smpteFps).toBe(25)
    expect(parsed.tempos).toEqual([])
    expect(parsed.timingAt(0)).toEqual({ bpm: null, key: null, meter: null })
    expect(parsed.durationSec).toBeCloseTo(1.0, 3)
    expect(pitchName(69)).toBe('A4')
    expect(isBlackKey(61)).toBe(true)
    expect(isBlackKey(60)).toBe(false)
  })

  it('handles 20k overlapping same-pitch notes and excessive meta events in linear time', () => {
    const trk: number[] = [...vlq(0), 0x90, 60, 100]

    for (let i = 0; i < 19_999; i += 1) {
      trk.push(1, 60, 100)
    }

    for (let i = 0; i < 20_000; i += 1) {
      trk.push(1, 60, 0)
    }

    for (let i = 0; i < 5_000; i += 1) {
      trk.push(...meta(1, 0x51, [0x07, 0xa1, 0x20]))
    }

    trk.push(...meta(0, 0x2f, []))
    const raw = buildSmf([trk], 0, 480)
    const t0 = performance.now()
    const parsed = parseMidiBytes(raw)
    expect(performance.now() - t0).toBeLessThan(2000)
    expect(parsed.totalNotes).toBe(20_000)
    expect(parsed.notes[0]?.startTick).toBe(0)
    expect(parsed.tempos.length).toBeLessThanOrEqual(4097)
    expect(parsed.warnings.length).toBeGreaterThan(0)
  })

  it('rejects oversized MIDI data URLs before base64 decoding', () => {
    const oversized = 'A'.repeat(4 * Math.ceil((16 * 1024 * 1024 + 1) / 3))
    expect(() => dataUrlToUint8Array('data:audio/midi;base64,' + oversized)).toThrow('too large')
    expect(() => dataUrlToUint8Array('data:audio/midi,' + oversized)).toThrow('too large')
  })

  it('decodes base64 and percent-encoded binary MIDI data URLs and rejects invalid input', () => {
    const smf = buildSmf([[...vlq(0), 0x90, 60, 100, ...vlq(480), 0x80, 60, 0, ...meta(0, 0x2f, [])]], 0, 480)
    const b64 = Buffer.from(smf).toString('base64')
    expect(dataUrlToUint8Array(`data:audio/midi;base64,${b64}`)).toEqual(smf)

    // Non-base64 percent-encoded binary (contains raw 0x80/0x90/0xff bytes that would fail decodeURIComponent)
    const pct = [...smf].map(b => `%${b.toString(16).padStart(2, '0')}`).join('')
    expect(dataUrlToUint8Array(`data:audio/midi,${pct}`)).toEqual(smf)

    expect(() => parseMidiBytes(new Uint8Array(ascii('MThd')))).toThrow('Truncated MThd header')
    expect(() => parseMidiBytes(new Uint8Array([1, 2, 3]))).toThrow('missing MThd header')
    expect(() => dataUrlToUint8Array('https://example.com/a.mid')).toThrow('Invalid MIDI data URL')
  })
})
