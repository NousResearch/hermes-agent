import { expect, it } from 'vitest'

import { parseMidiBytes, soundingEnd } from './midi-parser'

function score(...tracks: number[][]) {
  const header = [77, 84, 104, 100, 0, 0, 0, 6, 0, 1, 0, tracks.length, 0, 96]
  return Uint8Array.from([
    ...header,
    ...tracks.flatMap(track => [77, 84, 114, 107, 0, 0, 0, track.length + 4, ...track, 0, 255, 47, 0])
  ])
}

it('times a note across a tempo change in another track and handles running status', () => {
  // One beat at 120 bpm and one at 60 bpm.
  const tempo = [96, 255, 81, 3, 15, 66, 64]
  const notes = [0, 144, 60, 100, 96, 64, 90, 96, 60, 0, 0, 64, 0]
  const midi = parseMidiBytes(score(tempo, notes))
  expect(midi.notes).toMatchObject([
    { pitch: 60, startSec: 0, endSec: 1.5 },
    { pitch: 64, startSec: 0.5, endSec: 1.5 }
  ])
  expect(midi.durationSec).toBe(1.5)
})

it('rejects text tables and a truncated header', () => {
  expect(() => parseMidiBytes(new TextEncoder().encode('"Paris",1'))).toThrow()
  expect(() => parseMidiBytes(score([]).slice(0, 9))).toThrow()
})

it('keeps a same-key attack when another track releases it at the same tick', () => {
  const data = score([96, 144, 60, 90, 96, 128, 60, 0], [0, 144, 60, 90, 96, 128, 60, 0])
  const extension = [88, 116, 114, 97, 0, 0, 0, 1, 42]
  const withExtension = Uint8Array.from([...data.slice(0, 14), ...extension, ...data.slice(14)])
  for (const bytes of [data, withExtension]) {
    expect(parseMidiBytes(bytes).notes).toMatchObject([
      { startSec: 0, endSec: 0.5 },
      { startSec: 0.5, endSec: 1 }
    ])
  }
})

it.each([120, 123])('releases only the stopped channel on CC%d', controller => {
  const bytes = score([0, 144, 60, 90, 0, 145, 60, 90, 96, 176, controller, 0, 96, 129, 60, 0])
  const ends = new Map(parseMidiBytes(bytes).notes.map(note => [note.channel, soundingEnd(note)]))
  expect(ends.get(0)).toBe(0.5)
  expect(ends.get(1)).toBe(1)
})

it('isolates same-channel releases and stops on different MIDI ports', () => {
  const melody = [0, 144, 60, 90, 96, 128, 60, 0]
  const otherPort = [0, 255, 33, 1, 1, 24, 128, 60, 0, 24, 176, 123, 0]
  expect(soundingEnd(parseMidiBytes(score(melody, otherPort)).notes[0]!)).toBe(0.5)
})
