import { expect, it } from 'vitest'

import { parseMidiBytes } from './midi-parser'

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
