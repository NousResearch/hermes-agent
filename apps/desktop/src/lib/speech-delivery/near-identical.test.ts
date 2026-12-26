import { describe, expect, it } from 'vitest'

import { hear, type Heard, heardFrom, selectNext, unheardUnits, unitIdsIn, unitsOf } from './content-cursor'

/** Read `text` the way the span loop does, `clip` sentences at a time, and return what was spoken. */
function readAll(text: string, clip = 1): string[] {
  const heard: Heard = heardFrom('')
  const spoken: string[] = []

  for (let guard = 0; guard < 50; guard += 1) {
    const next = selectNext(text, false, heard)

    if (!next) {
      break
    }

    const units = unitsOf(text)
    const inside = units.filter(unit => unit.end > next.start && unit.start < next.end)
    const range = { start: next.start, end: inside[Math.min(clip, inside.length) - 1].end }

    spoken.push(text.slice(range.start, range.end))
    hear(heard, text.slice(range.start, range.end), next.before, unitIdsIn(units, range))
  }

  return spoken
}

describe('sentences that differ by a word', () => {
  it.each([
    ['at the start', ['Amber', 'Birch', 'Cedar', 'Elder'].map(n => `${n} grows slowly beside the old stone wall in the garden.`)],
    ['in the middle', [1, 2, 3, 4].map(n => `The nightly backup finished step ${n} of the plan without any errors at all.`)],
    ['at the end', ['Linux', 'macOS', 'Windows'].map(n => `The full desktop test suite now passes on every machine running ${n}.`)],
    ['by two swapped numbers', ['The first room is 2 metres wide and 3 metres long.', 'The first room is 3 metres wide and 2 metres long.']]
  ])('reads every one of them, whole (%s)', (_where, sentences) => {
    expect(readAll(sentences.join(' '))).toEqual(sentences)
    expect(readAll(sentences.join('\n\n'), 2).join(' ').replace(/\s+/g, ' ')).toBe(sentences.join(' '))
  })

  it('still reads nothing again when the heard sentences come back in a rebuilt text', () => {
    const [one, two] = ['Amber', 'Birch'].map(n => `${n} grows slowly beside the old stone wall in the garden.`)
    const heard = heardFrom('')

    hear(heard, `${one} ${two}`, [], unitIdsIn(unitsOf(`${one} ${two}`), { start: 0, end: 999 }))

    expect(unheardUnits(`${one}\n\n${two}\n\n${one}\n\n${two}`, heard)).toEqual([])
    expect(unheardUnits(`${one}\n\n**Birch** grows slowly beside the _old stone wall_ in the garden.`, heard)).toEqual([])
  })
})
