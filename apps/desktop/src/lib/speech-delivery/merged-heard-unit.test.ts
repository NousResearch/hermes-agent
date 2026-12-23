import { describe, expect, it } from 'vitest'

import { hear, heardFrom, selectNext, unitIdsIn, unitsOf } from './content-cursor'

describe('a heard unit that the rebuilt text joined to the next one', () => {
  const STREAMED = 'Restoring the heading, then building now.\n\nHeading restored. Building now:'
  const LATER = 'All verified independently, not just from the report, and both builds hold all five fixes.'
  const REBUILT = `Restoring the heading, then building now.\n\nHeading restored. Building now:**Build complete, clean after 53 seconds, exit 0.**\n\n${LATER}`

  const heardSoFar = () => {
    const heard = heardFrom('')
    hear(heard, STREAMED, [], unitIdsIn(unitsOf(STREAMED), { start: 0, end: STREAMED.length }))
    hear(heard, LATER, [], unitIdsIn(unitsOf(LATER), { start: 0, end: LATER.length }))

    return heard
  }

  it('reads only the joined-on words', () => {
    const selection = selectNext(REBUILT, false, heardSoFar())

    expect(selection).not.toBeNull()
    expect(REBUILT.slice(selection!.start, selection!.end).trim()).toMatch(/^Build complete, clean after 53 seconds, exit 0\.\*\*$/)
  })

  it('a sentence that only opens with words of a heard sentence is read whole', () => {
    const heard = heardSoFar()
    const text = `${REBUILT.slice(0, REBUILT.indexOf('**Build'))}\n\n${LATER}\n\nBuilding the remaining two notes now, then verifying.`
    const selection = selectNext(text, false, heard)

    expect(text.slice(selection!.start, selection!.end).trim()).toBe('Building the remaining two notes now, then verifying.')
  })
})
