import { describe, expect, it } from 'vitest'

import { heardFrom, selectNext } from './content-cursor'

describe('a sentence that grew after a short prefix of it was read', () => {
  const HEARD = 'Three failing jobs confirmed from the output files (one, two and four). One open question:'
  const NOW = `${HEARD} my second run of the build came back clean with empty output, so I need the inputs.`

  it('reads only the new words', () => {
    const selection = selectNext(NOW, false, heardFrom(HEARD))

    expect(selection).not.toBeNull()
    expect(NOW.slice(selection!.start, selection!.end).trim()).toBe(
      'my second run of the build came back clean with empty output, so I need the inputs.'
    )
  })

  it('a new sentence that only opens like an earlier, not-last one is read whole', () => {
    const heard = heardFrom('One open question: the first one. Then a different sentence was read last here.')
    const text = 'One open question: the second one is a different question entirely and must be read.'
    const selection = selectNext(text, false, heard)

    expect(text.slice(selection!.start, selection!.end)).toBe(text)
  })
})
