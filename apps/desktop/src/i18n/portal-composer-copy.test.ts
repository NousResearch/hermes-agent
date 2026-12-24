import { describe, expect, it } from 'vitest'

import { portalComposerCopy } from './portal-composer-copy'

describe('Russian portal composer starters', () => {
  // The agent name is substituted as typed (nominative). Russian would decline it in any
  // other position ("Спросите Гера" instead of "Спросите Геру"), so it must stay the subject.
  it('keep a user-chosen agent name in the nominative, at the start of every line', () => {
    for (const name of ['Гера', 'Hermes', 'Мария Петровна']) {
      for (const starter of portalComposerCopy.ru.portalPlaceholders) {
        expect(starter(name).startsWith(`${name} `), starter(name)).toBe(true)
        expect(starter(name).split(name)).toHaveLength(2)
      }
    }
  })
})
