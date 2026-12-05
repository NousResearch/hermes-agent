import { expect, it } from 'vitest'

import { firstTimeCopy } from './first-time-copy'

it.each(['en', 'fr', 'de', 'es', 'ja', 'zh', 'zh-hant', 'ru', 'ar'])(
  'uses Unitalk identity on the first-run surfaces in %s',
  locale => {
    const copy = firstTimeCopy(locale)
    expect(copy.splash.eyebrow).toBe('Unitalk')
    expect(copy.landing.title).toContain('Unitalk')
    expect(copy.held.hermes).toBe('Unitalk')
  }
)
