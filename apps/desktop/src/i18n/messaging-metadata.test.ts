import { expect, it } from 'vitest'

import { BUNDLED_LOCALES } from './catalog'
import { TEST_CATALOGS } from './catalogs.test-util'
import { messagingMetadata } from './messaging-metadata'
import reference from './messaging/ru.json'

const literals =
  /[A-Z]+(?:_[A-Z0-9]+)+|https?:\/\/[\w./:-]*[\w/]|hermes (?:gateway|photon) setup|@BotFather|@userinfobot|\/newbot|\b(?:true|false|allowlist|disabled|pairing|open|yes)\b|\d+(?:\.\d+)*/g

it.each(BUNDLED_LOCALES.filter(locale => locale !== 'en'))('covers messaging metadata in %s', locale => {
  const copy = messagingMetadata(locale)!
  for (const section of ['descriptions', 'names', 'intros', 'fields'] as const) {
    expect(Object.keys(copy[section]).sort()).toEqual(Object.keys(reference[section]).sort())
    for (const [key, source] of Object.entries(reference[section])) {
      const target = copy[section][key]
      const text = JSON.stringify(target)
      if (typeof target === 'string') {
        expect(target.trim(), key).toBeTruthy()
      } else {
        expect(target.help.trim(), key).toBeTruthy()
        expect((target.label ?? TEST_CATALOGS[locale].messaging.fieldCopy[key]?.label)?.trim(), key).toBeTruthy()
      }
      for (const value of JSON.stringify(source).match(literals) ?? []) {
        expect(text, key).toContain(value)
      }
    }
  }
})
