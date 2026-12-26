import { afterEach, describe, expect, it } from 'vitest'

import { BOTS_LOCALES } from '@/plugins/hermes-bots/i18n'
import { BOTS_REDESIGN_WORDING } from '@/plugins/hermes-bots/redesign-wording'
import { ID } from '@/plugins/hermes-bots/shared'

import { registerPluginLocales, translatePlugin } from './plugin-i18n'

let dispose = () => {}

afterEach(() => dispose())

const register = () => {
  dispose = registerPluginLocales(ID, BOTS_LOCALES, { redesign: BOTS_REDESIGN_WORDING })
}

describe('Bot Mode wording per shell', () => {
  it('leaves no classic noun in the redesign’s English wording', () => {
    register()
    const english = BOTS_LOCALES.en as Record<string, Record<string, unknown>>

    for (const [namespace, leaves] of Object.entries(english)) {
      for (const [key, value] of Object.entries(leaves)) {
        const sample = typeof value === 'function' ? [2, 3, 4] : []
        const text = translatePlugin(ID, 'en', `${namespace}.${key}`, sample, 'redesign')

        // `[bot:<name>]` is the cron title tag syntax, not copy.
        expect(text.replace(/\[bot:[^\]]*\]/g, ''), `${namespace}.${key}`).not.toMatch(/\bbots?\b/i)
      }
    }
  })

  // The redesign names the destructive group chat action "Delete group chat" everywhere it is
  // offered, confirmed, retried or reported; classic keeps "Disband".
  const disbandVerb: Record<string, RegExp> = {
    // "حلّ" alone also means "replaced" (حلّت محل), so match it only on a group chat.
    ar: /(^|\s)حلّ?\s(محادثة|المجموعة|المحادثة|الدردشة)|حلها|حُلّت المجموعة/,
    de: /auflös|aufgelöst|Auflösung/i,
    en: /disband/i,
    es: /disol|disuel/i,
    fr: /dissou|dissol/i,
    ja: /解散/,
    ru: /распус|роспуск/i,
    zh: /解散/,
    'zh-hant': /解散/
  }

  it.each(Object.entries(disbandVerb))(
    'says Delete group chat, never Disband, in the redesign (%s)',
    (locale, verb) => {
      register()
      const english = BOTS_LOCALES.en as Record<string, Record<string, unknown>>

      for (const namespace of ['group', 'canonical']) {
        for (const [key, value] of Object.entries(english[namespace])) {
          const text = translatePlugin(
            ID,
            locale,
            `${namespace}.${key}`,
            typeof value === 'function' ? ['Launch crew', 3] : [],
            'redesign'
          )

          expect(text, `${namespace}.${key}`).not.toMatch(verb)
        }
      }
    }
  )
})
