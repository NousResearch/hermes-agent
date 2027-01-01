import { expect, it } from 'vitest'

import type { MessagingPlatformInfo } from '@/hermes'
import { de } from '@/i18n/de'
import { en } from '@/i18n/en'

import { platformError } from './platform-copy'

const card = (patch: Partial<MessagingPlatformInfo>) => patch as MessagingPlatformInfo

it("words a plugin that did not load in the user's language, and passes other errors through", () => {
  const failed = { error_code: 'plugin_load_failed', error_message: 'This plugin could not be loaded.' }

  expect(platformError(card({ ...failed, missing_module: 'inkbox_sdk' }), de.messaging)).toMatch(
    /Python-Paket inkbox_sdk/
  )
  expect(platformError(card(failed), de.messaging)).toBe(de.messaging.catalog.pluginNotLoaded)
  expect(platformError(card(failed), en.messaging)).toMatch(/gateway log/)
  expect(platformError(card({ error_code: 'auth', error_message: 'Bad token' }), de.messaging)).toBe('Bad token')
  expect(platformError(card({ error_message: null }), en.messaging)).toBe('')
})
