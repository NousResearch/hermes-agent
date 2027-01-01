import { expect, it } from 'vitest'

import type { BundledLocale } from '@/i18n/types'

import wordings from '../../../../../tests/fixtures/routine_ask_wordings.json'

import { routineAskCopy } from './routine-ask-copy'
import { routinesCopy } from './routines-copy'

// Python reads the same file (tests/tools/test_cronjob_quote_review.py): the words the app adds are no consent.
it('has every wording the consent check is tested with', () => {
  const locales = Object.keys(wordings.request) as BundledLocale[]

  expect(locales).toHaveLength(9)
  expect(Object.fromEntries(locales.map(locale => [locale, routineAskCopy(locale).request('{0}')]))).toEqual(
    wordings.request
  )
  expect(Object.fromEntries(locales.map(locale => [locale, routinesCopy(locale).askInChatPrompt]))).toEqual(
    wordings.starter
  )
})
