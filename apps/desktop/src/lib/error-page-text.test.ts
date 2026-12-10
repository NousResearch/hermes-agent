// @vitest-environment jsdom
import { expect, test } from 'vitest'

import { en } from '@/i18n/en'

import { errorMessageText } from './error-page-text'

test('a proxy HTML page becomes the one-line status sentence, never the markup', () => {
  const page = `502: <!DOCTYPE html><html><head><title>502 Bad Gateway</title></head><body>origin down</body></html>`

  expect(errorMessageText(new Error(page))).toBe(en.notifications.errors.errorPage(502))
  expect(errorMessageText(new Error(`Error invoking remote method 'hermes:api': Error: ${page}`))).toBe(
    en.notifications.errors.errorPage(502)
  )
})

test('a plain-text failure keeps its own message', () => {
  expect(errorMessageText(new Error('503: Service Unavailable'))).toBe('503: Service Unavailable')
  expect(errorMessageText(new Error('boom'))).toBe('boom')
  expect(errorMessageText('oops')).toBe('oops')
  expect(errorMessageText(42)).toBe('42')
})
