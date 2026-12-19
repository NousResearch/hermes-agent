import { expect, it } from 'vitest'

import { TRANSLATIONS } from '@/i18n'
import { legacyCatalog } from '@/test/legacy-locales'

it('calls the Account & Plan section Plan limits, keeping the billing keys', () => {
  expect(TRANSLATIONS.en.settings.billing.sections.usage).toBe('Plan limits')
  expect(TRANSLATIONS.en.settings.billing.usage.title).toBe('Plan limits')
})

it.each([
  ['de', 'Tariflimits'],
  ['es', 'Límites del plan'],
  ['fr', 'Limites du forfait'],
  ['zh', '套餐限额'],
  ['zh-hant', '方案限制']
] as const)('translates Plan limits in %s', (locale, label) => {
  expect(legacyCatalog(locale).settings.billing.sections.usage).toBe(label)
  expect(legacyCatalog(locale).settings.billing.usage.title).toBe(label)
})
