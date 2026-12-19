// @vitest-environment jsdom
import { applyDocumentLocale } from '@hermes/shared/i18n'
import { beforeEach, expect, it } from 'vitest'

import tokens from './index.css?inline'

beforeEach(() => {
  document.documentElement.dataset.shell = 'portal'
  const style = document.createElement('style')
  style.textContent = tokens
  document.head.append(style)
})

it.each(['ja', 'en'])('keeps fallback text lighter than emphasis even in mixed content (%s)', locale => {
  applyDocumentLocale(locale)
  const styles = getComputedStyle(document.documentElement)
  const weight = (name: string) => Number(styles.getPropertyValue(name))

  // A family with only regular and bold faces selects bold above 500.
  expect(weight('--portal-weight-regular')).toBe(400)
  expect(weight('--portal-weight-medium')).toBe(500)
  expect(weight('--portal-weight-semibold')).toBeGreaterThan(500)
  expect(weight('--font-weight-normal')).toBe(weight('--portal-weight-regular'))
  expect(weight('--font-weight-medium')).toBe(weight('--portal-weight-medium'))
  expect(weight('--portal-sidebar-row-weight')).toBe(weight('--portal-weight-regular'))
  expect(weight('--portal-sidebar-action-weight')).toBe(weight('--portal-weight-regular'))
})

it('changes the preferred regional faces for shared glyphs when the UI language changes', () => {
  for (const [locale, apple, windows, linux] of [
    ['ja', 'Hiragino Sans', 'Yu Gothic UI', 'Noto Sans CJK JP'],
    ['zh', 'PingFang SC', 'Microsoft YaHei', 'Noto Sans CJK SC'],
    ['zh-hant', 'PingFang TC', 'Microsoft JhengHei', 'Noto Sans CJK TC'],
    ['ko', 'Apple SD Gothic Neo', 'Malgun Gothic', 'Noto Sans CJK KR']
  ]) {
    applyDocumentLocale(locale)
    const fallback = getComputedStyle(document.documentElement).getPropertyValue('--portal-font-fallback')
    for (const face of [apple, windows, linux]) {
      expect(fallback).toContain(face)
    }
  }
})
