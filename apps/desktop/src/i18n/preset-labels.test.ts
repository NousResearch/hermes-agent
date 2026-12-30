import { expect, it } from 'vitest'

import { COMPLETION_SOUND_VARIANTS } from '@/lib/completion-sound'
import { BUILTIN_THEME_LIST } from '@/themes/presets'

import { BUNDLED_LOCALES } from './catalog'
import { TEST_CATALOGS } from './catalogs.test-util'

it.each(BUNDLED_LOCALES)('covers all built-in preset labels in %s', locale => {
  const labels = TEST_CATALOGS[locale].presetLabels
  for (const { name, description } of BUILTIN_THEME_LIST) {
    expect(labels.themes[name]).toBeTruthy()
    if (locale === 'en') {expect(labels.themes[name]).toBe(description)}
  }
  for (const { id, name } of COMPLETION_SOUND_VARIANTS) {
    expect(labels.sounds[id]).toBeTruthy()
    if (locale === 'en') {expect(labels.sounds[id]).toBe(name)}
  }
  for (const id of ['sidebar-left', 'sidebar-right', 'basic', 'focus', 'default', 'quad', 'terminal-deck'])
    {expect(labels.layouts[id]).toBeTruthy()}
})
