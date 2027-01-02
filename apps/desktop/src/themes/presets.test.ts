import { describe, expect, it } from 'vitest'

import { BUILTIN_THEME_LIST, DEFAULT_TYPOGRAPHY, emberTheme, nousTheme } from './presets'
import type { DesktopTheme } from './types'

// #40364: none of the UI text/mono fonts carry emoji glyphs, so every font
// stack must end with a color-emoji fallback or emoji render as tofu on
// platforms whose default font lacks them (e.g. Linux).
describe('theme typography emoji fallback (#40364)', () => {
  const stacks: Array<[string, string]> = [
    ['DEFAULT_TYPOGRAPHY.fontSans', DEFAULT_TYPOGRAPHY.fontSans],
    ['DEFAULT_TYPOGRAPHY.fontMono', DEFAULT_TYPOGRAPHY.fontMono],
    // A theme may override only fontMono (fontSans then falls back to the
    // default, which already carries the emoji stack), so skip undefined.
    ...BUILTIN_THEME_LIST.flatMap(theme =>
      (
        [
          [`${theme.name}.fontSans`, theme.typography?.fontSans],
          [`${theme.name}.fontMono`, theme.typography?.fontMono]
        ] as Array<[string, string | undefined]>
      ).filter((entry): entry is [string, string] => typeof entry[1] === 'string')
    )
  ]

  it.each(stacks)('%s includes a color-emoji font', (_label, stack) => {
    expect(stack).toMatch(/Apple Color Emoji|Segoe UI Emoji|Noto Color Emoji|(^|,\s*)emoji\b/)
  })
})

describe('theme typography Latin Extended fallback (#61392)', () => {
  const monoStacks: Array<[string, string]> = [
    ['DEFAULT_TYPOGRAPHY.fontMono', DEFAULT_TYPOGRAPHY.fontMono],
    ...BUILTIN_THEME_LIST.map(
      theme =>
        [
          `${theme.name}.effectiveFontMono`,
          theme.typography?.fontMono ?? nousTheme.typography?.fontMono ?? DEFAULT_TYPOGRAPHY.fontMono
        ] as [string, string]
    )
  ]

  it.each(monoStacks)('%s falls back to bundled JetBrains Mono before generic fonts', (_label, stack) => {
    const jetbrains = stack.indexOf('JetBrains Mono')

    expect(jetbrains).toBeGreaterThanOrEqual(0)

    const genericIndexes = [
      stack.indexOf('ui-monospace'),
      stack.indexOf('monospace'),
      stack.indexOf('Apple Color Emoji'),
      stack.indexOf('Segoe UI Emoji'),
      stack.indexOf('Noto Color Emoji')
    ].filter(index => index >= 0)

    expect(genericIndexes.length).toBeGreaterThan(0)
    expect(jetbrains).toBeLessThan(Math.min(...genericIndexes))
  })
})

// Skins inherit typography they do not set (see `applyTheme` in context.tsx), so
// a URL left on Nous is fetched by every skin without one of its own. Resolve the
// merge the way the app does rather than checking each declaration alone.
describe('theme typography font stylesheets', () => {
  const effectiveFontUrl = (theme: DesktopTheme) =>
    ({ ...DEFAULT_TYPOGRAPHY, ...nousTheme.typography, ...theme.typography }).fontUrl

  const localThemes = BUILTIN_THEME_LIST.filter(theme => theme !== emberTheme)

  it('covers a skin that inherits the Nous typography', () => {
    expect(localThemes.some(theme => theme.typography === undefined)).toBe(true)
  })

  it.each(localThemes.map(theme => [theme.name, theme] as const))(
    '%s requests no external stylesheet',
    (_name, theme) => {
      expect(effectiveFontUrl(theme)).toBeFalsy()
    }
  )

  it('ember keeps its explicit IBM Plex Mono stylesheet', () => {
    expect(effectiveFontUrl(emberTheme)).toContain('IBM+Plex+Mono')
  })
})

describe('theme typography Thai script fallback (HADESK-266)', () => {
  const thaiFamilies = ['Noto Sans Thai', 'Sukhumvit Set', 'Thonburi', 'Leelawadee UI']

  // A theme may override only fontMono (fontSans then falls back to the
  // default, which already carries the Thai families), so test the stack each
  // skin actually renders with — the portal shell included.
  const sansStacks: Array<[string, string]> = [
    ['DEFAULT_TYPOGRAPHY.fontSans', DEFAULT_TYPOGRAPHY.fontSans],
    ...BUILTIN_THEME_LIST.map(
      theme =>
        [
          `${theme.name}.effectiveFontSans`,
          theme.typography?.fontSans ?? DEFAULT_TYPOGRAPHY.fontSans
        ] as [string, string]
    )
  ]

  it.each(sansStacks)('%s places Thai sans-serif fallbacks before generic families', (label, stack) => {
    // Cyberpunk's sans stack falls back through the mono chain, so `monospace`
    // is the generic family that follows its Thai faces.
    const genericIndexes = ['system-ui', 'sans-serif', 'monospace']
      .map(face => stack.indexOf(face))
      .filter(index => index >= 0)

    expect(genericIndexes.length).toBeGreaterThan(0)

    const genericIdx = Math.min(...genericIndexes)

    for (const face of thaiFamilies) {
      const idx = stack.indexOf(face)

      expect(idx, `${face} missing from ${label}`).toBeGreaterThanOrEqual(0)
      expect(idx, `${face} must precede the generic families in ${label}`).toBeLessThan(genericIdx)
    }
  })
})
