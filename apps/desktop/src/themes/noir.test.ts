import { contrastRatio } from '@hermes/shared/color'
import { describe, expect, it } from 'vitest'

import { BUILTIN_THEMES, noirTheme } from './presets'

const channels = (hex: string) => {
  const match = /^#([0-9a-f]{2})([0-9a-f]{2})([0-9a-f]{2})$/i.exec(hex)

  if (!match) {
    throw new Error(`${hex} is not a six-digit hex`)
  }

  return match.slice(1).map(channel => Number.parseInt(channel, 16))
}

/** No channel may run ahead of the others by more than a rounding step: zero blue/indigo cast. */
const expectNeutral = (hex: string) => {
  const [r, g, b] = channels(hex)

  expect(Math.max(r!, g!, b!) - Math.min(r!, g!, b!), hex).toBeLessThanOrEqual(2)
}

describe('Noir is a true neutral pure-black theme', () => {
  it('ships in the built-in gallery under its own id', () => {
    expect(BUILTIN_THEMES.noir).toBe(noirTheme)
    expect(noirTheme.label).toBe('Noir')
  })

  it('paints dark surfaces with pure black and neutral graphite', () => {
    const dark = noirTheme.darkColors!

    expect(dark.background).toBe('#09090b')
    expect(dark.sidebarBackground).toBe('#09090b')
    expect(dark.popover).toBe('#141416')
    expect(dark.foreground).toBe('#f5f5f5')

    for (const hex of [
      dark.background,
      dark.sidebarBackground!,
      dark.card,
      dark.popover,
      dark.foreground,
      dark.border,
      dark.muted
    ]) {
      expectNeutral(hex)
    }
  })

  it('paints the window canvas true black (and white in light)', () => {
    expect(noirTheme.customCSS).toContain('--portal-skin-window: #ffffff;')
    expect(noirTheme.customCSS).toContain('--portal-skin-window: #000000;')
  })

  it('keeps its light pair neutral too', () => {
    for (const hex of [
      noirTheme.colors.background,
      noirTheme.colors.card,
      noirTheme.colors.popover,
      noirTheme.colors.foreground,
      noirTheme.colors.border,
      noirTheme.colors.sidebarBackground!
    ]) {
      expectNeutral(hex)
    }
  })

  it.each([noirTheme.colors, noirTheme.darkColors!])('keeps text readable on its surfaces', colors => {
    const pairs = [
      [colors.foreground, colors.background],
      [colors.mutedForeground, colors.background],
      [colors.mutedForeground, colors.card],
      [colors.primaryForeground, colors.primary],
      [colors.popoverForeground, colors.popover],
      [colors.secondaryForeground, colors.secondary],
      [colors.destructiveForeground, colors.destructive]
    ]

    for (const [foreground, background] of pairs) {
      expect(contrastRatio(foreground, background)).toBeGreaterThanOrEqual(4.5)
    }
  })
})
