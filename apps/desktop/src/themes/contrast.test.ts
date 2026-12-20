import { contrastRatio } from '@hermes/shared/color'
import { describe, expect, it } from 'vitest'

import { ensureContrastOklch } from './color'
import { getBaseColors } from './context'
import {
  auditDesktopTheme,
  auditThemeColors,
  enforceThemeColors,
  resolveColorHex,
  WCAG_AA_TEXT,
  WCAG_AA_UI
} from './contrast'
import { portalTheme } from './portal'
import { BUILTIN_THEME_LIST } from './presets'
import { retintTheme } from './retint'
import { skinToDesktopTheme } from './skin'
import { convertVscodeColorTheme } from './vscode'

describe('WCAG AA contrast baseline across all themes (HADESK-309)', () => {
  it('passes 4.5:1 text and 3.0:1 UI contrast across every built-in preset in light and dark modes', () => {
    const failures: Array<{ theme: string; mode: string; issues: ReturnType<typeof auditThemeColors> }> = []

    for (const theme of BUILTIN_THEME_LIST) {
      const report = auditDesktopTheme(theme)

      if (report.issues.light.length > 0) {
        failures.push({ theme: theme.name, mode: 'light', issues: report.issues.light })
      }

      if (report.issues.dark.length > 0) {
        failures.push({ theme: theme.name, mode: 'dark', issues: report.issues.dark })
      }
    }

    expect(failures).toEqual([])
  })

  it('auto-enforces WCAG AA on adversarial blue-on-blue Hermes-created YAML skins', () => {
    const hostile = skinToDesktopTheme({
      name: 'blue-on-blue',
      colors: {
        background: '#0d2f86',
        ui_text: '#2244aa',
        ui_accent: '#0053fd',
        banner_dim: '#1b3d96',
        ui_error: '#442255'
      }
    })

    expect(hostile).not.toBeNull()
    const report = auditDesktopTheme(hostile!)
    expect(report.passing).toBe(true)
    expect(report.issues.light).toEqual([])
    expect(report.issues.dark).toEqual([])
  })

  it('auto-enforces WCAG AA on imported low-contrast VS Code themes', () => {
    const result = convertVscodeColorTheme({
      name: 'Low Contrast Test',
      type: 'dark',
      colors: {
        'editor.background': '#102040',
        'editor.foreground': '#304878',
        'descriptionForeground': '#203860',
        'focusBorder': '#183880',
        'errorForeground': '#552030'
      }
    })

    const report = auditDesktopTheme(result.theme)
    expect(report.passing).toBe(true)
  })

  it('preserves WCAG AA across accent retinting', () => {
    const base = BUILTIN_THEME_LIST.find(t => t.name === 'nous')!

    for (const accent of ['#0053fd', '#facc15', '#10b981', '#ec4899', '#8b5cf6', '#f97316']) {
      const retinted = retintTheme(base, accent)
      const report = auditDesktopTheme(retinted)
      expect(report.passing, `retint ${accent}: ${JSON.stringify(report.issues)}`).toBe(true)
    }
  })

  it('flags themes with customCSS as unverifiable even when their palette passes', () => {
    const custom = skinToDesktopTheme({
      name: 'custom-css-skin',
      colors: { background: '#111111', ui_text: '#ffffff', ui_accent: '#60a5fa' },
      customCSS: '.foo { color: #222; }'
    })!

    const report = auditDesktopTheme(custom)
    expect(report.passing).toBe(true)
    expect(report.hasUnverifiableCustomCss).toBe(true)
  })

  it('leaves already-compliant palettes untouched and exports AA constants', () => {
    expect(WCAG_AA_TEXT).toBe(4.5)
    expect(WCAG_AA_UI).toBe(3.0)
    const portal = BUILTIN_THEME_LIST.find(t => t.name === 'portal')!
    expect(enforceThemeColors(portal.colors)).toBe(portal.colors)
  })

  it('enforces WCAG AA on synthesized light palettes for dark-only themes', () => {
    for (const name of ['midnight', 'ember', 'mono', 'slate', 'cyberpunk']) {
      const light = getBaseColors(name, 'light')
      expect(auditThemeColors(light), `synth light ${name}`).toEqual([])
    }
  })

  it('resolves mid-luminance dead-zone accent colors where neither white nor dark ink reaches 4.5:1', () => {
    const deadZone = skinToDesktopTheme({
      name: 'dead-zone',
      colors: {
        background: '#0d1117',
        ui_text: '#e6edf3',
        ui_accent: '#d04a4a',
        ui_error: '#d04a4a'
      }
    })!

    expect(auditDesktopTheme(deadZone).passing).toBe(true)
  })

  it.each(['#777777', '#888888'])(
    'reaches 4.5:1 by walking the opposite lightness direction to its endpoint (%s)',
    background => {
      // White itself tops out below AA on both grays (4.48:1 and 3.55:1), so the
      // only answer is the other end of the lightness axis.
      expect(contrastRatio('#ffffff', background)).toBeLessThan(WCAG_AA_TEXT)

      const enforced = ensureContrastOklch('#ffffff', background, WCAG_AA_TEXT)
      expect(contrastRatio(enforced, background)).toBeGreaterThanOrEqual(WCAG_AA_TEXT)

      const result = convertVscodeColorTheme({
        name: `Gray ${background}`,
        type: 'dark',
        colors: { 'editor.background': background, 'editor.foreground': '#ffffff' }
      })

      expect(auditDesktopTheme(result.theme).passing).toBe(true)
    }
  )

  it('flattens translucent ink over the backdrop before measuring it', () => {
    expect(resolveColorHex('rgba(0, 0, 0, 0.1)', '#ffffff')).toBe('#e6e6e6')
    expect(resolveColorHex('rgb(0 0 0 / 10%)', '#ffffff')).toBe('#e6e6e6')
    expect(resolveColorHex('#0000001a', '#ffffff')).toBe('#e5e5e5')
    expect(resolveColorHex('#000a', '#ffffff')).toBe('#555555')

    const report = auditDesktopTheme({
      ...portalTheme,
      colors: { ...portalTheme.colors, foreground: 'rgba(0, 0, 0, 0.1)' }
    })

    expect(report.passing).toBe(false)
    expect(report.issues.light.some(issue => issue.foregroundKey === 'foreground')).toBe(true)
  })

  it('reports a color it cannot measure as unverifiable rather than passing it', () => {
    const report = auditDesktopTheme({
      ...portalTheme,
      colors: { ...portalTheme.colors, mutedForeground: 'var(--no-such-ink)' }
    })

    expect(report.passing).toBe(true)
    expect(report.unverifiable.light).toContain('mutedForeground')
  })
})
