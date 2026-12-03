import { contrastRatio, relativeLuminance } from '@hermes/shared/color'
import { afterEach, describe, expect, it } from 'vitest'

import { isSharedPreferenceKey } from '@/lib/ui-preferences/keys'
import { applyAppearance } from '@/store/appearance-apply'
import {
  activeDarkVariant,
  DARK_VARIANT_KEY,
  persistDarkVariant,
  PROFILE_DARK_VARIANTS_KEY,
  resolveEffectiveDarkVariant,
  storedDarkVariant
} from '@/store/dark-variant'

import {
  $baseColorOverride,
  activeBaseColor,
  BASE_COLOR_KEY,
  persistBaseColor,
  PROFILE_BASE_COLORS_KEY,
  setBaseColorOverride
} from './base-color'
import { hexToOklch } from './color'
import type {
  DARK_VARIANTS} from './precision-studio';
import {
  apcaLc,
  BASE_COLOR_SWATCHES,
  buildPrecisionStudioCustomCSS,
  DEFAULT_BASE_COLOR_HEX,
  derivePrecisionPalette,
  deriveSurfaceLadder,
  PORTAL_ACCENT_HEX,
  PRECISION_STUDIO_THEME_NAME,
  resolveBaseColorPick
} from './precision-studio'
import { BUILTIN_THEMES, defaultSkinName, skinInShell } from './presets'

const EXTREME_BASES = [
  ...BASE_COLOR_SWATCHES.map(swatch => swatch.hex),
  '#ff0000',
  '#00ff00',
  '#0000ff',
  '#ffff00',
  '#ff00ff',
  '#00ffff',
  '#fafafa',
  '#050505',
  '#808080'
]

const ACCENT_MATRIX = [
  ...Object.values(PORTAL_ACCENT_HEX),
  '#0000f2',
  '#000000',
  '#ffffff',
  '#ff0000',
  '#00ff00'
]

const MODE_VARIANT_MATRIX: ReadonlyArray<{ mode: 'light' | 'dark'; variant: (typeof DARK_VARIANTS)[number] }> = [
  { mode: 'light', variant: 'default' },
  { mode: 'dark', variant: 'default' },
  { mode: 'dark', variant: 'dimmed' },
  { mode: 'dark', variant: 'high-contrast' }
]

afterEach(() => {
  window.localStorage.clear()
  setBaseColorOverride(null)
})

describe('Precision Studio surface ladder & contrast guardrails', () => {
  it('derives strictly monotonic, low-chroma neutral surfaces for every base colour including extremes', () => {
    for (const baseHex of EXTREME_BASES) {
      for (const { mode, variant } of MODE_VARIANT_MATRIX) {
        const ladder = deriveSurfaceLadder(baseHex, mode, variant)

        const order =
          mode === 'dark'
            ? [ladder.inset, ladder.canvas, ladder.sidebar, ladder.stage, ladder.card, ladder.control, ladder.elevated]
            : [ladder.inset, ladder.canvas, ladder.sidebar, ladder.stage, ladder.card, ladder.elevated]

        for (let i = 1; i < order.length; i += 1) {
          const prevY = relativeLuminance(order[i - 1]) ?? -1
          const currY = relativeLuminance(order[i]) ?? -1

          expect(currY, `${mode}/${variant} ${baseHex} step ${i}: ${order[i - 1]} -> ${order[i]}`).toBeGreaterThan(
            prevY
          )
        }

        const chromaCap = mode === 'dark' ? (variant === 'high-contrast' ? 0.016 : 0.026) : 0.024

        for (const [name, hex] of Object.entries(ladder)) {
          const lch = hexToOklch(hex)

          expect(lch, `${mode}/${variant} ${baseHex} ${name}`).not.toBeNull()
          expect(lch!.c, `${mode}/${variant} ${baseHex} ${name} (${hex}) chroma`).toBeLessThanOrEqual(chromaCap)
        }
      }
    }
  })

const THRESHOLDS = {
  standard: {
    primaryWcag: 9.0,
    primaryApca: 85,
    secondaryWcag: 5.5,
    secondaryApca: 60,
    tertiaryWcag: 4.5,
    tertiaryApca: 42,
    disabledApca: 30,
    focusWcag: 3.0,
    fieldWcag: 3.0,
    strongWcag: 3.5,
    brandFillWcag: 3.0,
    brandInkWcag: 4.5,
    brandInkApca: 60,
    onBrandWcag: 4.5
  },
  hcDark: {
    primaryWcag: 12.0,
    primaryApca: 95,
    secondaryWcag: 7.5,
    secondaryApca: 75,
    tertiaryWcag: 5.5,
    tertiaryApca: 55,
    disabledApca: 36,
    focusWcag: 4.5,
    fieldWcag: 4.5,
    strongWcag: 6.0,
    brandFillWcag: 4.5,
    brandInkWcag: 7.0,
    brandInkApca: 75,
    onBrandWcag: 7.0
  }
} as const

function assertPaletteMeetsDualGate(
  baseHex: string,
  accentHex: string,
  mode: 'light' | 'dark',
  variant: (typeof DARK_VARIANTS)[number]
): void {
  const p = derivePrecisionPalette(baseHex, accentHex, mode, variant)
  const label = `${mode}/${variant} base=${baseHex} accent=${accentHex}`
  const gate = mode === 'dark' && variant === 'high-contrast' ? THRESHOLDS.hcDark : THRESHOLDS.standard
  const allSurfaces = [p.surfaces.canvas, p.surfaces.sidebar, p.surfaces.stage, p.surfaces.card, p.surfaces.elevated]
  const panelSurfaces = [p.surfaces.sidebar, p.surfaces.stage, p.surfaces.card, p.surfaces.elevated]

  for (const surface of allSurfaces) {
    expect(contrastRatio(p.text.primary, surface) ?? 0, `${label} primary wcag`).toBeGreaterThanOrEqual(gate.primaryWcag)
    expect(Math.abs(apcaLc(p.text.primary, surface)), `${label} primary apca`).toBeGreaterThanOrEqual(gate.primaryApca)
    expect(contrastRatio(p.text.secondary, surface) ?? 0, `${label} secondary wcag`).toBeGreaterThanOrEqual(gate.secondaryWcag)
    expect(Math.abs(apcaLc(p.text.secondary, surface)), `${label} secondary apca`).toBeGreaterThanOrEqual(gate.secondaryApca)
    expect(contrastRatio(p.text.tertiary, surface) ?? 0, `${label} tertiary wcag`).toBeGreaterThanOrEqual(gate.tertiaryWcag)
    expect(Math.abs(apcaLc(p.text.tertiary, surface)), `${label} tertiary apca`).toBeGreaterThanOrEqual(gate.tertiaryApca)
    expect(Math.abs(apcaLc(p.text.disabled, surface)), `${label} disabled apca`).toBeGreaterThanOrEqual(gate.disabledApca)
    expect(contrastRatio(p.brand.focusRing, surface) ?? 0, `${label} focusRing wcag`).toBeGreaterThanOrEqual(gate.focusWcag)
  }

  for (const surface of panelSurfaces) {
    expect(contrastRatio(p.borders.field, surface) ?? 0, `${label} field border wcag`).toBeGreaterThanOrEqual(gate.fieldWcag)
    expect(contrastRatio(p.borders.strong, surface) ?? 0, `${label} strong border wcag`).toBeGreaterThanOrEqual(gate.strongWcag)
    expect(contrastRatio(p.brand.fill, surface) ?? 0, `${label} brand fill vs panel`).toBeGreaterThanOrEqual(gate.brandFillWcag)
    expect(contrastRatio(p.brand.ink, surface) ?? 0, `${label} brand ink wcag`).toBeGreaterThanOrEqual(gate.brandInkWcag)
    expect(Math.abs(apcaLc(p.brand.ink, surface)), `${label} brand ink apca`).toBeGreaterThanOrEqual(gate.brandInkApca)
  }

  expect(contrastRatio(p.brand.onBrand, p.brand.fill) ?? 0, `${label} onBrand rest`).toBeGreaterThanOrEqual(gate.onBrandWcag)
  expect(contrastRatio(p.brand.onBrand, p.brand.hover) ?? 0, `${label} onBrand hover`).toBeGreaterThanOrEqual(gate.onBrandWcag)
  expect(contrastRatio(p.brand.onBrand, p.brand.pressed) ?? 0, `${label} onBrand pressed`).toBeGreaterThanOrEqual(gate.onBrandWcag)
}

  it('meets WCAG 2.2 AA and APCA Lc targets across the full base x accent x mode/variant grid', () => {
    for (const baseHex of EXTREME_BASES) {
      for (const accentHex of ACCENT_MATRIX) {
        for (const { mode, variant } of MODE_VARIANT_MATRIX) {
          assertPaletteMeetsDualGate(baseHex, accentHex, mode, variant)
        }
      }
    }
  })

  it('produces distinctly lifted dimmed surfaces and crisp dark HC surfaces', () => {
    const def = deriveSurfaceLadder(DEFAULT_BASE_COLOR_HEX, 'dark', 'default')
    const dimmed = deriveSurfaceLadder(DEFAULT_BASE_COLOR_HEX, 'dark', 'dimmed')
    const hc = deriveSurfaceLadder(DEFAULT_BASE_COLOR_HEX, 'dark', 'high-contrast')

    expect(relativeLuminance(dimmed.stage)!).toBeGreaterThan(relativeLuminance(def.stage)!)
    expect(relativeLuminance(hc.canvas)!).toBeLessThan(relativeLuminance(def.canvas)!)
  })
})

describe('Base colour & dark variant persistence and sync', () => {
  it('resolves preset swatches, custom hexes, and resets cleanly', () => {
    expect(resolveBaseColorPick('default')).toEqual({ id: null, hex: DEFAULT_BASE_COLOR_HEX })
    expect(resolveBaseColorPick('slate')).toEqual({ id: null, hex: DEFAULT_BASE_COLOR_HEX })
    expect(resolveBaseColorPick('warm-stone')).toEqual({ id: 'warm-stone', hex: '#1d1a17' })
    expect(resolveBaseColorPick('#a1b2c3')).toEqual({ id: 'custom:#a1b2c3', hex: '#a1b2c3' })
    expect(resolveBaseColorPick('custom:#345')).toEqual({ id: 'custom:#334455', hex: '#334455' })
    expect(resolveBaseColorPick('not-a-color')).toBeUndefined()
  })

  it('persists base colours per profile, supports live override preview, and shares keys with Webapp sync', () => {
    expect(activeBaseColor('default')).toEqual({ id: null, hex: DEFAULT_BASE_COLOR_HEX })

    setBaseColorOverride('#ff6600')
    expect($baseColorOverride.get()).toBe('#ff6600')

    expect(persistBaseColor('pine', 'work')).toBe(true)
    expect($baseColorOverride.get()).toBeNull()
    expect(activeBaseColor('work')).toEqual({ id: 'pine', hex: '#131b17' })

    expect(persistBaseColor('#223344', 'personal')).toBe(true)
    expect(activeBaseColor('personal')).toEqual({ id: 'custom:#223344', hex: '#223344' })
    expect(activeBaseColor('work')).toEqual({ id: 'pine', hex: '#131b17' })

    expect(persistBaseColor('invalid-color', 'work')).toBe(false)
    expect(activeBaseColor('work')).toEqual({ id: 'pine', hex: '#131b17' })

    expect(persistBaseColor(null, 'work')).toBe(true)
    expect(activeBaseColor('work')).toEqual({ id: null, hex: DEFAULT_BASE_COLOR_HEX })

    expect(isSharedPreferenceKey(BASE_COLOR_KEY)).toBe(true)
    expect(isSharedPreferenceKey(PROFILE_BASE_COLORS_KEY)).toBe(true)
    expect(isSharedPreferenceKey(DARK_VARIANT_KEY)).toBe(true)
    expect(isSharedPreferenceKey(PROFILE_DARK_VARIANTS_KEY)).toBe(true)
  })

  it('persists dark variants per profile and honors prefers-contrast: more when unset', () => {
    expect(storedDarkVariant('default')).toBeNull()
    expect(resolveEffectiveDarkVariant(null, false)).toBe('default')
    expect(resolveEffectiveDarkVariant(null, true)).toBe('high-contrast')
    expect(resolveEffectiveDarkVariant('dimmed', true)).toBe('dimmed')

    persistDarkVariant('dimmed', 'work')
    expect(activeDarkVariant(false, 'work')).toBe('dimmed')
    expect(activeDarkVariant(true, 'work')).toBe('dimmed')

    persistDarkVariant('high-contrast', 'personal')
    expect(activeDarkVariant(false, 'personal')).toBe('high-contrast')
    expect(activeDarkVariant(false, 'work')).toBe('dimmed')

    persistDarkVariant('default', 'work')
    expect(storedDarkVariant('work')).toBeNull()
  })

  it('validates and applies baseColor and darkVariant through applyAppearance', () => {
    const ok = applyAppearance({ baseColor: 'warm-stone', darkVariant: 'dimmed' })

    expect(ok).toEqual({ applied: { baseColor: 'warm-stone', darkVariant: 'dimmed' }, success: true })
    expect(activeBaseColor().id).toBe('warm-stone')
    expect(activeDarkVariant(false)).toBe('dimmed')

    const badBase = applyAppearance({ baseColor: 'neon-garbage' })

    expect(badBase.success).toBe(false)
  })

  it('registers Precision Studio cleanly without changing default skins or leaking CSS onto Portal', () => {
    expect(BUILTIN_THEMES[PRECISION_STUDIO_THEME_NAME]).toBeDefined()
    expect(defaultSkinName(true)).toBe('portal')
    expect(defaultSkinName(false)).toBe('nous')
    expect(skinInShell(PRECISION_STUDIO_THEME_NAME, true)).toBe(true)
    expect(skinInShell(PRECISION_STUDIO_THEME_NAME, false)).toBe(true)

    const css = buildPrecisionStudioCustomCSS(
      derivePrecisionPalette(DEFAULT_BASE_COLOR_HEX, PORTAL_ACCENT_HEX.blue, 'dark', 'default')
    )

    expect(css).toContain(":root[data-shell='portal'][data-custom-skin]")
    expect(css).toContain('--portal-surface-canvas:')
    expect(css).toContain('--portal-sidebar-background:')
    expect(css).toContain('--portal-sidebar-panel-background:')
    expect(css).toContain('--portal-page-sidebar-background:')
    expect(css).toContain('--portal-surface-stage:')
    expect(css).toContain('--portal-surface-stage-veil-conversation:')
    expect(css).toContain('--portal-page-background:')
    expect(css).toContain('--portal-settings-card:')
    expect(css).toContain('--portal-composer-fill:')
    expect(css).toContain('--portal-focus-ring-knockout:')
    expect(css).toContain('.portal-composer-edge')
    expect(css).not.toContain('--portal-spectrum-red')
  })

  it('visibly tints canvas, left sidebar, stage, and cards differently across Graphite, Pine, and Warm Stone', () => {
    const graphite = derivePrecisionPalette('#161618', PORTAL_ACCENT_HEX.blue, 'dark', 'default')
    const pine = derivePrecisionPalette('#131b17', PORTAL_ACCENT_HEX.blue, 'dark', 'default')
    const warmStone = derivePrecisionPalette('#1d1a17', PORTAL_ACCENT_HEX.blue, 'dark', 'default')

    for (const key of ['canvas', 'sidebar', 'stage', 'card'] as const) {
      expect(pine.surfaces[key], `pine vs graphite ${key}`).not.toBe(graphite.surfaces[key])
      expect(warmStone.surfaces[key], `warm-stone vs graphite ${key}`).not.toBe(graphite.surfaces[key])
      expect(pine.surfaces[key], `pine vs warm-stone ${key}`).not.toBe(warmStone.surfaces[key])
    }

    // Graphite stays achromatic; Pine and Warm Stone carry distinct low-chroma hues on canvas + sidebar.
    expect(hexToOklch(graphite.surfaces.canvas)!.c).toBeLessThan(0.002)
    expect(hexToOklch(pine.surfaces.canvas)!.c).toBeGreaterThanOrEqual(0.012)
    expect(hexToOklch(pine.surfaces.sidebar)!.c).toBeGreaterThanOrEqual(0.012)
    expect(hexToOklch(warmStone.surfaces.canvas)!.c).toBeGreaterThanOrEqual(0.012)
    expect(hexToOklch(warmStone.surfaces.sidebar)!.c).toBeGreaterThanOrEqual(0.012)
  })
})
