// @vitest-environment jsdom
import { contrastRatio, mix } from '@hermes/shared/color'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import { isSharedPreferenceKey } from '@/lib/ui-preferences/keys'

import {
  bindDesktopMetrics,
  captureDesktopMetricsGate,
  DESKTOP_METRICS_STATE_KEY,
  persistDesktopMetricsForTests,
  resetDesktopMetricsForTests
} from './desktop-metrics'
import { immediateMetricsLocks, setMetricsGate } from './desktop-metrics-test-locks'
import { pickPortalAccent, PORTAL_ACCENTS } from './portal-accent'
import { $shellChoice } from './shell-variant'

function recorded(): string {
  persistDesktopMetricsForTests()

  return Array.from({ length: window.localStorage.length }, (_, i) => window.localStorage.key(i) ?? '')
    .filter(key => key.startsWith(DESKTOP_METRICS_STATE_KEY))
    .map(key => window.localStorage.getItem(key))
    .join('')
}

/** One page load: the store reads what this browser kept. */
async function load() {
  vi.resetModules()

  return import('./portal-accent')
}

beforeEach(() => {
  immediateMetricsLocks()
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  $apiRequestScope.set({ connectionId: 'gateway', profile: 'default' })
  bindDesktopMetrics(null, 'gateway|default')
  $shellChoice.set(true)
})

afterEach(() => {
  vi.unstubAllGlobals()
  delete document.documentElement.dataset.portalAccent
  resetDesktopMetricsForTests()
})

describe('the redesign’s accent', () => {
  it('starts on the blue, paints a pick on <html> at once, and keeps it for the next visit', async () => {
    const first = await load()
    const stop = first.installPortalAccentAttribute()
    expect(document.documentElement.dataset.portalAccent).toBeUndefined()

    first.pickPortalAccent('violet')
    expect(document.documentElement.dataset.portalAccent).toBe('violet')
    stop()

    const second = await load()
    second.installPortalAccentAttribute()
    expect(second.$portalAccent.get()).toBe('violet')

    second.pickPortalAccent('blue')
    expect(document.documentElement.dataset.portalAccent).toBeUndefined()
  })

  it('is saved where the light / dark mode is: a machine-level preference that moves with the account', async () => {
    const { PORTAL_ACCENT_KEY } = await load()

    expect(isSharedPreferenceKey(PORTAL_ACCENT_KEY)).toBe(true)
    expect(isSharedPreferenceKey('hermes-desktop-mode-v1')).toBe(true)
  })

  it('previews locally, persists a custom pick and clears the custom ink on a preset', async () => {
    const first = await load()
    const root = document.documentElement
    const stop = first.installPortalAccentAttribute()
    first.$accentPreview.set('#ae77ff')
    expect(root.style.getPropertyValue('--portal-custom-fill')).toBe('#ae77ff')
    expect(first.$portalAccent.get()).toBe('blue')
    first.$accentPreview.set(null)
    expect(root.dataset.portalAccent).toBeUndefined()

    first.pickPortalAccent('#ae77ff')
    expect((await load()).$portalAccent.get()).toBe('#ae77ff')
    first.pickPortalAccent('orange')
    expect(root.style.getPropertyValue('--portal-custom-fill')).toBe('')
    stop()
  })

  it('keeps custom brand ink readable over the tinted selections in both modes', async () => {
    const first = await load()
    const root = document.documentElement
    const stop = first.installPortalAccentAttribute()

    for (const accent of ['#ae77ff', '#888888', '#ff0000'] as const) {
      first.pickPortalAccent(accent)
      const lightInk = root.style.getPropertyValue('--portal-custom-light')
      const darkInk = root.style.getPropertyValue('--portal-custom-dark')
      expect(contrastRatio(lightInk, mix('#f2f2f2', accent, 0.12))).toBeGreaterThanOrEqual(4.5)
      expect(contrastRatio(darkInk, mix('#0b0b24', accent, 0.25))).toBeGreaterThanOrEqual(4.5)
    }

    stop()
  })

  it('reads a damaged stored value as the blue', async () => {
    window.localStorage.setItem('hermes.desktop.portalAccent.v1', 'chartreuse')

    expect((await load()).$portalAccent.get()).toBe('blue')
  })

  it('counts a pick by its colour’s code, behind consent', async () => {
    pickPortalAccent('pink')
    expect(recorded()).toBe('')

    await setMetricsGate(captureDesktopMetricsGate, 'on')
    pickPortalAccent('orange')
    pickPortalAccent('orange')

    expect(recorded()).toContain('"ia.theme_pick.color_orange|click":1')
  })

  it('counts every one of the eight colours, the bright ones included', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    for (const accent of PORTAL_ACCENTS.filter(accent => accent !== 'blue')) {
      pickPortalAccent(accent)
      expect(recorded()).toContain(`"ia.theme_pick.color_${accent}|click":1`)
    }
  })

  it('migrates the retired atom pick: read as salmon, never saved back', async () => {
    window.localStorage.setItem('hermes.desktop.portalAccent.v1', 'atom')

    const { $portalAccent, installPortalAccentAttribute, PORTAL_ACCENT_KEY } = await load()
    expect($portalAccent.get()).toBe('salmon')
    const stop = installPortalAccentAttribute()
    expect(document.documentElement.dataset.portalAccent).toBe('salmon')
    stop()

    // Re-saving under the retired name is impossible: the type has no atom, and the
    // next real pick overwrites the stored string with its own code.
    expect(PORTAL_ACCENTS.includes('atom' as never)).toBe(false)
    $portalAccent.set('violet')
    expect(window.localStorage.getItem(PORTAL_ACCENT_KEY)).toBe('violet')
    $portalAccent.set('salmon')
    expect(window.localStorage.getItem(PORTAL_ACCENT_KEY)).toBe('salmon')
  })

  it('emits the salmon pick under its new code, not the retired atom id', async () => {
    await setMetricsGate(captureDesktopMetricsGate, 'on')

    pickPortalAccent('salmon')
    expect(recorded()).toContain('"ia.theme_pick.color_salmon|click":1')
    expect(recorded()).not.toContain('color_atom')
  })
})
