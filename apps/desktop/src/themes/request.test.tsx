import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'

import { __resetBackendSkinSync } from './backend-sync'
import { modePref, skinPref, ThemeProvider, useTheme } from './context'
import { midnightTheme } from './presets'
import { requestMode, requestTheme } from './request'
import type { DesktopTheme } from './types'
import { THEMES_AREA } from './user-themes'

const cssVar = (name: string) => window.document.documentElement.style.getPropertyValue(name)

describe('requestTheme', () => {
  let ctx: ReturnType<typeof useTheme>

  function Probe() {
    ctx = useTheme()

    return null
  }

  const renderProbe = () =>
    render(
      <ThemeProvider>
        <Probe />
      </ThemeProvider>
    )

  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
  })

  afterEach(cleanup)

  it('switches the painted theme from outside React', () => {
    renderProbe()

    let accepted = false
    act(() => {
      accepted = requestTheme('mono')
    })

    expect(accepted).toBe(true)
    expect(ctx.themeName).toBe('mono')
  })

  // The imperative door must land in the same place the React one does, or a
  // plugin-driven switch would evaporate on the next profile read.
  it('persists per profile like a manual pick', () => {
    renderProbe()

    act(() => void requestTheme('midnight'))

    expect(skinPref.resolve('default')).toBe('midnight')
  })

  it('switches and persists light/dark from outside React', () => {
    renderProbe()

    act(() => requestMode('dark'))

    expect(ctx.mode).toBe('dark')
    expect(modePref.resolve('default')).toBe('dark')
  })

  it('paints bounded Portal tokens only while their theme is painted', () => {
    const theme: DesktopTheme = {
      ...midnightTheme,
      name: 'ink',
      portal: {
        controlRadius: 0,
        composerRadius: 14,
        titleTracking: -0.5,
        compactSpacing: 10,
        fastMs: 95,
        baseMs: Number.NaN,
        slowMs: -1,
        cardRadius: 999,
        divider: '#aabbcc',
        floatingShadow: 'none',
        composerShadow: 'raised'
      }
    }
    const dispose = registry.register({ area: THEMES_AREA, data: theme, id: 'ink' })
    try {
      renderProbe()
      act(() => ctx.previewTheme('ink', 'light'))
      expect(cssVar('--portal-radius-control')).toBe('0px')
      expect(cssVar('--portal-radius-composer')).toBe('14px')
      expect(cssVar('--portal-tracking-title')).toBe('-0.5px')
      expect(cssVar('--portal-space-compact')).toBe('10px')
      expect(cssVar('--theme-portal-fast')).toBe('95ms')
      expect(cssVar('--theme-portal-base')).toBe('')
      expect(cssVar('--theme-portal-slow')).toBe('')
      expect(cssVar('--portal-radius-card')).toBe('')
      expect(cssVar('--portal-stroke-divider')).toBe('#aabbcc')
      expect(cssVar('--portal-shadow-floating')).toBe('none')
      expect(cssVar('--portal-shadow-composer')).toContain('var(--portal-raw-shadow-20)')
      act(() => ctx.clearThemePreview())
      expect(cssVar('--portal-radius-control')).toBe('')
      expect(cssVar('--theme-portal-fast')).toBe('')
      act(() => void requestTheme('ink'))
      act(() => requestMode('dark'))
      expect(cssVar('--portal-space-compact')).toBe('10px')
      act(() => void requestTheme('mono'))
      expect(cssVar('--portal-stroke-divider')).toBe('')
      expect(cssVar('--portal-shadow-floating')).toBe('')
    } finally {
      dispose()
    }
  })

  it('refuses a name that does not resolve, leaving the appearance untouched', () => {
    renderProbe()

    act(() => void requestTheme('mono'))
    const painted = cssVar('--theme-foreground')

    let accepted = true
    act(() => {
      accepted = requestTheme('a-theme-nobody-installed')
    })

    expect(accepted).toBe(false)
    expect(ctx.themeName).toBe('mono')
    expect(cssVar('--theme-foreground')).toBe(painted)
  })

  // The whole plugin loop: contribute a palette through THEMES_AREA, then
  // activate it on an event with no component in scope.
  it('activates a theme contributed through the registry', () => {
    const zeus: DesktopTheme = { ...midnightTheme, description: 'Zeus', label: 'Zeus', name: 'zeus' }
    const dispose = registry.register({ area: THEMES_AREA, data: zeus, id: 'zeus' })

    renderProbe()

    let accepted = false
    act(() => {
      accepted = requestTheme('zeus')
    })

    expect(accepted).toBe(true)
    expect(ctx.themeName).toBe('zeus')

    dispose()
  })
})
