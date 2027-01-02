import { act, cleanup, render } from '@testing-library/react'
import { useLayoutEffect } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import type { HermesConnection } from '@/global'
import {
  $connection,
  $selectedStoredSessionId,
  forgetSessionOwnerHintsForSession,
  setSessionOwnerHint
} from '@/store/session'

import { $backendCustomCSS, __resetBackendSkinSync } from './backend-sync'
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

  it('keeps a request with the chat that received it if focus moves before the next paint', () => {
    const home = 'saved-home-chat'
    const work = 'saved-work-chat'
    setSessionOwnerHint(home, { connectionId: 'local', profile: 'home', targetProfile: 'home' })
    setSessionOwnerHint(work, { connectionId: 'local', profile: 'work', targetProfile: 'work' })
    skinPref.assign('home', 'noir')
    modePref.assign('home', 'light')
    skinPref.assign('work', 'mono')
    modePref.assign('work', 'light')

    try {
      $selectedStoredSessionId.set(home)
      renderProbe()
      act(() => {
        requestTheme('midnight')
        requestMode('dark')
        $selectedStoredSessionId.set(work)
      })

      expect(skinPref.resolve('work')).toBe('mono')
      expect(modePref.resolve('work')).toBe('light')
      expect(skinPref.resolve('home')).toBe('midnight')
      expect(modePref.resolve('home')).toBe('dark')
    } finally {
      act(() => $selectedStoredSessionId.set(null))
      forgetSessionOwnerHintsForSession(home)
      forgetSessionOwnerHintsForSession(work)
    }
  })

  it('paints only the incoming palette when focus and the owner stylesheet change together', () => {
    const work = 'saved-work-chat'
    $connection.set({ mode: 'local', sharedPrimary: true } as HermesConnection)
    setSessionOwnerHint(work, { connectionId: 'local', profile: 'work', targetProfile: 'work' })
    skinPref.assign('work', 'midnight')
    skinPref.assign('default', 'noir')
    modePref.assign('default', 'dark')
    $backendCustomCSS.set({ noir: 'body { color: red; }' })

    const paints: string[] = []
    function PaletteReader() {
      ctx = useTheme()
      useLayoutEffect(() => {
        paints.push(cssVar('--theme-background-seed'))
      })

      return null
    }

    try {
      render(
        <ThemeProvider>
          <PaletteReader />
        </ThemeProvider>
      )
      paints.length = 0
      act(() => $selectedStoredSessionId.set(work))
      expect(ctx.themeName).toBe('midnight')
      expect(paints).toEqual([ctx.theme.colors.background])
    } finally {
      act(() => $selectedStoredSessionId.set(null))
      forgetSessionOwnerHintsForSession(work)
      act(() => $connection.set(null))
    }
  })

  it('holds transitions through the first paint even between two dark skins', () => {
    vi.useFakeTimers()
    try {
      skinPref.assign('default', 'noir')
      modePref.assign('default', 'dark')
      renderProbe()
      const root = window.document.documentElement
      delete root.dataset.themeSwitching
      act(() => ctx.setTheme('midnight'))
      vi.advanceTimersToNextFrame()
      expect(root.dataset.themeSwitching).toBeDefined()
      act(() => ctx.setTheme('noir'))
      vi.advanceTimersToNextFrame()
      expect(root.dataset.themeSwitching).toBeDefined()
      vi.advanceTimersToNextFrame()
      expect(root.dataset.themeSwitching).toBeUndefined()
    } finally {
      vi.useRealTimers()
    }
  })

  it.each([null, 'noir'])('keeps a late Marketplace pick in Work with fallback %s', fallback => {
    const work = 'saved-work-chat'
    $connection.set({ mode: 'local', sharedPrimary: true } as HermesConnection)
    setSessionOwnerHint(work, { connectionId: 'local', profile: 'work', targetProfile: 'work' })
    if (fallback) {
      skinPref.assign('work', 'mono')
      skinPref.assign('default', fallback)
    }

    try {
      $selectedStoredSessionId.set(work)
      renderProbe()
      const onInstalled = ctx.setTheme
      act(() => $selectedStoredSessionId.set(null))
      const initial = ctx.themeName
      act(() => onInstalled('midnight'))

      expect(ctx.themeName).toBe(initial)
      act(() => $selectedStoredSessionId.set(work))
      expect(ctx.themeName).toBe('midnight')
      act(() => $selectedStoredSessionId.set(null))
      expect(ctx.themeName).toBe(initial)
      expect(skinPref.stored('default')).toBe(fallback)
    } finally {
      act(() => $selectedStoredSessionId.set(null))
      forgetSessionOwnerHintsForSession(work)
      act(() => $connection.set(null))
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
      act(() => dispose())
    }
  })
})
