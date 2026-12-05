import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { type ThemeContextValue, ThemeProvider, useTheme } from './context'

const SKIN_KEY = 'hermes-desktop-theme-v2'

let seen: ThemeContextValue | null = null

function Probe() {
  seen = useTheme()

  return null
}

const mount = () =>
  render(
    <ThemeProvider>
      <Probe />
    </ThemeProvider>
  )

beforeEach(() => {
  window.localStorage.clear()
  $shellChoice.set(null)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  seen = null
})

it('uses the Unitalk default in both shells without saving a pick', () => {
  mount()
  expect(seen?.themeName).toBe('unitalk')
  expect(seen?.defaultThemeName).toBe('unitalk')

  act(() => $shellChoice.set(false))
  expect(seen?.themeName).toBe('unitalk')
  expect(seen?.defaultThemeName).toBe('unitalk')

  act(() => $shellChoice.set(true))
  expect(seen?.themeName).toBe('unitalk')
  expect(window.localStorage.getItem(SKIN_KEY)).toBeNull()
})

it('keeps an explicit pick in both shells', () => {
  mount()
  act(() => seen?.setTheme('forest'))
  expect(seen?.themeName).toBe('forest')

  act(() => $shellChoice.set(false))
  expect(seen?.themeName).toBe('forest')
  expect(seen?.defaultThemeName).toBe('unitalk')
})

it('lists the Unitalk skins in classic and adds Portal only in the redesign', () => {
  mount()
  expect(seen?.availableThemes.map(theme => theme.name)).toContain('portal')

  act(() => $shellChoice.set(false))
  expect(seen?.availableThemes.map(theme => theme.name)).toEqual([
    'microsoft',
    'apple',
    'google',
    'chatgpt',
    'claude',
    'grok',
    'github',
    'midnight',
    'noir',
    'slate',
    'forest',
    'unitalk'
  ])
})

it('paints a Portal pick as the classic default in classic and restores it with the redesign', () => {
  mount()
  act(() => seen?.setTheme('portal'))
  const stored = window.localStorage.getItem(SKIN_KEY)

  act(() => $shellChoice.set(false))
  expect(seen?.themeName).toBe('unitalk')
  expect(window.localStorage.getItem(SKIN_KEY)).toBe(stored)

  act(() => $shellChoice.set(true))
  expect(seen?.themeName).toBe('portal')
})

it('refuses the Portal skin as an explicit classic pick', () => {
  $shellChoice.set(false)
  mount()
  act(() => seen?.setTheme('portal'))
  expect(seen?.themeName).toBe('unitalk')
})
