import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { type ThemeContextValue, ThemeProvider, useTheme } from './context'
import { portalTheme } from './portal'
import { installUserTheme, removeUserTheme } from './user-themes'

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
  delete window.document.documentElement.dataset.customSkin
  seen = null
})

it('leaves the default Portal skin without a custom-skin switch', () => {
  mount()

  expect(seen?.themeName).toBe('portal')
  expect(window.document.documentElement.dataset.hermesTheme).toBe('portal')
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
})

it('marks every non-Portal skin, both modes, and clears it when Portal returns', () => {
  mount()

  act(() => seen?.setTheme('everforest'))
  expect(window.document.documentElement.dataset.hermesTheme).toBe('everforest')
  expect(window.document.documentElement.dataset.customSkin).toBe('')

  act(() => seen?.setMode('light'))
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(true)

  act(() => seen?.setMode('dark'))
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(true)

  act(() => seen?.setTheme('noir'))
  expect(window.document.documentElement.dataset.customSkin).toBe('')

  act(() => seen?.setTheme('portal'))
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
})

it('follows a highlight preview and restores the committed skin on clear', () => {
  mount()

  act(() => seen?.previewTheme('nous', 'dark'))
  expect(window.document.documentElement.dataset.customSkin).toBe('')

  act(() => seen?.clearThemePreview())
  expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
})

it('hides the Portal artwork gallery when a non-Portal skin is active', async () => {
  const { MakeItYours } = await import('@/app/discovery/make-it-yours')
  $shellChoice.set(true)

  function Harness() {
    seen = useTheme()

    return <MakeItYours />
  }

  const { container } = render(
    <ThemeProvider>
      <Harness />
    </ThemeProvider>
  )

  expect(container.querySelector('.discovery-artworks')).not.toBeNull()

  act(() => seen?.setTheme('noir'))
  expect(container.querySelector('.discovery-artworks')).toBeNull()

  act(() => seen?.setTheme('everforest'))
  expect(container.querySelector('.discovery-artworks')).toBeNull()

  act(() => seen?.setTheme('portal'))
  expect(container.querySelector('.discovery-artworks')).not.toBeNull()

  const retinted = { ...portalTheme, name: 'portal-accent-6432a8', accentOf: portalTheme.name }

  try {
    act(() => {
      installUserTheme(retinted)
      seen?.setTheme(retinted.name)
    })
    expect(window.document.documentElement.hasAttribute('data-custom-skin')).toBe(false)
    expect(container.querySelector('.discovery-artworks')).not.toBeNull()
  } finally {
    act(() => removeUserTheme(retinted.name))
  }
})
