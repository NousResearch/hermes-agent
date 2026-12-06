import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { createPluginContext } from '@/contrib/plugin'
import { KEYBINDS_AREA } from '@/lib/keybinds/actions'
import { keybindHandled } from '@/lib/keybinds/handled-keys'

import { useKeybinds } from './use-keybinds'

vi.mock('@/app/chat/close-tab', () => ({ closeActiveTab: vi.fn() }))
vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

// No built-in binds this chord, so only the contributions below answer it.
const CHORD = { altKey: true, bubbles: true, cancelable: true, code: 'KeyK', ctrlKey: false, key: 'k' }

let disposers: Array<() => void> = []

beforeEach(() => {
  localStorage.clear()
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Linux x86_64')
  window.document.documentElement.dataset.hermesDesktopHost = 'browser'
})

afterEach(() => {
  disposers.forEach(dispose => dispose())
  disposers = []
  cleanup()
  vi.restoreAllMocks()
  window.document.body.replaceChildren()
  delete window.document.documentElement.dataset.hermesDesktopHost
})

// Registers one keybind contribution bound to the chord, the way a plugin ships a hotkey.
function contribute(id: string, run: () => boolean | void, options: { passthrough?: true } = {}) {
  disposers.push(
    createPluginContext('decline-test').register({
      id,
      area: KEYBINDS_AREA,
      data: { id, category: 'view', defaults: ['alt+k'], label: id, run, ...options }
    })
  )
}

function mountKeybinds() {
  const deps = {
    archiveSelectedSession: vi.fn(),
    openNewSessionTab: vi.fn(),
    requestGateway: vi.fn(),
    startFreshSession: vi.fn(),
    toggleCommandCenter: vi.fn(),
    toggleSelectedPin: vi.fn()
  }

  renderHook(() => useKeybinds(deps), {
    wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>
  })
}

function press() {
  const event = new KeyboardEvent('keydown', CHORD)

  act(() => {
    window.document.body.dispatchEvent(event)
  })

  return event
}

it('leaves a declined passthrough chord unprevented and unhandled', () => {
  mountKeybinds()
  const declined = vi.fn(() => false)
  contribute('decline.passes', declined, { passthrough: true })

  const event = press()

  expect(declined, 'the passthrough action must run once').toHaveBeenCalledOnce()
  expect(event.defaultPrevented, 'a passthrough action that declines must leave the chord unprevented').toBe(false)
  expect(keybindHandled(event), 'a declined chord is not handled by an action').toBe(false)
})

it('hands a declined passthrough chord to the next action bound to the same chord', () => {
  mountKeybinds()
  const declined = vi.fn(() => false)
  const acting = vi.fn()
  contribute('decline.first', declined, { passthrough: true })
  contribute('decline.second', acting)

  const event = press()

  expect(declined, 'the first action runs and declines').toHaveBeenCalledOnce()
  expect(acting, 'the next action bound to the chord must run after the decline').toHaveBeenCalledOnce()
  expect(event.defaultPrevented, 'the next action acts on the chord, so it is prevented').toBe(true)
  expect(keybindHandled(event), 'the next action handles the chord').toBe(true)
})

it.each([
  ['undefined', () => undefined],
  ['true', () => true]
])('prevents a passthrough chord whose action acts (returns %s)', (_label, run) => {
  mountKeybinds()
  const acting = vi.fn(run)
  contribute('decline.acts', acting, { passthrough: true })

  const event = press()

  expect(acting, 'the action runs').toHaveBeenCalledOnce()
  expect(event.defaultPrevented, 'an action that acts prevents the chord').toBe(true)
  expect(keybindHandled(event), 'an action that acts handles the chord').toBe(true)
})

it('prevents and stops at an action without passthrough, even when it returns false', () => {
  mountKeybinds()
  const declined = vi.fn(() => false)
  const next = vi.fn()
  contribute('decline.plain', declined)
  contribute('decline.second', next)

  const event = press()

  expect(declined, 'the plain action runs').toHaveBeenCalledOnce()
  expect(event.defaultPrevented, 'a plain action prevents the chord whatever it returns').toBe(true)
  expect(next, 'without passthrough the chord is not handed to the next action').not.toHaveBeenCalled()
  expect(keybindHandled(event), 'a plain action handles the chord').toBe(true)
})
