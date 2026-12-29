// F11 ownership bridge: main claims plain F11 for fullscreen on Windows/Linux,
// so the renderer must tell it when a saved binding, keybind recording, or the
// focused integrated terminal owns the key instead (#179325).
import { act, cleanup, renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

beforeEach(() => {
  vi.resetModules()
  localStorage.clear()
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('Linux x86_64')
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  Object.assign(window, { hermesDesktop: undefined })
  window.document.body.replaceChildren()
})

interface ForwardedShortcut {
  alt?: boolean
  code?: string
  control?: boolean
  key: string
  meta?: boolean
  repeat?: boolean
  shift?: boolean
}

/** Stand in for the preload bridge main uses to arbitrate F11. */
function installF11Bridge() {
  const active = vi.fn()
  const forwarded: ((input: ForwardedShortcut) => void)[] = []

  Object.assign(window, {
    hermesDesktop: {
      onF11Shortcut: (callback: (input: ForwardedShortcut) => void) => {
        forwarded.push(callback)

        return () => forwarded.splice(forwarded.indexOf(callback), 1)
      },
      setF11ShortcutActive: active
    }
  })

  return {
    active,
    deliver: (input: ForwardedShortcut) => forwarded.forEach(callback => callback(input)),
    last: () => active.mock.calls.at(-1)?.[0]
  }
}

async function mountKeybinds() {
  const { useKeybinds } = await import('./use-keybinds')
  const undoArchivedSession = vi.fn()

  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: vi.fn(),
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn(),
        undoArchivedSession
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  return { undoArchivedSession }
}

it('claims F11 while a saved plain f11 combo exists, and releases it when cleared', async () => {
  const bridge = installF11Bridge()
  const { setBinding } = await import('@/store/keybinds')

  await mountKeybinds()
  expect(bridge.last()).toBe(false)

  act(() => setBinding('session.undoArchive', ['f11']))
  expect(bridge.last()).toBe(true)

  act(() => setBinding('session.undoArchive', []))
  expect(bridge.last()).toBe(false)
})

it('claims F11 while a keybind recording is in flight', async () => {
  const bridge = installF11Bridge()
  const { beginCapture, endCapture } = await import('@/store/keybinds')

  await mountKeybinds()
  expect(bridge.last()).toBe(false)

  act(() => beginCapture('session.undoArchive'))
  expect(bridge.last()).toBe(true)

  act(() => endCapture())
  expect(bridge.last()).toBe(false)
})

it('claims F11 while focus sits in the integrated terminal', async () => {
  const bridge = installF11Bridge()
  await mountKeybinds()

  const terminal = window.document.createElement('div')
  terminal.dataset.interactiveTerminal = ''
  terminal.tabIndex = 0
  window.document.body.append(terminal)

  act(() => {
    terminal.focus()
    terminal.dispatchEvent(new FocusEvent('focusin', { bubbles: true }))
  })
  expect(bridge.last()).toBe(true)

  act(() => {
    terminal.blur()
    terminal.dispatchEvent(new FocusEvent('focusout', { bubbles: true }))
  })
  expect(bridge.last()).toBe(false)
})

it('does not claim F11 for a modified f11 binding main never intercepts', async () => {
  const bridge = installF11Bridge()
  const { setBinding } = await import('@/store/keybinds')

  await mountKeybinds()

  act(() => setBinding('session.undoArchive', ['mod+f11']))
  expect(bridge.last()).toBe(false)
})

it('releases F11 ownership on unmount', async () => {
  const bridge = installF11Bridge()

  await mountKeybinds()
  cleanup()

  expect(bridge.last()).toBe(false)
})

it('runs a saved f11 binding exactly once when the preview guest forwards F11', async () => {
  const bridge = installF11Bridge()
  const { setBinding } = await import('@/store/keybinds')
  const { undoArchivedSession } = await mountKeybinds()

  act(() => setBinding('session.undoArchive', ['f11']))

  act(() => bridge.deliver({ code: 'F11', key: 'F11' }))
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)

  // Main swallows the guest's repeats; one that still arrives must not re-run it.
  act(() => bridge.deliver({ code: 'F11', key: 'F11', repeat: true }))
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)

  // Unbound F11 keeps walking the normal path (no action to run).
  act(() => setBinding('session.undoArchive', []))
  act(() => bridge.deliver({ code: 'F11', key: 'F11' }))
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)
})
