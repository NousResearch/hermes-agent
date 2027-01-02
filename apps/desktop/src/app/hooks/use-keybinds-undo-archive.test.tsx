// HADESK-510: ⌘Z / Ctrl+Z restores the most recently archived chat, but only
// outside text fields — inside the composer or any input the chord stays the
// platform's own text undo.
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

/** Stand in for the preload bridge main uses to route its native Edit → Undo. */
function installUndoBridge() {
  let requested: ((source?: 'menu') => void) | undefined
  const active = vi.fn()

  Object.assign(window, {
    hermesDesktop: {
      onUndoShortcut: (callback: (source?: 'menu') => void) => {
        requested = callback

        return () => {
          requested = undefined
        }
      },
      setArchiveUndoShortcutActive: active
    }
  })

  return { active, request: (source?: 'menu') => requested?.(source) }
}

async function mountKeybinds() {
  const { useKeybinds } = await import('./use-keybinds')
  const undoArchivedSession = vi.fn()
  const archiveSelectedSession = vi.fn()

  renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession,
        openNewSessionTab: vi.fn(),
        requestGateway: vi.fn(),
        startFreshSession: vi.fn(),
        toggleCommandCenter: vi.fn(),
        toggleSelectedPin: vi.fn(),
        undoArchivedSession
      }),
    { wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter> }
  )

  const pressUndo = (target: EventTarget) => {
    const event = new KeyboardEvent('keydown', {
      bubbles: true,
      cancelable: true,
      code: 'KeyZ',
      ctrlKey: true,
      key: 'z'
    })

    act(() => {
      target.dispatchEvent(event)
    })

    return event
  }

  return { archiveSelectedSession, pressUndo, undoArchivedSession }
}

it('keeps Edit → Undo separate from a reassigned archive chord', async () => {
  const bridge = installUndoBridge()
  const { rememberArchivedSession } = await import('@/store/archive-undo')
  const { setBinding } = await import('@/store/keybinds')
  const { archiveSelectedSession, undoArchivedSession } = await mountKeybinds()

  act(() => {
    setBinding('session.undoArchive', [])
    setBinding('session.archive', ['mod+z'])
    rememberArchivedSession({ sessionId: 'previous' })
    bridge.request('menu')
  })

  // The menu item is the Undo command: it restores even though the chord it
  // used to own now archives. Only the physical ⌘Z follows the saved binding.
  expect(archiveSelectedSession).not.toHaveBeenCalled()
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)

  act(() => {
    bridge.request()
  })

  expect(archiveSelectedSession).toHaveBeenCalledTimes(1)
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)
})

it('keeps a captured Edit → Undo from restoring', async () => {
  const bridge = installUndoBridge()
  const { rememberArchivedSession } = await import('@/store/archive-undo')
  const { beginCapture } = await import('@/store/keybinds')
  const { undoArchivedSession } = await mountKeybinds()

  act(() => {
    beginCapture('session.archive')
    rememberArchivedSession({ sessionId: 'archived-once' })
    bridge.request('menu')
  })

  expect(undoArchivedSession).not.toHaveBeenCalled()
})

it('runs the undo chord from the page', async () => {
  const { pressUndo, undoArchivedSession } = await mountKeybinds()
  const event = pressUndo(window.document.body)

  expect(undoArchivedSession).toHaveBeenCalledTimes(1)
  expect(event.defaultPrevented).toBe(true)
})

it('leaves Ctrl+Z to the focused text field', async () => {
  const { pressUndo, undoArchivedSession } = await mountKeybinds()
  const input = window.document.createElement('textarea')
  window.document.body.append(input)
  input.focus()

  const event = pressUndo(input)

  expect(undoArchivedSession).not.toHaveBeenCalled()
  expect(event.defaultPrevented).toBe(false)
})

it('claims the native menu undo only while an archive is pending outside text', async () => {
  const bridge = installUndoBridge()
  // The hook is loaded after resetModules, so read the same store instance it sees.
  const { rememberArchivedSession } = await import('@/store/archive-undo')
  const { undoArchivedSession } = await mountKeybinds()

  void act(() => rememberArchivedSession({ sessionId: 'archived-once' }))
  expect(bridge.active).toHaveBeenLastCalledWith(true)

  act(() => bridge.request())
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)

  const input = window.document.createElement('textarea')
  window.document.body.append(input)
  input.focus()
  void act(() => input.dispatchEvent(new FocusEvent('focusin', { bubbles: true })))
  expect(bridge.active).toHaveBeenLastCalledWith(false)

  act(() => bridge.request())
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)
})

it('respects a cleared native undo binding', async () => {
  const bridge = installUndoBridge()
  const { rememberArchivedSession } = await import('@/store/archive-undo')
  const { setBinding } = await import('@/store/keybinds')
  const { undoArchivedSession } = await mountKeybinds()

  act(() => {
    setBinding('session.undoArchive', [])
    rememberArchivedSession({ sessionId: 'archived-once' })
    bridge.request()
  })

  expect(undoArchivedSession).not.toHaveBeenCalled()
})

it('records the forwarded chord instead of restoring while capturing', async () => {
  const bridge = installUndoBridge()
  const { rememberArchivedSession } = await import('@/store/archive-undo')
  const { $capture, $comboIndex, beginCapture } = await import('@/store/keybinds')
  const { undoArchivedSession } = await mountKeybinds()

  act(() => {
    beginCapture('session.archive')
    rememberArchivedSession({ sessionId: 'archived-once' })
    bridge.request()
  })

  expect(undoArchivedSession).not.toHaveBeenCalled()
  expect($capture.get()).toBeNull()
  expect($comboIndex.get().get('mod+z')).toContain('session.archive')
})

it('routes the native macOS undo bridge through the saved ⌘Z binding', async () => {
  vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel')
  const bridge = installUndoBridge()
  const { rememberArchivedSession } = await import('@/store/archive-undo')
  const { undoArchivedSession } = await mountKeybinds()
  let forwarded: KeyboardEvent | undefined
  const record = (event: Event) => {
    forwarded = event as KeyboardEvent
  }

  window.document.addEventListener('keydown', record, { capture: true })
  void act(() => rememberArchivedSession({ sessionId: 'archived-once' }))
  act(() => bridge.request())
  window.document.removeEventListener('keydown', record, { capture: true })

  expect(forwarded?.code).toBe('KeyZ')
  expect(forwarded?.metaKey).toBe(true)
  expect(forwarded?.ctrlKey).toBe(false)
  expect(undoArchivedSession).toHaveBeenCalledTimes(1)
})
