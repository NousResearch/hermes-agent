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
  window.document.body.replaceChildren()
})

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

  return { pressUndo, undoArchivedSession }
}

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
