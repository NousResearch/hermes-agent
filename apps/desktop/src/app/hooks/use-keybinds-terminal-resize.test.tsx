import { renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { keybindClaimedFromTerminal } from '@/lib/keybinds/handled-keys'
import { bindingsFor, resetBinding, setBinding } from '@/store/keybinds'

import { useKeybinds } from './use-keybinds'

const mocks = vi.hoisted(() => ({ cycleTerminal: vi.fn(), resizeTreePane: vi.fn(() => true) }))

vi.mock('@/app/right-sidebar/terminal/terminals', () => ({
  closeActiveTerminal: vi.fn(),
  createTerminal: vi.fn(),
  cycleTerminal: mocks.cycleTerminal
}))

vi.mock('@/components/pane-shell/tree/renderer/split-resize', () => ({
  PANE_RESIZE_STEP_PX: 60,
  resizeTreePane: mocks.resizeTreePane
}))

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'light', setMode: vi.fn() })
}))

const deps = {
  archiveSelectedSession: vi.fn(),
  openNewSessionTab: vi.fn(),
  requestGateway: vi.fn(),
  startFreshSession: vi.fn(),
  toggleCommandCenter: vi.fn(),
  toggleSelectedPin: vi.fn()
}

/** xterm's keyboard input inside the user's terminal (see instance.tsx). */
function focusedTerminal(): HTMLTextAreaElement {
  const terminal = window.document.createElement('div')
  terminal.dataset.terminal = ''
  terminal.dataset.interactiveTerminal = ''
  const input = window.document.createElement('textarea')
  input.className = 'xterm-helper-textarea'
  terminal.append(input)
  window.document.body.append(terminal)
  input.focus()

  return input
}

function focusedComposer(): HTMLTextAreaElement {
  const input = window.document.createElement('textarea')
  window.document.body.append(input)
  input.focus()

  return input
}

function press(target: EventTarget, init: KeyboardEventInit): KeyboardEvent {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init })
  target.dispatchEvent(event)

  return event
}

const CTRL_SHIFT_DOWN = { code: 'ArrowDown', ctrlKey: true, key: 'ArrowDown', shiftKey: true }
const CTRL_SHIFT_UP = { code: 'ArrowUp', ctrlKey: true, key: 'ArrowUp', shiftKey: true }

/** The VS Code muscle memory: Ctrl+Shift+Up/Down resize instead of walking tabs. */
function bindVsCodeResize() {
  setBinding('view.prevTerminal', [])
  setBinding('view.nextTerminal', [])
  setBinding('view.growTerminal', ['ctrl+shift+up'])
  setBinding('view.shrinkTerminal', ['ctrl+shift+down'])
}

describe('grow / shrink terminal keybinds', () => {
  let unmount: (() => void) | undefined

  beforeEach(() => {
    unmount = renderHook(() => useKeybinds(deps), {
      wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>
    }).unmount
  })

  afterEach(() => {
    unmount?.()
    unmount = undefined

    for (const id of ['view.prevTerminal', 'view.nextTerminal', 'view.growTerminal', 'view.shrinkTerminal']) {
      resetBinding(id)
    }

    mocks.cycleTerminal.mockReset()
    mocks.resizeTreePane.mockClear()
    window.document.body.replaceChildren()
  })

  it('ship unbound, so the default arrow chords keep walking terminal tabs', () => {
    expect(bindingsFor('view.growTerminal')).toEqual([])
    expect(bindingsFor('view.shrinkTerminal')).toEqual([])

    press(focusedTerminal(), CTRL_SHIFT_UP)

    expect(mocks.resizeTreePane).not.toHaveBeenCalled()
  })

  it('resize from the focused terminal once bound, and keep the chord off the shell', () => {
    bindVsCodeResize()

    const up = press(focusedTerminal(), CTRL_SHIFT_UP)
    const down = press(focusedTerminal(), CTRL_SHIFT_DOWN)

    expect(mocks.resizeTreePane.mock.calls).toEqual([
      ['terminal', 60],
      ['terminal', -60]
    ])
    expect([up.defaultPrevented, down.defaultPrevented]).toEqual([true, true])
    expect([keybindClaimedFromTerminal(up), keybindClaimedFromTerminal(down)]).toEqual([true, true])
    expect(mocks.cycleTerminal).not.toHaveBeenCalled()
  })

  it('resize with focus outside any input', () => {
    bindVsCodeResize()
    press(window.document.body, CTRL_SHIFT_DOWN)

    expect(mocks.resizeTreePane).toHaveBeenCalledExactlyOnceWith('terminal', -60)
  })

  it('leave an arrow binding to the composer', () => {
    bindVsCodeResize()
    const event = press(focusedComposer(), CTRL_SHIFT_UP)

    expect(event.defaultPrevented).toBe(false)
    expect(mocks.resizeTreePane).not.toHaveBeenCalled()
  })
})
