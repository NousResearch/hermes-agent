import { renderHook } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { keybindClaimedFromTerminal } from '@/lib/keybinds/handled-keys'
import { resetBinding, setBinding } from '@/store/keybinds'

import { useKeybinds } from './use-keybinds'

const mocks = vi.hoisted(() => ({ cycleTerminal: vi.fn(), toggleTerminalPane: vi.fn() }))

vi.mock('@/app/right-sidebar/terminal/terminals', () => ({
  closeActiveTerminal: vi.fn(),
  createTerminal: vi.fn(),
  cycleTerminal: mocks.cycleTerminal
}))

vi.mock('@/app/right-sidebar/terminal/reveal-focus', () => ({
  toggleTerminalPane: mocks.toggleTerminalPane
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

/** xterm's keyboard input inside a terminal, matching instance.tsx: the
 *  [data-terminal] scope carries [data-interactive-terminal] only on the
 *  user PTY, not on a read-only agent mirror. */
function focusedTerminal(interactive: boolean): HTMLTextAreaElement {
  const terminal = window.document.createElement('div')
  terminal.dataset.terminal = ''

  if (interactive) {
    terminal.dataset.interactiveTerminal = ''
  }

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

describe('terminal tab cycling chords', () => {
  let unmount: (() => void) | undefined

  beforeAll(() => {
    // The handlers ask the live tree whether the terminal pane is on screen.
    registry.register({ id: 'terminal', area: 'panes', title: 'terminal', render: () => null })
  })

  beforeEach(() => {
    $layoutTree.set(split('row', [group(['workspace']), group(['terminal'])]))
    unmount = renderHook(() => useKeybinds(deps), {
      wrapper: ({ children }: { children: ReactNode }) => <MemoryRouter>{children}</MemoryRouter>
    }).unmount
  })

  afterEach(() => {
    unmount?.()
    unmount = undefined
    $layoutTree.set(null)
    resetBinding('view.nextTerminal')
    resetBinding('view.showTerminal')
    mocks.cycleTerminal.mockReset()
    mocks.toggleTerminalPane.mockReset()
    window.document.body.replaceChildren()
  })

  it('cycles from the focused interactive terminal and keeps the chord off the shell', () => {
    const down = press(focusedTerminal(true), CTRL_SHIFT_DOWN)
    const up = press(focusedTerminal(true), CTRL_SHIFT_UP)

    expect(mocks.cycleTerminal.mock.calls).toEqual([[1], [-1]])
    expect([down.defaultPrevented, up.defaultPrevented]).toEqual([true, true])
    expect([keybindClaimedFromTerminal(down), keybindClaimedFromTerminal(up)]).toEqual([true, true])
  })

  it('cycles from a read-only agent terminal', () => {
    const event = press(focusedTerminal(false), CTRL_SHIFT_DOWN)

    expect(event.defaultPrevented).toBe(true)
    expect(mocks.cycleTerminal).toHaveBeenCalledExactlyOnceWith(1)
  })

  it('still cycles with focus outside any input', () => {
    press(window.document.body, CTRL_SHIFT_UP)

    expect(mocks.cycleTerminal).toHaveBeenCalledExactlyOnceWith(-1)
  })

  it('leaves the arrow chords to the composer and other inputs', () => {
    const event = press(focusedComposer(), CTRL_SHIFT_DOWN)

    expect(event.defaultPrevented).toBe(false)
    expect(mocks.cycleTerminal).not.toHaveBeenCalled()
  })

  it('leaves a shift-only rebind to the shell', () => {
    setBinding('view.nextTerminal', ['shift+down'])
    const event = press(focusedTerminal(true), { code: 'ArrowDown', key: 'ArrowDown', shiftKey: true })

    expect(event.defaultPrevented).toBe(false)
    expect(mocks.cycleTerminal).not.toHaveBeenCalled()
  })

  it('keeps other actions rebound onto an arrow chord out of the terminal', () => {
    setBinding('view.showTerminal', ['ctrl+shift+right'])
    const event = press(focusedTerminal(true), { code: 'ArrowRight', ctrlKey: true, key: 'ArrowRight', shiftKey: true })

    expect(event.defaultPrevented).toBe(false)
    expect(mocks.toggleTerminalPane).not.toHaveBeenCalled()
  })

  it('leaves shared Ctrl chords of other actions reaching the shell', () => {
    // Ctrl+` (show terminal) runs from the terminal but is not a claim.
    const event = press(focusedTerminal(true), { code: 'Backquote', ctrlKey: true, key: '`' })

    expect(mocks.toggleTerminalPane).toHaveBeenCalledOnce()
    expect(keybindClaimedFromTerminal(event)).toBe(false)
  })
})
