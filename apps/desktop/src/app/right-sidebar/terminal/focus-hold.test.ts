// @vitest-environment jsdom
import { afterAll, afterEach, expect, it, vi } from 'vitest'

import { revealDesktopPaneForSession } from '@/store/pane-focus'

import { terminalFocusHeld } from './focus-hold'
import { toggleTerminalPane } from './reveal-focus'
import { $terminals, createTerminal, cycleTerminal, ensureTerminal, selectTerminal } from './terminals'

// A narrow window.
vi.stubGlobal('matchMedia', () => ({ addEventListener: vi.fn(), matches: true, removeEventListener: vi.fn() }))
afterAll(() => vi.unstubAllGlobals())

const add = <K extends keyof HTMLElementTagNameMap>(tag: K) => document.body.appendChild(document.createElement(tag))

/** The agent of the chat in front asks for the terminal while the user types a message. */
function agentOpensTerminal() {
  const message = add('textarea')
  message.focus()
  revealDesktopPaneForSession('terminal', 'runtime-a', true)

  return message
}

afterEach(() => {
  window.dispatchEvent(new Event('pointerdown'))
  document.body.replaceChildren()
  $terminals.set([])
})

it('keeps a terminal an agent opens off the keyboard until the user leaves the text box', () => {
  const message = agentOpensTerminal()
  message.dispatchEvent(new Event('pointerdown', { bubbles: true }))
  // The pane makes its first shell by itself; that is still the agent's open.
  ensureTerminal()
  expect(terminalFocusHeld()).toBe(true)

  add('button').dispatchEvent(new Event('pointerdown', { bubbles: true }))
  expect(terminalFocusHeld()).toBe(false)
})

it.each([
  ['New Terminal', () => void createTerminal()],
  ['picking a tab', () => selectTerminal('any')],
  ['the next-tab shortcut', () => cycleTerminal(1)],
  ['the terminal shortcut', () => toggleTerminalPane()]
])('gives the keyboard to the shell on %s, typed from the message box', (_how, open) => {
  agentOpensTerminal()
  expect(terminalFocusHeld()).toBe(true)

  open()
  expect(terminalFocusHeld()).toBe(false)
})

it('holds nothing for a chat out of sight, whose request opens nothing, or when the user is not typing', () => {
  add('textarea').focus()
  revealDesktopPaneForSession('terminal', 'runtime-elsewhere', false)
  expect(terminalFocusHeld()).toBe(false)

  document.body.replaceChildren()
  revealDesktopPaneForSession('terminal', 'runtime-a', true)
  expect(terminalFocusHeld()).toBe(false)
})
