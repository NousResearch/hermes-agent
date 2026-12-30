// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { holdTerminalFocus, terminalFocusHeld } from './focus-hold'

const add = <K extends keyof HTMLElementTagNameMap>(tag: K) => document.body.appendChild(document.createElement(tag))

afterEach(() => {
  window.dispatchEvent(new Event('pointerdown'))
  document.body.replaceChildren()
})

it('keeps a terminal an agent opens off the keyboard until the user leaves the text box', () => {
  const [message, button] = [add('textarea'), add('button')]
  message.focus()
  holdTerminalFocus()
  message.dispatchEvent(new Event('pointerdown', { bubbles: true }))
  expect(terminalFocusHeld()).toBe(true)

  button.dispatchEvent(new Event('pointerdown', { bubbles: true }))
  expect(terminalFocusHeld()).toBe(false)
})

it('lets it take the keyboard when the user is not typing, or goes to the terminal', () => {
  holdTerminalFocus()
  expect(terminalFocusHeld()).toBe(false)

  const terminal = add('div')
  terminal.dataset.terminal = ''
  const shell = terminal.appendChild(document.createElement('textarea'))
  add('textarea').focus()
  holdTerminalFocus()
  shell.focus()
  expect(terminalFocusHeld()).toBe(false)
})
