// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { registerFloatingComposer } from './floating-target'
import { getActiveComposer } from './focus'

const unregister: Array<() => void> = []

afterEach(() => {
  unregister.splice(0).forEach(dispose => dispose())
  document.body.innerHTML = ''
})

function mountChat(id: string, target: string) {
  const zone = document.createElement('div')
  zone.dataset.treeGroup = id
  zone.innerHTML = `<div data-chat-surface data-composer-surface-id="${id}"><button>Copy</button></div>
    <div data-composer-owner="${id}"><div data-slot="composer-rich-input" tabindex="-1"></div></div>`
  document.body.append(zone)
  unregister.push(registerFloatingComposer(id, { groupId: id, target }))

  return {
    button: zone.querySelector('button')!,
    editor: zone.querySelector<HTMLElement>('[data-slot="composer-rich-input"]')!,
    transcript: zone.querySelector('[data-chat-surface]')!
  }
}

let x = 0

const move = (target: Element) =>
  target.dispatchEvent(new PointerEvent('pointermove', { bubbles: true, buttons: 0, clientX: (x += 40), clientY: 40 }))

const key = (type: 'keydown' | 'keyup', target: Element) =>
  target.dispatchEvent(new KeyboardEvent(type, { bubbles: true, code: 'Enter', key: 'Enter' }))

it('keeps the keyboard and the message target in the chat being used while the pointer crosses another', () => {
  const left = mountChat('left', 'main')
  const right = mountChat('right', 'tile:right')
  left.editor.focus()

  key('keydown', left.editor)
  move(right.transcript)
  move(right.editor)
  key('keyup', left.editor)
  move(right.transcript)
  expect(document.activeElement).toBe(left.editor)
  expect(getActiveComposer('focus')).toBe('main')

  // A click is the user's choice: the chat clicked gets the target and the keyboard, without moving the mouse.
  right.transcript.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, buttons: 1 }))
  right.transcript.dispatchEvent(new PointerEvent('pointerup', { bubbles: true }))
  expect(getActiveComposer('focus')).toBe('tile:right')
  expect(document.activeElement).toBe(right.editor)
})

it('hands the keyboard back inside the chat being used, but never under a held key', () => {
  const chat = mountChat('only', 'main')
  chat.button.dispatchEvent(new PointerEvent('pointerdown', { bubbles: true, buttons: 1 }))
  chat.button.focus()

  // Enter held on a button: its repeats must not land in the message box and send the draft.
  key('keydown', chat.button)
  move(chat.transcript)
  expect(document.activeElement).toBe(chat.button)

  key('keyup', chat.button)
  move(chat.transcript)
  expect(document.activeElement).toBe(chat.editor)
})
