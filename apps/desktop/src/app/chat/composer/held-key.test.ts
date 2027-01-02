// @vitest-environment jsdom
import './held-key'

import { afterEach, expect, it } from 'vitest'

import { $floatingComposerOwner } from './floating-state'

afterEach(() => {
  $floatingComposerOwner.set(null)
  document.body.innerHTML = ''
})

function mountChat(id: string, conversation = id) {
  const surface = document.createElement('div')
  surface.innerHTML = `<div data-chat-surface data-composer-surface-id="${id}" data-composer-conversation="${conversation}">
    <button>Copy</button><div data-composer-owner="${id}"><div data-slot="composer-root"><div data-slot="composer-rich-input"></div></div></div></div>`
  document.body.append(surface)

  return {
    button: surface.querySelector('button')!,
    editor: surface.querySelector('[data-slot="composer-rich-input"]')!,
    root: surface.querySelector<HTMLElement>('[data-chat-surface]')!
  }
}

/** Whether the key got through to `target`. */
function key(target: Element, name: string, init: KeyboardEventInit = {}) {
  let heard = false
  const listen = () => (heard = true)
  target.addEventListener('keydown', listen)
  target.dispatchEvent(
    new KeyboardEvent('keydown', { bubbles: true, cancelable: true, code: name, key: name, ...init })
  )
  target.removeEventListener('keydown', listen)

  return heard
}

const held = { repeat: true }

it.each(['Enter', 'Escape', 'Backspace', 'ArrowUp', 'h'])('keeps a held %s in the chat it was pressed in', name => {
  const left = mountChat('left')
  const right = mountChat('right')

  expect(key(left.editor, name)).toBe(true)
  expect(key(left.editor, name, held)).toBe(true)
  // Focus moved to the other chat (click, keyboard, or a chat opened there) with the key still down.
  expect(key(right.editor, name, held)).toBe(false)
  expect(key(right.button, name, held)).toBe(false)
  expect(key(right.editor, name)).toBe(true)
})

it('remembers where each key went down when another is pressed meanwhile', () => {
  const left = mountChat('left')
  const right = mountChat('right')

  key(left.editor, 'Enter')
  key(right.editor, 'Shift')
  expect(key(right.editor, 'Enter', held)).toBe(false)

  // Released, then held down where no key event reaches the app (a web page): nothing says it began here.
  key(right.editor, 'Enter')
  window.dispatchEvent(new KeyboardEvent('keyup', { code: 'Enter', key: 'Enter' }))
  expect(key(right.editor, 'Enter', held)).toBe(false)
})

it('stops when another conversation opens in the same pane', () => {
  const chat = mountChat('main', 'lisbon')
  key(chat.editor, 'Enter')
  chat.root.dataset.composerConversation = 'porto'

  expect(key(chat.editor, 'Enter', held)).toBe(false)
  expect(key(chat.editor, 'Enter')).toBe(true)
})

it('lets a letter carry on from the page into the message box, but not Enter', () => {
  const chat = mountChat('main')
  $floatingComposerOwner.set({ groupId: 'zone', id: 'main', target: 'main' })

  key(document.body, 'h')
  expect(key(chat.editor, 'h', held)).toBe(true)
  key(document.body, 'Enter')
  expect(key(chat.editor, 'Enter', held)).toBe(false)
})
