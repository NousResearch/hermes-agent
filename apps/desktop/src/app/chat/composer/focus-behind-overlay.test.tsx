/** The composer behind an overlay: refused while one is open, free again the moment it starts to close,
 *  with the caret where the text ends. */
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { DropdownMenu, DropdownMenuContent, DropdownMenuItem, DropdownMenuTrigger } from '@/components/ui/dropdown-menu'
import { composerFocusKeysAllowed } from '@/lib/keybinds/composer-focus-keys'
import { stubMenuDomApis } from '@/test/jsdom'

import { focusComposerInput, focusEditorWithCaret } from './focus'
import { caretOffsetInEditor, placeCaretEnd, renderComposerContents, RICH_INPUT_SLOT } from './rich-editor'

const doc = window.document
let composer: HTMLElement

beforeEach(() => {
  composer = doc.createElement('div')
  composer.dataset.slot = RICH_INPUT_SLOT
  composer.tabIndex = 0
  doc.body.append(composer)
})

afterEach(() => {
  cleanup()
  doc.body.replaceChildren()
})

/** Mounts `html` over the composer and puts focus on its `[data-row]`. */
function overlay(html: string): HTMLElement {
  doc.body.insertAdjacentHTML('beforeend', html)
  const row = doc.querySelector<HTMLElement>('[data-row]')!
  row.focus()

  return row
}

const ROW = '<button data-row type="button">Row</button>'
const popper = (attributes: string, inside = ROW) =>
  `<div data-radix-popper-content-wrapper><div ${attributes}>${inside}</div></div>`

it.each([
  ['menu', (state: string) => popper(`role="menu" data-state="${state}"`)],
  ['select', (state: string) => popper(`role="listbox" data-state="${state}"`)],
  ['popover', (state: string) => popper(`role="dialog" data-state="${state}"`)],
  ['hover card, no role', (state: string) => popper(`data-state="${state}"`)],
  ['list inside a popover', (state: string) => popper(`data-state="${state}"`, `<div role="listbox">${ROW}</div>`)],
  ['dialog', (state: string) => `<div role="dialog" data-state="${state}">${ROW}</div>`],
  [
    'submenu inside a closing or open dialog',
    (state: string) => `<div role="dialog" data-state="${state}">${popper('role="menu" data-state="closed"')}</div>`
  ]
])('%s: holds focus and letters while open, lets both go once it closes', (_name, html) => {
  const letter = (target: EventTarget) => {
    const event = new KeyboardEvent('keydown', { bubbles: true, key: 'g' })
    target.dispatchEvent(event)

    return composerFocusKeysAllowed(event, 'type')
  }

  const open = overlay(html('open'))
  focusComposerInput(composer)
  expect(doc.activeElement).toBe(open)
  expect(letter(open)).toBe(false)

  doc.body.replaceChildren(composer)

  const closing = overlay(html('closed'))
  expect(letter(closing)).toBe(true)
  focusComposerInput(composer)
  expect(doc.activeElement).toBe(composer)
})

it('lets a letter reach the message while only a tooltip shows', () => {
  doc.body.insertAdjacentHTML('beforeend', popper('data-slot="tooltip-content" data-state="instant-open"'))

  expect(composerFocusKeysAllowed(new KeyboardEvent('keydown', { key: 'g' }), 'type')).toBe(true)
})

it('puts the caret after a draft repainted behind an open menu, without taking its focus', () => {
  renderComposerContents(composer, 'first')
  focusEditorWithCaret(composer)
  placeCaretEnd(composer)
  const row = overlay(popper('role="menu" data-state="open"'))

  // Chromium leaves the caret in the editor when a menu row takes focus; jsdom moves it to the row.
  window.getSelection()?.collapse(composer, 1)
  renderComposerContents(composer, 'first plugin words')
  placeCaretEnd(composer)
  expect(doc.activeElement).toBe(row)
  expect(caretOffsetInEditor(composer)).toBe('first plugin words'.length)
})

it('leaves focus in the message when a closed menu would hand it to its button', async () => {
  stubMenuDomApis()
  // jsdom has no editing: say what a browser would.
  Object.defineProperty(composer, 'isContentEditable', { value: true })

  const menu = (open: boolean) => (
    <DropdownMenu open={open}>
      <DropdownMenuTrigger>Model</DropdownMenuTrigger>
      <DropdownMenuContent>
        <DropdownMenuItem>Fast</DropdownMenuItem>
      </DropdownMenuContent>
    </DropdownMenu>
  )

  const { rerender } = render(menu(true))
  rerender(menu(false))
  composer.focus()
  await act(() => new Promise(resolve => setTimeout(resolve, 20)))

  expect(doc.querySelector('[role="menu"]')).toBeNull()
  expect(doc.activeElement).toBe(composer)
})
