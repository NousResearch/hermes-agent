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

const MENU = (state: string) => `role="menu" data-slot="dropdown-menu-content" data-state="${state}"`

it.each([
  ['menu', (state: string) => popper(MENU(state))],
  ['select', (state: string) => popper(`role="listbox" data-state="${state}"`)],
  ['popover', (state: string) => popper(`role="dialog" data-state="${state}"`)],
  ['hover card, no role', (state: string) => popper(`data-state="${state}"`)],
  ['list inside a popover', (state: string) => popper(`data-state="${state}"`, `<div role="listbox">${ROW}</div>`)],
  ['dialog', (state: string) => `<div role="dialog" data-state="${state}">${ROW}</div>`],
  [
    'submenu inside a closing or open dialog',
    (state: string) => `<div role="dialog" data-state="${state}">${popper('role="menu" data-state="closed"')}</div>`
  ]
])('%s: holds focus while open, lets it go once it closes', (_name, html) => {
  const open = overlay(html('open'))
  focusComposerInput(composer)
  expect(doc.activeElement).toBe(open)

  doc.body.replaceChildren(composer)

  overlay(html('closed'))
  focusComposerInput(composer)
  expect(doc.activeElement).toBe(composer)
})

// Only the dropdown menu leaves focus in the message once it is gone. Behind any other overlay the
// word would start in the message and end on that overlay's button.
it.each([
  ['open menu', popper(MENU('open')), false],
  ['closing menu', popper(MENU('closed')), true],
  ['closing select', popper('role="listbox" data-state="closed"'), false],
  ['closing context menu', popper('role="menu" data-slot="context-menu-content" data-state="closed"'), false],
  ['closing dialog', `<div role="dialog" data-state="closed">${ROW}</div>`, false],
  ['menu inside a closing dialog', `<div role="dialog" data-state="closed">${popper(MENU('closed'))}</div>`, false]
])('%s: a letter reaches the message: %#', (_name, html, reaches) => {
  const event = new KeyboardEvent('keydown', { bubbles: true, key: 'g' })
  overlay(html).dispatchEvent(event)

  expect(composerFocusKeysAllowed(event, 'type')).toBe(reaches)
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
