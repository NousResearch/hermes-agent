// @vitest-environment jsdom
import { renderHook } from '@testing-library/react'
import { createElement, type ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

vi.mock('@/themes/context', () => ({
  useTheme: () => ({ resolvedMode: 'dark' as const, setMode: () => undefined })
}))

import { registerFloatingComposer } from '@/app/chat/composer/floating-target'
import { focusComposerInput, onComposerFocusRequest, onComposerInsertRequest } from '@/app/chat/composer/focus'
import { useKeybinds } from '@/app/hooks/use-keybinds'
import { isForeignKeystroke } from '@/components/assistant-ui/clarify/core/use-clarify-keys-handlers'
import { neighborIndex } from '@/components/pane-shell/tree/focus-neighbor'
import { $activeTreeGroup } from '@/components/pane-shell/tree/store'
import { resetAllBindings, setBinding } from '@/store/keybinds'

type Rect = [left: number, top: number, right: number, bottom: number]

const box = ([left, top, right, bottom]: Rect) => ({ bottom, left, right, top })

const wrapper = ({ children }: { children: ReactNode }) => createElement(MemoryRouter, null, children)

let cleanups: (() => void)[] = []

/** A pane at `rect`; jsdom has no layout, so its box is given. */
function pane(html: string, rect: Rect): HTMLElement {
  const holder = document.createElement('div')
  holder.innerHTML = html
  const el = holder.firstElementChild as HTMLElement
  el.getBoundingClientRect = () => new DOMRect(rect[0], rect[1], rect[2] - rect[0], rect[3] - rect[1])
  document.body.append(el)

  return el
}

/** A chat, registered as a composer surface the way a mounted ChatView is: only the selected one may
 *  take the caret. */
function chat(id: string, target: string, rect: Rect) {
  pane(
    `<div data-tree-group="${id}"><div data-zone-body="${id}">
       <div data-chat-surface data-composer-surface-id="surface-${id}" data-composer-target="${target}">
         <button>Copy</button>
         <div data-composer-owner="surface-${id}" data-tree-group="${id}">
           <div contenteditable="true" data-slot="composer-rich-input" id="${target}" tabindex="0"></div>
         </div>
       </div>
     </div></div>`,
    rect
  )
  cleanups.push(registerFloatingComposer(`surface-${id}`, { groupId: id, target }))
}

/** The redesign's window: nav | chat list | chat. */
function mountWindow() {
  pane(
    `<nav data-slot="global-nav"><button id="badge"></button><button aria-current="page" id="nav-chats"></button></nav>`,
    [0, 0, 200, 800]
  )
  pane(
    `<div data-tree-group="sessions"><div data-zone-body="sessions">
       <button id="filter"></button>
       <div data-slot="row-button" id="row-1" tabindex="0"></div>
       <div aria-current="page" data-slot="row-button" id="row-open" tabindex="0"></div>
     </div></div>`,
    [200, 0, 480, 800]
  )
  chat('main', 'main', [486, 0, 1400, 800])
}

const byId = (id: string) => document.getElementById(id)!

const focusedId = () => document.activeElement?.id

function press(key: string, init: KeyboardEventInit = { ctrlKey: true }) {
  const event = new KeyboardEvent('keydown', {
    bubbles: true,
    cancelable: true,
    code: `Key${key.toUpperCase()}`,
    key,
    ...init
  })

  ;(document.activeElement ?? document.body).dispatchEvent(event)

  return event
}

/** Paste `text` wherever focus is. */
function paste(text: string) {
  const event = new Event('paste', { bubbles: true, cancelable: true })
  const getData = (type: string) => (type.startsWith('text') ? text : '')
  Object.defineProperty(event, 'clipboardData', { value: { files: { item: () => null, length: 0 }, getData, items: [] } })
  ;(document.activeElement ?? document.body).dispatchEvent(event)
}

/** The composer bus answers on the next macrotask. */
const settle = () => new Promise(resolve => setTimeout(resolve, 40))

beforeEach(() => {
  resetAllBindings()

  for (const [key, side] of Object.entries({ h: 'Left', j: 'Down', k: 'Up', l: 'Right' })) {
    setBinding(`view.focusPane${side}`, [`ctrl+${key}`])
  }

  const { unmount } = renderHook(
    () =>
      useKeybinds({
        archiveSelectedSession: () => undefined,
        openNewSessionTab: () => undefined,
        requestGateway: <T>() => Promise.resolve(undefined as T),
        startFreshSession: () => undefined,
        toggleCommandCenter: () => undefined,
        toggleSelectedPin: () => undefined
      }),
    { wrapper }
  )

  cleanups = [unmount, onComposerFocusRequest(({ target }) => focusComposerInput(document.getElementById(target)))]
})

afterEach(() => {
  cleanups.forEach(cleanup => cleanup())
  document.body.replaceChildren()
  $activeTreeGroup.set(null)
  resetAllBindings()
})

describe('neighborIndex', () => {
  it('takes the nearest box on that side, and none at the edge', () => {
    const nav = box([0, 0, 200, 800])
    const list = box([200, 0, 480, 800])
    const main = box([486, 0, 1400, 800])

    expect(neighborIndex(main, [nav, list], 'left')).toBe(1)
    expect(neighborIndex(nav, [main, list], 'right')).toBe(1)
    expect(neighborIndex(nav, [list, main], 'left')).toBe(-1)
    expect(neighborIndex(main, [nav, list], 'down')).toBe(-1)
  })

  it('prefers the longer shared edge between equally near boxes, and ignores diagonal ones', () => {
    const list = box([200, 0, 480, 800])
    const top = box([486, 0, 1400, 550])
    const bottom = box([486, 556, 1400, 800])

    expect(neighborIndex(list, [bottom, top], 'right')).toBe(1)
    expect(neighborIndex(top, [list, bottom], 'down')).toBe(1)
    expect(neighborIndex(box([0, 0, 100, 100]), [box([100, 100, 200, 200])], 'right')).toBe(-1)
  })
})

describe('moving focus between panes', () => {
  it('walks from the chat to the open chat in the list, to the current nav item, and back', async () => {
    mountWindow()
    byId('main').focus()

    expect(press('h').defaultPrevented).toBe(true)
    await settle()
    expect(focusedId()).toBe('row-open')

    press('h')
    expect(focusedId()).toBe('nav-chats')

    press('h')
    expect(focusedId()).toBe('nav-chats')

    press('l')
    expect(focusedId()).toBe('row-open')

    press('l')
    await settle()
    expect(focusedId()).toBe('main')
  })

  it('hands the caret from one split chat to the other', async () => {
    chat('a', 'main', [0, 0, 500, 800])
    chat('b', 'tile:b', [506, 0, 1000, 800])
    byId('main').focus()

    press('l')
    await settle()
    expect(focusedId()).toBe('tile:b')
    expect($activeTreeGroup.get()).toBe('b')

    press('h')
    await settle()
    expect(focusedId()).toBe('main')
  })

  it('starts from the zone last worked in when nothing has focus', () => {
    mountWindow()
    $activeTreeGroup.set('sessions')

    press('h')
    expect(focusedId()).toBe('nav-chats')
  })

  it('skips covered zones: a full page is the pane beside the nav', () => {
    mountWindow()
    document.querySelectorAll('[data-tree-group]').forEach(zone => zone.setAttribute('inert', ''))
    pane('<div data-overlay-surface data-page-surface><button id="setting"></button></div>', [200, 0, 1400, 800])
    byId('nav-chats').focus()

    press('l')
    expect(focusedId()).toBe('setting')

    press('h')
    expect(focusedId()).toBe('nav-chats')
  })

  it('enters and leaves a terminal, which floats over its zone from outside the layout', async () => {
    mountWindow()
    pane('<div data-tree-group="tools"><button id="strip"></button></div>', [1406, 0, 1800, 800])
    // The zone's kept-alive body: a host outside the zone that repeats its id.
    pane('<div data-pane-host="terminal" data-tree-group="tools"><div data-terminal-slot></div></div>', [1406, 40, 1800, 800])
    pane('<div data-terminal><textarea class="xterm-helper-textarea" id="term"></textarea></div>', [1406, 40, 1800, 800])
    byId('main').focus()

    press('l')
    expect(focusedId()).toBe('term')

    // Clicking into the terminal never tells the layout its zone is in use.
    $activeTreeGroup.set('main')
    press('h')
    await settle()
    expect(focusedId()).toBe('main')
  })

  it('keeps plain keys in the pane, where up/down and j/k walk its items', async () => {
    mountWindow()
    const typed: (string | undefined)[] = []
    cleanups.push(onComposerFocusRequest(({ typeChar }) => typed.push(typeChar)))
    byId('main').focus()
    press('h')

    press('k', {})
    expect(focusedId()).toBe('row-1')
    press('ArrowUp', { code: 'ArrowUp' })
    expect(focusedId()).toBe('filter')
    press('j', {})
    press('ArrowDown', { code: 'ArrowDown' })
    expect(focusedId()).toBe('row-open')
    // No pane below: the pane key walks the list as well.
    setBinding('view.focusPaneUp', ['mod+alt+up'])
    press('ArrowUp', { altKey: true, code: 'ArrowUp', ctrlKey: true })
    expect(focusedId()).toBe('row-1')

    expect(press('a', {}).defaultPrevented).toBe(false)
    // The focused row re-rendered away: focus is on the body, the keyboard still the pane's.
    byId('row-1').blur()
    press('a', {})
    expect(typed).toEqual([])
    press('j', {})
    expect(focusedId()).toBe('row-open')
  })

  it('types j into the chat from a pane the mouse is used in', () => {
    mountWindow()
    const typed: (string | undefined)[] = []
    cleanups.push(onComposerFocusRequest(({ typeChar }) => typed.push(typeChar)))
    $activeTreeGroup.set('sessions')
    press('h')
    byId('nav-chats').dispatchEvent(new MouseEvent('pointerdown', { bubbles: true }))

    press('j', {})
    expect(typed).toEqual(['j'])
  })

  it('keeps a paste out of the chat while a pane holds the keyboard, until the mouse is used', async () => {
    mountWindow()
    const pasted: string[] = []
    cleanups.push(onComposerInsertRequest(({ text }) => pasted.push(text)))
    byId('main').focus()
    press('h')
    expect(focusedId()).toBe('row-open')

    paste('held back')
    await settle()
    expect(pasted).toEqual([])

    byId('row-open').dispatchEvent(new MouseEvent('pointerdown', { bubbles: true }))
    expect(focusedId()).toBe('row-open')
    paste('to the chat')
    await settle()
    expect(pasted).toEqual(['to the chat'])
  })

  it('leaves up/down to a tree in the pane, and maps j/k onto its arrows', () => {
    mountWindow()
    pane('<div data-tree-group="files"><div role="tree" id="tree" tabindex="0"></div></div>', [1406, 0, 1800, 800])
    const keys: string[] = []
    byId('tree').addEventListener('keydown', event => keys.push(event.key))
    byId('main').focus()
    press('l')
    expect(focusedId()).toBe('tree')

    press('j', {})
    press('ArrowUp', { code: 'ArrowUp' })
    expect(keys).toEqual(['ArrowDown', 'ArrowUp'])
    expect(focusedId()).toBe('tree')
  })

  it('moves on from a chat row without the row hearing the key: Alt+arrow there reorders the chats', () => {
    mountWindow()
    setBinding('view.focusPaneUp', ['mod+alt+up'])
    const heard: string[] = []
    byId('row-open').addEventListener('keydown', event => heard.push(event.key))
    byId('main').focus()
    press('h')

    press('ArrowUp', { altKey: true, code: 'ArrowUp', ctrlKey: true })
    expect(focusedId()).toBe('row-1')
    press('j', {})
    press('k', {})
    expect(focusedId()).toBe('row-1')
    expect(heard).toEqual([])
  })

  it('steps through every line of a mixed list, and through radios that have no arrow keys', () => {
    pane('<nav data-slot="global-nav"><button aria-current="page" id="nav-page"></button></nav>', [0, 0, 200, 800])
    pane(
      `<div data-tree-group="sessions">
         <button data-slot="row-button" id="chat"></button>
         <div data-slot="portal-project-row" id="project" role="button" tabindex="0"></div>
         <div id="item"><span><button data-slot="row-button" id="chat-2"></button></span><button id="dots"></button></div>
         <div id="fold"><button data-slot="row-button" id="more"></button><button data-slot="row-button" id="less"></button></div>
         <button id="older"></button>
         <div role="radiogroup"><button id="all" role="radio"></button><button id="unread" role="radio"></button></div>
         <button id="play"></button><div id="time" role="slider" tabindex="0"></div>
       </div>`,
      [200, 0, 480, 800]
    )
    // The controls above and below the row are in line with its ⋮, which is still not the next item.
    const place = (el: Element, rect: Rect) => {
      el.getBoundingClientRect = () => new DOMRect(...rect)
    }
    place(byId('project'), [440, 150, 20, 20])
    place(byId('item'), [200, 198, 280, 34])
    place(byId('chat-2').parentElement!, [210, 200, 220, 30])
    place(byId('chat-2'), [210, 200, 220, 30])
    place(byId('dots'), [440, 205, 20, 20])
    place(byId('fold'), [200, 236, 280, 28])
    place(byId('more'), [210, 240, 100, 20])
    place(byId('less'), [320, 240, 100, 20])
    place(byId('older'), [440, 280, 20, 20])
    place(byId('play'), [210, 400, 20, 20])
    place(byId('time'), [240, 400, 200, 20])
    byId('nav-page').focus()
    press('l')

    const walk = (keys: string) => [...keys].map(key => (press(key, {}), focusedId()))
    expect(walk('jjlhj')).toEqual(['project', 'chat-2', 'dots', 'chat-2', 'more'])
    expect(walk('ljkkj')).toEqual(['less', 'older', 'less', 'chat-2', 'more'])
    expect(walk('jjjkj')).toEqual(['older', 'all', 'unread', 'all', 'unread'])
    expect(walk('jlh')).toEqual(['play', 'time', 'play'])
  })

  it('lets go of a pane that is hidden, and of a page once its zone shows the chat again', () => {
    mountWindow()
    const typed: (string | undefined)[] = []
    cleanups.push(onComposerFocusRequest(({ typeChar }) => typeChar && typed.push(typeChar)))
    byId('main').focus()
    press('h')
    const list = byId('row-open').closest<HTMLElement>('[data-tree-group]')!
    list.checkVisibility = () => false
    byId('row-open').blur()
    // The chord that shows it again does not give it the keyboard back.
    press('Control')
    list.checkVisibility = () => true
    press('a', {})
    expect(typed).toEqual(['a'])

    // Library, in the chat's own zone: from there to the message box, then to a button of the chat.
    const editor = byId('main')
    editor.insertAdjacentHTML('beforebegin', '<button id="copy"></button>')
    byId('nav-chats').focus()
    editor.closest('[data-chat-surface]')!.setAttribute('inert', '')
    // A browser focuses nothing inert; jsdom does.
    editor.focus = () => undefined
    editor.closest('[data-zone-body]')!.insertAdjacentHTML('afterbegin', '<button id="library"></button>')
    press('l')
    press('l')
    expect(focusedId()).toBe('library')
    editor.closest('[data-chat-surface]')!.removeAttribute('inert')
    Reflect.deleteProperty(editor, 'focus')
    editor.focus()
    byId('copy').focus()
    press('b', {})
    expect(typed).toEqual(['a', 'b'])
  })

  it('never answers the chat from a pane holding the keyboard, also when its focused row has gone', () => {
    mountWindow()
    pane(
      '<div data-approval-stack><div data-stack-active="true"></div><button data-approval-run id="run"></button></div>',
      [500, 600, 900, 700]
    )
    const approved = vi.fn()
    const letterIsForeign = () => isForeignKeystroke(new KeyboardEvent('keydown', { key: 'a' }), null)
    byId('run').addEventListener('click', approved)
    byId('main').focus()
    press('h')

    // In a menu opened from the pane, a letter is the menu's.
    openMenu()
    expect(letterIsForeign()).toBe(true)
    byId('menu').remove()
    byId('row-open').focus()
    byId('row-open').remove()

    press('Enter', { code: 'Enter' })
    expect(approved).not.toHaveBeenCalled()
    expect(letterIsForeign()).toBe(true)

    document.body.dispatchEvent(new MouseEvent('pointerdown', { bubbles: true }))
    press('Enter', { code: 'Enter' })
    expect(approved).toHaveBeenCalledOnce()
    expect(letterIsForeign()).toBe(false)
  })

  it('lands on the page that covers a chat in its own zone, and steps past its text fields', () => {
    pane('<nav data-slot="global-nav"><button aria-current="page" id="nav-page"></button></nav>', [0, 0, 200, 800])
    pane(
      `<div data-tree-group="main"><div data-zone-body="main">
         <div data-composer-target="main" inert><div contenteditable="true" data-slot="composer-rich-input"></div></div>
         <textarea id="ask"></textarea>
         <button id="first"></button><input id="search" /><button id="second"></button>
       </div></div>`,
      [200, 0, 1400, 800]
    )
    byId('nav-page').focus()

    press('l')
    expect(focusedId()).toBe('first')
    press('j', {})
    expect(focusedId()).toBe('second')
  })

  it('moves between lines with j/k and along one with h/l', () => {
    pane('<nav data-slot="global-nav"><button aria-current="page" id="nav-page"></button></nav>', [0, 0, 200, 800])
    pane(
      `<div data-overlay-surface data-page-surface>
         <button id="above"></button><button id="got-it"></button><button id="go"></button><button id="below"></button>
       </div>`,
      [200, 0, 1400, 800]
    )

    for (const [id, x, y, width, height] of [
      ['above', 800, 60, 290, 36],
      ['got-it', 890, 226, 56, 28],
      ['go', 957, 228, 136, 24],
      ['below', 501, 400, 592, 62]
    ] as const) {
      byId(id).getBoundingClientRect = () => new DOMRect(x, y, width, height)
    }

    byId('nav-page').focus()
    press('l')
    const steps = ['j', 'h', 'l', 'l', 'j', 'k', 'l', 'k'].map(key => (press(key, {}), focusedId()))
    expect(steps).toEqual(['got-it', 'got-it', 'go', 'go', 'below', 'got-it', 'go', 'above'])
  })

  it('goes on into a page opened from the nav, which focuses itself', () => {
    pane('<nav data-slot="global-nav"><button aria-current="page" id="nav-page"></button></nav>', [0, 0, 200, 800])
    pane(
      '<div data-overlay-surface data-page-surface id="page" tabindex="-1"><button id="first"></button></div>',
      [200, 0, 1400, 800]
    )
    byId('nav-page').focus()
    press('l')
    press('h')
    expect(focusedId()).toBe('nav-page')

    byId('page').focus()
    expect(press('j', {}).defaultPrevented).toBe(true)
    expect(focusedId()).toBe('first')

    // Opened with the mouse, the page's letters stay its own.
    byId('nav-page').focus()
    byId('nav-page').dispatchEvent(new MouseEvent('pointerdown', { bubbles: true }))
    byId('page').focus()
    press('j', {})
    expect(focusedId()).toBe('page')
  })

  it('moves across radio tiles without picking one, by the tile rather than its hidden input', () => {
    pane('<nav data-slot="global-nav"><button aria-current="page" id="nav-page"></button></nav>', [0, 0, 200, 800])
    pane(
      `<div data-overlay-surface data-page-surface><button id="top"></button>
         <div role="radiogroup">
           <label><input checked id="light" name="mode" type="radio" /></label>
           <label><input id="dark" name="mode" type="radio" /></label>
         </div><button id="scroll"></button>
         <input id="field" /><button id="below"></button>
       </div>`,
      [200, 0, 1400, 800]
    )
    const place = (el: Element, rect: Rect) => {
      el.getBoundingClientRect = () => new DOMRect(...rect)
    }
    place(byId('top'), [500, 30, 50, 20])
    place(byId('light').parentElement!, [500, 200, 90, 60])
    place(byId('dark').parentElement!, [600, 200, 90, 60])
    // Floats over the seam between the tiles.
    place(byId('scroll'), [585, 215, 30, 30])
    place(byId('below'), [500, 400, 90, 30])
    byId('nav-page').focus()
    press('l')

    const steps = ['j', 'l', 'h', 'j', 'k'].map(key => (press(key, {}), focusedId()))
    expect(steps).toEqual(['light', 'dark', 'light', 'below', 'light'])
    expect(press('ArrowRight', { code: 'ArrowRight' }).defaultPrevented).toBe(true)
    expect(focusedId()).toBe('dark')
    expect((byId('light') as HTMLInputElement).checked).toBe(true)

    // Reached any other way, a radio keeps its native arrows.
    byId('dark').dispatchEvent(new MouseEvent('pointerdown', { bubbles: true }))
    expect(press('ArrowLeft', { code: 'ArrowLeft' }).defaultPrevented).toBe(false)
  })

  const openMenu = () => {
    pane(
      '<div data-state="open" id="menu" role="menu" tabindex="-1"><div id="item" role="menuitem" tabindex="-1"></div></div>',
      [400, 200, 600, 500]
    )
    const keys: string[] = []
    byId('menu').addEventListener('keydown', event => keys.push(event.key))
    byId('item').focus()

    return keys
  }

  it('moves through a menu opened from the pane with the same keys', () => {
    mountWindow()
    byId('main').focus()
    press('h')
    const keys = openMenu()

    press('j', {})
    press('k', {})
    press('h', {})
    expect(keys.filter(key => key.startsWith('Arrow'))).toEqual(['ArrowDown', 'ArrowUp', 'ArrowLeft'])
    expect(focusedId()).toBe('item')

    // The menu's own arrows reach it once, untouched.
    keys.length = 0
    expect(press('ArrowDown', { code: 'ArrowDown' }).defaultPrevented).toBe(false)
    expect(keys).toEqual(['ArrowDown'])
  })

  it('hands a widget one arrow when a pane key is rebound to that bare arrow', () => {
    mountWindow()
    pane('<div data-tree-group="files"><div role="tree" id="tree" tabindex="0"></div></div>', [1406, 0, 1800, 800])
    setBinding('view.focusPaneDown', ['down'])
    const heard: string[] = []
    const note = (event: Event) => heard.push(event.defaultPrevented ? 'used up' : 'to act on')

    byId('tree').addEventListener('keydown', note)
    byId('main').focus()
    press('l')
    expect(focusedId()).toBe('tree')
    press('ArrowDown', { code: 'ArrowDown' })
    // The forwarded arrow only: the key press itself stops at the shortcut.
    expect(heard).toEqual(['to act on'])

    heard.length = 0
    openMenu()
    byId('menu').addEventListener('keydown', note)
    press('ArrowDown', { code: 'ArrowDown' })
    expect(heard).toEqual(['to act on'])
  })

  it('leaves the letters of any other menu to its typeahead, while the pane keys still move in it', () => {
    mountWindow()
    const keys = openMenu()

    expect(press('j', {}).defaultPrevented).toBe(false)
    expect(keys).toEqual(['j'])
    press('h')
    expect(keys).toContain('ArrowLeft')
    expect(focusedId()).toBe('item')
  })

  it('steps through a dialog opened from the pane, and leaves a letter typed in its field alone', () => {
    mountWindow()
    byId('main').focus()
    press('h')
    pane(
      '<div data-state="open" role="dialog"><input id="name" /><button id="cancel"></button><button id="ok"></button></div>',
      [400, 200, 800, 500]
    )
    byId('cancel').focus()
    press('j', {})
    expect(focusedId()).toBe('ok')

    byId('name').focus()
    expect(press('j', {}).defaultPrevented).toBe(false)
    expect(focusedId()).toBe('name')
  })

  it("opens the focused item's menu only in a pane holding the keyboard", () => {
    mountWindow()
    const opened: string[] = []
    const note = (event: Event) => opened.push((event.target as HTMLElement).id)
    document.body.addEventListener('contextmenu', note)
    cleanups.push(() => document.body.removeEventListener('contextmenu', note))

    byId('row-1').focus()
    press('m', {})
    expect(opened).toEqual([])

    byId('main').focus()
    press('h')
    press('m', {})
    expect(opened).toEqual(['row-open'])

    // The file tree's menu sits on the row inside the focused item.
    byId('row-1').innerHTML = '<div data-slot="tree-row" id="file"></div>'
    byId('row-1').focus()
    press('m', {})
    expect(opened).toEqual(['row-open', 'file'])
  })

  it('leaves focus in an open dialog', () => {
    mountWindow()
    pane('<div data-state="open" role="dialog"><button id="confirm"></button></div>', [400, 200, 800, 500])
    byId('confirm').focus()

    press('h')
    expect(focusedId()).toBe('confirm')
  })

  it('focuses a pane with nothing to operate, so the next press starts there', () => {
    mountWindow()
    const empty = pane('<div data-tree-group="empty"><p>Nothing here</p></div>', [1406, 0, 1800, 800])
    byId('main').focus()

    press('l')
    expect(document.activeElement).toBe(empty)

    press('h')
    expect($activeTreeGroup.get()).toBe('main')
  })
})
