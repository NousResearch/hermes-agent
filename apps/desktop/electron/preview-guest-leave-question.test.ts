import { EventEmitter } from 'node:events'

import type { NavigationEntry, WebContents } from 'electron'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { GUEST_PRESS_CHANNEL } from './preview-guest-gesture'
import { replaceAndReturn } from './preview-guest-leave'
import {
  announcePreviewNavigation,
  LEAVE_MS,
  noteGuestCommand,
  PREVIEW_LEAVE_CHANNEL,
  type PreviewLeaveEvent,
  type PreviewNavigationNotice,
  repeatPreviewStep,
  watchPreviewGuestLeave
} from './preview-guest-leave-question'

const SITE = 'https://docs.example'

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

/** A tab on `/editor`, between `/plain` and `/later`, as Electron keeps its history. */
function openTab() {
  const owner = { isDestroyed: () => false, send: vi.fn() }
  let states = 0
  const entryOf = (path: string): NavigationEntry => ({ pageState: `state ${++states}`, title: '', url: SITE + path })
  let entries = ['/plain', '/editor', '/later'].map(entryOf)
  let active = 1

  const history = {
    getActiveIndex: () => active,
    getAllEntries: () => entries,
    getEntryAtIndex: (index: number) => entries[index],
    goBack: vi.fn(),
    goForward: vi.fn(),
    goToIndex: vi.fn(),
    length: () => entries.length
  }

  const guest = Object.assign(new EventEmitter(), {
    hostWebContents: owner,
    id: 7,
    ipc: new EventEmitter(),
    loadURL: async () => undefined,
    navigationHistory: history
  }) as unknown as EventEmitter & WebContents

  watchPreviewGuestLeave(guest)
  guest.emit('did-navigate')

  const start = (path: string, isSameDocument: boolean, isMainFrame = true) =>
    guest.emit('did-start-navigation', { isMainFrame, isSameDocument, url: SITE + path })

  /** The page gives itself another address. */
  const push = (path: string) => {
    start(path, true)
    entries = [...entries.slice(0, active + 1), entryOf(path)]
    active += 1
    guest.emit('did-navigate-in-page', {}, SITE + path, true)
  }

  /** Another page is on screen. */
  const land = (path: string) => {
    start(path, false)
    entries = [...entries.slice(0, active + 1), entryOf(path)]
    active += 1
    guest.emit('did-navigate')
  }

  /** History is full: the oldest entry falls off. */
  const dropOldest = () => {
    entries = entries.slice(1)
    active -= 1
  }

  /** The page objects to being left; returns whether it was left all the same. */
  const object = () => {
    const preventDefault = vi.fn()
    guest.emit('will-prevent-unload', { preventDefault })

    return preventDefault.mock.calls.length === 1
  }

  const sender = owner as unknown as WebContents
  const announce = (notice: PreviewNavigationNotice) => announcePreviewNavigation(sender, guest, notice)
  const told = () => owner.send.mock.lastCall?.[1] as PreviewLeaveEvent
  const repeat = (question = told().question) => repeatPreviewStep(sender, guest, question)

  return { announce, dropOldest, guest, history, land, object, owner, push, repeat, sender, start, told }
}

type Tab = ReturnType<typeof openTab>

it('keeps a page that asks to stay, and says what would have left it', () => {
  const { announce, guest, object, owner, told } = openTab()

  noteGuestCommand(guest, 'back')
  expect(object()).toBe(false)
  expect(owner.send.mock.lastCall).toEqual([
    PREVIEW_LEAVE_CHANNEL,
    { command: 'back', link: undefined, question: expect.any(Number), webContentsId: 7 }
  ])

  guest.ipc.emit(GUEST_PRESS_CHANNEL, {}, 'mouse', 0, `${SITE}/next`)
  expect(object()).toBe(false)
  expect(told()).toMatchObject({ command: undefined, link: `${SITE}/next` })

  announce({ kind: 'open', url: `${SITE}/other` })
  object()
  expect(told()).toMatchObject({ command: 'open', link: undefined })
  // Nothing is left over for the next time.
  object()
  expect(told()).toMatchObject({ command: undefined, link: undefined })
})

it('asks nobody about a page that Stop ends for the camera, also while a question about it is open', () => {
  const { announce, guest, object, owner, start, told } = openTab()

  announce({ kind: 'reload' })
  object()
  const { question } = told()
  owner.send.mockClear()

  replaceAndReturn(guest)
  expect(object()).toBe(true)
  expect(owner.send).not.toHaveBeenCalled()

  // The page that comes back is asked about again, and Leave from before does not count for it.
  start('about:blank', false)
  guest.emit('did-navigate', {}, 'about:blank')
  guest.emit('did-navigate', {}, `${SITE}/editor`)
  announce({ kind: 'reload', question })
  expect(object()).toBe(false)
  expect(owner.send).toHaveBeenCalledOnce()
})

it.each<[string, PreviewNavigationNotice, string]>([
  ['Back', { kind: 'back' }, '/plain'],
  ['Forward', { kind: 'forward' }, '/later'],
  ['an address', { kind: 'open', url: `${SITE}/editor#end` }, '/editor#end']
])('forgets %s once it only moved within the page', (_name, notice, path) => {
  const { announce, object, start, told } = openTab()

  announce(notice)
  start(path, true)
  object()
  expect(told().command).toBeUndefined()
})

it.each<PreviewNavigationNotice>([
  { kind: 'back' },
  { kind: 'close' },
  { kind: 'open', url: `${SITE}/other` },
  { kind: 'reload' }
])('still knows about $kind when the page changes its address before it objects', notice => {
  const { announce, object, push, told } = openTab()

  announce(notice)
  push('/editor?draft=42')
  object()
  expect(told().command).toBe(notice.kind)
})

describe('a Leave is good for its own navigation only', () => {
  const leave = (tab: Tab) => {
    tab.announce({ kind: 'reload' })
    expect(tab.object()).toBe(false)
    tab.announce({ kind: 'reload', question: tab.told().question })
  }

  it('lets that navigation go, once', () => {
    const tab = openTab()

    leave(tab)
    expect(tab.object()).toBe(true)
    expect(tab.object()).toBe(false)
  })

  it.each<[string, (tab: Tab) => void]>([
    ['the page moves within itself', tab => tab.push('/editor?draft=42')],
    ['another navigation starts', tab => tab.start('/other', false)],
    ['it does not start in time', () => vi.advanceTimersByTime(LEAVE_MS)],
    ['the user types in the page', tab => tab.guest.emit('before-input-event', {}, { type: 'keyDown' })],
    ['the user presses in the page', tab => tab.guest.emit('before-mouse-event', {}, { type: 'mouseDown' })],
    ['the user taps the page', tab => tab.guest.emit('input-event', {}, { type: 'gestureTap' })],
    ['the agent acts', tab => tab.announce({ kind: 'none' })],
    ['the agent reloads', tab => tab.announce({ kind: 'reload' })],
    ['a gesture in the page starts another', tab => noteGuestCommand(tab.guest, 'reload')]
  ])('ends when %s', (_name, happens) => {
    const tab = openTab()

    leave(tab)
    happens(tab)
    expect(tab.object()).toBe(false)
  })

  it('is not ended by a frame inside the page', () => {
    const tab = openTab()

    leave(tab)
    tab.start('/ad', false, false)
    expect(tab.object()).toBe(true)
  })

  it.each<[string, (tab: Tab) => void]>([
    ['was answered before', tab => void tab.announce({ kind: 'reload', question: tab.told().question })],
    ['was about an earlier page', tab => tab.land('/next')],
    ['is older than a gesture in the page', tab => noteGuestCommand(tab.guest, 'back')]
  ])('is refused for a question that %s', (_name, happens) => {
    const tab = openTab()

    tab.announce({ kind: 'reload' })
    tab.object()
    const { question } = tab.told()
    happens(tab)
    tab.announce({ kind: 'reload', question })
    expect(tab.object()).toBe(false)
  })

  it('still answers its question when the agent did something in the page meanwhile', () => {
    const tab = openTab()

    tab.announce({ kind: 'reload' })
    tab.object()
    const { question } = tab.told()
    tab.announce({ kind: 'none' })
    tab.announce({ kind: 'reload', question })
    expect(tab.object()).toBe(true)
  })

  it('is taken only from the window that shows the page', () => {
    const tab = openTab()

    tab.announce({ kind: 'reload' })
    tab.object()
    const notice = { kind: 'reload', question: tab.told().question } as const
    announcePreviewNavigation(openTab().sender, tab.guest, notice)
    expect(tab.object()).toBe(false)
  })
})

describe('Leave on Back or Forward goes to the page the user meant', () => {
  const ask = (tab: Tab, kind: 'back' | 'forward') => {
    tab.announce({ kind })
    expect(tab.object()).toBe(false)
  }

  it.each(['back', 'forward'] as const)('one step %s while the page stood still', kind => {
    const tab = openTab()

    ask(tab, kind)
    expect(tab.repeat()).toBe(true)
    expect(kind === 'back' ? tab.history.goBack : tab.history.goForward).toHaveBeenCalledOnce()
    expect(tab.object()).toBe(true)
  })

  it.each<[string, (tab: Tab) => void, number]>([
    ['gave itself an address', tab => tab.push('/editor?draft=42'), 0],
    [
      'gave itself two, and the history was full',
      tab => {
        tab.land('/form')
        ask(tab, 'back')
        tab.push('/form?1')
        tab.dropOldest()
        tab.push('/form?2')
      },
      0
    ]
  ])('when the page %s meanwhile', (_name, happens, index) => {
    const tab = openTab()

    ask(tab, 'back')
    happens(tab)
    expect(tab.repeat()).toBe(true)
    expect(tab.history.goToIndex).toHaveBeenCalledExactlyOnceWith(index)
    expect(tab.object()).toBe(true)
  })

  it('past the addresses the page gave itself before', () => {
    const tab = openTab()

    tab.push('/editor?draft=42')
    ask(tab, 'back')
    tab.push('/editor?draft=43')
    tab.repeat()
    expect(tab.history.goToIndex).toHaveBeenCalledExactlyOnceWith(0)
  })

  it('and nowhere when that page has left the history', () => {
    const tab = openTab()

    ask(tab, 'forward')
    tab.push('/later')
    expect(tab.repeat()).toBe(false)
    expect(tab.history.goToIndex).not.toHaveBeenCalled()
    expect(tab.object()).toBe(false)
  })

  it('and nowhere when another page is on screen by then', () => {
    const tab = openTab()

    ask(tab, 'back')
    const { question } = tab.told()
    tab.land('/next')
    // No page went missing: there is nothing to tell the user.
    expect(tab.repeat(question)).toBe(true)
    expect(tab.history.goBack).not.toHaveBeenCalled()
    expect(tab.history.goToIndex).not.toHaveBeenCalled()
  })
})
