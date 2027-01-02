import { EventEmitter } from 'node:events'

import type { BrowserWindow, WebContents } from 'electron'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { watchHeldKeys } from './ask-once'
import { UNSAVED_ANSWER_MS } from './preview-guest-unsaved'
import { type ActiveWork, NO_ACTIVE_WORK } from './quit-guard'
import { createQuitHold } from './quit-hold'
import { onSessionEnd } from './session-end'

vi.mock('electron', () => ({ webContents: { getAllWebContents: () => [] } }))
vi.mock('./preview-guest-throttle', () => ({ isPreviewGuestSession: () => true }))

beforeEach(() => void vi.useFakeTimers())
afterEach(() => void vi.useRealTimers())

const PAGES = {
  'always asks to stay': async () => true,
  'has nothing unsaved': async () => false,
  hangs: () => new Promise(() => undefined),
  none: null
}

type PageKind = keyof typeof PAGES
type WindowState = 'cannot be shown' | 'front' | 'hidden' | 'minimized' | 'none'
const STATES: WindowState[] = ['front', 'hidden', 'minimized', 'none', 'cannot be shown']
/** How a quit reaches the app. The last three may not be held up. */
type Source = 'menu' | 'session end' | 'shortcut' | 'update restart' | 'window x'

/** The app as main wires it: `before-quit` and the last window's `close` both come by the hold. */
function app(state: WindowState, page: PageKind, running: ActiveWork = NO_ACTIVE_WORK) {
  const on = { hidden: state === 'hidden' || state === 'cannot be shown', minimized: state === 'minimized' }

  const window = Object.assign(new EventEmitter(), {
    isDestroyed: () => false,
    isMinimized: () => on.minimized,
    isVisible: () => !on.hidden,
    restore: () => (on.minimized = false),
    show: () => (on.hidden = state === 'cannot be shown')
  }) as unknown as BrowserWindow

  const windows = state === 'none' ? [] : [window]
  const answer = PAGES[page]

  const guest = {
    getTitle: () => 'Form',
    getURL: () => '',
    isCrashed: () => false,
    isDestroyed: () => false,
    mainFrame: { framesInSubtree: [{ executeJavaScript: answer }] }
  } as unknown as WebContents

  let reply!: (response: number) => void
  const showMessageBox = vi.fn(
    (..._args: unknown[]) => new Promise(resolve => (reply = response => resolve({ response })))
  )
  const showMainWindow = vi.fn()
  const seen = { mustGo: false, ownsBackend: true, quit: false, work: running }

  const hold = createQuitHold({
    hiddenWindow: () => windows[0],
    mustGo: () => seen.mustGo,
    ownsBackend: () => seen.ownsBackend,
    pages: () => (answer ? [guest] : []),
    prompts: { showMessageBox } as never,
    quit: () => quit(),
    showMainWindow,
    restoreFromTray: () => undefined,
    unhide: () => undefined,
    windows: () => windows,
    work: () => seen.work,
    workWindow: () => windows.find(one => one.isVisible())
  })

  const request = () => void (seen.quit = !hold.hold({ preventDefault: () => undefined }))
  const quit = request

  const from: Record<Source, () => void> = {
    menu: quit,
    'session end': () => {
      hold.confirm()
      quit()
    },
    shortcut: quit,
    'update restart': () => {
      seen.mustGo = true
      quit()
    },
    'window x': request
  }

  const signals = new EventEmitter()
  const idle = new EventEmitter()
  onSessionEnd({
    app: Object.assign(new EventEmitter(), { quit }),
    platform: 'linux',
    powerMonitor: idle,
    settle: hold.confirm,
    signals
  })

  return {
    from,
    hasQuit: () => seen.quit,
    hold,
    putAway: () => void (on.minimized = true),
    isShown: () => windows.length > 0 && !on.hidden && !on.minimized,
    reply: async (response: number) => {
      reply(response)
      await vi.advanceTimersByTimeAsync(0)
    },
    showMainWindow,
    showMessageBox,
    signals,
    onAttachedGateway: () => void (seen.ownsBackend = false),
    startsWork: (work: ActiveWork) => (seen.work = work),
    window
  }
}

const settled = () => vi.advanceTimersByTimeAsync(UNSAVED_ANSWER_MS)

describe.each<Source>(['menu', 'shortcut', 'window x'])('a quit from %s', source => {
  describe.each(STATES)('with the window: %s', state => {
    it('asks about a page that wants to stay, where the user sees it, and goes on a second request once it can be read', async () => {
      const one = app(state, 'always asks to stay')
      one.from[source]()
      // The other half of a double click, before the page has even answered.
      one.from[source]()
      expect(one.hasQuit()).toBe(false)
      await vi.advanceTimersByTimeAsync(0)
      expect(one.showMessageBox).toHaveBeenCalledOnce()
      expect(one.showMessageBox.mock.lastCall).toHaveLength(one.isShown() ? 2 : 1)
      expect(one.isShown()).toBe(!['cannot be shown', 'none'].includes(state))

      for (const [wait, at] of [
        [100, 100],
        [350, 450],
        [150, 600]
      ]) {
        await vi.advanceTimersByTimeAsync(wait)
        one.from[source]()
        expect(one.hasQuit(), `${at} ms`).toBe(at === 600)
      }

      expect(one.showMessageBox).toHaveBeenCalledOnce()
    })

    it('goes on the second request at once when no dialog can be shown', async () => {
      const one = app(state, 'always asks to stay')
      one.showMessageBox.mockRejectedValue(new Error('no display'))
      one.from[source]()
      await vi.advanceTimersByTimeAsync(0)
      expect(one.hasQuit()).toBe(false)
      one.from[source]()
      expect(one.hasQuit()).toBe(true)
    })

    it('goes on Quit; on Stay the app is on screen and asks the next time', async () => {
      const one = app(state, 'always asks to stay')
      one.from[source]()
      await settled()
      await one.reply(0)
      expect(one.hasQuit()).toBe(false)
      expect(one.showMainWindow).toHaveBeenCalledTimes(one.isShown() ? 0 : 1)

      one.from[source]()
      await settled()
      expect(one.showMessageBox).toHaveBeenCalledTimes(2)
      await one.reply(1)
      expect(one.hasQuit()).toBe(true)
    })

    it.each<PageKind>(['none', 'has nothing unsaved', 'hangs'])('goes without a question, page: %s', async page => {
      const one = app(state, page)
      one.from[source]()
      expect(one.hasQuit()).toBe(page === 'none')
      await settled()
      expect(one.hasQuit()).toBe(true)
      expect(one.showMessageBox).not.toHaveBeenCalled()
    })
  })
})

describe.each<Source>(['session end', 'update restart'])('%s', source => {
  it.each(STATES.flatMap(state => (Object.keys(PAGES) as PageKind[]).map(page => [state, page] as const)))(
    'is never held up, window: %s, page: %s',
    async (state, page) => {
      const first = app(state, page)
      first.from[source]()
      expect(first.hasQuit()).toBe(true)

      const second = app(state, page)
      second.from.menu()
      await settled()
      second.from[source]()
      expect(second.hasQuit()).toBe(true)
      expect(first.showMessageBox).not.toHaveBeenCalled()
    }
  )
})

it('asks about a page on Ctrl-C, by the same rule, and not on SIGTERM', async () => {
  const one = app('front', 'always asks to stay')
  one.signals.emit('SIGINT')
  one.signals.emit('SIGINT')
  await settled()
  expect(one.hasQuit()).toBe(false)
  expect(one.showMessageBox).toHaveBeenCalledOnce()
  one.signals.emit('SIGINT')
  expect(one.hasQuit()).toBe(true)

  const ended = app('front', 'always asks to stay')
  ended.signals.emit('SIGTERM')
  expect(ended.hasQuit()).toBe(true)
})

// With no unsaved page a quit does what it did before pages were asked.
describe.each([
  ['running chats', { count: 1, titles: ['Fix login'] }],
  ['unsaved files', { ...NO_ACTIVE_WORK, unsavedFiles: ['notes.md'] }]
])('a quit with %s and no unsaved page', (name, work: ActiveWork) => {
  describe.each<PageKind>(['none', 'has nothing unsaved'])('page: %s', page => {
    it.each(['menu', 'Ctrl-C'])('asks once from %s, and ignores further requests until the answer', async source => {
      const one = app('front', page, work)
      const request = source === 'menu' ? one.from.menu : () => void one.signals.emit('SIGINT')

      for (let times = 0; times < 4; times++) {
        request()
        await settled()
        expect(one.hasQuit()).toBe(false)
      }

      expect(one.showMessageBox).toHaveBeenCalledOnce()
      await one.reply(1)
      expect(one.hasQuit()).toBe(true)
    })

    it('leaves a minimized window as it is, and goes when no window is visible', async () => {
      const minimized = app('minimized', page, work)
      minimized.from.menu()
      await settled()
      await minimized.reply(0)
      expect(minimized.hasQuit()).toBe(false)
      expect(minimized.isShown()).toBe(false)
      expect(minimized.showMainWindow).not.toHaveBeenCalled()

      const hidden = app('hidden', page, work)
      hidden.from.menu()
      await settled()
      expect(hidden.hasQuit()).toBe(true)
      expect(hidden.showMessageBox).not.toHaveBeenCalled()
    })

    it('keeps files, and nothing else, when the dialog fails, each time', async () => {
      const one = app('front', page, work)
      one.showMessageBox.mockRejectedValue(new Error('no display'))

      for (let times = 0; times < 2; times++) {
        one.from.menu()
        await settled()
        expect(one.hasQuit()).toBe(name === 'running chats')
      }
    })
  })
})

it.each<[PageKind, number]>([
  ['none', 0],
  ['has nothing unsaved', 0],
  ['always asks to stay', 1]
])('on a gateway that outlives the app, only the page can hold a quit mid-chat, page: %s', async (page, questions) => {
  const one = app('front', page, { count: 11, titles: ['Fix login'] })
  one.onAttachedGateway()
  one.from.menu()
  await settled()
  expect(one.showMessageBox).toHaveBeenCalledTimes(questions)
  expect(one.hasQuit()).toBe(questions === 0)
})

it('leaves a window that the user put away during the question where it is', async () => {
  const one = app('front', 'always asks to stay')
  one.from.menu()
  await settled()
  one.putAway()
  await one.reply(0)
  expect(one.hasQuit()).toBe(false)
  expect(one.showMainWindow).not.toHaveBeenCalled()
})

it('lets a window that stays take back only a quit that was let go, not one still being asked about', async () => {
  const one = app('front', 'always asks to stay')
  one.from.menu()
  await settled()
  one.hold.release()
  // Still the same question: a second request after a moment is meant, and goes.
  await vi.advanceTimersByTimeAsync(1_000)
  one.from.menu()
  await settled()
  expect(one.hold.isSettled()).toBe(true)

  one.hold.release()
  expect(one.hold.isSettled()).toBe(false)
})

it('still asks about a chat that starts while a quit nobody was asked about waits', async () => {
  const one = app('front', 'has nothing unsaved')
  one.from.menu()
  await settled()
  expect(one.hasQuit()).toBe(true)
  one.startsWork({ count: 1, titles: [] })
  one.from.menu()
  await settled()
  expect(one.hasQuit()).toBe(false)
  expect(one.showMessageBox).toHaveBeenCalledOnce()
})

// Last: it leaves the time of a held key behind, and the next test's clock starts anew.
it('takes a held key for no second request, however long it is held', async () => {
  const electron = new EventEmitter()
  const contents = new EventEmitter()
  watchHeldKeys(electron as never)
  electron.emit('web-contents-created', {}, contents)
  const one = app('front', 'always asks to stay')
  one.from.shortcut()

  for (let held = 0; held < 3_000; held += 100) {
    await vi.advanceTimersByTimeAsync(100)
    contents.emit('before-input-event', {}, { isAutoRepeat: true })
    one.from.shortcut()
    expect(one.hasQuit()).toBe(false)
  }

  await vi.advanceTimersByTimeAsync(1_000)
  contents.emit('before-input-event', {}, { isAutoRepeat: false })
  one.from.shortcut()
  expect(one.hasQuit()).toBe(true)
})
