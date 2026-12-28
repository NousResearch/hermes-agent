// @vitest-environment jsdom
import { type Terminal, Terminal as XTerm } from '@xterm/xterm'
import { afterAll, afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { markKeybindHandled } from '@/lib/keybinds/handled-keys'
import { $notifications } from '@/store/notifications'

import { terminalMenuHandleFor } from './terminal-context-menu'
import { bindTerminalActivity, bindTerminalClipboard } from './terminal-input-bindings'

it('routes word erase only to a live shell and releases the context-menu handle on cleanup', () => {
  const host = document.createElement('div')
  host.setAttribute('data-terminal', '')

  const term = {
    attachCustomKeyEventHandler: vi.fn(),
    getSelection: () => '',
    selectAll: vi.fn()
  } as unknown as Terminal

  const markActivity = vi.fn()
  const writeInput = vi.fn()
  let hasSession = true
  const dispose = bindTerminalClipboard(term, host, markActivity, writeInput, () => hasSession)
  const handle = terminalMenuHandleFor(host)!

  expect(handle.wordErase?.()).toBe(true)
  expect(writeInput).toHaveBeenCalledExactlyOnceWith('\x17')
  expect(markActivity).toHaveBeenCalledOnce()

  hasSession = false
  expect(handle.wordErase?.()).toBe(false)
  expect(writeInput).toHaveBeenCalledTimes(1)

  hasSession = true
  expect(handle.wordErase?.()).toBe(true)
  expect(writeInput).toHaveBeenCalledTimes(2)
  dispose()
  expect(terminalMenuHandleFor(host)).toBeNull()
})

it('keeps a plain Alt chord Hermes ran off the PTY and leaves shared Ctrl keys and other cancels to the shell', () => {
  const attachCustomKeyEventHandler = vi.fn()
  const term = { attachCustomKeyEventHandler, getSelection: () => '' } as unknown as Terminal
  const dispose = bindTerminalClipboard(term, document.createElement('div'), vi.fn(), vi.fn(), () => true)
  const passToPty = attachCustomKeyEventHandler.mock.calls[0]![0] as (event: KeyboardEvent) => boolean

  const ran = (init: KeyboardEventInit) => {
    const event = new KeyboardEvent('keydown', { cancelable: true, ...init })
    event.preventDefault()
    markKeybindHandled(event)

    return event
  }

  expect(passToPty(ran({ altKey: true, key: 't' }))).toBe(false)
  // Ctrl+D is EOF in the shell even though it is also a Hermes chord.
  expect(passToPty(ran({ ctrlKey: true, key: 'd' }))).toBe(true)
  expect(passToPty(new KeyboardEvent('keydown', { altKey: true, key: 'b' }))).toBe(true)

  // Cancelled by someone else (a tooltip's Escape, a declined passthrough
  // chord): still the shell's.
  const cancelled = new KeyboardEvent('keydown', { altKey: true, cancelable: true, key: '9' })
  cancelled.preventDefault()
  expect(passToPty(cancelled)).toBe(true)
  dispose()
})

it('keeps a handled tab or session switch off the PTY and leaves the same keys unhandled to the shell', () => {
  const attachCustomKeyEventHandler = vi.fn()
  const term = { attachCustomKeyEventHandler, getSelection: () => '' } as unknown as Terminal
  const dispose = bindTerminalClipboard(term, document.createElement('div'), vi.fn(), vi.fn(), () => true)
  const passToPty = attachCustomKeyEventHandler.mock.calls[0]![0] as (event: KeyboardEvent) => boolean

  const ran = (actionId: string, init: KeyboardEventInit) => {
    const event = new KeyboardEvent('keydown', { cancelable: true, ...init })
    event.preventDefault()
    markKeybindHandled(event, actionId)

    return event
  }

  // ⌃Tab / ⌃⇧Tab switched the zone away from Terminal: no Tab / Backtab byte.
  expect(passToPty(ran('session.next', { ctrlKey: true, key: 'Tab' }))).toBe(false)
  expect(passToPty(ran('session.prev', { ctrlKey: true, key: 'Tab', shiftKey: true }))).toBe(false)
  // Ctrl+3 as a tab or session jump: no ESC byte.
  expect(passToPty(ran('view.tabSlot.3', { ctrlKey: true, key: '3' }))).toBe(false)
  expect(passToPty(ran('session.slot.3', { ctrlKey: true, key: '3' }))).toBe(false)
  // Ctrl+H rebound to move to the pane on the left: no Backspace byte.
  expect(passToPty(ran('view.focusPaneLeft', { ctrlKey: true, key: 'h' }))).toBe(false)

  // Unhandled Tab and Ctrl+digit (a declined passthrough) still reach the shell,
  // as do shared Ctrl chords Hermes also ran.
  expect(passToPty(new KeyboardEvent('keydown', { key: 'Tab' }))).toBe(true)
  expect(passToPty(new KeyboardEvent('keydown', { ctrlKey: true, key: 'Tab' }))).toBe(true)
  expect(passToPty(new KeyboardEvent('keydown', { ctrlKey: true, key: '3' }))).toBe(true)
  expect(passToPty(ran('session.new', { ctrlKey: true, key: 'd' }))).toBe(true)
  expect(passToPty(ran('view.toggleSidebar', { ctrlKey: true, key: 'b' }))).toBe(true)
  dispose()
})

it('types the punctuation a macOS layout composes with Option and keeps every other Option chord as Meta', () => {
  const platform = vi.spyOn(navigator, 'platform', 'get').mockReturnValue('MacIntel')
  const attachCustomKeyEventHandler = vi.fn()
  const input = vi.fn()
  const markActivity = vi.fn()
  const term = { attachCustomKeyEventHandler, getSelection: () => '', input } as unknown as Terminal
  const dispose = bindTerminalClipboard(term, document.createElement('div'), markActivity, vi.fn(), () => true)
  const passToPty = attachCustomKeyEventHandler.mock.calls[0]![0] as (event: KeyboardEvent) => boolean
  const option = (key: string, code: string) => new KeyboardEvent('keydown', { altKey: true, cancelable: true, code, key })

  // German layout: Option+L is `@`, Option+7 is `|`, Option+5 is `[`.
  for (const [key, code] of [['@', 'KeyL'], ['|', 'Digit7'], ['[', 'Digit5']] as const) {
    const event = option(key, code)
    expect(passToPty(event)).toBe(false)
    expect(event.defaultPrevented).toBe(true)
    expect(input).toHaveBeenLastCalledWith(key, true)
  }

  expect(markActivity).toHaveBeenCalledTimes(3)

  // US layout: Option+B (`∫`), a dead key, and a base-letter echo stay with xterm's Meta mode.
  input.mockClear()
  expect(passToPty(option('∫', 'KeyB'))).toBe(true)
  expect(passToPty(option('Dead', 'KeyE'))).toBe(true)
  expect(passToPty(option('b', 'KeyB'))).toBe(true)
  expect(input).not.toHaveBeenCalled()

  dispose()
  platform.mockRestore()
})

// A real xterm, wired the way use-terminal-session wires it: activity, onData
// to the PTY, then the clipboard bindings.
function mountTerminal() {
  const host = document.createElement('div')
  document.body.append(host)
  const term = new XTerm({ allowProposedApi: true, cols: 80, rows: 10 })
  term.open(host)
  const markActivity = vi.fn()
  const pty = vi.fn()
  const unbindActivity = bindTerminalActivity(term, host, markActivity)
  const input = term.onData(pty)
  const unbindClipboard = bindTerminalClipboard(term, host, markActivity, pty, () => true)
  const textarea = host.querySelector<HTMLTextAreaElement>('.xterm-helper-textarea')!
  textarea.focus()

  const unmount = () => {
    unbindClipboard()
    input.dispose()
    unbindActivity()
    term.dispose()
    host.remove()
  }

  return { markActivity, pty, term, textarea, unmount }
}

const pasteChord = (mac: boolean): KeyboardEventInit =>
  mac ? { key: 'v', metaKey: true } : { ctrlKey: true, key: 'V', shiftKey: true }

// Stand-in for the browser: dispatch the chord's keydown to xterm's textarea
// and, only if nothing cancelled it, its default action, a trusted paste event
// carrying the clipboard. Synthetic events prove the xterm wiring, not that a
// real browser maps the chord to paste.
function pressPaste(textarea: HTMLTextAreaElement, chord: KeyboardEventInit, clipboard: string | null) {
  const keydown = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...chord })
  textarea.dispatchEvent(keydown)

  if (!keydown.defaultPrevented && clipboard !== null) {
    const paste = new Event('paste', { bubbles: true, cancelable: true })
    Object.defineProperty(paste, 'clipboardData', {
      value: { getData: (type: string) => (type === 'text/plain' ? clipboard : '') }
    })
    textarea.dispatchEvent(paste)
  }

  textarea.dispatchEvent(new KeyboardEvent('keyup', { bubbles: true, cancelable: true, ...chord }))

  return keydown
}

const flush = () => new Promise(resolve => setTimeout(resolve, 0))

describe('terminal paste chord', () => {
  const originalMatchMedia = window.matchMedia

  // xterm measures the device pixel ratio through matchMedia when it opens; jsdom has none.
  beforeAll(() => {
    window.matchMedia = (query: string) =>
      ({
        addEventListener: () => undefined,
        addListener: () => undefined,
        matches: false,
        media: query,
        removeEventListener: () => undefined,
        removeListener: () => undefined
      }) as unknown as MediaQueryList
  })

  afterAll(() => {
    window.matchMedia = originalMatchMedia
  })

  afterEach(() => {
    delete document.documentElement.dataset.hermesDesktopHost
    $notifications.set([])
    vi.unstubAllGlobals()
    vi.restoreAllMocks()
  })

  describe('in the browser-hosted Desktop with clipboard reads unavailable', () => {
    // Firefox only grants navigator.clipboard.readText after its own paste prompt.
    const deniedRead = () => vi.fn(() => Promise.reject(new DOMException('Clipboard read denied', 'NotAllowedError')))

    beforeEach(() => {
      document.documentElement.dataset.hermesDesktopHost = 'browser'
    })

    it.each([
      ['Ctrl+Shift+V', false],
      ['⌘V', true]
    ])('delivers %s through the native paste exactly once', async (_name, mac) => {
      vi.spyOn(navigator, 'platform', 'get').mockReturnValue(mac ? 'MacIntel' : 'Linux x86_64')
      const readClipboard = deniedRead()
      vi.stubGlobal('hermesDesktop', { readClipboard })
      const { markActivity, pty, textarea, unmount } = mountTerminal()

      const keydown = pressPaste(textarea, pasteChord(mac), 'echo clip')
      await flush()

      expect(keydown.defaultPrevented).toBe(false)
      expect(pty).toHaveBeenCalledExactlyOnceWith('echo clip')
      expect(readClipboard).not.toHaveBeenCalled()
      expect(markActivity).toHaveBeenCalled()
      unmount()
    })

    it('delivers multiline text as one plain paste, and as one bracketed paste once the shell asks', async () => {
      const readClipboard = deniedRead()
      vi.stubGlobal('hermesDesktop', { readClipboard })
      const { pty, term, textarea, unmount } = mountTerminal()

      pressPaste(textarea, pasteChord(false), 'one\ntwo\r\nthree')
      await flush()
      expect(pty).toHaveBeenCalledExactlyOnceWith('one\rtwo\rthree')

      pty.mockClear()
      await new Promise<void>(resolve => term.write('\x1b[?2004h', resolve))
      pressPaste(textarea, pasteChord(false), 'one\ntwo\r\nthree')
      await flush()
      expect(pty).toHaveBeenCalledExactlyOnceWith('\x1b[200~one\rtwo\rthree\x1b[201~')
      expect(readClipboard).not.toHaveBeenCalled()
      unmount()
    })

    it('sends nothing for a chord the browser refuses and says how to paste', async () => {
      vi.stubGlobal('hermesDesktop', { readClipboard: deniedRead() })
      const { markActivity, pty, textarea, unmount } = mountTerminal()

      pressPaste(textarea, pasteChord(false), null)
      await flush()

      expect(pty).not.toHaveBeenCalled()
      expect(markActivity).not.toHaveBeenCalled()
      await vi.waitFor(() => expect($notifications.get().map(({ message }) => message)).toEqual([expect.stringMatching(/Shift\+Insert/)]), {
        timeout: 3000
      })
      unmount()
    })
  })

  describe('in Electron Desktop', () => {
    it('cancels the native paste and pastes the main-process clipboard exactly once', async () => {
      const readClipboard = vi.fn(async () => 'one\ntwo')
      vi.stubGlobal('hermesDesktop', { readClipboard })
      const { markActivity, pty, term, textarea, unmount } = mountTerminal()
      await new Promise<void>(resolve => term.write('\x1b[?2004h', resolve))

      // Electron delivers no native paste for a cancelled chord; the clipboard
      // here would duplicate the paste if the chord were left uncancelled.
      const keydown = pressPaste(textarea, pasteChord(false), 'one\ntwo')

      expect(keydown.defaultPrevented).toBe(true)
      await vi.waitFor(() => expect(pty).toHaveBeenCalledExactlyOnceWith('\x1b[200~one\rtwo\x1b[201~'))
      await flush()
      expect(pty).toHaveBeenCalledTimes(1)
      expect(readClipboard).toHaveBeenCalledOnce()
      expect(markActivity).toHaveBeenCalled()
      unmount()
    })
  })
})
