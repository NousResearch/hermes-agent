// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

import { installGuestFind } from './preview-guest-find'
import { installGuestPrint, isPageChord } from './preview-guest-keys'

afterEach(() => vi.restoreAllMocks())

/** jsdom events are never trusted, and only trusted keys count: hand the listener one that says so. */
function press(target: EventTarget, listener: (event: never) => void, init: KeyboardEventInit): void {
  const event = new KeyboardEvent('keydown', { bubbles: true, cancelable: true, ...init })
  const seen = new Proxy(event, {
    get: (of, name) => {
      const value = name === 'isTrusted' ? true : Reflect.get(of, name, of)

      return typeof value === 'function' ? value.bind(of) : value
    }
  })

  listener(seen as never)
  target.dispatchEvent(event)
}

it('passes on a browser key only when the page left it alone', async () => {
  const listeners = new Map<string, (event: never) => void>()
  const original = window.addEventListener.bind(window)
  vi.spyOn(window, 'addEventListener').mockImplementation(((name: string, run: never, options: never) => {
    if (!listeners.has(name)) {
      listeners.set(name, run)
    }

    original(name, run, options)
  }) as never)

  const sendKey = vi.fn()
  installGuestFind(window, false, { openFindBar: vi.fn(), sendKey })

  const onKeyDown = listeners.get('keydown')!
  const editor = document.body.appendChild(document.createElement('textarea'))
  editor.addEventListener('keydown', event => event.key === 'l' && event.preventDefault())

  press(editor, onKeyDown, { code: 'KeyL', ctrlKey: true, key: 'l' })
  press(editor, onKeyDown, { code: 'KeyR', ctrlKey: true, key: 'r' })
  press(editor, onKeyDown, { code: 'KeyR', key: 'r' })

  await vi.waitFor(() => expect(sendKey).toHaveBeenCalled())
  expect(sendKey.mock.calls.map(([{ key }]) => key)).toEqual(['r'])
})

it('takes chords, never a key that types', () => {
  const key = { altKey: true, code: 'KeyE', ctrlKey: false, key: '€', metaKey: false, shiftKey: false }

  expect(isPageChord(key, true)).toBe(false)
  expect(isPageChord({ ...key, ctrlKey: true }, false, true)).toBe(false)
  expect(isPageChord({ ...key, key: 'ArrowLeft' }, false)).toBe(true)
})

it('asks the app to print, also from a frame a page fills itself, and never the system', () => {
  const ask = vi.fn()

  installGuestPrint({ executeInMainWorld: ({ args = [], func }) => func(...(args as never[])) }, ask)
  window.print()

  const frame = document.body.appendChild(document.createElement('iframe'))
  frame.contentWindow!.print()

  expect(ask.mock.calls).toEqual([
    [false, false],
    [true, false]
  ])
})
