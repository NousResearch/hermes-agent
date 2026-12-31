import assert from 'node:assert/strict'

import { describe, test } from 'vitest'

import {
  GUEST_EXTERNAL_CHANNEL,
  type GuestClickEvent,
  type GuestPressEvent,
  installGuestExternalHandoff,
  installGuestPressReport
} from './preview-guest-preload'

// Preview-pane guest bridge: a Ctrl/Cmd+Shift-clicked link goes to the system browser. Every other
// click is the main process's decision (preview-guest-popups.test.ts).
function click(event: GuestClickEvent, spendPress = () => true) {
  const sent: unknown[] = []
  installGuestExternalHandoff({
    addEventListener: (_type, listener) => listener(event),
    sendToHost: (channel, ...args) => sent.push([channel, ...args]),
    spendPress
  })

  return sent
}

const link = (href: unknown) => () => [{ localName: 'span' }, { baseURI: 'https://site.test/a', href, localName: 'a' }]
const URL = 'https://www.google.com/search?q=traceback'
const chord = { button: 0, composedPath: link(URL), isTrusted: true, shiftKey: true }

describe('installGuestExternalHandoff', () => {
  test('forwards a real Ctrl+Shift or Cmd+Shift click on a link', () => {
    assert.deepEqual(click({ ...chord, ctrlKey: true }), [[GUEST_EXTERNAL_CHANNEL, URL]])
    assert.deepEqual(click({ ...chord, metaKey: true }), [[GUEST_EXTERNAL_CHANNEL, URL]])
    // An SVG link's href is an object with the address as written.
    assert.deepEqual(click({ ...chord, composedPath: link({ animVal: '/item' }), ctrlKey: true }), [
      [GUEST_EXTERNAL_CHANNEL, 'https://site.test/item']
    ])
  })

  test('forwards no synthetic click, no other click, and nothing that is not a web link', () => {
    for (const change of [
      { isTrusted: false },
      { ctrlKey: false },
      { shiftKey: false },
      { button: 1 },
      { defaultPrevented: true },
      { composedPath: link('mailto:a@b.example') },
      { composedPath: link('file:///etc/passwd') },
      { composedPath: () => [] }
    ]) {
      assert.deepEqual(click({ ...chord, ctrlKey: true, ...change }), [], JSON.stringify(change))
    }
  })

  test('sends nothing when the page already used the press', () => {
    assert.deepEqual(
      click({ ...chord, ctrlKey: true }, () => false),
      []
    )
  })
})

test('installGuestPressReport reports real presses only, when they happened and the link they were on', () => {
  const listeners = new Map<string, (event: GuestPressEvent) => void>()
  const sent: unknown[] = []
  installGuestPressReport({
    addEventListener: (type, listener) => void listeners.set(type, listener),
    report: (kind, at, href) => sent.push([kind, Math.round((Date.now() - at) / 100), href])
  })
  const fire = (type: string, event: object) =>
    listeners.get(type)?.({
      composedPath: () => [],
      isTrusted: true,
      timeStamp: performance.now() - 2000,
      type,
      ...event
    })

  fire('pointerdown', { button: 0 })
  fire('click', { button: 0, pointerType: 'mouse' })
  fire('keydown', { composedPath: link(URL) })
  fire('keydown', { isTrusted: false })
  fire('pointerdown', { button: 2 })
  // A finger going down may be a scroll; the tap is the click.
  fire('pointerdown', { button: 0, pointerType: 'touch' })
  fire('click', { button: 0, pointerType: 'touch' })
  assert.deepEqual(sent, [
    ['mouse', 20, undefined],
    ['key', 20, URL],
    ['touch', 20, undefined]
  ])
})
