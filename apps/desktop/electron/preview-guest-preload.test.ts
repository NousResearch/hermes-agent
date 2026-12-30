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

const link = (href: string) => ({ closest: () => ({ href }) })
const URL = 'https://www.google.com/search?q=traceback'
const chord = { button: 0, isTrusted: true, shiftKey: true, target: link(URL) }

describe('installGuestExternalHandoff', () => {
  test('forwards a real Ctrl+Shift or Cmd+Shift click on a link', () => {
    assert.deepEqual(click({ ...chord, ctrlKey: true }), [[GUEST_EXTERNAL_CHANNEL, URL]])
    assert.deepEqual(click({ ...chord, metaKey: true }), [[GUEST_EXTERNAL_CHANNEL, URL]])
  })

  test('forwards no synthetic click, no other click, and nothing that is not a web link', () => {
    for (const change of [
      { isTrusted: false },
      { ctrlKey: false },
      { shiftKey: false },
      { button: 1 },
      { defaultPrevented: true },
      { target: link('mailto:a@b.example') },
      { target: link('file:///etc/passwd') },
      { target: { closest: () => null } },
      { target: null }
    ]) {
      assert.deepEqual(click({ ...chord, ctrlKey: true, ...change }), [], JSON.stringify(change))
    }
  })

  test('sends nothing when the page already used the press', () => {
    assert.deepEqual(click({ ...chord, ctrlKey: true }, () => false), [])
  })
})

test('installGuestPressReport reports real presses only, with the link they were on', () => {
  const listeners = new Map<string, (event: GuestPressEvent) => void>()
  const sent: unknown[] = []
  installGuestPressReport({
    addEventListener: (type, listener) => void listeners.set(type, listener),
    report: (kind, href) => sent.push([kind, href])
  })
  const fire = (type: string, event: object) =>
    listeners.get(type)?.({ composedPath: () => [], isTrusted: true, type, ...event })

  fire('pointerdown', { button: 0 })
  fire('click', { button: 0, composedPath: () => [{ localName: 'span' }, { href: URL, localName: 'a' }] })
  fire('click', { isTrusted: false })
  fire('pointerdown', { button: 2 })
  assert.deepEqual(sent, [
    ['pointerdown', undefined],
    ['click', URL]
  ])
})
