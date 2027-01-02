// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

afterEach(() => {
  vi.resetModules()
  window.sessionStorage.clear()
  window.localStorage.clear()
})

/** The window after a reload: new modules, the same storage. */
const reload = async () => {
  vi.resetModules()

  return { ...(await import('./composer')), ...(await import('./drafted-sessions')) }
}

it('still knows after a reload which chat a new chat became, whatever chat is restored', async () => {
  const before = await reload()
  const fresh = before.rotateFreshDraftKey()
  before.recordDraftedSession(fresh, 'chat-a')

  const after = await reload()
  after.announceNewSessionDraftKey('chat-b')
  after.adoptNewSessionDraft('chat-b')

  expect(after.draftedSession(fresh)).toBe('chat-a')
  // The next new chat is not the one that was sent.
  expect(after.freshDraftScope()).not.toBe(fresh)
  expect(after.draftedSession(after.freshDraftScope())).toBeUndefined()
})

it('keeps what was typed in the next new chat through a second reload', async () => {
  const before = await reload()
  before.recordDraftedSession(before.rotateFreshDraftKey(), 'chat-a')

  const first = await reload()
  const next = first.freshDraftScope()
  first.stashSessionDraft(null, 'not sent yet', [])

  const second = await reload()
  expect(second.freshDraftScope()).toBe(next)
  expect(second.takeSessionDraft(null).text).toBe('not sent yet')
})

it('keeps the unsent words of this window when another one starts a new chat', async () => {
  const mine = await reload()
  const key = mine.freshDraftScope()
  mine.stashSessionDraft(null, 'words of this window', [])
  window.localStorage.setItem('hermes.desktop.freshDraftKey', '__new__:of-another-window')

  const after = await reload()
  expect(after.freshDraftScope()).toBe(key)
  expect(after.takeSessionDraft(null).text).toBe('words of this window')
})

it('keeps the key of a new chat that was not sent, and with it what was typed there', async () => {
  const fresh = (await reload()).rotateFreshDraftKey()

  expect((await reload()).freshDraftScope()).toBe(fresh)
})
