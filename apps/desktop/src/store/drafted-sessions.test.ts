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

it('keeps the key of a new chat that was not sent, and with it what was typed there', async () => {
  const fresh = (await reload()).rotateFreshDraftKey()

  expect((await reload()).freshDraftScope()).toBe(fresh)
})
