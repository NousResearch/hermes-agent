// @vitest-environment jsdom
import { afterEach, expect, it, vi } from 'vitest'

afterEach(() => {
  vi.unstubAllGlobals()
  vi.resetModules()
  window.localStorage.clear()
})

/** The sidebar of a window just launched on this machine, before its gateway has opened. */
async function launch(lastChat: null | string) {
  vi.resetModules()
  vi.stubGlobal('hermesDesktop', { localProfile: 'default' })
  const session = await import('@/store/session')
  session.setRememberedSessionId(lastChat, 'default')
  const { collectCurrentProvisionalChats } = await import('./provisional-chats')

  return { ...session, rows: () => collectCurrentProvisionalChats('Untitled chat').length }
}

it('a launch onto the new chat lists it from the first frame, before the gateway opens', async () => {
  const { rows, setActiveSessionId, setFreshDraftReady } = await launch(null)

  expect(rows()).toBe(1)
  setFreshDraftReady(true)
  expect(rows()).toBe(1)

  // Once a chat has been open, only a ready draft is a new chat again.
  setFreshDraftReady(false)
  setActiveSessionId('runtime')
  setActiveSessionId(null)
  expect(rows()).toBe(0)
})

it('a launch that reopens the last chat never lists a new one', async () => {
  const { rows } = await launch('last')

  expect(rows()).toBe(0)
})
