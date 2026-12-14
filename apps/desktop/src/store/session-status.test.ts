// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

const KEY = 'hermes.desktop.sessionStatusOpen'

async function load() {
  vi.resetModules()

  return import('./session-status')
}

describe('session status store', () => {
  beforeEach(() => {
    window.localStorage.clear()
  })

  it('names its pane and rests closed', async () => {
    const store = await load()

    expect(store.SESSION_STATUS_PANE_ID).toBe('session-status')
    expect(store.$sessionStatusOpen.get()).toBe(false)
  })

  it('opens, closes and toggles', async () => {
    const store = await load()

    store.openSessionStatus()
    expect(store.$sessionStatusOpen.get()).toBe(true)
    store.closeSessionStatus()
    expect(store.$sessionStatusOpen.get()).toBe(false)
    store.toggleSessionStatus()
    expect(store.$sessionStatusOpen.get()).toBe(true)
    store.toggleSessionStatus()
    expect(store.$sessionStatusOpen.get()).toBe(false)
  })

  it('persists across reloads under its key', async () => {
    const store = await load()

    store.openSessionStatus()
    expect(window.localStorage.getItem(KEY)).toBe('true')

    const reloaded = await load()

    expect(reloaded.$sessionStatusOpen.get()).toBe(true)
    reloaded.closeSessionStatus()
    expect((await load()).$sessionStatusOpen.get()).toBe(false)
  })

  it('treats garbage storage as closed', async () => {
    window.localStorage.setItem(KEY, 'maybe')

    expect((await load()).$sessionStatusOpen.get()).toBe(false)
  })
})
