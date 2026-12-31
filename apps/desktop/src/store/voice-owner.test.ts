// Two windows are two instances of this store. A window that crashes while dictating sends no
// release; all that happens is that the browser frees the locks it held (#180493).
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

const browserLocks = globalThis.navigator.locks
let crash: () => void = () => undefined

async function openWindow() {
  vi.resetModules()
  const store = await import('./voice-owner')
  store.$dictating.listen(() => undefined)

  return store
}

beforeEach(() => {
  const crashed = Promise.withResolvers<void>()
  crash = () => crashed.resolve()
  vi.stubGlobal('navigator', {
    locks: {
      request: (name: string, run: () => unknown) =>
        browserLocks.request(name, () => Promise.race([run(), crashed.promise]))
    }
  })
})

afterEach(() => {
  crash()
  vi.unstubAllGlobals()
})

it('stays quiet while another window dictates, and no longer once that window crashed', async () => {
  const dictating = await openWindow()
  const other = await openWindow()

  dictating.claimVoice(dictating.mintVoiceToken(), false)
  await vi.waitFor(() => expect(other.$dictating.get()).toBe(true))
  // Nothing expires: a background tab's dictation counts for as long as the tab is there.
  await new Promise(resolve => setTimeout(resolve, 300))
  expect(other.$dictating.get()).toBe(true)

  crash()
  await vi.waitFor(() => expect(other.$dictating.get()).toBe(false))
  expect(other.$voiceOwner.get()).toBeNull()
})

it('a dictation that ended normally does not end the next one', async () => {
  const dictating = await openWindow()
  const other = await openWindow()
  const token = dictating.mintVoiceToken()

  dictating.claimVoice(token, false)
  await vi.waitFor(() => expect(other.$dictating.get()).toBe(true))
  dictating.releaseVoice(token)
  dictating.claimVoice(token, false)
  await new Promise(resolve => setTimeout(resolve, 200))
  expect(other.$dictating.get()).toBe(true)

  dictating.releaseVoice(token)
  await vi.waitFor(() => expect(other.$dictating.get()).toBe(false))
})

it('without Web Locks only this window’s own dictation counts', async () => {
  vi.stubGlobal('navigator', {})
  const dictating = await openWindow()
  const other = await openWindow()

  dictating.claimVoice(dictating.mintVoiceToken(), false)
  await vi.waitFor(() => expect(other.$voiceOwner.get()?.remote).toBe(true))
  expect(dictating.$dictating.get()).toBe(true)
  expect(other.$dictating.get()).toBe(false)
})
