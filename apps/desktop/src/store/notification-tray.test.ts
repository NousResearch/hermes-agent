// @vitest-environment jsdom
import { atom } from 'nanostores'
import { beforeEach, expect, it, vi } from 'vitest'

import { $trayCleared, $traySeen, createNotificationTray, type TrayItemState } from './notification-tray'

beforeEach(() => {
  window.localStorage.clear()
  $traySeen.set([])
  $trayCleared.set([])
})

const item = (id: string, state: null | TrayItemState) => ({ id, $state: atom<null | TrayItemState>(state) })

it('lists items in table order and leaves out the ones with nothing to show', () => {
  const update = item('update', null)
  const splash = item('splash', { news: null })
  const signUp = item('sign-up', { news: 'v1' })
  const tray = createNotificationTray([update, splash, signUp])

  expect(tray.$listed.get().map(entry => entry.id)).toEqual(['splash', 'sign-up'])

  update.$state.set({ news: '1.2.0' })
  expect(tray.$listed.get().map(entry => entry.id)).toEqual(['update', 'splash', 'sign-up'])
})

it('lights the bell for unseen news, clears it when seen, and lights it again for the next news', () => {
  const update = item('update', { news: '1.2.0' })
  const quiet = item('splash', { news: null })
  const tray = createNotificationTray([update, quiet])

  expect([...tray.$unseen.get()]).toEqual(['update'])

  tray.markAllSeen()
  expect(tray.$unseen.get().size).toBe(0)

  update.$state.set({ news: '1.3.0' })
  expect([...tray.$unseen.get()]).toEqual(['update'])
})

it('keeps what was seen across a reload of the page', async () => {
  createNotificationTray([item('update', { news: '1.2.0' })]).markAllSeen()

  vi.resetModules()
  const reloaded = await import('./notification-tray')
  const tray = reloaded.createNotificationTray([item('update', { news: '1.2.0' })])
  expect(tray.$unseen.get().size).toBe(0)
})

it('refuses two items with one id, whose seen news would collide', () => {
  expect(() => createNotificationTray([item('update', null), item('update', null)])).toThrow(/duplicate/)
})

it('takes a cleared item out of the tray until it announces something else', () => {
  const update = item('update', { news: '1.2.0' })
  const splash = item('splash', { news: null })
  const tray = createNotificationTray([update, splash])

  tray.clear('update')
  tray.clear('splash')
  expect(tray.$listed.get()).toEqual([])

  // The next update is a different announcement; the splash's entry says nothing new and stays away.
  update.$state.set({ news: '1.3.0' })
  expect(tray.$listed.get().map(entry => entry.id)).toEqual(['update'])
  expect([...tray.$unseen.get()]).toEqual(['update'])
})

it('drops a dismissed item from the bell at once, before its action is read', () => {
  const update = item('update', { news: '1.2.0' })
  const tray = createNotificationTray([update])

  expect([...tray.$unseen.get()]).toEqual(['update'])

  tray.clear('update')
  expect(tray.$unseen.get().size).toBe(0)
  expect(tray.$listed.get()).toEqual([])
})

it('keeps what was cleared across a reload of the page', async () => {
  createNotificationTray([item('update', { news: '1.2.0' })]).clear('update')

  vi.resetModules()
  const reloaded = await import('./notification-tray')
  const tray = reloaded.createNotificationTray([item('update', { news: '1.2.0' })])
  expect(tray.$listed.get()).toEqual([])
})

it('keeps what was seen or cleared of a keepWhileAbsent item while it is away; other items forget as before', () => {
  const mobile = { ...item('mobile-app', { news: 'v1' }), keepWhileAbsent: true }
  const plain = item('plain', { news: 'v1' })
  const update = item('update', { news: '1.2.0' })
  const tray = createNotificationTray([mobile, plain, update])

  tray.markAllSeen()
  tray.clear('mobile-app')
  tray.clear('plain')

  // Both go away (a disconnect) while the tray prunes: opened, and another row cleared.
  mobile.$state.set(null)
  plain.$state.set(null)
  update.$state.set({ news: '1.3.0' })
  tray.markAllSeen()
  tray.clear('update')

  mobile.$state.set({ news: 'v1' })
  plain.$state.set({ news: 'v1' })
  expect(tray.$listed.get().map(entry => entry.id)).toEqual(['plain'])
  expect([...tray.$unseen.get()]).toEqual(['plain'])
})
