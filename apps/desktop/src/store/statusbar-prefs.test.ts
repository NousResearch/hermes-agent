// @vitest-environment jsdom
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { hydrateFromSnapshot } from '@/lib/ui-preferences/sync'

const LEGACY_VISIBLE_KEY = 'hermes.desktop.statusbarVisible'

const loadStore = () => import('./statusbar-prefs')

const SHELL_KEY = 'hermes.desktop.agentShell.v1'

describe('statusbar whole-bar visibility', () => {
  beforeEach(() => {
    window.localStorage.clear()
    window.localStorage.setItem(SHELL_KEY, 'false')
    vi.resetModules()
  })

  it('shows the bar on a fresh install and for installs that hid it under the v1 key', async () => {
    window.localStorage.setItem(LEGACY_VISIBLE_KEY, 'false')

    const { $statusbarVisible } = await loadStore()

    expect($statusbarVisible.get()).toBe(true)
  })

  it('still honours a hide made after the update', async () => {
    const first = await loadStore()

    first.toggleStatusbarVisible()
    expect(first.$statusbarVisible.get()).toBe(false)

    vi.resetModules()
    const reloaded = await loadStore()

    expect(reloaded.$statusbarVisible.get()).toBe(false)
  })

  it('has no strip in the redesign, so no toggle there can change the classic preference', async () => {
    const store = await loadStore()
    const { setPortalPreferred } = await import('./shell-variant')
    expect(store.$statusbarShown.get()).toBe(true)

    setPortalPreferred(true)
    expect((await import('./statusbar-strip')).$statusbarStripAvailable.get()).toBe(false)
    expect(store.$statusbarShown.get()).toBe(false)
    store.toggleStatusbarVisible()
    expect(store.$statusbarVisible.get()).toBe(true)

    setPortalPreferred(false)
    expect(store.$statusbarShown.get()).toBe(true)
    store.toggleStatusbarVisible()
    expect(store.$statusbarShown.get()).toBe(false)
  })

  it('keeps the Simple-mode policy: the bar rests hidden unless the free tier Sign in needs it', async () => {
    const store = await loadStore()
    const mode = await import('./interface-mode')
    mode.setInterfaceMode('simple')
    expect(store.$statusbarShown.get()).toBe(false)
    mode.setModeContext({ freeTierSignInOpen: true })
    expect(store.$statusbarShown.get()).toBe(true)
  })
})

describe('statusbar hidden items', () => {
  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  it('surfaces the approval pill for installs that hid it under the v1 defaults, keeping their other choices', async () => {
    window.localStorage.setItem(
      'hermes.desktop.statusbarHidden',
      JSON.stringify(['approval-mode', 'cron', 'gateway-health'])
    )

    const { $statusbarHiddenIds } = await loadStore()

    expect($statusbarHiddenIds.get()).toEqual(['cron', 'gateway-health'])
  })

  it('still honours hiding the approval pill after the update', async () => {
    const first = await loadStore()

    first.setStatusbarItemVisible('approval-mode', false)

    vi.resetModules()
    const reloaded = await loadStore()

    expect(reloaded.$statusbarHiddenIds.get()).toContain('approval-mode')
  })

  it('surfaces the context-usage readout for installs that hid it under the v2 defaults (HADESK-708)', async () => {
    window.localStorage.setItem(
      'hermes.desktop.statusbarHidden.v2',
      JSON.stringify(['context-usage', 'cron', 'cache-hit-rate'])
    )

    const { $statusbarHiddenIds } = await loadStore()

    // The meter was hidden by default and users could not find it after the
    // redesign; the update brings it back without touching any other choice.
    expect($statusbarHiddenIds.get()).toEqual(['cron', 'cache-hit-rate'])
  })

  it('surfaces the context-usage readout for installs that hid it under the v1 defaults too', async () => {
    window.localStorage.setItem(
      'hermes.desktop.statusbarHidden',
      JSON.stringify(['approval-mode', 'context-usage', 'cron'])
    )

    const { $statusbarHiddenIds } = await loadStore()

    // An install that never toggled an item under v2 jumps straight from v1:
    // this migration surfaces both defaults it replaced, keeping the rest.
    expect($statusbarHiddenIds.get()).toEqual(['cron'])
  })

  it('migrates a v2 layout that arrived through the machine-wide store (fresh origin)', async () => {
    // A fresh Webapp/browser origin has no localStorage layout of its own; boot
    // hydrates the shared store first, and `.v2` stays readable so the v3 seed
    // can migrate those choices instead of silently restoring the defaults.
    hydrateFromSnapshot({
      exists: true,
      generation: 'g1',
      revision: 1,
      values: { 'hermes.desktop.statusbarHidden.v2': JSON.stringify(['context-usage', 'cron']) }
    })

    const { $statusbarHiddenIds } = await loadStore()

    expect($statusbarHiddenIds.get()).toEqual(['cron'])
  })

  it('ships the context-usage readout visible on a fresh install and still persists hiding it', async () => {
    const first = await loadStore()

    expect(first.STATUSBAR_HIDDEN_BY_DEFAULT).not.toContain('context-usage')
    expect(first.$statusbarHiddenIds.get()).not.toContain('context-usage')

    first.setStatusbarItemVisible('context-usage', false)

    vi.resetModules()
    const reloaded = await loadStore()

    expect(reloaded.$statusbarHiddenIds.get()).toContain('context-usage')
  })
})

describe('statusbar item order', () => {
  const ORDER_KEY = 'hermes.desktop.statusbarOrder.v1'

  beforeEach(() => {
    window.localStorage.clear()
    vi.resetModules()
  })

  it('keeps the shipped order until the user moves something', async () => {
    const { $statusbarOrder, orderStatusbarIds } = await loadStore()

    expect($statusbarOrder.get()).toEqual([])
    expect(orderStatusbarIds(['a', 'b', 'c'], $statusbarOrder.get())).toEqual(['a', 'b', 'c'])
  })

  it('applies a saved order, leaving an item added later in its shipped slot', async () => {
    const { orderStatusbarIds } = await loadStore()

    expect(orderStatusbarIds(['a', 'b', 'c'], ['c', 'a', 'b'])).toEqual(['c', 'a', 'b'])
    // `new` shipped second: it keeps that slot, the known items fill the rest in saved order.
    expect(orderStatusbarIds(['a', 'new', 'b', 'c'], ['c', 'b', 'a'])).toEqual(['c', 'new', 'b', 'a'])
    // Saved ids that are gone (an unloaded plugin) and duplicates are ignored.
    expect(orderStatusbarIds(['a', 'b'], ['gone', 'b', 'b', 'a'])).toEqual(['b', 'a'])
  })

  it('persists a move of the shown chips without disturbing hidden ones or unloaded plugins', async () => {
    const first = await loadStore()

    first.$statusbarOrder.set(['plugin:gone'])
    // Candidates in shipped order; `b` is hidden, so only a, c, d are on the bar.
    first.moveStatusbarItems(['a', 'b', 'c', 'd'], ['d', 'a', 'c'])

    expect(first.orderStatusbarIds(['a', 'b', 'c', 'd'], first.$statusbarOrder.get())).toEqual(['d', 'b', 'a', 'c'])
    expect(first.$statusbarOrder.get()).toContain('plugin:gone')

    vi.resetModules()
    const reloaded = await loadStore()

    expect(reloaded.orderStatusbarIds(['a', 'b', 'c', 'd'], reloaded.$statusbarOrder.get())).toEqual([
      'd',
      'b',
      'a',
      'c'
    ])
  })

  it('stores nothing once the bar is back in its shipped order, and resets to it', async () => {
    const store = await loadStore()

    store.moveStatusbarItems(['a', 'b', 'c'], ['b', 'a', 'c'])
    expect(store.isStatusbarOrderDefault(store.$statusbarOrder.get())).toBe(false)

    store.moveStatusbarItems(['a', 'b', 'c'], ['a', 'b', 'c'])
    expect(store.$statusbarOrder.get()).toEqual([])
    expect(store.isStatusbarOrderDefault(store.$statusbarOrder.get())).toBe(true)

    store.moveStatusbarItems(['a', 'b', 'c'], ['c', 'b', 'a'])
    store.resetStatusbarOrder()
    expect(store.$statusbarOrder.get()).toEqual([])
  })

  it('reads a damaged stored order as the shipped one', async () => {
    window.localStorage.setItem(ORDER_KEY, JSON.stringify(['b', 7, '', 'b', null, 'a']))

    const { $statusbarOrder } = await loadStore()

    expect($statusbarOrder.get()).toEqual(['b', 'a'])

    vi.resetModules()
    window.localStorage.setItem(ORDER_KEY, '{"not":"a list"}')
    expect((await loadStore()).$statusbarOrder.get()).toEqual([])
  })

  it('leaves the show/hide reset alone: order has its own reset', async () => {
    const store = await loadStore()

    store.moveStatusbarItems(['a', 'b'], ['b', 'a'])
    store.resetStatusbarLayout()

    expect(store.$statusbarOrder.get()).not.toEqual([])
  })

  it('is a machine-wide preference like show/hide, and follows a move made in another window', async () => {
    const { isSharedPreferenceKey } = await import('@/lib/ui-preferences/keys')
    const { $statusbarOrder } = await loadStore()

    expect(isSharedPreferenceKey('hermes.desktop.statusbarHidden.v3')).toBe(true)
    expect(isSharedPreferenceKey(ORDER_KEY)).toBe(true)

    const moved = JSON.stringify(['approval-mode', 'workspace-cwd'])

    window.localStorage.setItem(ORDER_KEY, moved)
    window.dispatchEvent(new StorageEvent('storage', { key: ORDER_KEY, newValue: moved }))

    expect($statusbarOrder.get()).toEqual(['approval-mode', 'workspace-cwd'])
  })
})
