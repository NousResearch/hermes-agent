// @vitest-environment jsdom
import { QueryClient, QueryObserver } from '@tanstack/react-query'
import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { useStatusSnapshot } from '@/app/shell/hooks/use-status-snapshot'
import { getStatus } from '@/hermes'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { $setupReadyTick } from '@/store/live-sync'
import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId, forgetSessionOwnerHintsForSession, setSessionOwnerHint } from '@/store/session'
import {
  $backendCustomCSS,
  $backendProfileSkins,
  $backendThemes,
  $backgroundSkinSwitch,
  $pendingSkinApply,
  __resetBackendSkinSync
} from '@/themes/backend-sync'

import { handleLifecycleEvent } from './lifecycle'
import type { GatewayEventContext } from './types'

vi.mock(import('@/hermes'), async importOriginal => ({
  ...(await importOriginal()),
  getStatus: vi.fn()
}))

type GatewayRequester = <T = unknown>(method: string, params?: Record<string, unknown>) => Promise<T>

function setupReadyContext(fromActiveSource: boolean): GatewayEventContext {
  const payload = {
    error: '',
    finished_at: 1_700_000_100,
    free_tier_account: true,
    free_tier_route: true,
    has_identity: true,
    inference_provider: 'nous',
    other_providers: false,
    provider_configured: true
  }

  return {
    deps: {} as GatewayEventContext['deps'],
    event: { payload, type: 'setup.ready' },
    explicitSid: '',
    fromActiveSource: () => fromActiveSource,
    isActiveEvent: false,
    occurredAt: 1_700_000_100,
    payload: payload as GatewayEventContext['payload'],
    scheduleConfigRefresh: vi.fn(),
    sessionId: null
  }
}

async function flushAsync() {
  await act(async () => {
    await vi.advanceTimersByTimeAsync(0)
  })
}

/** Mount the status snapshot on an open gateway and return its requester with
 *  the open-time readiness round already consumed. */
async function mountedStatusSnapshot() {
  const requestGateway = vi.fn(
    async (method: string) => (method === 'setup.runtime_check' ? { ok: true } : { provider_configured: true }) as never
  )

  renderHook(() => useStatusSnapshot('open', requestGateway as unknown as GatewayRequester))
  await flushAsync()
  requestGateway.mockClear()
  vi.mocked(getStatus).mockClear()

  return requestGateway
}

function callsTo(requestGateway: ReturnType<typeof vi.fn>, method: string) {
  return requestGateway.mock.calls.filter(([called]) => called === method)
}

describe('handleLifecycleEvent setup.ready', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    vi.spyOn(document, 'hasFocus').mockReturnValue(true)
    vi.mocked(getStatus)
      .mockReset()
      .mockResolvedValue({} as never)
    $setupReadyTick.set(0)
  })

  afterEach(() => {
    cleanup()
    vi.restoreAllMocks()
    vi.useRealTimers()
  })

  it('claims the event and triggers one free-tier refresh plus one readiness evaluation from the active source', async () => {
    const requestGateway = await mountedStatusSnapshot()

    expect(handleLifecycleEvent(setupReadyContext(true))).toBe(true)
    await flushAsync()

    expect(callsTo(requestGateway, 'free_tier.status')).toHaveLength(1)
    expect(callsTo(requestGateway, 'setup.runtime_check')).toHaveLength(1)
    expect(callsTo(requestGateway, 'setup.status')).toHaveLength(1)
    // The push is a readiness seam, not a status tick.
    expect(getStatus).not.toHaveBeenCalled()
  })

  it('claims but ignores setup.ready from a non-active source', async () => {
    const requestGateway = await mountedStatusSnapshot()

    expect(handleLifecycleEvent(setupReadyContext(false))).toBe(true)
    await flushAsync()

    expect(requestGateway).not.toHaveBeenCalled()
    expect($setupReadyTick.get()).toBe(0)
  })
})

describe('handleLifecycleEvent multiplexed profile skins (HADESK-628)', () => {
  const skinEventCtx = (
    type: 'gateway.ready' | 'skin.changed',
    payload: Record<string, unknown>,
    opts: { eventProfile?: string; fromActiveSource?: boolean } = {}
  ): GatewayEventContext => ({
    deps: {} as GatewayEventContext['deps'],
    event: { payload, profile: opts.eventProfile, type },
    explicitSid: '',
    fromActiveSource: () => opts.fromActiveSource ?? true,
    isActiveEvent: false,
    occurredAt: 1_700_000_200,
    payload: payload as GatewayEventContext['payload'],
    scheduleConfigRefresh: vi.fn(),
    sessionId: null
  })

  const synthwave = {
    name: 'synthwave-84',
    profile: 'hermes-contributor',
    colors: { background: '#262335', ui_accent: '#ff7edb', banner_text: '#f4eee4' },
    customCSS: ':root { --portal-skin-window: #1c1528; }'
  }

  beforeEach(() => {
    window.localStorage.clear()
    __resetBackendSkinSync()
    $activeGatewayProfile.set('hermes-contributor')
  })

  afterEach(() => {
    $activeGatewayProfile.set('default')
    __resetBackendSkinSync()
    window.localStorage.clear()
  })

  it('seeds served secondary profile skins from gateway.ready without misattributing launch-home skin', () => {
    // Primary socket stamps event.profile to the active profile (hermes-contributor),
    // while ready.skin belongs to default (skin_profile: 'default').
    const readyPayload = {
      skin: { name: 'ares', colors: { background: '#111111', ui_accent: '#ff0000' }, customCSS: '.def {}' },
      skin_profile: 'default',
      profile_skins: {
        'hermes-contributor': synthwave
      }
    }

    expect(
      handleLifecycleEvent(skinEventCtx('gateway.ready', readyPayload, { eventProfile: 'hermes-contributor' }))
    ).toBe(true)

    expect($backendThemes.get()['synthwave-84']?.name).toBe('synthwave-84')
    expect($backendProfileSkins.get()['hermes-contributor']).toBe('synthwave-84')
    expect($backendProfileSkins.get().default).toBe('ares')
    expect($pendingSkinApply.get()).toBeNull()
    // Default's built-in customCSS must not clobber the active secondary profile's CSS store.
    expect($backendCustomCSS.get().ares).toBeUndefined()
  })

  it('keeps live skin changes and built-in CSS with the focused chat, not the socket home', () => {
    const chat = 'saved-theme-chat'
    const home = { profile: synthwave.profile, name: 'slate', customCSS: '.home {}' }
    const other = { profile: 'default', name: 'slate', customCSS: '.other {}' }
    const source = { eventProfile: home.profile }
    setSessionOwnerHint(chat, { connectionId: 'local', profile: other.profile, targetProfile: 'default' })

    try {
      $selectedStoredSessionId.set(chat)
      handleLifecycleEvent(skinEventCtx('skin.changed', home, source))
      expect($pendingSkinApply.get()).toBeNull()
      handleLifecycleEvent(skinEventCtx('skin.changed', other, source))
      expect($pendingSkinApply.get()).toBe('slate')
      expect($backendCustomCSS.get().slate).toBe(other.customCSS)

      $selectedStoredSessionId.set(null)
      expect($backendCustomCSS.get().slate).toBe(home.customCSS)
      $selectedStoredSessionId.set(chat)
      expect($backendCustomCSS.get().slate).toBe(other.customCSS)
    } finally {
      $selectedStoredSessionId.set(null)
      forgetSessionOwnerHintsForSession(chat)
    }
  })

  it('applies skin.changed for the active secondary profile on the shared primary socket', () => {
    expect(handleLifecycleEvent(skinEventCtx('skin.changed', synthwave, { eventProfile: 'hermes-contributor' }))).toBe(
      true
    )

    expect($backendThemes.get()['synthwave-84']?.name).toBe('synthwave-84')
    expect($pendingSkinApply.get()).toBe('synthwave-84')
  })

  it('does not hijack the active secondary profile when launch-home default emits skin.changed', () => {
    const defaultChanged = {
      name: 'slate',
      profile: 'default',
      colors: { background: '#10141c', ui_accent: '#7aa2f7' },
      customCSS: '.default-only {}'
    }

    // Even though use-gateway-boot stamps event.profile='hermes-contributor' on session-less
    // shared-primary events, payload.profile='default' must keep it off hermes-contributor.
    expect(
      handleLifecycleEvent(skinEventCtx('skin.changed', defaultChanged, { eventProfile: 'hermes-contributor' }))
    ).toBe(true)

    expect($pendingSkinApply.get()).toBeNull()
    expect($backendCustomCSS.get().slate).toBeUndefined()
    expect($backendProfileSkins.get().default).toBe('slate')
  })

  it('keeps a background secondary profile custom skin without repainting active default', () => {
    $activeGatewayProfile.set('default')

    expect(handleLifecycleEvent(skinEventCtx('skin.changed', synthwave, { eventProfile: 'default' }))).toBe(true)

    expect($pendingSkinApply.get()).toBeNull()
    expect($backgroundSkinSwitch.get()).toEqual({ name: 'synthwave-84', profile: 'hermes-contributor' })
    expect($backendThemes.get()['synthwave-84']).toBeUndefined()
    expect($backendProfileSkins.get()['hermes-contributor']).toBe('synthwave-84')

    $activeGatewayProfile.set('hermes-contributor')
    expect($backendThemes.get()['synthwave-84']?.name).toBe('synthwave-84')
  })

  it("keeps a background profile's same-named skin off the active profile until it becomes active", () => {
    $activeGatewayProfile.set('default')

    const neon = (background: string, profile: string) => ({
      name: 'neon',
      profile,
      colors: { background, ui_accent: '#ff33aa', banner_text: '#eeeeee' }
    })

    const background = () => $backendThemes.get().neon?.colors.background

    handleLifecycleEvent(
      skinEventCtx(
        'gateway.ready',
        {
          skin: neon('#101010', 'default'),
          skin_profile: 'default',
          profile_skins: { 'hermes-contributor': neon('#202020', 'hermes-contributor') }
        },
        { eventProfile: 'default' }
      )
    )
    expect(background()).toBe('#101010')

    handleLifecycleEvent(
      skinEventCtx('skin.changed', neon('#303030', 'hermes-contributor'), { eventProfile: 'default' })
    )
    expect(background()).toBe('#101010')

    $activeGatewayProfile.set('hermes-contributor')
    expect(background()).toBe('#303030')

    $activeGatewayProfile.set('default')
    expect(background()).toBe('#101010')
  })

  it('drops the backend skin of a profile a reconnect reports back on the stock skin', () => {
    const ready = (profileSkins?: Record<string, unknown>) =>
      skinEventCtx(
        'gateway.ready',
        { skin: { name: 'default' }, skin_profile: 'default', ...(profileSkins && { profile_skins: profileSkins }) },
        { eventProfile: 'hermes-contributor' }
      )

    handleLifecycleEvent(ready({ 'hermes-contributor': synthwave }))
    expect($backendProfileSkins.get()['hermes-contributor']).toBe('synthwave-84')

    // A ready without the host-scoped list (a profile-bound socket, an older backend) says nothing.
    handleLifecycleEvent(ready())
    expect($backendProfileSkins.get()['hermes-contributor']).toBe('synthwave-84')

    handleLifecycleEvent(ready({}))
    expect($backendProfileSkins.get()['hermes-contributor']).toBeUndefined()
  })

  it('repaints a skin a reconnect reported back on stock when that profile switches to it again', () => {
    const ready = (profileSkins: Record<string, unknown>) =>
      skinEventCtx(
        'gateway.ready',
        { skin: { name: 'default' }, skin_profile: 'default', profile_skins: profileSkins },
        { eventProfile: 'hermes-contributor' }
      )

    handleLifecycleEvent(skinEventCtx('skin.changed', synthwave, { eventProfile: 'hermes-contributor' }))
    expect($pendingSkinApply.get()).toBe('synthwave-84')
    $pendingSkinApply.set(null) // the provider consumed it

    // Back on stock while disconnected, then switched to synthwave again after the reconnect.
    handleLifecycleEvent(ready({}))
    handleLifecycleEvent(skinEventCtx('skin.changed', synthwave, { eventProfile: 'hermes-contributor' }))
    expect($pendingSkinApply.get()).toBe('synthwave-84')
  })

  it("drops the outgoing profile's built-in skin CSS when the incoming one never reported that skin", () => {
    $activeGatewayProfile.set('default')

    handleLifecycleEvent(
      skinEventCtx(
        'gateway.ready',
        {
          skin: { name: 'default' },
          skin_profile: 'default',
          profile_skins: {
            'hermes-contributor': { name: 'mono', profile: 'hermes-contributor', customCSS: '.work-mono {}' }
          }
        },
        { eventProfile: 'default' }
      )
    )

    $activeGatewayProfile.set('hermes-contributor')
    expect($backendCustomCSS.get().mono).toBe('.work-mono {}')

    // default never reported mono: a saved Desktop mono pick there paints stock Mono.
    $activeGatewayProfile.set('default')
    expect($backendCustomCSS.get().mono).toBeUndefined()
  })

  it("keeps a background profile's built-in skin CSS and paints it when that profile becomes active", () => {
    $activeGatewayProfile.set('default')

    handleLifecycleEvent(
      skinEventCtx(
        'gateway.ready',
        {
          skin: { name: 'mono', customCSS: '.default-mono {}' },
          skin_profile: 'default',
          profile_skins: {
            'hermes-contributor': { name: 'mono', profile: 'hermes-contributor', customCSS: '.work-mono {}' }
          }
        },
        { eventProfile: 'default' }
      )
    )
    expect($backendCustomCSS.get().mono).toBe('.default-mono {}')

    $activeGatewayProfile.set('hermes-contributor')
    expect($backendCustomCSS.get().mono).toBe('.work-mono {}')

    $activeGatewayProfile.set('default')
    expect($backendCustomCSS.get().mono).toBe('.default-mono {}')
  })

  it('treats a profile a reconnect leaves out as a live switch to the stock skin', () => {
    const ready = (profileSkins: Record<string, unknown>, launchSkin: Record<string, unknown> = { name: 'default' }) =>
      skinEventCtx(
        'gateway.ready',
        { skin: launchSkin, skin_profile: 'default', profile_skins: profileSkins },
        { eventProfile: 'hermes-contributor' }
      )

    const stockCSS = { name: 'default', profile: 'hermes-contributor', customCSS: '.work-stock {}' }
    const launchStockCSS = { name: 'default', customCSS: '.launch-stock {}' }

    // On screen: the stylesheet of its old `default` skin goes, and so does its fallback. Its mono
    // overlay stays for a saved mono pick, as it does after a live switch to stock.
    handleLifecycleEvent(skinEventCtx('skin.changed', stockCSS, { eventProfile: 'hermes-contributor' }))
    handleLifecycleEvent(
      ready({ 'hermes-contributor': { name: 'mono', profile: 'hermes-contributor', customCSS: '.work-mono {}' } })
    )
    expect($backendCustomCSS.get().nous).toBe('.work-stock {}')
    $pendingSkinApply.set(null)

    handleLifecycleEvent(ready({}))
    expect($backendCustomCSS.get().nous).toBeUndefined()
    expect($backendProfileSkins.get()['hermes-contributor']).toBeUndefined()
    expect($backendCustomCSS.get().mono).toBe('.work-mono {}')

    // In the background: the profile on screen keeps its own `default` stylesheet, and switching back
    // never brings the left-out profile's old one back.
    handleLifecycleEvent(ready({ 'hermes-contributor': stockCSS }))
    $activeGatewayProfile.set('default')
    handleLifecycleEvent(ready({}, launchStockCSS))
    expect($backendCustomCSS.get().nous).toBe('.launch-stock {}')
    $activeGatewayProfile.set('hermes-contributor')
    expect($backendCustomCSS.get().nous).toBeUndefined()

    // The backend never left `default`: a later CSS edit there repaints the stylesheet without an
    // activation over a saved pick, while a switch back to mono repaints.
    handleLifecycleEvent(skinEventCtx('skin.changed', stockCSS, { eventProfile: 'hermes-contributor' }))
    $pendingSkinApply.set(null)
    handleLifecycleEvent(ready({}))
    handleLifecycleEvent(
      skinEventCtx(
        'skin.changed',
        { ...stockCSS, customCSS: '.work-stock-v2 {}' },
        { eventProfile: 'hermes-contributor' }
      )
    )
    expect($backendCustomCSS.get().nous).toBe('.work-stock-v2 {}')
    expect($pendingSkinApply.get()).toBeNull()

    handleLifecycleEvent(
      skinEventCtx(
        'skin.changed',
        { name: 'mono', profile: 'hermes-contributor' },
        { eventProfile: 'hermes-contributor' }
      )
    )
    expect($pendingSkinApply.get()).toBe('mono')
  })
})

describe('handleLifecycleEvent model_catalog.changed', () => {
  function catalogChangedContext(queryClient: QueryClient, fromActiveSource: boolean): GatewayEventContext {
    return {
      ...setupReadyContext(fromActiveSource),
      deps: { queryClient } as unknown as GatewayEventContext['deps'],
      event: { payload: {}, type: 'model_catalog.changed' },
      payload: {} as GatewayEventContext['payload']
    }
  }

  it('re-reads a mounted model-options query when the active source reports a new catalog', async () => {
    const queryClient = new QueryClient()
    const queryKey = modelOptionsQueryKey('default', 'sid')
    const opening = Promise.withResolvers<string>()
    const queryFn = vi.fn(async () => 'updated').mockReturnValueOnce(opening.promise)
    const observer = new QueryObserver(queryClient, { queryFn, queryKey })
    const unsubscribe = observer.subscribe(() => undefined)

    await act(async () => {
      handleLifecycleEvent(catalogChangedContext(queryClient, false))
    })
    expect(queryFn).toHaveBeenCalledTimes(1)

    handleLifecycleEvent(catalogChangedContext(queryClient, true))
    opening.resolve('old')
    await vi.waitFor(() => expect(observer.getCurrentResult().data).toBe('updated'))

    queryFn.mockResolvedValueOnce('latest')
    handleLifecycleEvent(catalogChangedContext(queryClient, true))
    await vi.waitFor(() => expect(observer.getCurrentResult().data).toBe('latest'))
    unsubscribe()
  })
})
