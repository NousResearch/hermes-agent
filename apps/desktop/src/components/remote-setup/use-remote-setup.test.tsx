import { act, cleanup, renderHook, type RenderHookResult } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopConnectionProbeResult } from '@/global'
import { deferred } from '@/test/deferred'

import { useRemoteSetup } from './use-remote-setup'
import type { RemoteSetupHost } from './use-remote-setup'

function probeResult(authMode: 'oauth' | 'token', label: string): DesktopConnectionProbeResult {
  return {
    authMode,
    baseUrl: `https://${label}.example`,
    reachable: true,
    error: null,
    version: null,
    providers: [{ name: label, displayName: label }]
  }
}

beforeEach(() => {
  vi.useFakeTimers()
})
afterEach(() => {
  cleanup()
  vi.useRealTimers()
  Reflect.deleteProperty(window, 'hermesDesktop')
})

describe('remote setup owner', () => {
  it.each<RemoteSetupHost>(['first-run', 'settings', 'registry'])(
    'rejects stale probe results in %s despite fresh host callbacks',
    async (host: RemoteSetupHost): Promise<void> => {
      const oldProbe = deferred<DesktopConnectionProbeResult>()
      const newProbe = deferred<DesktopConnectionProbeResult>()
      const probeConnectionConfig = vi.fn().mockReturnValueOnce(oldProbe.promise).mockReturnValueOnce(newProbe.promise)

      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { probeConnectionConfig } })
      const { result, rerender } = renderHook(() => useRemoteSetup({ host, onNotice: () => {} }))
      act(() => {
        result.current.setAuthMode('oauth')
        result.current.setUrl('https://a.example')
      })
      await act(async () => {
        await vi.advanceTimersByTimeAsync(500)
      })
      act(() => result.current.setUrl('https://b.example'))
      rerender()
      await act(async () => {
        await vi.advanceTimersByTimeAsync(500)
      })
      expect(probeConnectionConfig.mock.calls).toEqual([['https://a.example'], ['https://b.example']])
      await act(async (): Promise<void> => {
        newProbe.resolve(probeResult('oauth', 'new'))
        oldProbe.resolve(probeResult('token', 'old'))
      })
      expect(result.current.payload).toEqual({
        mode: 'remote',
        remoteUrl: 'https://b.example',
        remoteAuthMode: 'oauth',
        remoteToken: undefined
      })
      expect(result.current.providerLabel).toBe('new')
    }
  )

  it('does not publish login completion after the editor unmounts without a probe bridge', async () => {
    const onNotice = vi.fn()
    const pendingLogin = deferred<{ connected: boolean }>()
    const oauthLoginConnectionConfig = vi.fn().mockReturnValue(pendingLogin.promise)

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { oauthLoginConnectionConfig } })
    const { result, unmount } = renderHook(() => useRemoteSetup({ host: 'registry', onNotice }))
    act(() => {
      result.current.setAuthMode('oauth')
      result.current.setUrl('https://a.example')
    })
    let login!: Promise<void>
    await act(async () => {
      login = result.current.signIn()
    })
    expect(oauthLoginConnectionConfig).toHaveBeenCalledExactlyOnceWith('https://a.example')
    unmount()
    await act(async (): Promise<void> => {
      pendingLogin.resolve({ connected: true })
      await login
    })
    expect(onNotice).not.toHaveBeenCalled()
  })

  it('signs a registry draft in through the auth proxy and carries the captured token into the payload', async () => {
    const onNotice = vi.fn()
    const pendingLogin = deferred<{ connected: boolean; ok: boolean; sessionToken?: string }>()
    const oauthLoginConnectionConfig = vi.fn().mockReturnValue(pendingLogin.promise)
    const probeConnectionConfig = vi.fn()

    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { oauthLoginConnectionConfig, probeConnectionConfig }
    })
    const { result } = renderHook(() =>
      useRemoteSetup({
        host: 'registry',
        onNotice,
        oauthLoginIdentity: () => ({
          authMode: 'proxy',
          connectionId: null,
          kind: 'remote',
          label: 'Proxy box'
        })
      })
    )
    act(() => {
      result.current.setAuthMode('proxy')
      result.current.setUrl('https://proxy.example')
    })
    await act(async (): Promise<void> => {
      await vi.advanceTimersByTimeAsync(500)
    })
    expect(probeConnectionConfig).not.toHaveBeenCalled()
    expect(result.current.authResolved).toBe(true)
    expect(result.current.canCommit).toBe(true)

    let login!: Promise<void>
    await act(async () => {
      login = result.current.signIn()
    })
    expect(oauthLoginConnectionConfig).toHaveBeenCalledExactlyOnceWith('https://proxy.example', {
      authMode: 'proxy',
      connectionId: null,
      kind: 'remote',
      label: 'Proxy box'
    })
    await act(async (): Promise<void> => {
      pendingLogin.resolve({ connected: true, ok: true, sessionToken: 'captured-token' })
      await login
    })
    expect(result.current.credentials.oauthConnected).toBe(true)
    expect(result.current.credentials.token).toBe('captured-token')
    expect(result.current.payload).toEqual({
      mode: 'remote',
      remoteAuthMode: 'proxy',
      remoteToken: 'captured-token',
      remoteUrl: 'https://proxy.example'
    })
    expect(onNotice).toHaveBeenCalledWith(
      expect.objectContaining({ kind: 'success', message: 'Signed in through your auth proxy.' })
    )
  })

  it('restores a saved auth-proxy session in settings without probing or requiring a token', async () => {
    const probeConnectionConfig = vi.fn()
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { probeConnectionConfig } })
    const { result } = renderHook(() => useRemoteSetup({ host: 'settings' }))
    act(() => {
      result.current.reset({
        authMode: 'proxy',
        oauthConnected: true,
        url: 'https://proxy.example'
      })
    })
    await act(async (): Promise<void> => {
      await vi.advanceTimersByTimeAsync(500)
    })
    expect(probeConnectionConfig).not.toHaveBeenCalled()
    expect(result.current.authResolved).toBe(true)
    expect(result.current.canTest).toBe(true)
    expect(result.current.canCommit).toBe(true)
    expect(result.current.payload).toEqual({
      mode: 'remote',
      remoteAuthMode: 'proxy',
      remoteToken: undefined,
      remoteUrl: 'https://proxy.example'
    })
  })

  it('pre-saves and signs in an auth-proxy settings connection, storing the returned session token', async () => {
    const beforeOAuthLogin = vi.fn().mockResolvedValue(undefined)
    const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({
      connected: true,
      ok: true,
      sessionToken: 'proxy-session'
    })
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { oauthLoginConnectionConfig } })
    const { result } = renderHook(() => useRemoteSetup({ host: 'settings', beforeOAuthLogin }))
    act(() => {
      result.current.setAuthMode('proxy')
      result.current.setUrl('https://proxy.example')
    })
    expect(result.current.authResolved).toBe(true)
    expect(result.current.canCommit).toBe(false)

    await act(async (): Promise<void> => {
      await result.current.signIn()
    })
    expect(beforeOAuthLogin).toHaveBeenCalledWith({
      mode: 'remote',
      remoteAuthMode: 'proxy',
      remoteToken: undefined,
      remoteUrl: 'https://proxy.example'
    })
    expect(oauthLoginConnectionConfig).toHaveBeenCalledWith('https://proxy.example', { authMode: 'proxy' })
    expect(result.current.credentials.oauthConnected).toBe(true)
    expect(result.current.payload.remoteToken).toBe('proxy-session')
    expect(result.current.canCommit).toBe(true)
  })

  it('clears a stale token when switching into or out of auth-proxy', () => {
    const { result } = renderHook(() => useRemoteSetup({ host: 'registry' }))
    act(() => {
      result.current.setUrl('https://a.example')
      result.current.setToken('stale-token')
    })
    expect(result.current.payload.remoteToken).toBe('stale-token')
    act(() => {
      result.current.setAuthMode('proxy')
    })
    expect(result.current.credentials.token).toBe('')
    expect(result.current.payload.remoteToken).toBeUndefined()
  })

  it.each<RemoteSetupHost>(['settings', 'first-run'])(
    'switches a saved auth-proxy connection back to token without re-probing in %s',
    async (host: RemoteSetupHost): Promise<void> => {
      const probeConnectionConfig = vi.fn()
      Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { probeConnectionConfig } })
      const { result } = renderHook(() => useRemoteSetup({ host }))
      act(() => {
        result.current.reset({
          authMode: 'proxy',
          oauthConnected: true,
          url: 'https://proxy.example'
        })
      })
      await act(async (): Promise<void> => {
        await vi.advanceTimersByTimeAsync(500)
      })
      expect(probeConnectionConfig).not.toHaveBeenCalled()
      expect(result.current.credentials.authMode).toBe('proxy')

      act(() => {
        result.current.setAuthMode('token')
      })
      expect(result.current.pinnedAuth).toBe(true)
      expect(result.current.credentials.authMode).toBe('token')
      expect(result.current.authResolved).toBe(true)
      act(() => {
        result.current.setToken('proxy-token')
      })
      expect(result.current.payload).toEqual({
        mode: 'remote',
        remoteAuthMode: 'token',
        remoteToken: 'proxy-token',
        remoteUrl: 'https://proxy.example'
      })
      expect(result.current.canTest).toBe(true)
      expect(result.current.canCommit).toBe(host === 'settings')
      await act(async (): Promise<void> => {
        await vi.advanceTimersByTimeAsync(500)
      })
      expect(probeConnectionConfig).not.toHaveBeenCalled()
    }
  )

  it('pins a manual auth pick after a failed probe instead of retrying it', async () => {
    const probeConnectionConfig = vi.fn().mockResolvedValue({
      authMode: 'unknown',
      baseUrl: 'https://proxy.example',
      error: 'redirected',
      providers: [],
      reachable: false,
      version: null
    } satisfies DesktopConnectionProbeResult)
    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: { probeConnectionConfig } })
    const { result } = renderHook(() => useRemoteSetup({ host: 'first-run' }))
    act(() => {
      result.current.setUrl('https://proxy.example')
    })
    await act(async (): Promise<void> => {
      await vi.advanceTimersByTimeAsync(500)
    })
    expect(result.current.probeStatus).toBe('error')
    act(() => {
      result.current.setAuthMode('token')
    })
    expect(result.current.pinnedAuth).toBe(true)
    expect(result.current.probeStatus).toBe('idle')
    expect(result.current.authResolved).toBe(true)
    expect(result.current.credentials.authMode).toBe('token')
    await act(async (): Promise<void> => {
      await vi.advanceTimersByTimeAsync(500)
    })
    expect(probeConnectionConfig).toHaveBeenCalledTimes(1)
  })

  it('signs out of an auth-proxy connection and clears its session state and token', async () => {
    const onNotice = vi.fn()
    const oauthLogoutConnectionConfig = vi.fn().mockResolvedValue({ connected: false, ok: true })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { oauthLogoutConnectionConfig }
    })
    const { result } = renderHook(() => useRemoteSetup({ host: 'settings', onNotice }))
    act(() => {
      result.current.reset({
        authMode: 'proxy',
        oauthConnected: true,
        token: 'captured-token',
        tokenPreview: '...token',
        tokenSet: true,
        url: 'https://proxy.example'
      })
    })
    await act(async (): Promise<void> => {
      await result.current.signOut()
    })
    expect(oauthLogoutConnectionConfig).toHaveBeenCalledWith('https://proxy.example', { authMode: 'proxy' })
    expect(result.current.credentials.oauthConnected).toBe(false)
    expect(result.current.credentials.token).toBe('')
    expect(result.current.credentials.tokenSet).toBe(false)
    expect(result.current.credentials.tokenPreview).toBeNull()
    expect(onNotice).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
  })

  it('signs out of an OAuth settings host with the legacy single-argument call', async () => {
    const oauthLogoutConnectionConfig = vi.fn().mockResolvedValue({ connected: false, ok: true })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { oauthLogoutConnectionConfig }
    })
    const { result } = renderHook(() => useRemoteSetup({ host: 'settings' }))
    act(() => {
      result.current.reset({
        authMode: 'oauth',
        oauthConnected: true,
        url: 'https://oauth.example'
      })
    })
    await act(async (): Promise<void> => {
      await result.current.signOut()
    })
    expect(oauthLogoutConnectionConfig).toHaveBeenCalledExactlyOnceWith('https://oauth.example')
    expect(result.current.credentials.oauthConnected).toBe(false)
  })

  it('signs out with the registry draft identity when the host supplies one', async () => {
    const oauthLogoutConnectionConfig = vi.fn().mockResolvedValue({ connected: false, ok: true })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { oauthLogoutConnectionConfig }
    })
    const { result } = renderHook(() =>
      useRemoteSetup({
        host: 'registry',
        oauthLoginIdentity: () => ({
          connectionId: 'proxy-box',
          kind: 'remote',
          label: 'Proxy box'
        })
      })
    )
    act(() => {
      result.current.setAuthMode('proxy')
      result.current.setUrl('https://proxy.example')
      result.current.reset({
        authMode: 'proxy',
        oauthConnected: true,
        url: 'https://proxy.example'
      })
    })
    await act(async (): Promise<void> => {
      await result.current.signOut()
    })
    expect(oauthLogoutConnectionConfig).toHaveBeenCalledWith('https://proxy.example', {
      authMode: 'proxy',
      connectionId: 'proxy-box',
      kind: 'remote',
      label: 'Proxy box'
    })
  })

  it('clears a stale captured token when a proxy sign-in succeeds without one', async () => {
    const oauthLoginConnectionConfig = vi.fn().mockResolvedValue({ connected: true, ok: true })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { oauthLoginConnectionConfig }
    })
    const { result } = renderHook(() => useRemoteSetup({ host: 'settings' }))
    act(() => {
      result.current.setAuthMode('proxy')
      result.current.setUrl('https://proxy.example')
      result.current.setToken('stale-token')
    })
    expect(result.current.payload.remoteToken).toBe('stale-token')

    await act(async (): Promise<void> => {
      await result.current.signIn()
    })
    expect(result.current.credentials.token).toBe('')
    expect(result.current.payload.remoteToken).toBeUndefined()
    expect(result.current.credentials.oauthConnected).toBe(true)
  })

  it('settles a pre-save login id only after a connected login, not a cancelled one', async () => {
    const settled = vi.fn()
    const oauthLoginConnectionConfig = vi
      .fn()
      .mockResolvedValueOnce({ cancelled: true, connected: false, connectionId: 'proxy-draft', ok: false })
      .mockResolvedValueOnce({ connected: true, connectionId: 'proxy-draft', ok: true })
    Object.defineProperty(window, 'hermesDesktop', {
      configurable: true,
      value: { oauthLoginConnectionConfig }
    })
    const { result } = renderHook(() =>
      useRemoteSetup({
        host: 'registry',
        oauthLoginIdentity: () => ({
          authMode: 'proxy',
          connectionId: null,
          kind: 'remote',
          label: 'Proxy box'
        }),
        onOAuthLoginSettled: settled
      })
    )
    act(() => {
      result.current.setAuthMode('proxy')
      result.current.setUrl('https://proxy.example')
    })
    await act(async (): Promise<void> => {
      await result.current.signIn()
    })
    expect(settled).not.toHaveBeenCalled()

    await act(async (): Promise<void> => {
      await result.current.signIn()
    })
    expect(settled).toHaveBeenCalledExactlyOnceWith('proxy-draft')
  })
})

it.each<RemoteSetupHost>(['first-run', 'settings', 'registry'])(
  'stale probes and credential tests cannot authorize %s',
  async (host: RemoteSetupHost): Promise<void> => {
    const probe: ReturnType<typeof deferred<DesktopConnectionProbeResult>> = deferred<DesktopConnectionProbeResult>()

    const tested: ReturnType<typeof deferred<Awaited<ReturnType<Window['hermesDesktop']['testConnectionConfig']>>>> =
      deferred()

    const bridge = {
      probeConnectionConfig: vi.fn<Window['hermesDesktop']['probeConnectionConfig']>().mockReturnValue(probe.promise),
      testConnectionConfig: vi.fn<Window['hermesDesktop']['testConnectionConfig']>().mockReturnValue(tested.promise)
    } satisfies Pick<Window['hermesDesktop'], 'probeConnectionConfig' | 'testConnectionConfig'>

    Object.defineProperty(window, 'hermesDesktop', { configurable: true, value: bridge })

    const {
      result
    }: RenderHookResult<ReturnType<typeof useRemoteSetup>, void> = renderHook((): ReturnType<typeof useRemoteSetup> =>
      useRemoteSetup({ host })
    )

    act((): void => {
      result.current.setAuthMode('oauth')
      result.current.setUrl('https://a.example')
    })
    await act(async (): Promise<void> => {
      await vi.advanceTimersByTimeAsync(500)
    })
    act((): void => {
      result.current.setUrl('not-a-url')
    })
    await act(async (): Promise<void> => {
      probe.resolve(probeResult('token', 'old'))
    })
    expect(result.current.probeStatus).not.toBe('done')
    expect(result.current.canTest).toBe(false)
    expect(result.current.credentials.authMode).toBe('oauth')

    bridge.probeConnectionConfig.mockResolvedValue(probeResult('token', 'new'))
    act((): void => {
      result.current.setAuthMode('token')
      result.current.setUrl('https://b.example')
      result.current.setToken('token-a')
    })
    await act(async (): Promise<void> => {
      await vi.advanceTimersByTimeAsync(500)
    })
    expect(result.current.canTest).toBe(true)
    let pending!: Promise<void>
    await act(async (): Promise<void> => {
      pending = result.current.test()
    })
    expect(bridge.testConnectionConfig).toHaveBeenCalledExactlyOnceWith({
      mode: 'remote',
      remoteUrl: 'https://b.example',
      remoteAuthMode: 'token',
      remoteToken: 'token-a'
    })
    act((): void => {
      result.current.setToken('token-b')
    })
    await act(async (): Promise<void> => {
      tested.resolve({ ok: true, baseUrl: 'https://b.example', version: null })
      await pending
    })
    expect(result.current.success).toBeNull()
    expect(result.current.testing).toBe(false)
    expect(result.current.canCommit).toBe(host !== 'first-run')
  }
)
