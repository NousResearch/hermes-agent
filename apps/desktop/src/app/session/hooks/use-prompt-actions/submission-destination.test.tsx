import { act, cleanup, renderHook } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { createSessionRpcDispatcher } from '@/app/contrib/session-rpc-dispatcher'
import { en } from '@/i18n/en'
import { createClientSessionState } from '@/lib/chat-runtime'
import { $connectionWires, recordConnectionWire } from '@/store/connection-wire'
import type * as Gateway from '@/store/gateway'
import { $notifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles } from '@/store/profile'
import { $connection, $sessions, _resetSessionOwnerHintsForTests, setSessionOwnerHint } from '@/store/session'
import { deleteRuntimeSessionOwner, recordRuntimeSessionEventScope } from '@/store/session-runtime-owners'
import { $sessionStates } from '@/store/session-states'
import { makeSessionInfo } from '@/test/session-info'

import { clearAllButStoredJournal, storedJournal } from './prepared-submissions-test-utils'
import { useSlashCommand } from './slash'
import { captureSubmissionDestination } from './submission-destination'
import { useSubmitPrompt } from './submit'
import type { GatewayRequest, SubmitTextOptions } from './utils'

const wire = vi.hoisted(() => ({ request: vi.fn(), release: vi.fn(), resolveOwner: vi.fn() }))
vi.mock('@/store/gateway', async original => ({
  ...(await original<Record<string, unknown>>()),
  requestGatewayForAgent: wire.request,
  requestGatewayForProfile: wire.request,
  retainGatewayForSessionTurn: vi.fn(async () => wire.release)
}))
vi.mock('../use-session-actions/utils', async original => {
  const actual = await original<Record<string, unknown>>()
  return {
    ...actual,
    resolveSessionOwner: (...args: unknown[]) =>
      wire.resolveOwner.getMockImplementation()
        ? wire.resolveOwner(...args)
        : (actual.resolveSessionOwner as (...a: unknown[]) => unknown)(...args)
  }
})

function deferred<T>() {
  let resolve!: (value: T) => void

  const promise = new Promise<T>(done => {
    resolve = done
  })

  return { promise, resolve }
}

function setup() {
  const activeSessionIdRef = { current: 'runtime-a' as string | null }
  const selectedStoredSessionIdRef = { current: 'stored-a' as string | null }

  const requestGateway = vi.fn(
    async (_method: string, params?: Record<string, unknown>) =>
      ({ admission_id: params?.submission_id, status: 'started' }) as never
  )

  const busyRef = { current: false }
  const state = createClientSessionState()

  const deps = {
    activeSessionIdRef,
    selectedStoredSessionIdRef,
    busyRef,
    copy: en.desktop,
    createBackendSessionForSend: vi.fn(async () => null),
    getRoutedStoredSessionId: () => null,
    getRuntimeIdForStoredSession: () => 'runtime-a',
    getRouteToken: () => 'same-route',
    requestGateway: requestGateway as GatewayRequest,
    runtimeIdByStoredSessionIdRef: { current: new Map([['stored-a', 'runtime-a']]) },
    resumeStoredSession: vi.fn(),
    syncAttachmentsForSubmit: vi.fn(async (sessionId: string) => ({ sessionId, attachments: [] })),
    updateSessionState: vi.fn((_sid, updater) => updater(state))
  }

  return { deps, requestGateway }
}

beforeEach(() => {
  window.localStorage.clear()
  $sessions.set([])
  $sessionStates.set({})
  $connection.set(null)
  $connectionWires.set({})
  $activeGatewayProfile.set('default')
  wire.request.mockReset()
  wire.request.mockImplementation(async (_connection, _profile, _method, params) => ({
    admission_id: params?.submission_id,
    status: 'started'
  }))
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
})

describe('submission intent destinations', () => {
  it('refuses an older queued draft with too many images before staging or submitting it', async () => {
    const { deps, requestGateway } = setup()
    $connection.set({ connectionId: 'local', wsUrl: 'ws://localhost/ws?native_dial=1' } as never)

    const attachments = Array.from({ length: 11 }, (_, index) => ({
      id: String(index),
      kind: 'image' as const,
      label: 'photo.png',
      path: '/cache/photo.png'
    }))

    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('queued images', { attachments, fromQueue: true })).toBe(false)
    })
    expect(deps.syncAttachmentsForSubmit).not.toHaveBeenCalled()
    expect(requestGateway.mock.calls.some(call => call[0] === 'prompt.submit')).toBe(false)
    expect(storedJournal()).toEqual({})
  })

  it.each([
    { command: '/example-command', known: true, method: 'slash.exec' },
    { command: '/config', known: true, method: 'config.get' },
    { command: '/example-command', known: false, method: 'slash.exec' }
  ])('routes a draft\'s first $command after its create moved the profile (owner known: $known)', async ({ command, known, method }) => {
    const { deps, requestGateway } = setup()
    deps.activeSessionIdRef.current = null
    deps.selectedStoredSessionIdRef.current = null
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
    deps.createBackendSessionForSend.mockImplementation(async () => {
      $activeGatewayProfile.set('work')
      $connection.set({ connectionId: 'local', mode: 'local', profile: 'work' } as never)
      deps.activeSessionIdRef.current = 'runtime-new'
      deps.selectedStoredSessionIdRef.current = 'stored-new'
      $sessionStates.set({ 'runtime-new': { ...createClientSessionState(), storedSessionId: 'stored-new' } })
      $sessions.set(known ? ([{ connection_id: 'local', id: 'stored-new', profile: 'work' }] as never) : [])

      return 'runtime-new' as never
    })
    wire.request.mockResolvedValue({ output: 'ok' })
    const appendSessionTextMessage = vi.fn()

    const { result } = renderHook(() =>
      useSlashCommand({
        ...deps,
        appendSessionTextMessage,
        branchCurrentSession: async () => true,
        handleSkinCommand: () => '',
        handoffSession: async () => ({ ok: true }),
        openMemoryGraph: vi.fn(),
        openPickedSession: vi.fn(),
        refreshSessions: async () => undefined,
        startFreshSessionDraft: vi.fn(),
        submitPromptText: vi.fn(async () => true)
      })
    )

    await act(async () => {
      await result.current(command)
    })

    const refusal = expect.stringContaining('Submission destination changed')
    const sent = wire.request.mock.calls.filter(([, , sentMethod]) => sentMethod === method)
    expect(requestGateway.mock.calls.filter(([sentMethod]) => sentMethod === method)).toEqual([])

    if (known) {
      expect(sent).toEqual([['local', 'work', method, expect.objectContaining({ session_id: 'runtime-new' })]])
      expect(appendSessionTextMessage).not.toHaveBeenCalledWith('runtime-new', 'system', refusal, 'stored-new')
    } else {
      expect(sent).toEqual([])
      expect(appendSessionTextMessage).toHaveBeenCalledWith('runtime-new', 'system', refusal, 'stored-new')
    }
  })

  it('wakes a sleeping tile owner for attachment staging before prompt.submit', async () => {
    const { $connectionsRegistry } = await import('@/store/connection-registry-state')
    const gateway = await vi.importActual<typeof Gateway>('@/store/gateway')
    const { deps } = setup()
    const owner = { connectionId: 'owl', profile: 'research' }
    const original = window.hermesDesktop
    const { HermesGateway } = await import('@/hermes')
    const getConnectionFor = vi.fn(async () => ({ port: 6161, profile: owner.profile, token: 'fixture' }))
    window.hermesDesktop = { ...original, getConnectionFor, getGatewayWsUrlFor: async () => 'ws://localhost:6161/ws' } as never
    let connected = false
    vi.spyOn(HermesGateway.prototype, 'connect').mockImplementation(async () => { connected = true })
    vi.spyOn(HermesGateway.prototype, 'connectionState', 'get').mockImplementation(() => connected ? 'open' : 'closed')
    const request = vi.spyOn(HermesGateway.prototype, 'request').mockImplementation(async (method: string, params?: Record<string, unknown>) =>
      (method === 'prompt.submit' ? { admission_id: params?.submission_id, status: 'started' } : { status: 'complete' }) as never
    )
    $sessions.set([{ id: 'stored-a', connection_id: owner.connectionId, profile: owner.profile }] as never)
    $connectionsRegistry.set({
      connections: [{ id: 'owl', kind: 'cloud', label: 'Owl', cloudAccountId: 'acct', cloudMachineId: 'm1' }],
      primary: 'local', secureTokenStorage: true, version: 2
    } as never)
    wire.request.mockImplementation(gateway.requestGatewayForAgent)
    const send = renderHook(() => useSubmitPrompt({
      ...deps,
      syncAttachmentsForSubmit: async (sessionId, attachments, options) => {
        await options!.requestGateway!('file.attach', { session_id: sessionId })
        return { sessionId, attachments }
      }
    }))
    try {
      await expect(gateway.requestGatewayForAgent('owl', 'research', 'session.usage')).rejects.toThrow(/asleep/)
      expect(getConnectionFor).not.toHaveBeenCalled()
      await act(async () => {
        expect(await send.result.current('read', { attachments: [{ id: 'a', kind: 'file', label: 'a.txt', path: '/a.txt' }] })).toBe(true)
      })
      expect(getConnectionFor).toHaveBeenCalledWith({ ...owner, wake: true })
      expect(request.mock.calls.map(([method]) => method)).toEqual(['file.attach', 'prompt.submit'])
    } finally {
      gateway.closeSecondaryGateways()
      $connectionsRegistry.set(null)
      window.hermesDesktop = original
    }
  })

  it('queues the first /queue of a draft on the owner its create published', async () => {
    const { deps } = setup()
    const wsUrl = 'ws://localhost/ws?native_dial=1'
    deps.activeSessionIdRef.current = null
    deps.selectedStoredSessionIdRef.current = null
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'default', wsUrl } as never)
    deps.createBackendSessionForSend.mockImplementation(async () => {
      $activeGatewayProfile.set('work')
      $connection.set({ connectionId: 'local', mode: 'local', profile: 'work', wsUrl } as never)
      $sessionStates.set({ 'runtime-new': { ...createClientSessionState(), storedSessionId: 'stored-new' } })
      $sessions.set([{ connection_id: 'local', id: 'stored-new', profile: 'work' }] as never)

      return 'runtime-new' as never
    })
    const submitPromptText = vi.fn(async (_text: string, _options?: { destination?: { owner?: unknown } }) => true)

    const { result } = renderHook(() =>
      useSlashCommand({
        ...deps,
        appendSessionTextMessage: vi.fn(),
        branchCurrentSession: async () => true,
        handleSkinCommand: () => '',
        handoffSession: async () => ({ ok: true }),
        openMemoryGraph: vi.fn(),
        openPickedSession: vi.fn(),
        refreshSessions: async () => undefined,
        startFreshSessionDraft: vi.fn(),
        submitPromptText
      })
    )

    await act(async () => {
      await result.current('/queue hello')
    })

    expect(submitPromptText).toHaveBeenCalledOnce()
    expect(submitPromptText.mock.calls[0]?.[1]?.destination?.owner).toEqual({ connectionId: 'local', profile: 'work' })
  })

  // N7 (ported from #135061): two panes in one window are enough. The owner replays a known
  // submission id as `terminal`, so a new message adopting the uncertain send's id would vanish.
  it('separate mounted composers submit identical text as distinct intents while an explicit retry retains its payload', async () => {
    const first = setup()
    const second = setup()
    first.requestGateway.mockRejectedValueOnce(new Error('lost acknowledgement'))
    const a = renderHook(() => useSubmitPrompt(first.deps))
    const b = renderHook(() => useSubmitPrompt(second.deps))
    await act(async () => { expect(await a.result.current('same text')).toBe(false) })
    const original = first.requestGateway.mock.calls.find(call => call[0] === 'prompt.submit')![1]!
    await act(async () => { expect(await b.result.current('same text')).toBe(true) })
    const other = second.requestGateway.mock.calls.find(call => call[0] === 'prompt.submit')![1]!
    expect(other.submission_id).not.toBe(original.submission_id)
    const retained = Object.values(storedJournal())
    expect(retained).toHaveLength(1)
    expect(retained[0]).toMatchObject({ id: original.submission_id, params: original })
    await act(async () => { expect(await a.result.current('same text', { submission_id: String(original.submission_id) })).toBe(true) })
    expect(first.requestGateway.mock.calls.filter(call => call[0] === 'prompt.submit')[1][1]).toEqual(original)
  })

  it('stages canonical images on the captured owner without a legacy image RPC', async () => {
    const { uploadComposerAttachment } = await import('.')
    const original = window.hermesDesktop
    const gate = deferred<string>()
    const api = vi.fn(async () => ({ path: '/owner/cache/images/exact.png', mime_type: 'image/png' }))
    window.hermesDesktop = { ...original, readFileDataUrl: () => gate.promise, api } as never
    $connection.set({ connectionId: 'local', wsUrl: 'ws://localhost/ws?native_dial=1' } as never)
    $activeGatewayProfile.set('alice')
    const request = vi.fn() as GatewayRequest

    try {
      const pending = uploadComposerAttachment({ id: 'img', kind: 'image', label: 'exact.png', path: '/native/exact.png' },
        { remote: false, sessionId: 'runtime-a', requestGateway: request })

      $activeGatewayProfile.set('bob')
      gate.resolve('data:image/png;base64,aGVsbG8=')
      const staged = await pending
      expect(staged).toMatchObject({ path: '/owner/cache/images/exact.png', mime: 'image/png', attachedSessionId: 'runtime-a' })
      expect(api).toHaveBeenCalledWith(expect.objectContaining({ method: 'POST', path: '/api/chat/image-upload', connectionId: 'local', profile: 'alice', body: { data_url: 'data:image/png;base64,aGVsbG8=', filename: 'exact.png' } }))
      expect(request).not.toHaveBeenCalled()
    } finally { window.hermesDesktop = original }
  })

  it('does not pin an unnamed remote primary canonical image upload to the local registry route', async () => {
    const { uploadComposerAttachment } = await import('.')
    const original = window.hermesDesktop
    const api = vi.fn(async () => ({ path: '/remote/cache/images/exact.png', mime_type: 'image/png' }))
    window.hermesDesktop = { ...original, readFileDataUrl: async () => 'data:image/png;base64,aGVsbG8=', api } as never
    $connection.set({ baseUrl: 'http://127.0.0.1:9999', mode: 'remote', wsUrl: 'ws://127.0.0.1:9999/api/ws' } as never)
    recordConnectionWire({ mode: 'remote' }, 'canonical')
    $activeGatewayProfile.set('default')
    const request = vi.fn() as GatewayRequest

    try {
      const staged = await uploadComposerAttachment(
        { id: 'img', kind: 'image', label: 'exact.png', path: '/client/exact.png' },
        { remote: true, sessionId: 'runtime-remote', requestGateway: request }
      )

      expect(staged).toMatchObject({ path: '/remote/cache/images/exact.png', mime: 'image/png' })
      expect(api).toHaveBeenCalledWith(expect.objectContaining({
        method: 'POST',
        path: '/api/chat/image-upload',
        profile: 'default',
        body: { data_url: 'data:image/png;base64,aGVsbG8=', filename: 'exact.png' }
      }))
      const call = (api.mock.calls[0] as unknown as [{ connectionId?: string }])[0]
      expect(call.connectionId).toBeUndefined()
      expect(request).not.toHaveBeenCalled()
    } finally { window.hermesDesktop = original }
  })

  it('aborts an unnamed remote primary upload without posting if the primary switches during readFileDataUrl', async () => {
    const { uploadComposerAttachment } = await import('.')
    const original = window.hermesDesktop
    let resolveRead!: (value: string) => void
    const deferredRead = new Promise<string>(resolve => {
      resolveRead = resolve
    })
    const api = vi.fn(async () => ({ path: '/other-remote/cache/images/exact.png', mime_type: 'image/png' }))
    window.hermesDesktop = { ...original, readFileDataUrl: () => deferredRead, api } as never
    $connection.set({ baseUrl: 'http://127.0.0.1:9999', mode: 'remote', wsUrl: 'ws://127.0.0.1:9999/api/ws' } as never)
    recordConnectionWire({ mode: 'remote' }, 'canonical')
    $activeGatewayProfile.set('default')
    const request = vi.fn() as GatewayRequest

    try {
      const uploadPromise = uploadComposerAttachment(
        { id: 'img', kind: 'image', label: 'exact.png', path: '/client/exact.png' },
        { remote: true, sessionId: 'runtime-remote', requestGateway: request }
      )
      await Promise.resolve()

      // Primary switches to a different remote host while bytes are still being read locally.
      $connection.set({ baseUrl: 'http://127.0.0.1:8888', mode: 'remote', wsUrl: 'ws://127.0.0.1:8888/api/ws' } as never)
      resolveRead('data:image/png;base64,aGVsbG8=')

      await expect(uploadPromise).rejects.toThrow('Submission destination changed')
      expect(api).not.toHaveBeenCalled()
      expect(request).not.toHaveBeenCalled()
    } finally { window.hermesDesktop = original }
  })

  it('aborts a second unnamed remote primary image upload when the primary switches while the first POST is pending', async () => {
    const { uploadComposerAttachment } = await import('.')
    const original = window.hermesDesktop
    let resolveFirstPost!: (value: { path: string; mime_type: string }) => void
    const firstPost = new Promise<{ path: string; mime_type: string }>(resolve => {
      resolveFirstPost = resolve
    })
    const api = vi.fn(() => firstPost)
    const readFileDataUrl = vi.fn(async () => 'data:image/png;base64,aGVsbG8=')
    window.hermesDesktop = { ...original, readFileDataUrl, api } as never
    $connection.set({ baseUrl: 'http://127.0.0.1:9999', mode: 'remote', wsUrl: 'ws://127.0.0.1:9999/api/ws' } as never)
    recordConnectionWire({ mode: 'remote' }, 'canonical')
    $activeGatewayProfile.set('default')
    const request = vi.fn() as GatewayRequest
    // Same single captureSubmissionDestination call that submitPrompt uses before its sequential upload loop.
    const destination = captureSubmissionDestination('runtime-remote', request)

    try {
      const firstUpload = uploadComposerAttachment(
        { id: 'img-1', kind: 'image', label: 'first.png', path: '/client/first.png' },
        { remote: true, sessionId: 'runtime-remote', requestGateway: destination.requestGateway }
      )
      await vi.waitFor(() => expect(api).toHaveBeenCalledTimes(1))

      // Primary switches from host A to host B while the first POST is in flight.
      $connection.set({ baseUrl: 'http://127.0.0.1:8888', mode: 'remote', wsUrl: 'ws://127.0.0.1:8888/api/ws' } as never)
      resolveFirstPost({ path: '/remote-a/cache/images/first.png', mime_type: 'image/png' })
      await firstUpload

      await expect(
        uploadComposerAttachment(
          { id: 'img-2', kind: 'image', label: 'second.png', path: '/client/second.png' },
          { remote: true, sessionId: 'runtime-remote', requestGateway: destination.requestGateway }
        )
      ).rejects.toThrow('Submission destination changed')

      expect(api).toHaveBeenCalledTimes(1)
      expect(readFileDataUrl).toHaveBeenCalledTimes(1)
      expect(request).not.toHaveBeenCalled()
    } finally { window.hermesDesktop = original }
  })

  it('retains exact canonical image parameters and identity through ambiguous submit and remount', async () => {
    const { deps, requestGateway } = setup()
    $connection.set({ connectionId: 'local', wsUrl: 'ws://localhost/ws?native_dial=1' } as never)
    const image = { id: 'image-retry', kind: 'image' as const, label: 'exact.png', path: '/owner/cache/images/exact.png', mime: 'image/png' }
    deps.syncAttachmentsForSubmit.mockResolvedValue({ sessionId: 'runtime-a', attachments: [image] } as never)
    requestGateway.mockRejectedValueOnce(new Error('connection closed'))
    let hook = renderHook(() => useSubmitPrompt(deps))
    await act(async () => { expect(await hook.result.current('image retry', { submission_id: 'image-retry', attachments: [image] })).toBe(false) })
    const first = requestGateway.mock.calls.find(call => call[0] === 'prompt.submit')![1]
    expect(first?.attachments).toEqual([{ path: image.path, mime: image.mime }])
    hook.unmount()
    hook = renderHook(() => useSubmitPrompt(deps))
    await act(async () => { expect(await hook.result.current('image retry', { submission_id: 'image-retry', attachments: [image] })).toBe(true) })
    expect(requestGateway.mock.calls.filter(call => call[0] === 'prompt.submit')[1][1]).toEqual(first)
    expect(deps.syncAttachmentsForSubmit).toHaveBeenCalledOnce()
    expect(storedJournal()).toEqual({})
  })


  it('allows presentation and registry metadata replacement on the same authority', async () => {
    const connection = {
      baseUrl: 'http://localhost:1',
      wsUrl: 'ws://localhost:1/ws',
      token: 'secret',
      connectionId: 'local',
      mode: 'local',
      profile: 'default'
    }

    $connection.set(connection as never)
    const request = vi.fn(async () => ({ ok: true }))
    const captured = captureSubmissionDestination(null, request as GatewayRequest)
    $connection.set({ ...connection, registryScoped: true, isVisible: false } as never)
    await expect(captured.requestGateway('prompt.submit', { text: 'hello' })).resolves.toEqual({ ok: true })
    expect(request).toHaveBeenCalledOnce()
  })

  it('rejects actual endpoint, credential, connection and profile changes', async () => {
    const connection = {
      baseUrl: 'http://localhost:1',
      wsUrl: 'ws://localhost:1/ws',
      token: 'secret',
      connectionId: 'local',
      mode: 'local',
      profile: 'default'
    }

    const request = vi.fn(async () => ({}))

    for (const change of [
      { baseUrl: 'http://other' },
      { wsUrl: 'ws://other/ws' },
      { token: 'other' },
      { connectionId: 'other' },
      { profile: 'other' },
      { mode: 'remote' }
    ]) {
      $connection.set(connection as never)
      const captured = captureSubmissionDestination(null, request as GatewayRequest)
      $connection.set({ ...connection, ...change } as never)
      await expect(captured.requestGateway('prompt.submit')).rejects.toThrow('Submission destination changed')
    }

    expect(request).not.toHaveBeenCalled()
  })
  it('reuses a prepared direct submission after ambiguous failure without restaging attachments', async () => {
    const { deps, requestGateway } = setup()
    requestGateway.mockRejectedValueOnce(new Error('connection closed'))
    let hook = renderHook(() => useSubmitPrompt(deps))
    await act(async () => {
      expect(await hook.result.current('retry me', { submission_id: 'explicit-retry' })).toBe(false)
    })
    expect(Object.values(storedJournal())).toMatchObject([{ text: 'retry me' }])
    hook.unmount()
    clearAllButStoredJournal()
    // A same-text send in another profile/session is a different intent; it
    // must neither reuse nor retire the original uncertain admission.
    $activeGatewayProfile.set('bob')
    deps.selectedStoredSessionIdRef.current = 'stored-b'
    deps.activeSessionIdRef.current = 'runtime-b'
    deps.runtimeIdByStoredSessionIdRef.current.set('stored-b', 'runtime-b')
    hook = renderHook(() => useSubmitPrompt(deps))
    await act(async () => {
      expect(await hook.result.current('retry me')).toBe(true)
    })
    expect(requestGateway.mock.calls[1][1]?.submission_id).not.toBe(requestGateway.mock.calls[0][1]?.submission_id)
    hook.unmount()
    $activeGatewayProfile.set('default')
    deps.selectedStoredSessionIdRef.current = 'stored-a'
    deps.activeSessionIdRef.current = 'runtime-a'
    hook = renderHook(() => useSubmitPrompt(deps))
    const { result } = hook
    await act(async () => {
      expect(await result.current('retry me', { submission_id: 'explicit-retry' })).toBe(true)
    })

    const calls = requestGateway.mock.calls.filter(
      call => call[0] === 'prompt.submit' && call[1]?.session_id === 'runtime-a'
    )

    expect(calls).toHaveLength(2)
    expect(calls[1][1]).toEqual(calls[0][1])
    // Text-only sends have nothing to upload, and the retained retry reuses its staged entry.
    expect(deps.syncAttachmentsForSubmit).not.toHaveBeenCalled()
    await act(async () => {
      expect(await result.current('retry me')).toBe(true)
    })
    expect(requestGateway.mock.calls.at(-1)?.[1]?.submission_id).not.toBe(calls[0][1]?.submission_id)
  })

  it.each([false, true])('keeps new-session %s kickoff identity and expansion across journal reload', async slash => {
    const { deps, requestGateway } = setup()
    deps.activeSessionIdRef.current = null
    deps.selectedStoredSessionIdRef.current = null
    $connection.set({ connectionId: 'local', profile: 'default', mode: 'local' } as never)
    deps.createBackendSessionForSend.mockImplementation(async () => {
      deps.activeSessionIdRef.current = 'runtime-a'
      deps.selectedStoredSessionIdRef.current = 'stored-a'
      $sessions.set([{ id: 'stored-a', connection_id: 'local', profile: 'default' }] as never)

      return 'runtime-a' as never
    })
    const accepted = new Map<string, Record<string, unknown>>()
    let loseAck = true
    let expansions = 0
    requestGateway.mockImplementation(async (method, params) => {
      if (method === 'slash.exec') {
        expansions++

        return {
          type: 'skill',
          name: 'private-skill',
          message: `expanded-${expansions}`,
          display: '/private-skill'
        } as never
      }

      if (method !== 'prompt.submit') {
        return {} as never
      }

      const id = String(params?.submission_id)
      const previous = accepted.get(id)

      if (previous) {
        expect(params).toEqual(previous)
      } else {
        accepted.set(id, params!)
      }

      if (loseAck) {
        throw new Error('connection closed')
      }

      return { admission_id: id, status: 'terminal' } as never
    })
    wire.request.mockImplementation((_connection, _profile, method, params) => requestGateway(method, params))

    const mount = () =>
      renderHook(() => {
        const submitPromptText = useSubmitPrompt(deps)

        const runSlash = useSlashCommand({
          ...deps,
          submitPromptText,
          appendSessionTextMessage: vi.fn(),
          branchCurrentSession: async () => true,
          handleSkinCommand: () => '',
          handoffSession: async () => ({ ok: true }),
          openMemoryGraph: vi.fn(),
          openPickedSession: vi.fn(),
          refreshSessions: async () => undefined,
          startFreshSessionDraft: vi.fn()
        })

        return slash ? runSlash : submitPromptText
      })

    const input = slash ? '/private-skill' : 'first prompt'
    let hook = mount()
    await act(async () => {
      expect(await hook.result.current(input, { submission_id: 'new-session-retry' })).toBe(false)
    })
    expect(Object.values(storedJournal())).toMatchObject([{ owner: { connectionId: 'local', profile: 'default' } }])
    hook.unmount()
    clearAllButStoredJournal()
    loseAck = false
    hook = mount()
    await act(async () => {
      expect(await hook.result.current(input, { submission_id: 'new-session-retry' })).toBe(true)
    })
    expect(accepted.size).toBe(1)
    expect(deps.createBackendSessionForSend).toHaveBeenCalledTimes(1)
    // Nothing to upload on either attempt; the retry reuses the journaled entry.
    expect(deps.syncAttachmentsForSubmit).not.toHaveBeenCalled()
    expect(expansions).toBe(slash ? 1 : 0)
  })

  it.each(['missing', 'wrong', '4094', 'lost-legacy'])(
    'requires a matching receipt or one pre-admission legacy refusal: %s',
    async mode => {
      const { deps, requestGateway } = setup()
      const refusal = Object.assign(new Error('durable admission unsupported'), { code: 4094 })
      requestGateway.mockImplementation(async (_method, params) => {
        if (mode === '4094' || mode === 'lost-legacy') {
          if (params?.submission_id) {
            throw refusal
          }

          if (mode === 'lost-legacy') {
            throw new Error('connection closed')
          }

          return { ok: true } as never
        }

        if (mode === 'missing') {
          return { ok: true } as never
        }

        return { admission_id: 'wrong-id', status: 'queued' } as never
      })
      let hook = renderHook(() => useSubmitPrompt(deps))
      await act(async () => {
        expect(await hook.result.current('receipt', { submission_id: `receipt-${mode}` })).toBe(mode === '4094')
      })
      hook.unmount()
      hook = renderHook(() => useSubmitPrompt(deps))

      if (mode !== '4094') {
        await act(async () => {
          expect(await hook.result.current('receipt', { submission_id: `receipt-${mode}` })).toBe(false)
        })
        const attempts = requestGateway.mock.calls.filter(call => call[0] === 'prompt.submit')

        if (mode === 'lost-legacy') { expect(attempts).toHaveLength(2) }
        const identified = attempts.filter(call => call[1]?.submission_id)
        expect(new Set(identified.map(call => call[1]?.submission_id)).size).toBe(1)
        expect(attempts.filter(call => !call[1]?.submission_id)).toHaveLength(mode === 'lost-legacy' ? 1 : 0)
      }
    }
  )

  it.each([true, false])('submits a fresh draft to the owner its create published after activation (owner known: %s)', async ownerKnown => {
    const { deps, requestGateway } = setup()
    deps.activeSessionIdRef.current = null
    deps.selectedStoredSessionIdRef.current = null
    deps.getRuntimeIdForStoredSession = () => 'runtime-new'
    $connection.set({ connectionId: 'local', profile: 'default', mode: 'local' } as never)
    deps.createBackendSessionForSend.mockImplementation(async () => {
      // A newly created profile finishes activating while session.create is in flight.
      $activeGatewayProfile.set('fresh-profile')
      $connection.set({ connectionId: 'local', profile: 'fresh-profile', mode: 'local' } as never)
      deps.activeSessionIdRef.current = 'runtime-new'
      deps.selectedStoredSessionIdRef.current = 'stored-new'

      if (ownerKnown) {
        $sessions.set([{ id: 'stored-new', connection_id: 'local', profile: 'fresh-profile' }] as never)
      }

      return 'runtime-new' as never
    })
    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('first message in the new profile')).toBe(ownerKnown)
    })

    expect(requestGateway.mock.calls.filter(call => call[0] === 'prompt.submit')).toHaveLength(0)
    const routed = wire.request.mock.calls.filter(call => call[2] === 'prompt.submit')

    if (ownerKnown) {
      expect(routed).toHaveLength(1)
      expect(routed[0].slice(0, 2)).toEqual(['local', 'fresh-profile'])
      expect(routed[0][3]).toMatchObject({ session_id: 'runtime-new', text: 'first message in the new profile' })
    } else {
      // Without a published owner the write keeps the entry authority, which has moved.
      expect(routed).toHaveLength(0)
    }
  })

  it('assigns one direct ID before preprocessing and keeps it through busy retries', async () => {
    const { deps, requestGateway } = setup()
    let attempts = 0
    requestGateway.mockImplementation(async (_method, params) => {
      if (++attempts === 1) {
        throw new Error('session busy')
      }

      return { admission_id: params?.submission_id, status: 'started' } as never
    })
    const { result } = renderHook(() => useSubmitPrompt(deps))
    await act(async () => {
      expect(await result.current('hello')).toBe(true)
    })
    const ids = requestGateway.mock.calls.map(call => call[1]?.submission_id)
    expect(ids.length).toBeGreaterThan(1)
    expect(ids[0]).toEqual(expect.any(String))
    expect(new Set(ids).size).toBe(1)
  })

  it.each([
    { id: 'runtime-a' },
    { id: 'tip', _lineage_root_id: 'stored-a' }
  ])('only touches the destination owner for optimistic activity on $id', async identity => {
    const { deps } = setup()
    const owner = { connectionId: 'owner-a', profile: 'work', targetProfile: 'alice' }
    const destination = captureSubmissionDestination('stored-a', deps.requestGateway, { owner })
    const row = makeSessionInfo({
      ...identity,
      connection_id: 'owner-a',
      profile: 'alice',
      last_active: 10,
      preview: 'old'
    })
    const twin = { ...row, connection_id: 'owner-b' }
    const sibling = { ...row, profile: 'work' }
    $sessions.set([twin, sibling, row])
    const { result } = renderHook(() => useSubmitPrompt(deps))
    await act(async () => {
      expect(await result.current('private text', { destination })).toBe(true)
    })
    expect($sessions.get().slice(0, 2)).toEqual([twin, sibling])
    expect($sessions.get()[2].preview).toBe('private text')
    expect($sessions.get()[2].last_active).toBeGreaterThan(10)
  })

  it('pins the exact owner before attachment preprocessing changes connection and profile', async () => {
    const { deps, requestGateway } = setup()
    $sessions.set([{ id: 'stored-a', connection_id: 'owner-a', profile: 'alice' }] as never)
    const gate = deferred<{ sessionId: string; attachments: [] }>()
    deps.syncAttachmentsForSubmit.mockImplementation(() => gate.promise)
    // Something to upload, so preprocessing awaits (a text-only send never waits there).
    const file = { id: 'file-a', kind: 'file' as const, label: 'notes.txt', path: '/work/notes.txt' }
    const { result } = renderHook(() => useSubmitPrompt(deps))
    let pending!: Promise<boolean>
    act(() => {
      pending = result.current('private text', { attachments: [file] as never })
    })
    $sessions.set([{ id: 'stored-a', connection_id: 'owner-b', profile: 'bob' }] as never)
    $activeGatewayProfile.set('bob')
    await act(async () => {
      gate.resolve({ sessionId: 'runtime-a', attachments: [] })
      expect(await pending).toBe(true)
    })
    expect(deps.syncAttachmentsForSubmit).toHaveBeenCalledWith(
      'runtime-a',
      [file],
      expect.objectContaining({
        storedSessionId: 'stored-a',
        requestGateway: expect.any(Function)
      })
    )
    expect(requestGateway).not.toHaveBeenCalled()
    expect(wire.request).toHaveBeenCalledWith(
      'owner-a',
      'alice',
      'prompt.submit',
      expect.objectContaining({ session_id: 'runtime-a', text: 'private text', submission_id: expect.any(String) }),
      expect.any(Number),
      undefined
    )
  })

  it('captures an attachment upload owner before native byte reading yields', async () => {
    const { uploadComposerAttachment } = await import('.')
    const gate = deferred<string>()
    const original = window.hermesDesktop
    window.hermesDesktop = { ...original, readFileDataUrl: vi.fn(() => gate.promise) } as never
    $sessions.set([{ id: 'stored-a', connection_id: 'owner-a', profile: 'alice' }] as never)
    wire.request.mockResolvedValue({ attached: true, ref_text: '@file:staged.txt' })
    const ambient = vi.fn(async () => ({ attached: true, ref_text: '@file:wrong.txt' })) as GatewayRequest
    const captured = captureSubmissionDestination('stored-a', ambient)
    $sessions.set([{ id: 'stored-a', connection_id: 'owner-b', profile: 'bob' }] as never)

    try {
      const pending = uploadComposerAttachment(
        { id: 'file-a', kind: 'file', label: 'private.txt', path: '/private.txt' },
        {
          remote: true,
          sessionId: 'runtime-a',
          storedSessionId: 'stored-a',
          requestGateway: captured.requestGateway
        }
      )

      $sessions.set([{ id: 'stored-a', connection_id: 'owner-b', profile: 'bob' }] as never)
      $activeGatewayProfile.set('bob')
      gate.resolve('data:text/plain;base64,cHJpdmF0ZQ==')
      await pending
      expect(wire.request).toHaveBeenCalledWith(
        'owner-a',
        'alice',
        'file.attach',
        expect.objectContaining({
          session_id: 'runtime-a',
          data_url: 'data:text/plain;base64,cHJpdmF0ZQ=='
        })
      )
      expect(ambient).not.toHaveBeenCalled()
    } finally {
      window.hermesDesktop = original
    }
  })

  it('pins slash fallback and generated kickoff to the entry owner and stored session', async () => {
    const { deps } = setup()
    $sessions.set([{ id: 'stored-a', connection_id: 'owner-a', profile: 'alice' }] as never)
    const gate = deferred<unknown>()
    const requests: Array<[string, string, string]> = []
    wire.request.mockImplementation(async (connection, profile, method) => {
      requests.push([connection, profile, method])

      if (method === 'slash.exec') {
        return gate.promise
      }

      return { type: 'skill', name: 'private-skill', message: 'expanded private skill' }
    })
    deps.requestGateway = vi.fn(async (method: string) => {
      if (method === 'slash.exec') {
        return gate.promise
      }

      return { type: 'skill', name: 'private-skill', message: 'expanded private skill' }
    }) as GatewayRequest
    const submitPromptText = vi.fn(async () => true)

    const { result } = renderHook(() =>
      useSlashCommand({
        ...deps,
        submitPromptText,
        appendSessionTextMessage: vi.fn(),
        branchCurrentSession: async () => true,
        handleSkinCommand: () => '',
        handoffSession: async () => ({ ok: true }),
        openMemoryGraph: vi.fn(),
        openPickedSession: vi.fn(),
        refreshSessions: async () => undefined,
        startFreshSessionDraft: vi.fn()
      })
    )

    let pending!: Promise<boolean>
    await act(async () => {
      pending = result.current('/private-skill')
    })
    deps.activeSessionIdRef.current = 'runtime-b'
    deps.selectedStoredSessionIdRef.current = 'stored-b'
    $sessions.set([{ id: 'stored-a', connection_id: 'owner-b', profile: 'bob' }] as never)
    $activeGatewayProfile.set('bob')
    await act(async () => {
      gate.resolve({ type: 'skill', name: 'private-skill', message: 'expanded private skill' })
      await pending
    })
    // Main's typed-slash metric (0631b2498cb) rides the same pinned destination.
    expect(requests).toEqual([
      ['owner-a', 'alice', 'shared_metrics.slash_command'],
      ['owner-a', 'alice', 'slash.exec']
    ])
    expect(submitPromptText).toHaveBeenCalledWith(
      'expanded private skill',
      expect.objectContaining({
        sessionId: 'runtime-a',
        storedSessionId: 'stored-a',
        submission_id: expect.any(String),
        destination: expect.any(Object)
      })
    )
  })
})

describe('an SSH-owned chat never falls back to the local host', () => {
  beforeEach(() => {
    _resetSessionOwnerHintsForTests()
    $profiles.set([])
    Reflect.deleteProperty(window, 'hermesDesktop')
    // The ambient socket is This device while the chat belongs to another
    // machine: what a swapped-out or re-pointed remote gateway leaves behind.
    $connection.set({ connectionId: 'local', mode: 'local', profile: 'default' } as never)
  })

  afterEach(() => {
    wire.resolveOwner.mockReset()
    $profiles.set([])
    Reflect.deleteProperty(window, 'hermesDesktop')
  })

  it("sends the prompt over the chat's own socket, not the ambient local socket", async () => {
    const { deps, requestGateway } = setup()
    setSessionOwnerHint('stored-a', { connectionId: 'ssh-homelab', mode: 'remote', profile: 'default' })

    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('deploy the branch')).toBe(true)
    })

    const submit = wire.request.mock.calls.find(([, , method]) => method === 'prompt.submit')

    expect(submit?.slice(0, 3)).toEqual(['ssh-homelab', 'default', 'prompt.submit'])
    expect(submit?.[3]).toMatchObject({ session_id: 'runtime-a', text: 'deploy the branch' })
    expect(requestGateway.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
  })

  it('fails the send when the SSH route is down instead of running it locally', async () => {
    const { deps, requestGateway } = setup()
    setSessionOwnerHint('stored-a', { connectionId: 'ssh-homelab', mode: 'remote', profile: 'default' })
    wire.request.mockRejectedValue(new Error('SSH tunnel closed'))

    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('deploy the branch')).toBe(false)
    })

    expect(wire.request.mock.calls.find(([, , method]) => method === 'prompt.submit')?.slice(0, 3)).toEqual([
      'ssh-homelab',
      'default',
      'prompt.submit'
    ])
    expect(requestGateway.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
  })

  it('refuses a stored chat whose owner cannot be resolved rather than riding the ambient backend', async () => {
    const { deps, requestGateway } = setup()
    // A registry with more than one source: the ambient backend is not the only
    // place the session can live, so an unknown owner is not a guess worth making.
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $profiles.set([{ name: 'default' }, { name: 'work' }] as never)

    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('deploy the branch')).toBe(false)
    })

    expect(requestGateway.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
    expect(wire.request).not.toHaveBeenCalled()
  })

  it('keeps the SSH owner proven only by an event on the bound runtime', async () => {
    const { deps, requestGateway } = setup()
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $sessionStates.set({ 'runtime-a': { ...createClientSessionState(), storedSessionId: 'stored-a' } })
    recordRuntimeSessionEventScope({ connectionId: 'ssh-homelab', profile: 'work', session_id: 'runtime-a' })

    try {
      const dispatch = createSessionRpcDispatcher({
        ambientRequest: requestGateway as GatewayRequest,
        runtimeIdByStoredSessionIdRef: deps.runtimeIdByStoredSessionIdRef,
        selectedStoredSessionIdRef: deps.selectedStoredSessionIdRef,
        sessionStateByRuntimeIdRef: { current: new Map() }
      })
      const { result } = renderHook(() => useSubmitPrompt({ ...deps, requestGateway: dispatch }))

      await act(async () => {
        expect(await result.current('follow up')).toBe(true)
      })

      expect(wire.request.mock.calls.find(([, , method]) => method === 'prompt.submit')?.slice(0, 3)).toEqual([
        'ssh-homelab',
        'work',
        'prompt.submit'
      ])
      expect(requestGateway).not.toHaveBeenCalled()
    } finally {
      deleteRuntimeSessionOwner('runtime-a')
    }
  })

  it('probes resolveSessionOwner lazily when synchronous hints miss and routes on hit', async () => {
    const { deps, requestGateway } = setup()
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $profiles.set([{ name: 'default' }, { name: 'work' }] as never)
    wire.resolveOwner.mockResolvedValue({ connectionId: 'ssh-homelab', mode: 'remote', profile: 'work' })

    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('deploy after cold link')).toBe(true)
    })

    expect(wire.resolveOwner).toHaveBeenCalledWith('stored-a')
    expect(wire.request.mock.calls.find(([, , method]) => method === 'prompt.submit')?.slice(0, 3)).toEqual([
      'ssh-homelab',
      'work',
      'prompt.submit'
    ])
    expect(requestGateway.mock.calls.some(([method]) => method === 'prompt.submit')).toBe(false)
  })

  it('adopts a late-probed owner before journaling a stored-session submit', async () => {
    const { deps } = setup()
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $profiles.set([{ name: 'default' }, { name: 'work' }] as never)
    wire.resolveOwner.mockResolvedValue({ connectionId: 'ssh-homelab', mode: 'remote', profile: 'work' })
    wire.request.mockRejectedValue(new Error('connection closed'))

    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      expect(await result.current('late owner send', { submission_id: 'late-owner' })).toBe(false)
    })

    expect(wire.resolveOwner).toHaveBeenCalledWith('stored-a')
    expect(wire.request).toHaveBeenCalledWith(
      'ssh-homelab',
      'work',
      'prompt.submit',
      expect.objectContaining({ session_id: 'runtime-a', submission_id: 'late-owner' }),
      expect.any(Number),
      undefined
    )
    expect(deps.requestGateway).not.toHaveBeenCalled()
    const journal = storedJournal()
    const [key] = Object.keys(journal)
    // The retry journal names the owner the probe proved, not local/default.
    expect(JSON.parse(key)[0]).toBe(JSON.stringify(['ssh-homelab', 'work']))
    expect(Object.values(journal)[0]).toMatchObject({
      owner: { connectionId: 'ssh-homelab', profile: 'work' }
    })
  })

  it('allows session-less RPCs on an unknown owner but still refuses a session-scoped one', async () => {
    const ambientRequest = vi.fn(async () => ({ listening: false })) as GatewayRequest
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $profiles.set([{ name: 'default' }, { name: 'work' }] as never)
    wire.resolveOwner.mockResolvedValue(undefined)

    const destination = captureSubmissionDestination('stored-a', ambientRequest, undefined, { ambient: true })

    await expect(destination.requestGateway('wake.status', {})).resolves.toEqual({ listening: false })
    expect(ambientRequest).toHaveBeenCalledWith('wake.status', {})
    await expect(
      destination.requestGateway('prompt.submit', { session_id: 'runtime-a' })
    ).rejects.toThrow(/owner|unresolved|route/i)
    expect(wire.resolveOwner).toHaveBeenCalledWith('stored-a')
  })

  it('refuses staging if the machine changes while only a profile is being resolved', async () => {
    const { deps, requestGateway } = setup()
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    wire.resolveOwner.mockImplementationOnce(async () => {
      $connection.set({ connectionId: 'homelab', mode: 'remote', profile: 'default' } as never)

      return 'default'
    })
    const { result } = renderHook(() => useSubmitPrompt(deps))

    await act(async () => {
      await result.current('look', {
        attachments: [{ id: 'image', kind: 'image', label: 'a.png', path: '/native/a.png' }]
      })
    })

    expect(deps.syncAttachmentsForSubmit).not.toHaveBeenCalled()
    expect(requestGateway).not.toHaveBeenCalled()
  })

  it('stays fail-closed when a retained submission carries an undefined owner', async () => {
    const ambientRequest = vi.fn(async () => ({ ok: true })) as GatewayRequest
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $profiles.set([{ name: 'default' }, { name: 'work' }] as never)
    wire.resolveOwner.mockResolvedValue(undefined)

    const destination = captureSubmissionDestination(
      'stored-a',
      ambientRequest,
      { owner: undefined },
      { ambient: true }
    )

    await expect(destination.requestGateway('prompt.submit', { session_id: 'runtime-a' })).rejects.toThrow(
      /owner|unresolved|route/i
    )
    expect(wire.resolveOwner).toHaveBeenCalledWith('stored-a')
    expect(ambientRequest).not.toHaveBeenCalled()
  })

  it('journals a runtime-event-only SSH skill kickoff and retries it without re-running the command', async () => {
    const { deps } = setup()
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $sessionStates.set({ 'runtime-a': { ...createClientSessionState(), storedSessionId: 'stored-a' } })
    recordRuntimeSessionEventScope({ connectionId: 'ssh-homelab', profile: 'work', session_id: 'runtime-a' })

    let promptFails = true
    wire.request.mockImplementation(async (_connection, _profile, method, params) => {
      if (method === 'slash.exec') {
        return { type: 'skill', name: 'private-skill', message: 'expanded private skill' }
      }

      if (method === 'prompt.submit' && promptFails) {
        throw new Error('connection closed')
      }

      return { admission_id: params?.submission_id, status: 'started' }
    })

    try {
      const submit = renderHook(() => useSubmitPrompt(deps))
      const slash = renderHook(() =>
        useSlashCommand({
          ...deps,
          appendSessionTextMessage: vi.fn(),
          branchCurrentSession: async () => true,
          handleSkinCommand: () => '',
          handoffSession: async () => ({ ok: true }),
          openMemoryGraph: vi.fn(),
          openPickedSession: vi.fn(),
          refreshSessions: async () => undefined,
          startFreshSessionDraft: vi.fn(),
          submitPromptText: (text: string, options?: SubmitTextOptions) => submit.result.current(text, options)
        })
      )

      await act(async () => {
        expect(await slash.result.current('/private-skill')).toBe(false)
      })

      const journal = storedJournal()
      const [key] = Object.keys(journal)
      const entry = Object.values(journal)[0]

      // The kickoff journals the owner the runtime event proved, not local/default.
      expect(JSON.parse(key)[0]).toBe(JSON.stringify(['ssh-homelab', 'work']))
      expect(entry.owner).toMatchObject({ connectionId: 'ssh-homelab', profile: 'work' })

      promptFails = false
      await act(async () => {
        expect(await slash.result.current('/private-skill', { submission_id: entry.id })).toBe(true)
      })

      // The retry reused the retained expansion: one exec, both prompts on the SSH route,
      // and nothing left behind in the journal.
      expect(wire.request.mock.calls.filter(([, , method]) => method === 'slash.exec')).toHaveLength(1)
      expect(
        wire.request.mock.calls
          .filter(([, , method]) => method === 'prompt.submit')
          .map(call => call.slice(0, 2))
      ).toEqual([
        ['ssh-homelab', 'work'],
        ['ssh-homelab', 'work']
      ])
      expect(storedJournal()).toEqual({})
    } finally {
      deleteRuntimeSessionOwner('runtime-a')
    }
  })

  it('explains a /new refusal when no profile owns the current chat', async () => {
    const { deps } = setup()
    $notifications.set([])
    Object.assign(window, { hermesDesktop: { connections: { list: vi.fn() } } })
    $profiles.set([{ name: 'default' }, { name: 'work' }] as never)
    wire.resolveOwner.mockResolvedValue(undefined)
    const startFreshSessionDraft = vi.fn()

    const { result } = renderHook(() =>
      useSlashCommand({
        ...deps,
        appendSessionTextMessage: vi.fn(),
        branchCurrentSession: async () => true,
        handleSkinCommand: () => '',
        handoffSession: async () => ({ ok: true }),
        openMemoryGraph: vi.fn(),
        openPickedSession: vi.fn(),
        refreshSessions: async () => undefined,
        startFreshSessionDraft,
        submitPromptText: vi.fn(async () => true)
      })
    )

    await act(async () => {
      await expect(result.current('/new')).rejects.toThrow(/owner|unresolved|route/i)
    })

    expect(startFreshSessionDraft).not.toHaveBeenCalled()
    expect($notifications.get()).toEqual([
      expect.objectContaining({ kind: 'error', message: en.desktop.sessionUnavailable })
    ])
  })
})
