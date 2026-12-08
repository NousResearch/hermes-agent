// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import * as sessionApi from '@/api/sessions'
import { $activeSessionId, $selectedStoredSessionId, $sessions } from '@/store/session'
import * as sessionStates from '@/store/session-states'

import { renameSessionPreferringRpc } from './session-actions-menu'

const { $sessionStates, $sessionTiles } = sessionStates

// The branched-session rename bug: a freshly branched session lives only in the
// gateway's runtime _sessions map (no state.db row yet), so REST PATCH
// /api/sessions/{id} 404s with "Session not found". renameSessionPreferringRpc
// must route the ACTIVE row through the session.title RPC (runtime id), which
// persists the row on demand, and otherwise fall back to REST.

// Hoisted so the vi.mock factories below (which vitest lifts to the top of the
// module) can reference these before the module body runs. This matters because
// projects.ts subscribes to $gateway at import and nanostores fires the
// subscriber synchronously — that reaches the @/store/gateway mock's
// activeGateway() during the transitive import on line 4, before a plain
// module-level const would be initialized (temporal dead zone).
const { renameSession, request, activeGateway } = vi.hoisted(() => ({
  renameSession: vi.fn(async () => ({ ok: true, title: 'rest-title' })),
  request: vi.fn(async () => ({ title: 'rpc-title' }) as never),
  activeGateway: vi.fn<() => { request: unknown } | null>(() => ({ request: undefined }))
}))

// Wire activeGateway's default return to the shared request mock now that it exists.
activeGateway.mockReturnValue({ request })

vi.mock('@/hermes', () => ({
  renameSession: (...args: unknown[]) => renameSession(...(args as [])),
  // profile.ts calls this at import (its $activeGatewayProfile subscribe fires
  // immediately), pulled in transitively via session-states.
  setApiRequestProfile: () => {},
  HermesGateway: class {}
}))

vi.mock('@/store/gateway', () => ({
  // projects.ts subscribes to $gateway at module load (its repo-scan sync fires
  // immediately), pulled in transitively via the session store. Provide a real
  // atom plus the hoisted activeGateway so the synchronous subscriber doesn't
  // throw on an incomplete mock or hit an uninitialized reference.
  $gateway: atom(null),
  activeGateway: () => activeGateway()
}))

const RUNTIME_ID = 'rt-runtime-1'
const STORED_ID = 'stored-branch-1'

afterEach(() => {
  renameSession.mockClear()
  request.mockClear()
  activeGateway.mockReset()
  activeGateway.mockReturnValue({ request })
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $sessionTiles.set([])
  $sessionStates.set({})
  $sessions.set([])
  $apiRequestScope.set({ connectionId: null, profile: null })
})

describe('renameSessionPreferringRpc', () => {
  it('renames the active branched session via the session.title RPC, not REST', async () => {
    $selectedStoredSessionId.set(STORED_ID)
    $activeSessionId.set(RUNTIME_ID)

    const result = await renameSessionPreferringRpc(STORED_ID, 'My branch')

    expect(request).toHaveBeenCalledWith('session.title', { session_id: RUNTIME_ID, title: 'My branch' })
    expect(renameSession).not.toHaveBeenCalled()
    expect(result.title).toBe('rpc-title')
  })

  it('resolves the owning profile from $sessions when profile argument is omitted', async () => {
    $selectedStoredSessionId.set('some-other-active-session')
    $sessions.set([{ id: STORED_ID, profile: 'personal', title: 'Own Google Docs document' } as never])

    await renameSessionPreferringRpc(STORED_ID, 'Prep Butler')

    expect(renameSession).toHaveBeenCalledWith(STORED_ID, 'Prep Butler', 'personal')
  })

  it('falls back to REST when the RPC fails (e.g. socket mid-reconnect)', async () => {
    // The active row's profile IS the ambient profile: this window is showing `work`.
    $apiRequestScope.set({ connectionId: null, profile: 'work' })
    $selectedStoredSessionId.set(STORED_ID)
    $activeSessionId.set(RUNTIME_ID)
    request.mockRejectedValueOnce(new Error('not connected'))

    const result = await renameSessionPreferringRpc(STORED_ID, 'My branch', 'work')

    expect(request).toHaveBeenCalledOnce()
    expect(renameSession).toHaveBeenCalledWith(STORED_ID, 'My branch', 'work')
    expect(result.title).toBe('rest-title')
  })

  it('uses REST for a non-active row (background/persisted session)', async () => {
    $selectedStoredSessionId.set('some-other-active-session')
    $activeSessionId.set(RUNTIME_ID)

    await renameSessionPreferringRpc(STORED_ID, 'My branch', 'work')

    expect(request).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith(STORED_ID, 'My branch', 'work')
  })

  it('renames a branched-draft TILE via RPC even when it is not the selected row (#70317)', async () => {
    // Branch opens as its own tab: NOT the selected primary row, and no DB row
    // yet — but the tile carries the bound runtime id. REST would 404 here.
    $selectedStoredSessionId.set('some-other-active-session')
    $activeSessionId.set('rt-other')
    $sessionTiles.set([{ storedSessionId: STORED_ID, runtimeId: RUNTIME_ID }])

    const result = await renameSessionPreferringRpc(STORED_ID, 'My branch')

    expect(request).toHaveBeenCalledWith('session.title', { session_id: RUNTIME_ID, title: 'My branch' })
    expect(renameSession).not.toHaveBeenCalled()
    expect(result.title).toBe('rpc-title')
  })

  it('resolves the runtime id from $sessionStates when no tile holds it (#70317)', async () => {
    $selectedStoredSessionId.set('some-other-active-session')
    $activeSessionId.set('rt-other')
    $sessionStates.set({
      [RUNTIME_ID]: { storedSessionId: STORED_ID } as never
    })

    await renameSessionPreferringRpc(STORED_ID, 'My branch')

    expect(request).toHaveBeenCalledWith('session.title', { session_id: RUNTIME_ID, title: 'My branch' })
    expect(renameSession).not.toHaveBeenCalled()
  })

  it('still uses REST when no surface holds a runtime id (persisted, not open)', async () => {
    // Nothing selected, no tile, no live state → genuinely a persisted-only
    // row; REST is correct (and resolves, because it has a DB row).
    $selectedStoredSessionId.set('some-other-active-session')

    await renameSessionPreferringRpc(STORED_ID, 'My branch', 'work')

    expect(request).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith(STORED_ID, 'My branch', 'work')
  })

  it('uses REST when clearing the title (RPC rejects empty titles)', async () => {
    $selectedStoredSessionId.set(STORED_ID)
    $activeSessionId.set(RUNTIME_ID)

    await renameSessionPreferringRpc(STORED_ID, '')

    expect(request).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith(STORED_ID, '', undefined)
  })

  it('uses REST when no gateway is connected', async () => {
    $selectedStoredSessionId.set(STORED_ID)
    $activeSessionId.set(RUNTIME_ID)
    activeGateway.mockReturnValue(null)

    await renameSessionPreferringRpc(STORED_ID, 'My branch')

    expect(request).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith(STORED_ID, 'My branch', undefined)
  })
})

it('renames an uncached remote result on its exact owner instead of the active gateway', async () => {
  const mutate = vi.spyOn(sessionApi, 'mutateSessionHttp').mockResolvedValue({ title: 'Remote name' })

  try {
    const owner = { connectionId: 'remote-b', profile: 'research' }
    await renameSessionPreferringRpc('remote-only', 'Remote name', 'research', owner)
    expect(mutate).toHaveBeenCalledWith('remote-only', 'PATCH', { title: 'Remote name' }, owner)
    expect(request).not.toHaveBeenCalled()
  } finally {
    mutate.mockRestore()
  }
})

it('preserves connection_id from a cached remote-only session row when ownerRoute is omitted', async () => {
  const mutate = vi.spyOn(sessionApi, 'mutateSessionHttp').mockResolvedValue({ title: 'Renamed remote' })
  $selectedStoredSessionId.set('local-active-chat')
  $sessions.set([
    { connection_id: 'remote-b', id: 'remote-only-1', profile: 'agent-a', title: 'Old remote title' } as never
  ])

  try {
    await renameSessionPreferringRpc('remote-only-1', 'Renamed remote')
    expect(mutate).toHaveBeenCalledWith(
      'remote-only-1',
      'PATCH',
      { title: 'Renamed remote' },
      {
        connectionId: 'remote-b',
        profile: 'agent-a'
      }
    )
    expect(renameSession).not.toHaveBeenCalled()
  } finally {
    mutate.mockRestore()
  }
})

it('does not combine a cached remote connection from another profile with an explicitly requested profile', async () => {
  const mutate = vi.spyOn(sessionApi, 'mutateSessionHttp').mockResolvedValue({ title: 'Renamed work' })
  $selectedStoredSessionId.set('local-active-chat')
  $sessions.set([{ connection_id: 'remote-b', id: 'shared-id', profile: 'agent-a', title: 'Remote copy' } as never])

  try {
    await renameSessionPreferringRpc('shared-id', 'Renamed work', 'work')
    expect(mutate).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith('shared-id', 'Renamed work', 'work')
  } finally {
    mutate.mockRestore()
  }
})

it('renames an untagged non-ambient-profile FTS hit by ITS profile, never by the ambient profile', async () => {
  // The window is on `default`, and a default-profile chat that happens to share the stored id is
  // open in a tile. An older FTS-only hit served by `research` arrives untagged (no registry id):
  // treating it as the ambient owner resolved that default runtime and retitled the wrong chat.
  const mutate = vi.spyOn(sessionApi, 'mutateSessionHttp').mockResolvedValue({ title: 'Research name' })
  const owned = vi.spyOn(sessionStates, 'requestForOwnedSession').mockResolvedValue({ title: 'wrong runtime' } as never)
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  $sessionTiles.set([
    {
      storedSessionId: 'twin-id',
      runtimeId: 'regular-profile-runtime',
      ownerRoute: { connectionId: 'local', profile: 'default' }
    }
  ])

  try {
    await renameSessionPreferringRpc('twin-id', 'Research name', 'research')

    // No runtime of the active profile was touched; the write names the hit's own profile.
    expect(owned).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith('twin-id', 'Research name', 'research')
  } finally {
    owned.mockRestore()
    mutate.mockRestore()
  }
})

it('does not match an unrouted local tile when renaming an untagged non-ambient-profile hit', async () => {
  const mutate = vi.spyOn(sessionApi, 'mutateSessionHttp').mockResolvedValue({ title: 'Research name' })
  const owned = vi.spyOn(sessionStates, 'requestForOwnedSession').mockResolvedValue({ title: 'wrong runtime' } as never)
  $apiRequestScope.set({ connectionId: null, profile: 'default' })
  $sessionTiles.set([
    {
      storedSessionId: 'twin-id',
      runtimeId: 'unrouted-default-runtime'
    }
  ])

  try {
    await renameSessionPreferringRpc('twin-id', 'Research name', 'research')

    expect(owned).not.toHaveBeenCalled()
    expect(renameSession).toHaveBeenCalledWith('twin-id', 'Research name', 'research')
  } finally {
    owned.mockRestore()
    mutate.mockRestore()
  }
})
