// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { sanitizeSavedPreviewMessages } from '@/app/session/hooks/use-saved-chat-preview'
import type { HermesConnection } from '@/global'
import type { ChatMessage } from '@/lib/chat-messages'
import { rescopeConnectionScopedStores } from '@/lib/connection-scoped'
import { $desktopBoot } from '@/store/boot'
import { $launchRestore, recomputeLaunchRestore } from '@/store/launch-restore'
import { $activeGatewayProfile, $showAllProfiles, ALL_PROFILES } from '@/store/profile'
import {
  $remoteLaunchActive,
  _resetRemoteLaunchForTests,
  abortRemoteLaunchOnFailure,
  clearRemoteLaunchForBaseUrl,
  clearRemoteLaunchForConnection,
  clearSavedLaunchCaches,
  installRemoteLaunchBoot,
  recordRemoteLaunchVerified,
  remoteLaunchConnectionDescriptor,
  remoteLaunchMachineKey,
  type RemoteLaunchTarget
} from '@/store/remote-launch'
import {
  $activeSessionId,
  $messages,
  $selectedStoredSessionId,
  $sessions,
  getRememberedSessionId,
  setConnection,
  setGatewayState,
  setMessages,
  setRememberedSessionId,
  setSelectedStoredSessionId,
  setSessions
} from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import {
  _resetSidebarSnapshotForTests,
  isSidebarSnapshotRow,
  markSidebarSnapshotLive,
  saveSidebarSnapshot,
  sidebarSnapshotScopeKey
} from '@/store/sidebar-snapshot'
import { loadTranscriptTail, saveTranscriptTail } from '@/store/transcript-tail-cache'
import type { SessionInfo } from '@/types/hermes'

const TARGET_A: RemoteLaunchTarget = {
  authMode: 'token',
  baseUrl: 'https://box-a.example',
  connectionId: 'conn-a',
  identityFingerprint: 'token:aaaaaaaaaaaaaaaaaaaaaaaaaaaaaaaa',
  profile: 'default',
  remoteKind: 'url'
}

const TARGET_A_OTHER_TOKEN: RemoteLaunchTarget = {
  ...TARGET_A,
  identityFingerprint: 'token:bbbbbbbbbbbbbbbbbbbbbbbbbbbbbbbb'
}

const TARGET_A_WORK: RemoteLaunchTarget = {
  ...TARGET_A,
  profile: 'work'
}

const TARGET_B: RemoteLaunchTarget = {
  authMode: 'token',
  baseUrl: 'https://box-b.example',
  connectionId: 'conn-b',
  identityFingerprint: 'token:cccccccccccccccccccccccccccccccc',
  profile: 'default',
  remoteKind: 'url'
}

const TARGET_SSH: RemoteLaunchTarget = {
  authMode: 'ssh',
  baseUrl: '',
  connectionId: 'conn-ssh',
  identityFingerprint: 'ssh:dddddddddddddddddddddddddddddddd',
  profile: 'default',
  remoteHost: 'alice@mini.local',
  remoteKind: 'ssh',
  sshPort: 2222
}

function makeBoot(overrides: Partial<ReturnType<typeof $desktopBoot.get>> = {}) {
  return {
    error: null,
    fakeMode: false,
    message: '',
    phase: 'renderer.boot.start',
    progress: 10,
    running: true,
    timestamp: Date.now(),
    visible: true,
    ...overrides
  }
}

function makeSession(id: string, profile = 'default'): SessionInfo {
  return {
    id,
    last_active: 1_700_000_000,
    message_count: 2,
    profile,
    started_at: 1_700_000_000,
    title: `Chat ${id}`
  } as SessionInfo
}

function makeConnection(target: RemoteLaunchTarget): HermesConnection {
  return {
    authMode: target.authMode === 'ssh' ? 'token' : target.authMode,
    baseUrl: target.remoteKind === 'ssh' ? 'http://127.0.0.1:49999' : target.baseUrl,
    connectionId: target.connectionId ?? undefined,
    mode: 'remote',
    profile: target.profile,
    remoteHost: target.remoteHost,
    remoteKind: target.remoteKind,
    ...(target.sshPort ? { ssh: { host: 'mini.local', port: target.sshPort, user: 'alice' } } : {}),
    token: 'tok',
    wsUrl: 'ws://127.0.0.1:49999/ws'
  } as unknown as HermesConnection
}

let logoutListeners: Array<(id?: string, baseUrl?: string) => void> = []
let connChangeListeners: Array<(payload: { connectionId?: string; reason?: string }) => void> = []

function installDesktop(
  opts: {
    assumeFreshInstall?: boolean
    localProfile?: null | string
    remoteLaunch?: null | RemoteLaunchTarget
  } = {}
) {
  logoutListeners = []
  connChangeListeners = []
  ;(window as unknown as { hermesDesktop: Record<string, unknown> }).hermesDesktop = {
    assumeFreshInstall: opts.assumeFreshInstall ?? false,
    connections: {
      onChanged: (cb: (payload: { connectionId?: string; reason?: string }) => void) => {
        connChangeListeners.push(cb)

        return () => {
          connChangeListeners = connChangeListeners.filter(fn => fn !== cb)
        }
      }
    },
    localProfile: opts.localProfile ?? null,
    onRemoteLogout: (cb: (id?: string, baseUrl?: string) => void) => {
      logoutListeners.push(cb)

      return () => {
        logoutListeners = logoutListeners.filter(fn => fn !== cb)
      }
    },
    remoteLaunch: opts.remoteLaunch ?? null
  }
}

function seedVerifiedRemote(target: RemoteLaunchTarget, sessionId = 'sess-1') {
  installDesktop({ remoteLaunch: target })
  const conn = makeConnection(target)
  const machine = remoteLaunchMachineKey(target)
  const scope = sidebarSnapshotScopeKey(machine, ALL_PROFILES)
  saveSidebarSnapshot(scope, [makeSession(sessionId, target.profile)])
  rescopeConnectionScopedStores(remoteLaunchConnectionDescriptor(target))
  setRememberedSessionId(sessionId, target.profile)
  saveTranscriptTail(
    sessionId,
    [{ id: 'm1', parts: [{ text: 'Hello from remote', type: 'text' }], role: 'assistant', timestamp: 1 }],
    { connectionId: target.connectionId ?? '', profile: target.profile }
  )
  recordRemoteLaunchVerified(conn, target.profile)
  // Simulate cold relaunch: reset in-memory state back to boot defaults.
  _resetRemoteLaunchForTests()
  _resetSidebarSnapshotForTests()
  setConnection(null)
  setGatewayState('connecting')
  setSessions([])
  setMessages([])
  setSelectedStoredSessionId(null)
  $activeSessionId.set(null)
  $activeGatewayProfile.set('default')
  $showAllProfiles.set(true)
  $shellChoice.set(null)
  $desktopBoot.set(makeBoot())
  rescopeConnectionScopedStores(undefined)
}

beforeEach(() => {
  window.localStorage.clear()
  window.history.replaceState(null, '', '/#/')
  _resetRemoteLaunchForTests()
  _resetSidebarSnapshotForTests()
  setConnection(null)
  setGatewayState('connecting')
  setSessions([])
  setMessages([])
  setSelectedStoredSessionId(null)
  $activeSessionId.set(null)
  $activeGatewayProfile.set('default')
  $showAllProfiles.set(true)
  $shellChoice.set(null)
  $desktopBoot.set(makeBoot())
  rescopeConnectionScopedStores(undefined)
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

afterEach(() => {
  _resetRemoteLaunchForTests()
  _resetSidebarSnapshotForTests()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('remote-launch scoped 0-RTT boot', () => {
  it('stays off on first start (no prior verified connection)', () => {
    installDesktop({ remoteLaunch: TARGET_A })
    const scope = sidebarSnapshotScopeKey(remoteLaunchMachineKey(TARGET_A), ALL_PROFILES)
    saveSidebarSnapshot(scope, [makeSession('sess-1')])

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
  })

  it('hydrates saved rows and rescopes storage on an exact returning (machine, identity, agent)', () => {
    seedVerifiedRemote(TARGET_A, 'sess-remote-1')
    installDesktop({ remoteLaunch: TARGET_A })

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    expect($remoteLaunchActive.get()).toBe(true)
    expect($sessions.get().map(s => s.id)).toEqual(['sess-remote-1'])
    expect($sessions.get().every(isSidebarSnapshotRow)).toBe(true)
    expect(getRememberedSessionId('default')).toBe('sess-remote-1')
    recomputeLaunchRestore()
    expect($launchRestore.get()).toBe('pending')
  })

  it('matches registry SSH across rotating loopback tunnel ports', () => {
    seedVerifiedRemote(TARGET_SSH, 'sess-ssh-1')
    installDesktop({ remoteLaunch: TARGET_SSH })

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    expect($sessions.get().map(s => s.id)).toEqual(['sess-ssh-1'])
  })

  it('refuses saved data and wipes caches when the identity/token changes on the same machine', () => {
    seedVerifiedRemote(TARGET_A, 'sess-secret-a')
    installDesktop({ remoteLaunch: TARGET_A_OTHER_TOKEN })

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
    expect(loadTranscriptTail('sess-secret-a', { connectionId: 'conn-a', profile: 'default' })).toBeNull()
  })

  it('refuses saved data when a different agent profile is targeted on the same machine', () => {
    seedVerifiedRemote(TARGET_A, 'sess-default')
    installDesktop({ remoteLaunch: TARGET_A_WORK })

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
  })

  it('drops stale sidebar snapshot when returning to remote A with a new token after visiting remote B (A -> B -> A2)', () => {
    seedVerifiedRemote(TARGET_A, 'sess-secret-a1')
    installDesktop({ remoteLaunch: TARGET_B })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    _resetRemoteLaunchForTests()
    setSessions([])
    rescopeConnectionScopedStores(null)

    // Return to remote A with a rotated token: A's old sidebar snapshot must be removed.
    installDesktop({ remoteLaunch: TARGET_A_OTHER_TOKEN })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    expect($remoteLaunchActive.get()).toBe(false)
    const remainingKeys = Array.from({ length: window.localStorage.length }, (_, i) => window.localStorage.key(i) ?? '')
    expect(remainingKeys.some(k => k.includes('conn-a'))).toBe(false)
  })

  it('hydrates a verified named remote profile in classic mode when $activeGatewayProfile starts at default', () => {
    seedVerifiedRemote(TARGET_A_WORK, 'sess-work-1')
    saveSidebarSnapshot(sidebarSnapshotScopeKey(remoteLaunchMachineKey(TARGET_A_WORK), 'work'), [makeSession('sess-work-1', 'work')])
    $shellChoice.set(false)
    $activeGatewayProfile.set('default')
    $showAllProfiles.set(false)
    installDesktop({ remoteLaunch: TARGET_A_WORK })

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    expect($remoteLaunchActive.get()).toBe(true)
    expect($activeGatewayProfile.get()).toBe('work')
    expect($sessions.get().map(s => s.id)).toContain('sess-work-1')
  })

  it('refuses saved data and clears transcript tails when another machine is chosen', () => {
    const bareRemoteA: RemoteLaunchTarget = { ...TARGET_A, connectionId: null }
    const bareRemoteB: RemoteLaunchTarget = { ...TARGET_B, connectionId: null }
    seedVerifiedRemote(bareRemoteA, 'shared-id')
    installDesktop({ remoteLaunch: bareRemoteB })

    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
    // Prevents bare connectionId:'' transcript tails from leaking across machines.
    expect(loadTranscriptTail('shared-id', { connectionId: '', profile: 'default' })).toBeNull()
  })

  it('stays off when credentials are missing (remoteLaunch: null) or under --fresh-install or secondary window', () => {
    seedVerifiedRemote(TARGET_A)
    installDesktop({ remoteLaunch: null })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)

    seedVerifiedRemote(TARGET_A)
    installDesktop({ assumeFreshInstall: true, remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)

    seedVerifiedRemote(TARGET_A)
    window.history.replaceState(null, '', '/?peer=1#/')
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
  })

  it('drops provisional snapshot rows and preview immediately on first boot retry or terminal boot error', () => {
    seedVerifiedRemote(TARGET_A, 'sess-1')
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    setSelectedStoredSessionId('sess-1')
    setMessages([{ id: 'm1', parts: [{ text: 'cached', type: 'text' }], role: 'assistant', timestamp: 1 }])

    // Unreachable remote enters retry on attempt 1: never keep a list that looks live.
    $desktopBoot.set(makeBoot({ phase: 'renderer.boot.retry', progress: 20 }))
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
    expect($messages.get()).toHaveLength(0)
    expect($selectedStoredSessionId.get()).toBeNull()

    // Terminal failure (e.g. 401/403 or exhausted retries) also clears the verified record.
    $desktopBoot.set(makeBoot({ error: 'Unauthorized', phase: 'renderer.boot.error', progress: 20, running: false }))
    _resetRemoteLaunchForTests()
    _resetSidebarSnapshotForTests()
    saveSidebarSnapshot(sidebarSnapshotScopeKey(remoteLaunchMachineKey(TARGET_A), ALL_PROFILES), [
      makeSession('sess-1')
    ])
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
  })

  it('aborts and clears verified record when boot completes without opening a socket (parked Cloud primary)', () => {
    seedVerifiedRemote(TARGET_A, 'sess-1')
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)

    $desktopBoot.set(makeBoot({ phase: 'renderer.ready', progress: 100, running: false }))
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
  })

  it('clears saved caches on remote sign-out and on removed registry connection', () => {
    seedVerifiedRemote(TARGET_A, 'sess-1')
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)

    logoutListeners.forEach(fn => fn())
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)
    expect(loadTranscriptTail('sess-1', { connectionId: 'conn-a', profile: 'default' })).toBeNull()

    // Removed registry connection clears that machine's verified entry and snapshot.
    seedVerifiedRemote(TARGET_A, 'sess-1')
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    connChangeListeners.forEach(fn => fn({ connectionId: 'conn-a', reason: 'removed' }))
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toHaveLength(0)

    _resetRemoteLaunchForTests()
    _resetSidebarSnapshotForTests()
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
  })

  it('records verification on first live remote connect and leaves live rows alone on later failures', () => {
    installDesktop({ remoteLaunch: TARGET_A })
    const scope = sidebarSnapshotScopeKey(remoteLaunchMachineKey(TARGET_A), ALL_PROFILES)
    saveSidebarSnapshot(scope, [makeSession('sess-live')])
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)

    setConnection(makeConnection(TARGET_A))
    setSessions([makeSession('sess-live')])
    markSidebarSnapshotLive(scope, [makeSession('sess-live')])
    setGatewayState('open')
    $desktopBoot.set(makeBoot({ phase: 'renderer.ready', progress: 100, running: false }))

    // Relaunch should now open directly from saved state.
    _resetRemoteLaunchForTests()
    _resetSidebarSnapshotForTests()
    setConnection(null)
    setGatewayState('connecting')
    setSessions([])
    $desktopBoot.set(makeBoot())
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)

    // After going live, abortRemoteLaunchOnFailure does not drop live rows.
    setSessions([makeSession('sess-live')])
    setGatewayState('open')
    abortRemoteLaunchOnFailure({ clearVerified: false })
    expect($sessions.get().map(s => s.id)).toEqual(['sess-live'])
  })

  it('clearSavedLaunchCaches and clearRemoteLaunchForConnection handle empty/missing state safely', () => {
    const spy = vi.spyOn(console, 'error').mockImplementation(() => {})
    clearSavedLaunchCaches()
    clearRemoteLaunchForConnection('')
    clearRemoteLaunchForConnection('does-not-exist')
    expect(spy).not.toHaveBeenCalled()
    spy.mockRestore()
  })
})

describe('sanitizeSavedPreviewMessages', () => {
  it('strips pending flags and unresolved approval, question, or password prompts while keeping answered ones', () => {
    const input: ChatMessage[] = [
      { id: 'u1', parts: [{ text: 'Hi', type: 'text' }], role: 'user', timestamp: 1 },
      {
        id: 'a-clarify-open',
        parts: [{ args: { question: 'Proceed?' }, toolCallId: 'c1', toolName: 'clarify', type: 'tool-call' }],
        pending: true,
        role: 'assistant',
        timestamp: 2
      },
      {
        id: 'a-approval-open',
        parts: [
          { text: 'Please approve', type: 'text' },
          { args: { cmd: 'rm -rf' }, toolCallId: 'c2', toolName: 'request_approval', type: 'tool-call' },
          { args: {}, toolCallId: 'c3', toolName: 'sudo_password', type: 'tool-call' },
          { args: {}, toolCallId: 'c4', toolName: 'secret_prompt', type: 'tool-call' }
        ],
        pending: true,
        role: 'assistant',
        timestamp: 3
      },
      {
        id: 'a-clarify-done',
        parts: [
          { text: 'Done', type: 'text' },
          { args: { question: 'Name?' }, result: 'Alice', toolCallId: 'c5', toolName: 'clarify', type: 'tool-call' }
        ],
        pending: false,
        role: 'assistant',
        timestamp: 4
      }
    ]

    const out = sanitizeSavedPreviewMessages(input)
    expect(out.map(m => m.id)).toEqual(['u1', 'a-approval-open', 'a-clarify-done'])
    expect(out.every(m => !m.pending)).toBe(true)
    expect(out[1]?.parts).toEqual([{ text: 'Please approve', type: 'text' }])
    expect(out[2]?.parts).toHaveLength(2)
  })

  it('invalidates verified record, tails, last-owner, and blocks re-verify on updated connection event (#2)', () => {
    seedVerifiedRemote(TARGET_SSH, 'sess-ssh-1')
    installDesktop({ remoteLaunch: TARGET_SSH })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)

    connChangeListeners.forEach(fn => fn({ connectionId: 'conn-ssh', reason: 'updated' }))
    expect($remoteLaunchActive.get()).toBe(false)
    expect(loadTranscriptTail('sess-ssh-1', { connectionId: 'conn-ssh', profile: 'default' })).toBeNull()
    expect(window.localStorage.getItem('hermes-desktop-last-launch-owner-v1')).toBeNull()

    // Re-verifying with the stale preload fingerprint in the same window must be ignored.
    recordRemoteLaunchVerified(makeConnection(TARGET_SSH), 'default')
    expect(window.localStorage.getItem('hermes-desktop-remote-verified-v1')).toBeNull()

    // Label-only 'saved' event preserves verified state.
    _resetRemoteLaunchForTests()
    seedVerifiedRemote(TARGET_SSH, 'sess-ssh-2')
    installDesktop({ remoteLaunch: TARGET_SSH })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    connChangeListeners.forEach(fn => fn({ connectionId: 'conn-ssh', reason: 'saved' }))
    expect($remoteLaunchActive.get()).toBe(true)
  })

  it('keeps other gateways intact when signing out of one gateway with baseUrl (#5)', () => {
    seedVerifiedRemote(TARGET_A, 'sess-a')
    seedVerifiedRemote(TARGET_B, 'sess-b')
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)

    logoutListeners.forEach(fn => fn('login-b', TARGET_B.baseUrl))
    expect($remoteLaunchActive.get()).toBe(true)
    expect(loadTranscriptTail('sess-a', { connectionId: 'conn-a', profile: 'default' })).not.toBeNull()
    expect(loadTranscriptTail('sess-b', { connectionId: 'conn-b', profile: 'default' })).toBeNull()

    // Relaunching A still hydrates; relaunching B does not.
    _resetRemoteLaunchForTests()
    _resetSidebarSnapshotForTests()
    setSessions([])
    installDesktop({ remoteLaunch: TARGET_A })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
    _resetRemoteLaunchForTests()
    _resetSidebarSnapshotForTests()
    setSessions([])
    installDesktop({ remoteLaunch: TARGET_B })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
  })

  it('keeps unrelated gateway B intact when gateway A identity changes (#5)', () => {
    seedVerifiedRemote(TARGET_B, 'sess-b')
    seedVerifiedRemote(TARGET_A, 'sess-a')
    installDesktop({ remoteLaunch: TARGET_A_OTHER_TOKEN })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    expect(loadTranscriptTail('sess-b', { connectionId: 'conn-b', profile: 'default' })).not.toBeNull()
    _resetRemoteLaunchForTests()
    _resetSidebarSnapshotForTests()
    setSessions([])
    installDesktop({ remoteLaunch: TARGET_B })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(true)
  })

  it('retires stale local marker after first targetless remote launch so later previews survive (#7 m1)', () => {
    installDesktop({ localProfile: 'default', remoteLaunch: null })
    expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)

    const survived: boolean[] = []
    const scope = { connectionId: 'conn-targetless', profile: 'default' }
    for (let i = 0; i < 3; i += 1) {
      _resetRemoteLaunchForTests()
      saveTranscriptTail('sess-t', [{ id: `m-${i}`, parts: [{ text: 'hi', type: 'text' }], role: 'assistant', timestamp: i }], scope)
      installDesktop({ localProfile: null, remoteLaunch: null })
      expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
      survived.push(loadTranscriptTail('sess-t', scope) !== null)
    }

    expect(survived).toEqual([false, true, true])
  })

  it('does not delete saved sidebar snapshots or tails across repeated null-target Cloud renewals (#4)', () => {
    const scope = { connectionId: 'cloud-portal', profile: 'default' }
    const snapKey = sidebarSnapshotScopeKey('registry:cloud-portal:https%3A%2F%2Fcloud.example', ALL_PROFILES)
    saveSidebarSnapshot(snapKey, [makeSession('sess-c1')])
    saveTranscriptTail('sess-c1', [{ id: 'm1', parts: [{ text: 'hi', type: 'text' }], role: 'assistant', timestamp: 1 }], scope)

    for (let i = 0; i < 2; i += 1) {
      _resetRemoteLaunchForTests()
      installDesktop({ localProfile: null, remoteLaunch: null })
      expect(installRemoteLaunchBoot($desktopBoot)).toBe(false)
    }

    expect(window.localStorage.getItem(snapKey)).not.toBeNull()
    expect(loadTranscriptTail('sess-c1', scope)).not.toBeNull()
  })

  it('clears all saved snapshots and transcript tails on sign-out when the connection cannot be identified (webapp connectionId local, no target)', () => {
    installDesktop({ localProfile: null, remoteLaunch: null })
    const url = 'https://app.example'
    const localScope = { connectionId: 'local', profile: 'default' }
    const otherScope = { connectionId: 'conn-b', profile: 'default' }
    const snapNoSlash = sidebarSnapshotScopeKey(`remote:${encodeURIComponent(url)}`, ALL_PROFILES)
    const snapSlash = sidebarSnapshotScopeKey(`remote:${encodeURIComponent(`${url}/`)}`, ALL_PROFILES)
    const snapLocal = sidebarSnapshotScopeKey('local', ALL_PROFILES)
    saveSidebarSnapshot(snapNoSlash, [makeSession('s1')])
    saveSidebarSnapshot(snapSlash, [makeSession('s1')])
    saveSidebarSnapshot(snapLocal, [makeSession('s1')])
    saveTranscriptTail('s1', [{ id: 'm1', parts: [{ text: 'old-secret', type: 'text' }], role: 'assistant', timestamp: 1 }], localScope)
    saveTranscriptTail('s2', [{ id: 'm2', parts: [{ text: 'other', type: 'text' }], role: 'assistant', timestamp: 1 }], otherScope)

    clearRemoteLaunchForBaseUrl(`${url}/`)

    expect(window.localStorage.getItem(snapNoSlash)).toBeNull()
    expect(window.localStorage.getItem(snapSlash)).toBeNull()
    expect(window.localStorage.getItem(snapLocal)).toBeNull()
    expect(loadTranscriptTail('s1', localScope)).toBeNull()
    expect(loadTranscriptTail('s2', otherScope)).toBeNull()
  })

  it('still clears only the matching connection when baseUrl resolves to a known connection id (even with trailing slash)', () => {
    seedVerifiedRemote(TARGET_A, 'sess-a')
    seedVerifiedRemote(TARGET_B, 'sess-b')
    installDesktop({ remoteLaunch: TARGET_A })
    const slashSnapB = sidebarSnapshotScopeKey(`registry:conn-b:${encodeURIComponent(`${TARGET_B.baseUrl}/`)}`, ALL_PROFILES)
    saveSidebarSnapshot(slashSnapB, [makeSession('sess-b-slash')])

    clearRemoteLaunchForBaseUrl(`${TARGET_B.baseUrl}/`)

    expect(window.localStorage.getItem(slashSnapB)).toBeNull()
    expect(loadTranscriptTail('sess-b', { connectionId: 'conn-b', profile: 'default' })).toBeNull()
    expect(loadTranscriptTail('sess-a', { connectionId: 'conn-a', profile: 'default' })).not.toBeNull()
  })
})
