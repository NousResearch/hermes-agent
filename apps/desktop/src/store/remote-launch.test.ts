// @vitest-environment jsdom
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $activeGatewayProfile } from './profile'
import {
  $remoteLaunchActive,
  $remoteLaunchPicture,
  _resetRemoteLaunchForTests,
  clearRemoteLaunchPicture,
  flushRemoteLaunchPicture,
  installRemoteLaunchBoot,
  onRemoteLaunchLiveSessions,
  type RemoteLaunchTarget
} from './remote-launch'
import {
  $connection,
  $gatewayState,
  $messages,
  $selectedStoredSessionId,
  $sessionResumeRequest,
  $sessions,
  _resetSessionOwnerHintsForTests,
  requestSessionResume,
  setMessages,
  setSelectedStoredSessionId,
  setSessionOwnerHint,
  setSessions
} from './session'
import { isSidebarSnapshotRow } from './sidebar-snapshot'

const KEY = 'hermes-desktop-remote-launch-picture-v1'

const mkTarget = (overrides: Partial<RemoteLaunchTarget> = {}): RemoteLaunchTarget => ({
  authMode: 'token',
  baseUrl: 'https://r.example',
  connectionId: 'conn-a',
  identityFingerprint: 'token:aaa',
  profile: 'default',
  remoteKind: 'url',
  ...overrides
})

function setupDesktop(
  target: RemoteLaunchTarget | null,
  opts: { fresh?: boolean; search?: string; browser?: boolean } = {}
) {
  const listeners: Record<string, Array<(detail?: unknown) => void>> = { logout: [], changed: [], applied: [] }
  const reg = (name: string) => (fn: (detail?: unknown) => void) => {
    listeners[name].push(fn)
    return () => {}
  }
  window.history.replaceState(null, '', opts.search ? `/${opts.search}` : '/')
  if (opts.browser) {
    document.documentElement.dataset.hermesDesktopHost = 'browser'
  } else {
    delete document.documentElement.dataset.hermesDesktopHost
  }
  ;(window as unknown as Record<string, unknown>).hermesDesktop = {
    assumeFreshInstall: Boolean(opts.fresh),
    connections: { onChanged: reg('changed') },
    launchId: 'l1',
    localProfile: null,
    onConnectionApplied: reg('applied'),
    onRemoteLogout: reg('logout'),
    remoteLaunch: target
  }
  return listeners
}

function saveLive(
  target: RemoteLaunchTarget,
  sessions: Array<Record<string, unknown>>,
  selected: string | null,
  messages: Array<Record<string, unknown>>
) {
  $connection.set({
    baseUrl: target.baseUrl,
    connectionId: target.connectionId ?? undefined,
    mode: 'remote',
    remoteHost: target.remoteHost,
    ssh: target.sshPort ? { port: target.sshPort } : undefined
  } as never)
  $activeGatewayProfile.set(target.profile)
  $gatewayState.set('open')
  setSessions(sessions as never)
  setSelectedStoredSessionId(selected)
  setMessages(messages as never)
  onRemoteLaunchLiveSessions()
  flushRemoteLaunchPicture()
}

describe('remote-launch single picture', () => {
  beforeEach(() => {
    vi.useFakeTimers()
    localStorage.clear()
    _resetRemoteLaunchForTests()
    $connection.set(null)
    $gatewayState.set('idle')
    $activeGatewayProfile.set('default')
    setSessions([])
    setMessages([])
    setSelectedStoredSessionId(null)
  })

  afterEach(() => {
    _resetRemoteLaunchForTests()
    delete (window as unknown as Record<string, unknown>).hermesDesktop
    delete document.documentElement.dataset.hermesDesktopHost
    vi.useRealTimers()
  })

  it('writes one picture excluding other connections/profiles (IdfG0) and sanitizing pending/interactive messages', () => {
    const target = mkTarget()
    setupDesktop(target)
    const boot = atom({ error: null as null | string, phase: 'init' })
    expect(installRemoteLaunchBoot(boot)).toBe(false)

    saveLive(
      target,
      [
        { id: 's1', title: 'mine', connection_id: 'conn-a', profile: 'default' },
        { id: 's2', title: 'other-conn', connection_id: 'conn-b', profile: 'default' },
        { id: 's3', title: 'other-prof', connection_id: 'conn-a', profile: 'work' }
      ],
      's1',
      [
        { id: 'm1', role: 'user', parts: [{ type: 'text', text: 'hi' }], pending: true },
        { id: 'm2', role: 'assistant', parts: [{ type: 'tool-call', toolName: 'ask_user_question', args: {} }] },
        { id: 'm3', role: 'assistant', parts: [{ type: 'text', text: 'hello' }], pending: true }
      ]
    )

    const keys = Array.from({ length: localStorage.length }, (_, i) => localStorage.key(i))
    expect(keys.filter(key => key?.includes('remote-launch'))).toEqual([KEY])
    const saved = JSON.parse(localStorage.getItem(KEY)!)
    expect(saved.sessions.map((s: { id: string }) => s.id)).toEqual(['s1'])
    expect(saved.lastSessionId).toBe('s1')
    expect(saved.lastMessages.map((m: { id: string }) => m.id)).toEqual(['m1', 'm3'])
    expect(saved.lastMessages.every((m: { pending?: boolean }) => m.pending === false)).toBe(true)
  })

  it('does not save the focused twin from a different connection under the primary row (M1)', () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    try {
      requestSessionResume('twin', { connectionId: 'conn-b', profile: 'default' })
      saveLive(
        target,
        [
          { id: 'twin', connection_id: 'conn-a', profile: 'default' },
          { id: 'twin', connection_id: 'conn-b', profile: 'default' }
        ],
        'twin',
        [{ id: 'from-b', role: 'user', parts: [{ type: 'text', text: 'B' }] }]
      )
      const saved = JSON.parse(localStorage.getItem(KEY)!)
      expect(saved.sessions.map((row: { connection_id: string }) => row.connection_id)).toEqual(['conn-a'])
      expect(saved.lastMessages).toEqual([])
      expect(saved.lastSessionId).toBeNull()

      // Unique matching chat with matching owner hint saves selection and messages.
      _resetSessionOwnerHintsForTests({ storage: true })
      requestSessionResume('only-a', { connectionId: 'conn-a', profile: 'default' })
      saveLive(target, [{ id: 'only-a', connection_id: 'conn-a', profile: 'default' }], 'only-a', [
        { id: 'from-a', role: 'user', parts: [{ type: 'text', text: 'A' }] }
      ])
      const ok = JSON.parse(localStorage.getItem(KEY)!)
      expect(ok.lastSessionId).toBe('only-a')
      expect(ok.lastMessages.map((m: { id: string }) => m.id)).toEqual(['from-a'])

      // Conflicting profile or unknown owner hint on a unique row skips selection and messages.
      requestSessionResume('only-a', { connectionId: 'conn-a', profile: 'work' })
      saveLive(target, [{ id: 'only-a', connection_id: 'conn-a', profile: 'default' }], 'only-a', [
        { id: 'from-work', role: 'user', parts: [{ type: 'text', text: 'W' }] }
      ])
      const conflict = JSON.parse(localStorage.getItem(KEY)!)
      expect(conflict.lastSessionId).toBeNull()
      expect(conflict.lastMessages).toEqual([])

      // Competing row from another connection matching only via lineage alias skips selection and messages.
      _resetSessionOwnerHintsForTests({ storage: true })
      saveLive(
        target,
        [
          { id: 'only-a', connection_id: 'conn-a', profile: 'default' },
          { id: 'alias-b', _lineage_root_id: 'only-a', connection_id: 'conn-b', profile: 'default' }
        ],
        'only-a',
        [{ id: 'from-alias', role: 'user', parts: [{ type: 'text', text: 'X' }] }]
      )
      const lineage = JSON.parse(localStorage.getItem(KEY)!)
      expect(lineage.lastSessionId).toBeNull()
      expect(lineage.lastMessages).toEqual([])
    } finally {
      _resetSessionOwnerHintsForTests({ storage: true })
    }
  })

  it('caps saved picture at 256 KiB: drops messages first, then drops whole picture (m1)', () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    const huge = 'x'.repeat(300 * 1024)
    saveLive(target, [{ id: 's1', title: 'small', connection_id: 'conn-a' }], 's1', [
      { id: 'm1', role: 'assistant', parts: [{ type: 'text', text: huge }] }
    ])
    const rowsOnly = JSON.parse(localStorage.getItem(KEY)!)
    expect(rowsOnly.sessions.map((s: { id: string }) => s.id)).toEqual(['s1'])
    expect(rowsOnly.lastSessionId).toBe('s1')
    expect(rowsOnly.lastMessages).toEqual([])

    saveLive(target, [{ id: 's1', title: huge, connection_id: 'conn-a' }], 's1', [])
    expect(localStorage.getItem(KEY)).toBeNull()
  })

  it('hydrates only when every identity field matches, adopts named profile (IbMOb), and clears on any mismatch (IbMOX)', () => {
    const target = mkTarget({
      profile: 'work',
      remoteKind: 'ssh',
      baseUrl: '',
      remoteHost: 'u@box',
      sshPort: 2222,
      remoteProfile: 'work'
    })
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 'w1', connection_id: 'conn-a', profile: 'work' }], 'w1', [
      { id: 'm1', role: 'user', parts: [{ type: 'text', text: 'ok' }] }
    ])
    const raw = localStorage.getItem(KEY)!

    // Exact match hydrates and adopts profile before render.
    _resetRemoteLaunchForTests()
    $gatewayState.set('idle')
    setSessions([])
    $activeGatewayProfile.set('default')
    setupDesktop(target)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
    expect($remoteLaunchActive.get()).toBe(true)
    expect($activeGatewayProfile.get()).toBe('work')
    expect($sessions.get().map(s => s.id)).toEqual(['w1'])
    expect($sessions.get().every(isSidebarSnapshotRow)).toBe(true)
    expect($remoteLaunchPicture.get()?.lastSessionId).toBe('w1')

    // Any single differing field deletes the picture and fails closed.
    const mismatches: Array<Partial<RemoteLaunchTarget>> = [
      { identityFingerprint: 'token:bbb' },
      { connectionId: 'conn-b' },
      { connectionId: null },
      { profile: 'default' },
      { remoteHost: 'u@other' },
      { sshPort: 22 },
      { remoteProfile: 'play' },
      { remoteKind: 'url', baseUrl: 'https://r.example' }
    ]
    for (const diff of mismatches) {
      localStorage.setItem(KEY, raw)
      _resetRemoteLaunchForTests()
      setSessions([])
      setupDesktop({ ...target, ...diff })
      expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(false)
      expect(localStorage.getItem(KEY)).toBeNull()
      expect($remoteLaunchActive.get()).toBe(false)
      expect($sessions.get()).toEqual([])
    }
  })

  it('local launch (null target) drops old remote picture without blocking later targetless remote (IcOoM)', () => {
    const target = mkTarget({ connectionId: null, baseUrl: 'https://env.example' })
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 'e1' }], 'e1', [])
    expect(localStorage.getItem(KEY)).not.toBeNull()

    _resetRemoteLaunchForTests()
    $gatewayState.set('idle')
    setupDesktop(null)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(false)
    expect(localStorage.getItem(KEY)).toBeNull()

    _resetRemoteLaunchForTests()
    $gatewayState.set('idle')
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 'e2' }], 'e2', [])
    expect(localStorage.getItem(KEY)).not.toBeNull()
  })

  it('deletes the whole picture on any logout, connection change, applied event, mismatch, or boot error, and blocks stale re-writes (IbxDG, IbxDQ, Ic3jK)', () => {
    const target = mkTarget()
    for (const trigger of ['logout', 'changed', 'applied', 'manual', 'connMismatch', 'bootError'] as const) {
      localStorage.clear()
      _resetRemoteLaunchForTests()
      setupDesktop(target)
      const boot = atom({ error: null as null | string, phase: 'init' })
      installRemoteLaunchBoot(boot)
      saveLive(target, [{ id: 's1', connection_id: 'conn-a' }], 's1', [{ id: 'm1', role: 'user', parts: [] }])
      // Relaunch so provisional UI is active.
      _resetRemoteLaunchForTests()
      $connection.set(null)
      $gatewayState.set('idle')
      setSessions([])
      const listeners = setupDesktop(target)
      const boot2 = atom({ error: null as null | string, phase: 'init' })
      expect(installRemoteLaunchBoot(boot2)).toBe(true)

      if (trigger === 'logout') {
        listeners.logout.forEach(fn => fn())
      } else if (trigger === 'changed') {
        listeners.changed.forEach(fn => fn())
      } else if (trigger === 'applied') {
        listeners.applied.forEach(fn => fn())
      } else if (trigger === 'manual') {
        clearRemoteLaunchPicture(true)
      } else if (trigger === 'connMismatch') {
        $connection.set({ baseUrl: 'https://other.example', connectionId: 'conn-a', mode: 'remote' } as never)
      } else {
        boot2.set({ error: 'auth failed', phase: 'renderer.boot.error' })
      }

      expect(localStorage.getItem(KEY)).toBeNull()
      expect($remoteLaunchActive.get()).toBe(false)
      expect($sessions.get()).toEqual([])

      // Stale preload target cannot save again in this invalidated window.
      saveLive(target, [{ id: 's2', connection_id: 'conn-a' }], 's2', [])
      expect(localStorage.getItem(KEY)).toBeNull()
    }
  })

  it.each([
    {
      detail: { connectionId: 'conn-b', reason: 'saved' },
      event: 'changed',
      keeps: true,
      name: 'a gateway being added'
    },
    {
      detail: { connectionId: 'conn-a', reason: 'saved' },
      event: 'changed',
      keeps: true,
      name: 'this gateway being renamed'
    },
    {
      detail: { connectionId: 'conn-b', reason: 'removed' },
      event: 'changed',
      keeps: true,
      name: 'another gateway being removed'
    },
    {
      detail: { connectionId: 'conn-b', reason: 'updated' },
      event: 'changed',
      keeps: true,
      name: 'another gateway being edited'
    },
    { detail: { profile: 'work' }, event: 'applied', keeps: true, name: 'another profile moving' },
    {
      detail: { connectionId: 'conn-a', reason: 'removed' },
      event: 'changed',
      keeps: false,
      name: 'this gateway being removed'
    },
    {
      detail: { connectionId: 'conn-a', reason: 'updated' },
      event: 'changed',
      keeps: false,
      name: 'this gateway being edited'
    },
    { detail: { profile: 'default' }, event: 'applied', keeps: false, name: 'this profile moving' },
    { detail: {}, event: 'applied', keeps: false, name: 'an apply that names no profile' }
  ])('$name: the picture, the chats on screen and later saves survive: $keeps', ({ detail, event, keeps }) => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 's1', connection_id: 'conn-a' }], 's1', [])

    _resetRemoteLaunchForTests()
    $connection.set(null)
    $gatewayState.set('connecting')
    setSessions([])
    const listeners = setupDesktop(target)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)

    listeners[event].forEach(fn => fn(detail))
    expect(localStorage.getItem(KEY) !== null).toBe(keeps)
    expect($remoteLaunchActive.get()).toBe(keeps)
    expect($sessions.get().map(s => s.id)).toEqual(keeps ? ['s1'] : [])

    saveLive(target, [{ id: 's2', connection_id: 'conn-a' }], 's2', [])
    expect(localStorage.getItem(KEY)?.includes('"s2"') ?? false).toBe(keeps)
  })

  it('saves and reopens a chat whose rows carry the profile the gateway maps this one to', () => {
    const target = mkTarget({ profile: 'mara', remoteProfile: 'work' })
    const chat = { id: 'c1', connection_id: 'conn-a', profile: 'work' }
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))

    try {
      requestSessionResume('c1', { connectionId: 'conn-a', profile: 'work' })
      saveLive(target, [chat, { id: 'other', connection_id: 'conn-a', profile: 'dad' }], 'c1', [
        { id: 'm1', role: 'user', parts: [] }
      ])

      _resetRemoteLaunchForTests()
      $connection.set(null)
      $gatewayState.set('connecting')
      setSessions([])
      setupDesktop(target)
      expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
      expect($sessions.get().map(s => s.id)).toEqual(['c1'])
      expect($activeGatewayProfile.get()).toBe('mara')
      expect($remoteLaunchPicture.get()?.lastSessionId).toBe('c1')
      expect($remoteLaunchPicture.get()?.lastMessages.map(m => m.id)).toEqual(['m1'])

      // The gateway's own `mara` holds the same id: which one was open is not known, so neither is reopened.
      _resetSessionOwnerHintsForTests({ storage: true })
      saveLive(target, [chat, { ...chat, profile: 'mara' }], 'c1', [{ id: 'm2', role: 'user', parts: [] }])
      expect(JSON.parse(localStorage.getItem(KEY)!)).toMatchObject({ lastMessages: [], lastSessionId: null })
    } finally {
      _resetSessionOwnerHintsForTests({ storage: true })
    }
  })

  const row = (profile: string, id: string, older?: string) => ({
    id,
    connection_id: 'conn-a',
    profile,
    ...(older ? { _lineage_root_id: older } : {})
  })

  it.each([
    {
      hint: undefined,
      name: "the mapped profile lists the chat's older id",
      rows: [row('mara', 'tip', 'root'), row('work', 'root')],
      saves: false
    },
    {
      hint: undefined,
      name: "the Desktop profile lists the mapped chat's older id",
      rows: [row('work', 'tip', 'root'), row('mara', 'root')],
      saves: false
    },
    {
      hint: undefined,
      name: 'both compressed chats came from one older id',
      rows: [row('mara', 'tip', 'root'), row('work', 'tip2', 'root')],
      saves: false
    },
    {
      hint: 'work',
      name: 'the older id was last opened in the mapped profile',
      rows: [row('mara', 'tip', 'root')],
      saves: false
    },
    {
      hint: 'mara',
      name: 'a mapped chat was started under the Desktop name',
      rows: [row('work', 'tip', 'root')],
      saves: true
    },
    {
      hint: undefined,
      name: 'one profile lists both ids',
      rows: [row('work', 'tip', 'root'), row('work', 'root')],
      saves: true
    }
  ])('checks every id of the last chat before saving or reopening it: $name: $saves', ({ hint, rows, saves }) => {
    const target = mkTarget({ profile: 'mara', remoteProfile: 'work' })
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))

    try {
      if (hint) {
        setSessionOwnerHint('root', { connectionId: 'conn-a', profile: hint })
      }
      saveLive(target, rows, 'tip', [{ id: 'm1', role: 'user', parts: [] }])
      const saved = JSON.parse(localStorage.getItem(KEY)!)
      expect([saved.lastSessionId, saved.lastMessages.length]).toEqual(saves ? ['tip', 1] : [null, 0])

      // A picture that names the chat anyway is held to the same rows when it loads.
      localStorage.setItem(
        KEY,
        JSON.stringify({ ...saved, lastMessages: [{ id: 'm1', role: 'user', parts: [] }], lastSessionId: 'tip' })
      )
      _resetRemoteLaunchForTests()
      $connection.set(null)
      $gatewayState.set('connecting')
      setupDesktop(target)
      expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
      const reopens = saves || hint !== undefined
      expect($remoteLaunchPicture.get()?.lastSessionId).toBe(reopens ? 'tip' : null)
      expect($remoteLaunchPicture.get()?.lastMessages.map(m => m.id)).toEqual(reopens ? ['m1'] : [])
    } finally {
      _resetSessionOwnerHintsForTests({ storage: true })
    }
  })

  it('saves and reopens a compressed chat that was opened under an older id', () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(
      target,
      [{ id: 'tip', _lineage_ids: ['root', 'tip'], _lineage_root_id: 'root', connection_id: 'conn-a' }],
      'root',
      [{ id: 'm1', role: 'user', parts: [] }]
    )

    _resetRemoteLaunchForTests()
    $connection.set(null)
    $gatewayState.set('connecting')
    setSessions([])
    setupDesktop(target)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
    expect($remoteLaunchPicture.get()?.lastSessionId).toBe('root')
    expect($remoteLaunchPicture.get()?.lastMessages.map(m => m.id)).toEqual(['m1'])
  })

  it('retry drops provisional UI and picture without latching invalidation so later connect saves fresh state', () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 's1', connection_id: 'conn-a' }], 's1', [])

    _resetRemoteLaunchForTests()
    $gatewayState.set('idle')
    setSessions([])
    setupDesktop(target)
    const boot = atom({ error: null as null | string, phase: 'init' })
    expect(installRemoteLaunchBoot(boot)).toBe(true)

    boot.set({ error: null, phase: 'renderer.boot.retry' })
    expect($remoteLaunchActive.get()).toBe(false)
    expect($sessions.get()).toEqual([])
    expect(localStorage.getItem(KEY)).toBeNull()

    saveLive(target, [{ id: 's2', connection_id: 'conn-a' }], 's2', [])
    expect(JSON.parse(localStorage.getItem(KEY)!).sessions.map((s: { id: string }) => s.id)).toEqual(['s2'])
  })

  it('peer, auxiliary, HUD, watch, fresh-install windows and the web app neither read nor write nor delete the picture', async () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 's1', connection_id: 'conn-a' }], 's1', [])
    const raw = localStorage.getItem(KEY)!

    for (const opts of [
      { search: '?peer=1' },
      { search: '?win=hud' },
      { search: '?win=secondary' },
      { search: '?watch=1' },
      { search: '?win=quick' },
      { search: '?win=overlay' },
      { search: '?win=wake' },
      { browser: true }
    ]) {
      vi.resetModules()
      setupDesktop(target, opts)
      const rl = await import('./remote-launch')
      const sess = await import('./session')
      const prof = await import('./profile')
      expect(rl.installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(false)
      expect(rl.$remoteLaunchActive.get()).toBe(false)
      expect(sess.$sessions.get()).toEqual([])
      rl.clearRemoteLaunchPicture(true)
      sess.$connection.set({ baseUrl: target.baseUrl, connectionId: 'conn-a', mode: 'remote' } as never)
      prof.$activeGatewayProfile.set(target.profile)
      sess.$gatewayState.set('open')
      sess.setSessions([{ id: 's-new', connection_id: 'conn-a' }] as never)
      rl.onRemoteLaunchLiveSessions()
      rl.flushRemoteLaunchPicture()
      expect(localStorage.getItem(KEY)).toBe(raw)
    }

    // --fresh-install on main window clears and never writes.
    vi.resetModules()
    setupDesktop(target, { fresh: true })
    const rl = await import('./remote-launch')
    expect(rl.installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(false)
    expect(localStorage.getItem(KEY)).toBeNull()
  })

  it('live server answer clears provisional state immediately and empty list removes saved picture', () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 's1', connection_id: 'conn-a' }], 's1', [])

    _resetRemoteLaunchForTests()
    $gatewayState.set('idle')
    setSessions([])
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    expect($remoteLaunchActive.get()).toBe(true)

    saveLive(target, [], null, [])
    expect($remoteLaunchActive.get()).toBe(false)
    expect($remoteLaunchPicture.get()).toBeNull()
    expect(localStorage.getItem(KEY)).toBeNull()
  })

  it('keeps $remoteLaunchActive true between live HTTP sessions and WS open so overlay does not flash back', () => {
    const target = mkTarget()
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    saveLive(target, [{ id: 's1', connection_id: 'conn-a' }], 's1', [])

    _resetRemoteLaunchForTests()
    $connection.set(null)
    $gatewayState.set('connecting')
    setSessions([])
    setupDesktop(target)
    installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))
    expect($remoteLaunchActive.get()).toBe(true)

    onRemoteLaunchLiveSessions()
    expect($remoteLaunchPicture.get()).toBeNull()
    expect($remoteLaunchActive.get()).toBe(true)

    $gatewayState.set('open')
    expect($remoteLaunchActive.get()).toBe(false)
  })

  it('drops corrupt pictures without throwing (IeVZr), resets provisional hash, and keeps live rows on abort between HTTP and WS (IeQDR)', () => {
    const target = mkTarget()
    const bad = {
      baseUrl: target.baseUrl,
      connectionId: target.connectionId,
      identity: target.identityFingerprint,
      lastMessages: [null],
      lastSessionId: 's1',
      profile: 'default',
      remoteHost: '',
      remoteKind: 'url',
      remoteProfile: '',
      sessions: [{ id: 's1', profile: 42 }],
      sshPort: 22,
      version: 1
    }
    localStorage.setItem(KEY, JSON.stringify(bad))
    setupDesktop(target)
    expect(() => installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).not.toThrow()
    expect(localStorage.getItem(KEY)).toBeNull()
    expect($remoteLaunchActive.get()).toBe(false)

    // Provisional abort resets #/<lastSessionId> to #/
    _resetRemoteLaunchForTests()
    localStorage.setItem(KEY, JSON.stringify({ ...bad, sessions: [{ id: 's1', connection_id: 'conn-a' }] }))
    setupDesktop(target)
    window.history.replaceState(null, '', '/#/s1')
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
    clearRemoteLaunchPicture(true)
    expect(window.location.hash).toBe('#/')

    // Abort after live HTTP rows arrived (before WS open) preserves live rows
    _resetRemoteLaunchForTests()
    $gatewayState.set('connecting')
    localStorage.setItem(KEY, JSON.stringify({ ...bad, sessions: [{ id: 's1', connection_id: 'conn-a' }] }))
    setupDesktop(target)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
    setSessions([{ id: 'live-1' }] as never)
    onRemoteLaunchLiveSessions()
    clearRemoteLaunchPicture(true)
    expect($sessions.get().map(s => s.id)).toEqual(['live-1'])
  })

  it('ends provisional state forever on socket open even after a failed first list; unrelated events only delete storage (Iewb9)', () => {
    const target = mkTarget()
    const seed = JSON.stringify({
      baseUrl: target.baseUrl,
      connectionId: target.connectionId,
      identity: target.identityFingerprint,
      lastMessages: [],
      lastSessionId: 'abc',
      profile: 'default',
      remoteHost: '',
      remoteKind: 'url',
      remoteProfile: '',
      sessions: [{ id: 'abc', connection_id: 'conn-a', profile: 'default' }],
      sshPort: 22,
      version: 1
    })
    for (const trigger of ['logout', 'rename', 'applied', 'bootError', 'draftSignInOrFailedSignOut'] as const) {
      localStorage.setItem(KEY, seed)
      _resetRemoteLaunchForTests()
      $gatewayState.set('connecting')
      const listeners = setupDesktop(target)
      const boot = atom({ error: null as null | string, phase: 'init' })
      expect(installRemoteLaunchBoot(boot)).toBe(true)

      // Socket opens while the first session list failed (onRemoteLaunchLiveSessions never called).
      window.history.replaceState(null, '', '/#/abc')
      setSelectedStoredSessionId('abc')
      setMessages([{ id: 'm-live', role: 'user', parts: [{ type: 'text', text: 'live' }] }] as never)
      $sessionResumeRequest.set({ sessionId: 'abc', seq: 1 } as never)
      $gatewayState.set('open')
      expect($remoteLaunchActive.get()).toBe(false)
      expect($remoteLaunchPicture.get()).toBeNull()

      if (trigger === 'logout') {
        listeners.logout.forEach(fn => fn())
      } else if (trigger === 'rename') {
        listeners.changed.forEach(fn => fn())
      } else if (trigger === 'applied') {
        listeners.applied.forEach(fn => fn())
      } else if (trigger === 'bootError') {
        boot.set({ error: 'later sign-in failed', phase: 'renderer.boot.error' })
      } else {
        clearRemoteLaunchPicture(true)
      }

      expect(localStorage.getItem(KEY)).toBeNull()
      expect(window.location.hash).toBe('#/abc')
      expect($selectedStoredSessionId.get()).toBe('abc')
      expect($messages.get()).toHaveLength(1)
      expect($sessions.get()).toHaveLength(1)
      expect($sessionResumeRequest.get()?.sessionId).toBe('abc')
    }
  })

  it('while provisional, abort resets any chat route incl. clicked row with query params and clears provisional resume request, keeping non-chat routes and live rows (Iewb7)', () => {
    const target = mkTarget()
    const seed = JSON.stringify({
      baseUrl: target.baseUrl,
      connectionId: target.connectionId,
      identity: target.identityFingerprint,
      lastMessages: [],
      lastSessionId: 'old',
      profile: 'default',
      remoteHost: '',
      remoteKind: 'url',
      remoteProfile: '',
      sessions: [
        { id: 'old', connection_id: 'conn-a', profile: 'default' },
        { id: 'B', connection_id: 'conn-a', profile: 'default' }
      ],
      sshPort: 22,
      version: 1
    })
    // Clicked row B with query params before live list arrived
    localStorage.setItem(KEY, seed)
    _resetRemoteLaunchForTests()
    $gatewayState.set('connecting')
    setupDesktop(target)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
    window.history.replaceState(null, '', '/#/B?connection=conn-a&profile=default')
    $sessionResumeRequest.set({ sessionId: 'B', seq: 2 } as never)
    clearRemoteLaunchPicture(true)
    expect(window.location.hash).toBe('#/')
    expect($sessionResumeRequest.get()).toBeNull()
    expect($sessions.get()).toEqual([])

    // Live list arrived before WS open, then retry -> route resets, live row stays, provisional request cleared
    localStorage.setItem(KEY, seed)
    _resetRemoteLaunchForTests()
    $gatewayState.set('connecting')
    setupDesktop(target)
    const boot = atom({ error: null as null | string, phase: 'init' })
    expect(installRemoteLaunchBoot(boot)).toBe(true)
    window.history.replaceState(null, '', '/#/old')
    $sessionResumeRequest.set({ sessionId: 'old', seq: 3 } as never)
    setSessions([{ id: 'live' }] as never)
    onRemoteLaunchLiveSessions()
    boot.set({ error: null, phase: 'renderer.boot.retry' })
    expect(window.location.hash).toBe('#/')
    expect($sessionResumeRequest.get()).toBeNull()
    expect($sessions.get().map(s => s.id)).toEqual(['live'])

    // Non-chat route (#/settings) is preserved on abort
    localStorage.setItem(KEY, seed)
    _resetRemoteLaunchForTests()
    $gatewayState.set('connecting')
    setupDesktop(target)
    expect(installRemoteLaunchBoot(atom({ error: null, phase: 'init' }))).toBe(true)
    window.history.replaceState(null, '', '/#/settings?tab=gateway')
    clearRemoteLaunchPicture(true)
    expect(window.location.hash).toBe('#/settings?tab=gateway')
  })
})
