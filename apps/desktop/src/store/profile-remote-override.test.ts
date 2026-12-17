// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $notifications } from './notifications'
import {
  $profileRemoteOverrides,
  $profileRouteFacts,
  $remoteOverrideDialogProfile,
  ensureInstructionsRoute,
  notifyRemoteOverrideAuthFailure,
  refreshMovedProfileRoutes,
  refreshProfileRemoteOverrides,
  remoteHostLabel
} from './profile-remote-override'
import {
  forgetInstructionDrafts,
  forgetRouteInstructionDrafts,
  instructionDraftSlot,
  keepInstructionDraft,
  readInstructionDraft
} from './project-instruction-drafts'
import { resolveInstructionsRoute } from './project-instruction-route.fixture'
import { projectInstructionsOwner } from './project-instructions'

const getConnectionConfig = vi.fn()

// What main reports (Electron's own route decisions) for a plain local profile, and for one with
// its own override, with no global remote and a local primary `default`.
const routeFor = (profile: string, profileRemoteOverride: boolean) =>
  resolveInstructionsRoute(profile, {
    defaultRemoteOverride: false,
    globalRemote: false,
    routeOptions: { ownEntry: profileRemoteOverride, primaryProfile: 'default', profileRemoteOverride }
  })

const LOCAL_ROUTE = routeFor('ops', false)
const OVERRIDE_ROUTE = routeFor('box', true)

beforeEach(() => {
  Object.defineProperty(window, 'hermesDesktop', {
    configurable: true,
    value: { getConnectionConfig }
  })
  $profileRemoteOverrides.set({})
  $remoteOverrideDialogProfile.set(null)
  $notifications.set([])
})

afterEach(() => {
  vi.clearAllMocks()
})

describe('remoteHostLabel', () => {
  it('keeps a non-default port and drops default ones', () => {
    expect(remoteHostLabel('https://hermes.example.com:8443/x')).toBe('hermes.example.com:8443')
    expect(remoteHostLabel('https://hermes.example.com:443')).toBe('hermes.example.com')
    expect(remoteHostLabel('http://hermes.example.com:80')).toBe('hermes.example.com')
  })

  it('returns empty for unparseable input', () => {
    expect(remoteHostLabel('not a url')).toBe('')
    expect(remoteHostLabel('')).toBe('')
  })
})

describe('refreshProfileRemoteOverrides', () => {
  it('publishes only profiles whose scope resolves to a remote override', async () => {
    getConnectionConfig.mockImplementation(async (profile: string) => {
      if (profile === 'work') {
        return { mode: 'remote', remoteUrl: 'https://work.example.com' }
      }

      if (profile === 'cloudy') {
        return { mode: 'cloud', remoteUrl: 'https://cloud.example.com:8443' }
      }

      return { instructionsRoute: LOCAL_ROUTE, mode: 'local', remoteUrl: '' }
    })

    await refreshProfileRemoteOverrides(['work', 'cloudy', 'home'])

    expect($profileRemoteOverrides.get()).toEqual({
      work: { host: 'work.example.com', url: 'https://work.example.com' },
      cloudy: { host: 'cloud.example.com:8443', url: 'https://cloud.example.com:8443' }
    })
  })

  it("publishes each profile's instructions route as main reports it, and a read without one as unknown", async () => {
    getConnectionConfig.mockImplementation(async (profile: string) => ({
      mode: profile === 'work' ? 'remote' : 'local',
      remoteUrl: profile === 'work' ? 'https://work.example.com' : '',
      ...(profile === 'home' ? {} : { instructionsRoute: profile === 'work' ? OVERRIDE_ROUTE : LOCAL_ROUTE })
    }))

    await refreshProfileRemoteOverrides(['work', 'notes', 'home'])

    expect($profileRouteFacts.get()).toEqual({
      routes: { notes: LOCAL_ROUTE, work: OVERRIDE_ROUTE },
      unknown: { home: true },
      unprofiledLocal: 'primary'
    })
  })

  it("an SSH override owns its profile's instruction drafts, so moving it from host A to B ends them", async () => {
    let host = 'a.example'
    getConnectionConfig.mockImplementation(async () => ({
      instructionsRoute: OVERRIDE_ROUTE,
      mode: 'ssh',
      remoteUrl: '',
      sshHost: host
    }))
    const reopen = () => readInstructionDraft(instructionDraftSlot(projectInstructionsOwner(null, 'box'), 'p', '/x'))

    try {
      await refreshProfileRemoteOverrides(['box'])
      // Electron routes it to its own pool (profileHasRemoteConnection); the badge map stays URL-only.
      expect($profileRemoteOverrides.get()).toEqual({})
      keepInstructionDraft(instructionDraftSlot(projectInstructionsOwner('local', 'box'), 'p', '/x'), {
        base: { content: '', revision: 'r1' },
        content: 'written on A'
      })
      expect(reopen()?.content).toBe('written on A')

      host = 'b.example'
      forgetRouteInstructionDrafts({ profile: 'box' })
      await refreshProfileRemoteOverrides(['box'])

      expect(reopen()).toBeUndefined()
    } finally {
      forgetInstructionDrafts('local')
      $profileRouteFacts.set({ routes: {} })
    }
  })

  it("a failed route read leaves the agent's drafts owner unknown, keeping this machine's text for later", async () => {
    const slot = () => instructionDraftSlot(projectInstructionsOwner('local', 'ops'), 'p', '/x')
    getConnectionConfig.mockResolvedValue({ instructionsRoute: LOCAL_ROUTE, mode: 'local', remoteUrl: '' })

    try {
      await refreshProfileRemoteOverrides(['default', 'ops'])
      keepInstructionDraft(slot(), { base: { content: '', revision: 'r1' }, content: 'this machine' })

      // Settings gave `ops` an override (Electron now routes it there), but this read failed.
      getConnectionConfig.mockImplementation(async (profile: string) => {
        if (profile === 'ops') {
          throw new Error('IPC hiccup')
        }

        return { instructionsRoute: LOCAL_ROUTE, mode: 'local', remoteUrl: '' }
      })
      await refreshProfileRemoteOverrides(['default', 'ops'])

      expect(projectInstructionsOwner('local', 'ops').connectionId).toBeNull()
      expect(projectInstructionsOwner(null, 'ops').connectionId).toBeNull()
      expect(readInstructionDraft(slot())).toBeUndefined()

      getConnectionConfig.mockResolvedValue({ instructionsRoute: LOCAL_ROUTE, mode: 'local', remoteUrl: '' })
      await refreshProfileRemoteOverrides(['default', 'ops'])
      expect(readInstructionDraft(slot())?.content).toBe('this machine')
    } finally {
      forgetInstructionDrafts('local')
      $profileRouteFacts.set({ routes: {} })
    }
  })

  it('every window re-reads the overrides when a route moves, not only the one that applied it', async () => {
    getConnectionConfig.mockResolvedValue({ instructionsRoute: LOCAL_ROUTE, mode: 'local', remoteUrl: '' })
    await refreshProfileRemoteOverrides(['other'])

    // Settings in another window saved a URL override for `other`; only route-changed reaches here.
    getConnectionConfig.mockResolvedValue({
      instructionsRoute: OVERRIDE_ROUTE,
      mode: 'remote',
      remoteUrl: 'https://a.example'
    })
    refreshMovedProfileRoutes()
    // No editor may inherit the old local key while Electron is answering.
    expect(projectInstructionsOwner(null, 'other').connectionId).toBeNull()
    await vi.waitFor(() => expect(Object.keys($profileRemoteOverrides.get())).toEqual(['other']))
    expect(projectInstructionsOwner(null, 'other').connectionId).toBe('@override:other')
  })

  it('drops a stale override entry when the profile went back to local', async () => {
    $profileRemoteOverrides.set({ work: { host: 'old.example.com', url: 'https://old.example.com' } })
    getConnectionConfig.mockResolvedValue({ instructionsRoute: LOCAL_ROUTE, mode: 'local', remoteUrl: '' })

    await refreshProfileRemoteOverrides(['work'])

    expect($profileRemoteOverrides.get()).toEqual({})
  })

  it('leaves a profile unbadged when its scope read fails, without failing the rest', async () => {
    getConnectionConfig.mockImplementation(async (profile: string) => {
      if (profile === 'broken') {
        throw new Error('bridge unavailable')
      }

      return { mode: 'remote', remoteUrl: 'https://ok.example.com' }
    })

    await refreshProfileRemoteOverrides(['broken', 'work'])

    expect(Object.keys($profileRemoteOverrides.get())).toEqual(['work'])
  })
})

describe('ensureInstructionsRoute', () => {
  type Read = PromiseWithResolvers<{ instructionsRoute?: typeof LOCAL_ROUTE }>

  // Holds each read of a *held* profile until the test answers it; the rest answer local at once.
  const hold = (...held: string[]) => {
    const reads = new Map<string, Read[]>()
    getConnectionConfig.mockImplementation((profile: string) => {
      if (!held.includes(profile)) {
        return Promise.resolve({ instructionsRoute: LOCAL_ROUTE })
      }
      const read: Read = Promise.withResolvers()
      reads.set(profile, [...(reads.get(profile) ?? []), read])

      return read.promise
    })

    return (profile: string, index = 0) => reads.get(profile)?.[index]
  }

  afterEach(() => $profileRouteFacts.set({ routes: {} }))

  it("keeps each cold profile's answer when another profile's lands first", async () => {
    $profileRouteFacts.set({ routes: {} })
    const read = hold('a', 'b')
    // Open A, close it, open B: both reads are in flight and A answers first.
    const a = ensureInstructionsRoute('a')
    const b = ensureInstructionsRoute('b')

    read('a')?.resolve({ instructionsRoute: LOCAL_ROUTE })
    await a
    read('b')?.resolve({ instructionsRoute: OVERRIDE_ROUTE })
    await b

    expect($profileRouteFacts.get().routes).toMatchObject({ a: LOCAL_ROUTE, b: OVERRIDE_ROUTE })
  })

  it('keeps a profile opened mid-refresh, and re-reads one the route move outdated', async () => {
    $profileRouteFacts.set({ routes: { rail: LOCAL_ROUTE } })
    const read = hold('rail', 'stale', 'c')
    // A read begun before the move answers with the old machine after it.
    const stale = ensureInstructionsRoute('stale')

    refreshMovedProfileRoutes()
    const c = ensureInstructionsRoute('c')

    read('c')?.resolve({ instructionsRoute: OVERRIDE_ROUTE })
    await c
    read('stale')?.resolve({ instructionsRoute: LOCAL_ROUTE })
    read('rail')?.resolve({ instructionsRoute: LOCAL_ROUTE })
    await vi.waitFor(() => expect(read('stale', 1)).toBeTruthy())
    expect($profileRouteFacts.get().routes.stale).toBeUndefined()

    read('stale', 1)?.resolve({ instructionsRoute: OVERRIDE_ROUTE })
    await stale

    expect($profileRouteFacts.get().routes).toMatchObject({ c: OVERRIDE_ROUTE, rail: LOCAL_ROUTE, stale: OVERRIDE_ROUTE })
  })
})

describe('notifyRemoteOverrideAuthFailure', () => {
  beforeEach(() => {
    $profileRemoteOverrides.set({ work: { host: 'work.example.com', url: 'https://work.example.com' } })
  })

  it('surfaces a re-enter-token toast whose action reopens the dialog on a 401', () => {
    const handled = notifyRemoteOverrideAuthFailure('work', new Error('WebSocket handshake failed: 401 Unauthorized'))

    expect(handled).toBe(true)
    const toast = $notifications.get()[0]
    expect(toast.kind).toBe('error')
    expect(toast.action).toBeTruthy()

    toast.action?.onClick()
    expect($remoteOverrideDialogProfile.get()).toBe('work')
  })

  it('ignores connectivity failures — a down host is not a rotated token', () => {
    expect(notifyRemoteOverrideAuthFailure('work', new Error('connect ECONNREFUSED 10.0.0.5:8000'))).toBe(false)
    expect(notifyRemoteOverrideAuthFailure('work', new Error('timeout waiting for backend'))).toBe(false)
    expect($notifications.get()).toEqual([])
  })

  it('ignores profiles without an override entirely', () => {
    expect(notifyRemoteOverrideAuthFailure('home', new Error('401 Unauthorized'))).toBe(false)
    expect($notifications.get()).toEqual([])
  })
})
