/**
 * Cloud-agent sign-in (cloud-agent-auth.ts): per-agent sign-in via the §5 exchange against the
 * portal-discovery-only agent registry (a row is a routing hint; only a recently confirmed binding
 * is an exchange audience), renderer hints, logout and org-switch cleanup, and discovery sharing.
 * The registry's own persistence is cloud-agent-registry.test.ts; the coordinator wiring main.ts
 * runs over both is native-token-coordinator-cloud.test.ts.
 */

import { expect, test } from 'vitest'

import { CLOUD_AGENT_NOT_FOUND_MESSAGE, createCloudAgentAuth, createCloudAgentRegistry } from './cloud-agent-auth'
import { AGENT_URL, agentTokens, EVIL_URL, gatewayTokens, memoryIo } from './cloud-agent-auth.test-helpers'
import { isCloudDiscoveryUnavailable } from './cloud-auth-errors'
import { normalizeRemoteBaseUrl } from './connection-config'
import { normalizeRegistry } from './connection-registry'
import { prepareCloudSelection } from './light-cloud-selection'
import { type NativeTokenSet } from './native-oauth'
import { isNativeRefreshAuthRejection } from './native-token-coordinator-deps'

// --- agent auth ---

function makeAuth(
  opts: {
    discover?: () => Promise<any[]>
    exchange?: (agentId: string) => Promise<NativeTokenSet>
    stored?: Record<string, NativeTokenSet>
    disk?: ReturnType<typeof memoryIo>
    nowMs?: () => number
  } = {}
) {
  const disk = opts.disk ?? memoryIo()
  const registry = createCloudAgentRegistry(disk.io, normalizeRemoteBaseUrl)
  const stored = new Map<string, NativeTokenSet>(Object.entries(opts.stored ?? {}))
  const cleared: string[] = []
  const exchanged: string[] = []
  const logs: string[] = []
  let portalCleared = false

  const auth = createCloudAgentAuth({
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    registry,
    exchangeForAgent:
      opts.exchange ??
      (async agentId => {
        exchanged.push(agentId)

        return agentTokens({ userId: agentId })
      }),
    storeAgentTokens: (url, tokens) => void stored.set(url, tokens),
    clearAgentTokens: url => {
      cleared.push(url)
      stored.delete(url)
    },
    listStoredTokenUrls: () => [...stored.keys()],
    loadStoredTokens: url => stored.get(url) ?? null,
    clearPortalSession: () => {
      portalCleared = true
    },
    discoverAgents: opts.discover,
    log: line => logs.push(line),
    nowMs: opts.nowMs
  })

  return { auth, registry, stored, cleared, exchanged, logs, portalCleared: () => portalCleared, disk }
}

test('agent sign-in resolves the agent id from the last discovery and stores the exchanged bearer', async () => {
  const { auth, stored, exchanged, registry } = makeAuth()

  auth.reconcileDiscovered([
    { id: 'agt_1', dashboardUrl: `${AGENT_URL}/` },
    { id: 'agt_x', dashboardUrl: null }
  ])

  await expect(auth.signIn(AGENT_URL)).resolves.toEqual({ baseUrl: AGENT_URL, connected: true })
  expect(exchanged).toEqual(['agt_1'])
  expect(stored.get(AGENT_URL)).toMatchObject({ accessToken: 'AGENT-AT-1', userId: 'agt_1' })
  expect(registry.agentIdFor(AGENT_URL)).toBe('agt_1')
})

test('M1: a renderer agent-id hint that matches the registry is used without re-discovery', async () => {
  let discoveries = 0

  const { auth, exchanged } = makeAuth({
    discover: async () => {
      discoveries++

      return []
    }
  })

  auth.reconcileDiscovered([{ id: 'agt_1', dashboardUrl: AGENT_URL }])
  await auth.signIn(AGENT_URL, 'agt_1')
  expect(exchanged).toEqual(['agt_1'])
  expect(discoveries).toBe(0)
})

test('M1: a hint that disagrees with the registry is never trusted: re-discover and use the portal answer', async () => {
  const { auth, exchanged, registry } = makeAuth({
    discover: async () => [{ id: 'agt_1', dashboardUrl: AGENT_URL }]
  })

  await auth.signIn(AGENT_URL, 'victim-agent')
  expect(exchanged).toEqual(['agt_1'])
  expect(registry.agentIdFor(AGENT_URL)).toBe('agt_1')
})

test('M1: a URL that is not a discovered agent dashboard is refused — no exchange, even with a hint', async () => {
  let discoveries = 0

  const { auth, exchanged, stored } = makeAuth({
    discover: async () => {
      discoveries++

      return [{ id: 'agt_1', dashboardUrl: AGENT_URL }]
    }
  })

  await expect(auth.signIn(EVIL_URL, 'agt_1')).rejects.toThrow(/could not find this agent/i)
  await expect(auth.signIn(EVIL_URL)).rejects.toThrow(/could not find this agent/i)
  expect(discoveries).toBe(2)
  expect(exchanged).toEqual([])
  expect(stored.size).toBe(0)
})

test('M1: a non-https dashboard URL is refused before any discovery or exchange', async () => {
  let discoveries = 0

  const { auth, exchanged } = makeAuth({
    discover: async () => {
      discoveries++

      return [{ id: 'agt_1', dashboardUrl: 'http://agent.example.test' }]
    }
  })

  await expect(auth.signIn('http://agent.example.test', 'agt_1')).rejects.toThrow(/https/i)
  expect(discoveries).toBe(0)
  expect(exchanged).toEqual([])
})

test('m4: one malformed discovery row is skipped without failing the others (and logs no tokens)', () => {
  const { auth, registry, logs } = makeAuth()

  expect(() =>
    auth.reconcileDiscovered([
      { id: 'bad', dashboardUrl: 'ftp://nope' },
      { id: 'bad2', dashboardUrl: 'http://plain-http.example.test' },
      { id: 'bad3', dashboardUrl: '::::' },
      { id: 'agt_1', dashboardUrl: AGENT_URL }
    ])
  ).not.toThrow()
  expect(registry.urls()).toEqual([AGENT_URL])
  expect(logs.length).toBe(3)
  expect(logs.join('\n')).not.toMatch(/token|bearer/i)
})

test('m3: logout clears the portal session and every stored cloud agent bearer, registry or not', async () => {
  const { auth, cleared, stored, portalCleared, registry } = makeAuth({
    stored: {
      // A cloud bearer whose best-effort registry write was lost.
      'https://orphan.cloud.example.test': agentTokens({ userId: 'agt_orphan' }),
      // A plain gateway login must survive a Cloud sign-out.
      'https://gw.example.test': gatewayTokens()
    }
  })

  auth.reconcileDiscovered([
    { id: 'agt_1', dashboardUrl: AGENT_URL },
    { id: 'agt_2', dashboardUrl: 'https://agent-2.cloud.example.test' }
  ])
  await auth.signIn(AGENT_URL, 'agt_1')
  await auth.signIn('https://agent-2.cloud.example.test', 'agt_2')
  auth.logout()

  expect(portalCleared()).toBe(true)
  expect([...new Set(cleared)].sort()).toEqual([
    AGENT_URL,
    'https://agent-2.cloud.example.test',
    'https://orphan.cloud.example.test'
  ])
  expect([...stored.keys()]).toEqual(['https://gw.example.test'])
  // The registry survives sign-out so saved connections re-exchange after
  // the next sign-in (M2).
  expect(registry.agentIdFor(AGENT_URL)).toBe('agt_1')
})

test('m1: a sign-in pinned to another org drops every cloud agent bearer and the registry, not the portal session', async () => {
  const { auth, stored, registry, portalCleared } = makeAuth({ stored: { 'https://gw.example.test': gatewayTokens() } })

  auth.adoptSessionOrg('org_a')
  auth.reconcileDiscovered([{ id: 'agt_1', dashboardUrl: AGENT_URL }])
  await auth.signIn(AGENT_URL, 'agt_1')
  auth.adoptSessionOrg('org_b')

  expect(registry.urls()).toEqual([])
  expect([...stored.keys()]).toEqual(['https://gw.example.test'])
  expect(portalCleared()).toBe(false)
})

// --- T2: stale registry vs. a mismatched hint ---

test("T2: a hint that disagrees with a STALE registry entry re-discovers; the portal's new id is exchanged", async () => {
  let discoveries = 0

  const { auth, exchanged, registry } = makeAuth({
    discover: async () => {
      discoveries++

      return [{ id: 'agt_new', dashboardUrl: AGENT_URL }]
    }
  })

  auth.reconcileDiscovered([{ id: 'agt_old', dashboardUrl: AGENT_URL }])
  await auth.signIn(AGENT_URL, 'agt_new')
  expect(discoveries).toBe(1)
  expect(exchanged).toEqual(['agt_new'])
  expect(registry.agentIdFor(AGENT_URL)).toBe('agt_new')
})

// --- N2: org change detected across a sign-out ---

test("N2: sign out of org A, sign in to org B → A's registry entries are dropped and never exchanged", async () => {
  const disk = memoryIo()
  const first = makeAuth({ disk })

  first.auth.adoptSessionOrg('org_a')
  first.auth.reconcileDiscovered([{ id: 'agt_a', dashboardUrl: AGENT_URL }])
  await first.auth.signIn(AGENT_URL, 'agt_a')
  first.auth.logout()
  expect(first.registry.agentIdFor(AGENT_URL)).toBe('agt_a')

  // Restart: the org is persisted with the registry (non-secret).
  const exchanged: string[] = []
  const registry = createCloudAgentRegistry(disk.io, normalizeRemoteBaseUrl)
  expect(registry.orgId()).toBe('org_a')

  const second = createCloudAgentAuth({
    normalizeBaseUrl: normalizeRemoteBaseUrl,
    registry,
    exchangeForAgent: async agentId => {
      exchanged.push(agentId)

      return agentTokens({ userId: agentId })
    },
    storeAgentTokens: () => undefined,
    clearAgentTokens: () => undefined,
    listStoredTokenUrls: () => [],
    loadStoredTokens: () => null,
    clearPortalSession: () => undefined
  })

  second.adoptSessionOrg('org_b')
  expect(registry.urls()).toEqual([])
  expect(registry.orgId()).toBe('org_b')
  await expect(second.signIn(AGENT_URL)).rejects.toThrow(/could not find this agent/i)
  expect(exchanged).toEqual([])
})

test('N2: signing in again to the SAME org keeps the registry; unknown-org entries are dropped for a known org', () => {
  const same = makeAuth()
  same.auth.adoptSessionOrg('org_a')
  same.auth.reconcileDiscovered([{ id: 'agt_a', dashboardUrl: AGENT_URL }])
  same.auth.adoptSessionOrg('org_a')
  expect(same.registry.agentIdFor(AGENT_URL)).toBe('agt_a')

  // A bare map written by an earlier build has no org: not trusted for org_b.
  const legacy = makeAuth({ disk: memoryIo(JSON.stringify({ [AGENT_URL]: 'agt_legacy' })) })
  expect(legacy.registry.agentIdFor(AGENT_URL)).toBe('agt_legacy')
  legacy.auth.adoptSessionOrg('org_b')
  expect(legacy.registry.urls()).toEqual([])
})

test("N2: an org change also clears the old org's stored agent bearers", async () => {
  const { auth, stored } = makeAuth({ stored: { 'https://gw.example.test': gatewayTokens() } })

  auth.adoptSessionOrg('org_a')
  auth.reconcileDiscovered([{ id: 'agt_a', dashboardUrl: AGENT_URL }])
  await auth.signIn(AGENT_URL, 'agt_a')
  auth.adoptSessionOrg('org_b')
  expect([...stored.keys()]).toEqual(['https://gw.example.test'])
})

test('N2: a discovery that started under org A and lands after a sign-in to org B is dropped', async () => {
  let release: (rows: any[]) => void = () => undefined

  const { auth, registry } = makeAuth({
    discover: () => new Promise(resolve => (release = resolve))
  })

  auth.adoptSessionOrg('org_a')
  const pending = auth.confirmedAgentIdFor(AGENT_URL)
  await Promise.resolve()

  auth.adoptSessionOrg('org_b')
  release([{ id: 'agt_a', dashboardUrl: AGENT_URL }])

  await expect(pending).resolves.toBeNull()
  expect(registry.urls()).toEqual([])
})

// --- N3: throttled background rediscovery ---

test('N3: confirmedAgentIdFor shares one discovery between concurrent callers and throttles repeats', async () => {
  let now = 0
  let discoveries = 0
  let listed: Array<{ id: string; dashboardUrl: string }> = []

  const { auth } = makeAuth({
    nowMs: () => now,
    discover: async () => {
      discoveries++

      return listed
    }
  })

  await expect(
    Promise.all([auth.confirmedAgentIdFor(AGENT_URL), auth.confirmedAgentIdFor(AGENT_URL)])
  ).resolves.toEqual([null, null])
  expect(discoveries).toBe(1)

  // Within the throttle window: no second portal round trip.
  listed = [{ id: 'agt_1', dashboardUrl: AGENT_URL }]
  now = 30_000
  await expect(auth.confirmedAgentIdFor(AGENT_URL)).resolves.toBeNull()
  expect(discoveries).toBe(1)

  now = 61_000
  await expect(auth.confirmedAgentIdFor(AGENT_URL)).resolves.toBe('agt_1')
  expect(discoveries).toBe(2)
  // Now known: served from the registry.
  await expect(auth.confirmedAgentIdFor(AGENT_URL)).resolves.toBe('agt_1')
  expect(discoveries).toBe(2)
})

test('N3: a failed discovery fails closed with a transient error (not sign-out); non-https URLs never trigger one', async () => {
  let discoveries = 0

  const { auth, logs, exchanged } = makeAuth({
    discover: async () => {
      discoveries++

      throw Object.assign(new Error('portal unreachable'), { statusCode: 503 })
    }
  })

  await expect(auth.confirmedAgentIdFor('http://plain.example.test')).resolves.toBeNull()
  expect(discoveries).toBe(0)

  const error = await auth.confirmedAgentIdFor(AGENT_URL).catch(e => e)
  expect(isCloudDiscoveryUnavailable(error)).toBe(true)
  expect(isNativeRefreshAuthRejection(error)).toBe(false)
  expect(discoveries).toBe(1)
  expect(logs.join('\n')).toMatch(/agent discovery failed/)

  await expect(auth.signIn(AGENT_URL)).rejects.toMatchObject({ cloudDiscoveryUnavailable: true })
  expect(exchanged).toEqual([])
})

test('N3: an explicit sign-in with no portal session surfaces the sign-in prompt, not a transient error', async () => {
  const { auth, exchanged } = makeAuth({
    discover: async () => {
      throw Object.assign(new Error('signed out'), { needsCloudLogin: true })
    }
  })

  await expect(auth.signIn(AGENT_URL)).rejects.toMatchObject({ needsCloudLogin: true })
  expect(exchanged).toEqual([])
})

// --- stale async: late discoveries and exchanges ---

test('an older discovery that lands after a newer one is dropped: a stale snapshot cannot re-bind a URL', () => {
  const { auth, registry } = makeAuth()

  const older = auth.beginDiscovery()
  const newer = auth.beginDiscovery()

  auth.reconcileDiscovered([{ id: 'agt_new', dashboardUrl: AGENT_URL }], newer)
  auth.reconcileDiscovered([{ id: 'agt_old', dashboardUrl: AGENT_URL }], older)

  expect(registry.bindingFor(AGENT_URL)?.agentId).toBe('agt_new')
})

test('agent sign-in never stores a bearer for a binding re-bound while its exchange was in flight', async () => {
  let auth: ReturnType<typeof makeAuth>['auth']

  const made = makeAuth({
    exchange: async agentId => {
      // A Settings refresh lands mid-flight and moves the URL to another agent.
      auth.reconcileDiscovered([{ id: 'agt_new', dashboardUrl: AGENT_URL }])

      return agentTokens({ userId: agentId })
    }
  })

  auth = made.auth
  auth.reconcileDiscovered([{ id: 'agt_old', dashboardUrl: AGENT_URL }])

  await expect(auth.signIn(AGENT_URL)).rejects.toThrow(CLOUD_AGENT_NOT_FOUND_MESSAGE)
  expect(made.stored.get(AGENT_URL)).toBeUndefined()
})

test('a sign-out during an in-flight exchange never stores the bearer it returns', async () => {
  let auth: ReturnType<typeof makeAuth>['auth']

  const made = makeAuth({
    exchange: async agentId => {
      // The user signs out while the portal is still answering.
      auth.logout()

      return agentTokens({ userId: agentId })
    }
  })

  auth = made.auth
  auth.reconcileDiscovered([{ id: 'agt_1', dashboardUrl: AGENT_URL }])

  await expect(auth.signIn(AGENT_URL, 'agt_1')).rejects.toThrow(/signed out/i)
  expect(made.stored.get(AGENT_URL)).toBeUndefined()
})

test('a Light selection is refused when another window signs out while its agents are being checked', async () => {
  const { auth } = makeAuth()
  auth.reconcileDiscovered([{ id: 'agt_1', dashboardUrl: AGENT_URL }])
  const pick = { id: 'agt_1', name: 'Research', dashboardUrl: AGENT_URL }

  const select = (check: () => Promise<unknown>) =>
    prepareCloudSelection(
      { mode: 'cloud', remoteUrl: AGENT_URL, remoteAuthMode: 'oauth', cloudName: pick.name, cloudSelection: [pick] },
      auth.sessionBindings(),
      check
    )

  const registry = normalizeRegistry({ connections: [] })
  expect((await select(async () => undefined))(registry).primary).not.toBe(registry.primary)
  const signedOut = await select(async () => auth.logout())
  expect(auth.isBindingCurrent(AGENT_URL, 'agt_1')).toBe(true)
  expect(() => signedOut(registry)).toThrow(/unavailable/)
})
