import { expect, it, vi } from 'vitest'

import { type ConnectionRegistry, normalizeConnectionInput, normalizeRegistry } from './connection-registry'
import { dialUrlRoute, followEditedGateway, routeAfterEdit, saveGatewayEdit } from './connection-route-follow'
import { resolveDesktopRemoteRoute } from './desktop-remote-route'

const URL = 'https://gateway.example.invalid'
const token = { encoding: 'plain', value: 'saved-token' }
const signIn = { authMode: 'oauth', token: undefined }

const list = (gateway: Record<string, unknown> = {}, more: Record<string, unknown>[] = [], primary = 'gw') =>
  normalizeRegistry({
    version: 2,
    primary,
    connections: [
      { id: 'local', kind: 'local', label: 'This device' },
      { id: 'gw', kind: 'remote', label: 'Gateway', url: URL, authMode: 'token', token, ...gateway },
      ...more
    ]
  })

const stale = (url = `${URL}/`): Record<string, any> => ({
  mode: 'remote',
  remote: { url, authMode: 'oauth' },
  profiles: { research: { mode: 'remote', url: 'https://research.example.invalid', authMode: 'oauth' } }
})

const row = (registry: ConnectionRegistry) => registry.connections.find(c => c.id === 'gw')!
const same = (secret: unknown) => secret

function disk(config = stale()) {
  const state = { config, registry: null as ConnectionRegistry | null }

  const io = {
    readConfig: () => state.config,
    writeConfig: (next: Record<string, any>) => {
      state.config = next
    },
    writeRegistry: (next: ConnectionRegistry) => {
      state.registry = next
    },
    encode: same,
    log: vi.fn()
  }

  return { state, io }
}

it.each([
  ['edited', list(signIn), 'gw'],
  [
    'added',
    normalizeRegistry({ version: 2, connections: [{ id: 'local', kind: 'local', label: 'This device' }] }),
    'local'
  ]
])('a token saved for an %s gateway is what the next launch dials', async (_name, before, primary) => {
  const { io, state } = disk()
  await saveGatewayEdit(row(list()), before, io)

  expect(state.registry?.primary).toBe(primary)
  expect(resolveDesktopRemoteRoute({ config: state.config, registry: state.registry! })).toMatchObject({
    authMode: 'token',
    source: 'settings',
    token
  })
  expect(state.config.profiles).toEqual(stale().profiles)
})

it('stores the carried token and headers the way Desktop stores its own', () => {
  const headers = { 'CF-Access': { encoding: 'plain', value: 'access' } }
  const encode = (secret: any) => ({ encoding: 'safeStorage', value: `sealed:${secret.value}` })

  expect(routeAfterEdit(stale(), undefined, row(list({ headers })), encode)?.remote).toEqual({
    url: `${URL}/`,
    authMode: 'token',
    token: { encoding: 'safeStorage', value: 'sealed:saved-token' },
    headers: { 'CF-Access': { encoding: 'safeStorage', value: 'sealed:access' } }
  })
})

it.each([
  ['another gateway', stale('https://other.example.invalid')],
  ['the same host under another path', stale(`${URL}/Team`)],
  ['a local route', { mode: 'local', remote: { url: URL } }],
  ['an SSH route', { mode: 'ssh', remote: { host: 'box.example.invalid' } }]
])('leaves %s alone', (_name, config) => {
  expect(routeAfterEdit(config, undefined, row(list()), same)).toBeNull()
})

it('paths that differ only in case are different gateways', () => {
  expect(routeAfterEdit(stale(`${URL}/Team`), undefined, row(list({ url: `${URL}/team` })), same)).toBeNull()
})

it('new proxy headers reach a route that signs in, and leave its sign-in alone', () => {
  const headers = { 'CF-Access': { encoding: 'plain', value: 'rotated' } }
  const next = routeAfterEdit(stale(), row(list(signIn)), row(list({ ...signIn, headers })), same)
  expect(next?.remote).toEqual({ url: `${URL}/`, authMode: 'oauth', headers })
})

it('a secret Desktop may not store fails the save before either file changes', async () => {
  const { io, state } = disk()

  const encode = () => {
    throw new Error('no keyring')
  }

  await expect(saveGatewayEdit(row(list()), list(signIn), { ...io, encode })).rejects.toThrow('no keyring')
  expect(state).toEqual({ config: stale(), registry: null })

  // The Webapp already saved its edit, so that one is only logged.
  followEditedGateway(list(signIn), list(), 'gw', { ...io, encode })
  expect(state.config).toEqual(stale())
  expect(io.log).toHaveBeenCalledWith(expect.stringContaining('no keyring'))
})

it('editing one header keeps those only the route has, whatever their case', async () => {
  const plain = (value: string) => ({ encoding: 'plain', value })
  const headers = { 'X-Proxy': plain('proxy'), 'x-team': plain('old'), 'X-Gone': plain('gone') }
  const { io, state } = disk({ mode: 'remote', remote: { url: URL, authMode: 'token', token, headers } })
  const before = list({ headers: { 'X-Team': plain('old'), 'x-gone': plain('gone') } })
  await saveGatewayEdit(row(list({ headers: { 'X-Team': plain('new') } })), before, io)

  expect(resolveDesktopRemoteRoute({ config: state.config, registry: state.registry! })).toMatchObject({
    headers: { 'X-Proxy': plain('proxy'), 'X-Team': plain('new') }
  })
  expect(Object.keys(state.config.remote.headers)).toEqual(['X-Proxy', 'X-Team'])
})

it('adding a gateway that signs in keeps the headers only the route has', () => {
  const plain = (value: string) => ({ encoding: 'plain', value })
  const config = { mode: 'remote', remote: { url: URL, authMode: 'oauth', headers: { 'X-Proxy': plain('proxy') } } }
  const added = row(list({ ...signIn, headers: { 'X-Team': plain('team') } }))
  expect(routeAfterEdit(config, undefined, added, same)?.remote).toEqual({
    url: URL,
    authMode: 'oauth',
    headers: { 'X-Proxy': plain('proxy'), 'X-Team': plain('team') }
  })
})

it('a token the Webapp saved that cannot be read leaves a working sign-in alone', () => {
  const { io, state } = disk()
  followEditedGateway(list(signIn), list(), 'gw', { ...io, encode: () => null })
  expect(state.config).toEqual(stale())
  expect(io.log).toHaveBeenCalledWith(expect.stringContaining('cannot be read'))
})

it('removing one header stores no other secret again', () => {
  const plain = (value: string) => ({ encoding: 'plain', value })
  const sealed = (value: string) => ({ encoding: 'safeStorage', value })
  const before = row(list({ headers: { 'CF-Id': plain('id'), 'CF-Secret': plain('secret') } }))
  const after = row(list({ headers: { 'CF-Id': plain('id') } }))
  const headers = { 'cf-id': sealed('id'), 'CF-Secret': sealed('secret') }
  const config = { mode: 'remote', remote: { url: URL, authMode: 'token', token: sealed('token'), headers } }

  const encode = () => {
    throw new Error('no keyring')
  }

  expect(routeAfterEdit(config, before, after, encode)?.remote).toEqual({
    url: URL,
    authMode: 'token',
    token: sealed('token'),
    headers: { 'CF-Id': sealed('id') }
  })
})

it.each(['oauth', 'token'])('a new token takes the headers saved with it to a route using %s', authMode => {
  const access = (value: string) => ({ 'CF-Access': { encoding: 'plain', value } })
  const config = { mode: 'remote', remote: { url: URL, authMode, headers: access('old') } }
  const before = row(list({ headers: access('rotated'), token: { encoding: 'plain', value: 'previous' } }))
  const next = routeAfterEdit(config, before, row(list({ headers: access('rotated') })), same)
  expect(next?.remote).toEqual({ url: URL, authMode: 'token', token, headers: access('rotated') })
})

it('a secret that cannot be read never replaces the one the route has', () => {
  const headers = { 'CF-Access': { encoding: 'safeStorage', value: 'locked' } }
  const working = { 'CF-Access': { encoding: 'plain', value: 'works' } }
  const config = { mode: 'remote', remote: { url: URL, authMode: 'oauth', headers: working } }
  const encode = (secret: any) => (secret.encoding === 'plain' ? secret : null)
  const next = routeAfterEdit(config, row(list({ ...signIn, headers })), row(list({ headers })), encode)
  expect(next?.remote).toEqual({ url: URL, authMode: 'token', token, headers: working })
})

it('a rename or a switch to sign-in keeps the working route', async () => {
  const headers = { 'CF-Access': { encoding: 'plain', value: 'newer' } }
  const working = { mode: 'remote', remote: { url: URL, authMode: 'token', token, headers } }

  for (const [entry, config] of [
    [row(list({ label: 'Renamed' })), stale()],
    [row(list(signIn)), working]
  ] as const) {
    const { io, state } = disk(config)
    await saveGatewayEdit(entry, list(), io)
    expect(state.config).toEqual(config)
    expect(row(state.registry!)).toEqual(entry)
  }
})

it('renaming a gateway stored with a trailing slash is still only a rename', async () => {
  const { io, state } = disk()
  const before = list({ url: `${URL}/` })
  const renamed = normalizeConnectionInput({ ...row(before), label: 'Renamed' }, before)
  expect([row(before).url, renamed.url]).toEqual([`${URL}/`, URL])
  await saveGatewayEdit(renamed, before, io)
  expect(state.config).toEqual(stale())
})

it('a failed list write restores the route', async () => {
  const { io, state } = disk()

  const writeRegistry = () => {
    throw new Error('disk full')
  }

  await expect(saveGatewayEdit(row(list()), list(signIn), { ...io, writeRegistry })).rejects.toThrow('disk full')
  expect(state.config).toEqual(stale())
})

it('a token changed by the Webapp reaches the route, a rename does not', () => {
  const { io, state } = disk()
  followEditedGateway(list(), list({ label: 'Renamed' }), 'gw', io)
  expect(state.config).toEqual(stale())
  followEditedGateway(list(signIn), list(), 'gw', io)
  expect(state.config.remote).toMatchObject({ authMode: 'token', token })
})

it('a gateway the Webapp saved again under a new id reaches the route', () => {
  const { io, state } = disk({
    mode: 'remote',
    remote: { url: URL, authMode: 'token', token: { encoding: 'plain', value: 'old' } }
  })
  const before = normalizeRegistry({ version: 2, connections: [{ id: 'local', kind: 'local', label: 'This device' }] })
  followEditedGateway(before, list(), 'gw', io)
  expect(state.config.remote.token).toEqual(token)
})

// --- files that already disagree -------------------------------------------

const refused = Object.assign(new Error('not signed in'), { needsOauthLogin: true })

function dialing(
  registry: ConnectionRegistry,
  failure: Error | null = refused,
  tokenFailure: Error | null = null,
  hasSignIn = false
) {
  const dial = vi.fn(async (route: any) => {
    if (route.authMode === 'oauth' && failure) {
      throw failure
    }

    return { authMode: route.authMode, token: route.token }
  })

  const verify = async () => {
    if (tokenFailure) {
      throw tokenFailure
    }
  }

  const route = resolveDesktopRemoteRoute({ config: stale(), registry }) as Parameters<typeof dialUrlRoute>[0]

  return {
    dial,
    connection: dialUrlRoute(route, registry, { dial, hasSignIn: async () => hasSignIn, verify, log: vi.fn() })
  }
}

it('uses the saved token when the gateway refuses the sign-in', async () => {
  await expect(dialing(list()).connection).resolves.toMatchObject({ authMode: 'token', connectionId: 'gw', token })
})

it('keeps a sign-in that works', async () => {
  const { connection, dial } = dialing(list(), null)
  await expect(connection).resolves.toMatchObject({ authMode: 'oauth' })
  expect(dial).toHaveBeenCalledOnce()
})

it.each([
  ['the gateway cannot be reached', list(), new Error('timeout'), null, false],
  ['the saved token is refused too', list(), refused, Object.assign(new Error('401'), { statusCode: 401 }), false],
  ['a stored sign-in is refused', list(), refused, null, true],
  ['the saved gateway signs in as well', list(signIn), refused, null, false],
  ['no saved gateway has this address', list({ url: 'https://other.example.invalid' }), refused, null, false]
])('reports the original error when %s', async (_name, registry, failure, tokenFailure, hasSignIn) => {
  await expect(dialing(registry, failure, tokenFailure, hasSignIn).connection).rejects.toBe(failure)
})

it('a timeout while checking the token stays a timeout, so startup retries', async () => {
  const timeout = new Error('timeout')
  await expect(dialing(list(), refused, timeout).connection).rejects.toBe(timeout)
})

it('with two rows for one address, only the primary one is used', async () => {
  const other = { encoding: 'plain', value: 'other-account' }
  const twin = [{ id: 'twin', kind: 'remote', label: 'Twin', url: URL, authMode: 'token', token: other }]
  await expect(dialing(list({}, twin, 'twin')).connection).resolves.toMatchObject({
    connectionId: 'twin',
    token: other
  })
  await expect(dialing(list({}, twin, 'local')).connection).rejects.toBe(refused)
  await expect(dialing(list(signIn, twin)).connection).rejects.toBe(refused)
})
