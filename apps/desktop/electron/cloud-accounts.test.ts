/**
 * Behaviour tests for Desktop's multi-account Hermes Cloud sessions: keying by person + team,
 * a second sign-in to the same key replacing its tokens, per-account isolation of bindings,
 * the legacy single-session migration, and revoke-on-remove. All I/O is injected.
 */

import { EventEmitter } from 'node:events'

import { expect, test } from 'vitest'

import { accountTokenKey, createDesktopAccounts } from './cloud-accounts'
import type { NativeTokenSet } from './native-oauth'

const PORTAL = 'https://portal.example.test'
const norm = (url: string) => String(url).trim().replace(/\/+$/, '')

function jwt(claims: Record<string, unknown>): string {
  const part = (value: unknown) => Buffer.from(JSON.stringify(value)).toString('base64url')

  return `${part({ alg: 'none' })}.${part({ exp: Math.floor(Date.now() / 1000) + 3600, ...claims })}.sig`
}

function fileIo(files: Map<string, string>, name: string) {
  return {
    readText: () => {
      const text = files.get(name)

      if (text === undefined) {
        throw new Error('ENOENT')
      }

      return text
    },
    writeText: (text: string) => void files.set(name, text)
  }
}

function makeFakeServerFactory() {
  const state: any = { handler: null }

  const createServer: any = (handler: any) => {
    state.handler = handler
    const server: any = new EventEmitter()
    server.listen = (_port: number, _host: string, cb: () => void) => cb()
    server.address = () => ({ address: '127.0.0.1', family: 'IPv4', port: 51999 })
    server.close = () => undefined

    return server
  }

  return { createServer, state }
}

function harness(initial: Record<string, NativeTokenSet> = {}) {
  const store = new Map<string, NativeTokenSet>(Object.entries(initial))
  const files = new Map<string, string>()
  const posts: Array<{ url: string; body: any }> = []
  const exchanges: Array<{ subject: string; audience: string }> = []
  const listings = new Map<string, any>()
  const { createServer, state } = makeFakeServerFactory()
  let nextAccess = ''
  const agentTokens = new Map<string, NativeTokenSet>()

  const accounts = createDesktopAccounts({
    portalBaseUrl: () => PORTAL,
    normalizeKey: norm,
    tokens: {
      load: key => store.get(norm(key)) ?? null,
      store: (key, tokens) => void store.set(norm(key), tokens),
      clear: key => void store.delete(norm(key)),
      keys: () => [...store.keys()]
    },
    agentTokens: {
      store: (url, tokens) => void agentTokens.set(norm(url), tokens),
      clear: url => void agentTokens.delete(norm(url)),
      load: url => agentTokens.get(norm(url)) ?? null,
      urls: () => [...agentTokens.keys()]
    },
    meta: fileIo(files, 'meta'),
    registryIo: id => fileIo(files, `registry:${id}`),
    legacyRegistryIo: () => (files.has('legacy-registry') ? fileIo(files, 'legacy-registry') : null),
    postJson: async (url, body: any) => {
      posts.push({ url, body })

      if (url.endsWith('/api/oauth/token') && body.grant_type === 'authorization_code') {
        return { access_token: nextAccess, refresh_token: `rt-${nextAccess.length}-${posts.length}`, expires_in: 900 }
      }

      if (url.endsWith('/api/oauth/token') && body.audience) {
        exchanges.push({ subject: body.subject_token, audience: body.audience })

        return { access_token: `agent-${body.audience}`, expires_in: 900 }
      }

      return {}
    },
    fetchJson: async (_url, _token, opts) => listings.get(opts.bearer) ?? { agents: [] },
    openExternal: async url => {
      const parsed = new URL(url)
      queueMicrotask(() =>
        state.handler(
          { url: `/callback?code=c&state=${parsed.searchParams.get('state')}` },
          { writeHead: () => undefined, end: () => undefined }
        )
      )
    },
    createServer
  })

  const signIn = async (claims: Record<string, unknown>) => {
    nextAccess = jwt(claims)

    return accounts.addAccount()
  }

  return { accounts, store, files, posts, exchanges, listings, agentTokens, signIn, access: () => nextAccess }
}

test('each person + team is its own account under its own token-store key', async () => {
  const h = harness()

  const a = await h.signIn({ sub: 'u1', org_id: 'org-a', scope: 'agents:read agents:connect agents:write', email: 'a@x' })
  const b = await h.signIn({ sub: 'u1', org_id: 'org-b', scope: 'agents:read agents:connect' })

  expect(a.account?.id).toBe('u1:org-a')
  expect(b.account?.id).toBe('u1:org-b')
  expect(h.accounts.list().map(x => x.id).sort()).toEqual(['u1:org-a', 'u1:org-b'])
  expect(h.store.has(norm(accountTokenKey(PORTAL, 'u1:org-a')))).toBe(true)
  expect(h.store.has(norm(accountTokenKey(PORTAL, 'u1:org-b')))).toBe(true)
  expect(h.accounts.get('u1:org-a')!.describe()).toMatchObject({ canCreate: true, label: 'a@x', source: 'desktop' })
  expect(h.accounts.get('u1:org-b')!.describe().canCreate).toBe(false)
})

test('a second sign-in landing on an existing account replaces its tokens', async () => {
  const h = harness()

  await h.signIn({ sub: 'u1', org_id: 'org-a', scope: 'agents:read' })
  const first = h.accounts.get('u1:org-a')!.session.storedTokens()!.accessToken
  await h.signIn({ sub: 'u1', org_id: 'org-a', scope: 'agents:read agents:write', v: 2 })

  expect(h.accounts.list()).toHaveLength(1)
  expect(h.accounts.get('u1:org-a')!.session.storedTokens()!.accessToken).not.toBe(first)
  expect(h.accounts.get('u1:org-a')!.describe().canCreate).toBe(true)
})

test("an account's binding never mints for another account", async () => {
  const h = harness()

  await h.signIn({ sub: 'u1', org_id: 'org-a', scope: 'agents:read agents:connect' })
  const accessA = h.access()
  await h.signIn({ sub: 'u2', org_id: 'org-b', scope: 'agents:read agents:connect' })
  const accessB = h.access()

  h.listings.set(accessA, { agents: [{ id: 'm-a', name: 'A', status: 'RUNNING', dashboardUrl: 'https://a.example' }] })
  h.listings.set(accessB, { agents: [] })

  const a = h.accounts.get('u1:org-a')!
  const b = h.accounts.get('u2:org-b')!
  a.auth.reconcileDiscovered((await a.list()).machines)
  b.auth.reconcileDiscovered((await b.list()).machines)

  await expect(b.auth.signIn('https://a.example')).rejects.toThrow(/Could not find this agent/)
  expect(h.exchanges).toEqual([])

  await a.auth.signIn('https://a.example')
  expect(h.exchanges).toEqual([{ subject: accessA, audience: 'agent:m-a' }])
})

test('the single session earlier builds stored under the portal URL moves to its account key', () => {
  const legacy: NativeTokenSet = {
    accessToken: jwt({ sub: 'u9', org_id: 'org-z' }),
    refreshToken: 'rt-legacy',
    expiresAt: Math.floor(Date.now() / 1000) + 600,
    provider: 'hermes-desktop',
    userId: ''
  }

  const h = harness({ [PORTAL]: legacy })
  h.files.set('legacy-registry', JSON.stringify({ version: 2, orgId: 'org-z', agents: { 'https://z.example': { agentId: 'm-z', confirmedAt: 1 } } }))

  expect(h.accounts.list().map(a => a.id)).toEqual(['u9:org-z'])
  expect(h.store.has(PORTAL)).toBe(false)
  expect(h.store.get(norm(accountTokenKey(PORTAL, 'u9:org-z')))?.refreshToken).toBe('rt-legacy')
  expect(h.accounts.get('u9:org-z')!.registry.agentIdFor('https://z.example')).toBe('m-z')
})

test('removing an account revokes its refresh token and forgets only its bindings and bearers', async () => {
  const h = harness()

  await h.signIn({ sub: 'u1', org_id: 'org-a', scope: 'agents:connect' })
  const accessA = h.access()
  await h.signIn({ sub: 'u2', org_id: 'org-b', scope: 'agents:connect' })
  const accessB = h.access()
  h.listings.set(accessA, { agents: [{ id: 'm-a', name: 'A', status: 'RUNNING', dashboardUrl: 'https://a.example' }] })
  h.listings.set(accessB, { agents: [{ id: 'm-b', name: 'B', status: 'RUNNING', dashboardUrl: 'https://b.example' }] })

  for (const id of ['u1:org-a', 'u2:org-b']) {
    const account = h.accounts.get(id)!
    account.auth.reconcileDiscovered((await account.list()).machines)
    await account.auth.signIn(id === 'u1:org-a' ? 'https://a.example' : 'https://b.example')
  }

  const refresh = h.accounts.get('u1:org-a')!.session.storedTokens()!.refreshToken
  await h.accounts.removeAccount('u1:org-a')

  expect(h.posts.at(-1)).toEqual({ url: `${PORTAL}/api/oauth/revoke`, body: { token: refresh, client_id: 'hermes-desktop' } })
  expect(h.accounts.list().map(a => a.id)).toEqual(['u2:org-b'])
  expect(h.agentTokens.has('https://a.example')).toBe(false)
  expect(h.agentTokens.has('https://b.example')).toBe(true)
})
