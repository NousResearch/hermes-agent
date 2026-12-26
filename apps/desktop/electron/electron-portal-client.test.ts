import { describe, expect, it } from 'vitest'

import type { JsonCacheValue } from './api-transport'
import { createElectronPortalClient, PortalRateLimitError } from './electron-portal-client'

const REQUEST = {
  accounts: [{ id: 'acct_1', label: 'work', mailbox: 'sid@example.com' }],
  agent: { id: 'inst_1', name: 'soc2-violator' },
  connector: 'gmail',
  permissions: { delete: false, read: true, watch: false, write: false },
  request_id: 'gr_1',
  status: 'pending'
}

const OVERVIEW = {
  accounts: [{ connector: 'gmail', id: 'acct_1', label: 'Work', mailbox: 'sid@example.com', named: true, usable: true }],
  agents: [
    {
      createdAt: '2026-12-24T00:00:00Z',
      id: 'inst_1',
      kind: 'install',
      name: 'Laptop',
      profiles: [{ accounts: { acct_1: REQUEST.permissions }, customized: true, profile: 'default' }],
      revoked: false
    }
  ]
}

function portal({
  answered = false,
  error,
  refreshed,
  token = 'person'
}: {
  answered?: boolean
  error?: Error
  refreshed?: null | string
  token?: null | string
} = {}) {
  const calls: string[] = []
  const opened: string[] = []
  let activeToken = token

  const client = createElectronPortalClient({
    accessToken: async options => {
      if (options?.forceRefresh) {
        activeToken = refreshed ?? null
      }

      return activeToken
    },
    agentIdFor: url => (url === 'https://cloud.test' ? 'hosted_1' : null),
    now: () => Date.parse('2026-12-25T00:00:00Z'),
    openExternal: async url => void opened.push(url),
    portalBaseUrl: () => 'https://portal.test',
    request: async (url, { bearer, body, method }): Promise<JsonCacheValue> => {
      const path = url.replace('https://portal.test', '')
      calls.push(`${method} ${path} ${JSON.stringify(body)}`)

      if (error) {
        throw error
      }

      if (bearer === 'expired') {
        throw Object.assign(new Error('401'), { statusCode: 401 })
      }

      if (bearer !== 'person') {
        throw Object.assign(new Error('403'), { statusCode: 403 })
      }

      if (path === '/api/v1/grants') {
        return OVERVIEW
      }

      if (path.startsWith('/api/v1/grants/agents/')) {
        return { applied: 'now' }
      }

      if (method === 'POST' && answered) {
        throw Object.assign(new Error('409'), { statusCode: 409 })
      }

      return method === 'POST'
        ? { status: url.endsWith('/deny') ? 'denied' : 'approved' }
        : { ...REQUEST, status: answered ? 'denied' : 'pending' }
    }
  })

  return { agentAccess: client.agentAccess, calls, client, grants: client.grants, opened }
}

const approval = { accountId: 'acct_1', permissions: REQUEST.permissions, requestId: 'gr_1' }

describe('ElectronPortalClient', () => {
  it('reads the accounts and approves one with the login of the person', async () => {
    const { calls, grants } = portal()

    expect(await grants.read('gr_1')).toMatchObject({
      request: { accounts: [{ id: 'acct_1' }], agentName: 'soc2-violator', connector: 'gmail' }
    })
    expect(await grants.approve(approval)).toBe('approved')
    expect(calls.at(-1)).toBe(
      `POST /api/v1/grants/requests/gr_1/approve ${JSON.stringify({ account_id: 'acct_1', permissions: REQUEST.permissions })}`
    )
  })

  it('refreshes once on 401 and succeeds with the renewed login', async () => {
    const { calls, grants } = portal({ refreshed: 'person', token: 'expired' })

    expect(await grants.read('gr_1')).toMatchObject({ kind: 'request', request: { connector: 'gmail' } })
    expect(calls).toHaveLength(2)
  })

  it('says signed-out when signed out or when login lacks grants scope, and approves nothing', async () => {
    const { calls, grants } = portal({ token: null })

    expect(await grants.read('gr_1')).toEqual({ kind: 'signed-out' })
    await expect(grants.approve(approval)).rejects.toThrow('Sign in')
    expect(calls).toEqual([])
    expect(await portal({ token: 'login from before grants:approve' }).grants.read('gr_1')).toEqual({
      kind: 'signed-out'
    })
  })

  it('scrubs raw transport errors so account mailboxes never leak, and handles 429 Retry-After', async () => {
    const leaked = Object.assign(new Error('500: {"mailbox":"sid.secret@example.com"}'), { statusCode: 500 })
    const failed = await portal({ error: leaked }).grants.read('gr_1').catch(e => e)
    expect(failed.message).not.toContain('sid.secret@example.com')

    const accessFailed = await portal({ error: leaked }).agentAccess.read().catch(e => e)
    expect(accessFailed.message).not.toContain('sid.secret@example.com')

    const limited = Object.assign(new Error('429: {"mailbox":"sid.secret@example.com"}'), {
      retryAfter: '17',
      statusCode: 429
    })
    const rateErr = await portal({ error: limited }).grants.approve(approval).catch(e => e)
    expect(rateErr).toBeInstanceOf(PortalRateLimitError)
    expect(rateErr.retryAfterSeconds).toBe(17)
    expect(rateErr.message).toBe('Too many tries. Try again in 17s.')
    expect(rateErr.message).not.toContain('sid.secret@example.com')
  })

  it('reads agent access, updates, revokes an agent, and blocks path traversal', async () => {
    const { agentAccess, calls, client } = portal()

    expect(await agentAccess.read()).toMatchObject({ kind: 'access', agents: [{ id: 'inst_1' }] })
    expect(client.hasCachedOwnedAgent('person', 'inst_1')).toBe(true)

    expect(
      await agentAccess.set({ accountId: 'acct_1', agentId: 'inst_1', permissions: REQUEST.permissions, profile: 'work' })
    ).toBe('now')
    expect(await agentAccess.followDefault('inst_1', 'work')).toBe('now')
    expect(await agentAccess.revokeAgent!('inst_1')).toBe('now')
    expect(client.hasCachedOwnedAgent('person', 'inst_1')).toBe(false)
    expect(calls.at(-1)).toBe('DELETE /api/v1/grants/agents/inst_1 undefined')

    await expect(agentAccess.followDefault('inst_1', 'default')).rejects.toThrow('Invalid agent access')
    await expect(agentAccess.revokeAgent!('../other')).rejects.toThrow('Invalid agent access')
    expect(await agentAccess.agentsAt(['https://cloud.test', 'https://other.test'])).toEqual(['hosted_1', null])

    const answering = (statusCode: number) =>
      portal({ error: Object.assign(new Error(String(statusCode)), { statusCode }) }).agentAccess.read()

    expect(await answering(404)).toEqual({ kind: 'off' })
    // The Portal could not tell whether limits are on. Saved as 'off', the controls would be hidden.
    await expect(answering(503)).rejects.toThrow("Can't reach Nous Portal")
  })

  it('reports the answer that stands when someone else answered first', async () => {
    expect(await portal({ answered: true }).grants.approve(approval)).toBe('denied')
  })

  it('opens the page of a request on its own Portal, and nothing that is not a request id', async () => {
    const { grants, opened } = portal({ token: null })

    expect(await grants.openPage('gr_1')).toBe('opened')

    for (const id of ['https://evil.test/grants/gr_1', '//evil.test', '../login', '@evil.test', undefined]) {
      await expect(grants.openPage(id)).rejects.toThrow('Not an access request id')
    }

    expect(opened).toEqual(['https://portal.test/grants/gr_1'])
  })

  it.each([
    ['https://portal.test/grants/gr_1', 'opened'],
    ['https://staging.portal.test/grants/gr_1', 'other-portal'],
    ['https://portal.test.evil.test/grants/gr_1', 'other-portal'],
    ['not an address', 'other-portal']
  ])('opens nothing for a request on another Portal (%s)', async (address, outcome) => {
    const { grants, opened } = portal({ token: null })

    expect(await grants.openPage('gr_1', address)).toBe(outcome)
    expect(opened).toEqual(outcome === 'opened' ? ['https://portal.test/grants/gr_1'] : [])
  })

  it('sends the login only to a request id, never to a path', async () => {
    const { calls, grants } = portal()

    await expect(grants.read('../../../connectors/policy')).rejects.toThrow('Not an access request id')
    expect(calls).toEqual([])
  })
})
