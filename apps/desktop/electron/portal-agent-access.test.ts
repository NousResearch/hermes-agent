import { describe, expect, it, vi } from 'vitest'

import { createPortalAgentAccess, type PortalAgentAccessDeps } from './portal-agent-access'

const base = 'https://portal.test/api/v1/grants'
const permissions = { delete: false, read: true, watch: true, write: false }
const change = { accountId: 'acct_1', agentId: 'inst_1', permissions, profile: 'work' }
const account = { connector: 'gmail', id: 'acct_1', label: 'Work', mailbox: null, named: true, usable: false }
const profile = { accounts: { acct_1: permissions }, customized: false, profile: 'default' }
const agent = {
  createdAt: '2026-06-01T00:00:00.000Z',
  id: 'inst_1',
  kind: 'install',
  name: 'Laptop',
  profiles: [profile],
  revoked: false
}

function portal(token: null | string = 'person', renewed = token) {
  const request = vi.fn<PortalAgentAccessDeps['request']>()
  const access = createPortalAgentAccess({
    accessToken: async options => (options?.forceRefresh ? renewed : token),
    agentIdFor: url => (url === 'https://box.test' ? 'cloud_1' : null),
    portalBaseUrl: () => 'https://portal.test',
    request
  })

  return { access, request }
}

describe('agent access', () => {
  it('reads only access data and changes one profile with the person’s login', async () => {
    const { access, request } = portal()

    request
      .mockResolvedValueOnce({ accounts: [{ ...account, private: true }], agents: [agent], token: 'person' })
      .mockResolvedValueOnce({ applied: 'applying' })
      .mockResolvedValueOnce({ applied: 'now' })
    expect(await access.read()).toEqual({ accounts: [account], agents: [agent], kind: 'access' })
    expect(await access.set(change)).toBe('applying')
    expect(await access.followDefault('inst_1', 'work')).toBe('now')
    expect(request.mock.calls).toEqual([
      [base, { bearer: 'person', method: 'GET' }],
      [
        `${base}/agents/inst_1/profiles/work/accounts/acct_1`,
        { bearer: 'person', body: { permissions }, method: 'PUT' }
      ],
      [`${base}/agents/inst_1/profiles/work`, { bearer: 'person', method: 'DELETE' }]
    ])
  })

  it('hides access without a suitable login or when off, but reports failed reads and writes', async () => {
    const guest = portal(null)

    expect(await guest.access.read()).toEqual({ kind: 'signed-out' })
    await expect(guest.access.set(change)).rejects.toThrow()
    expect(guest.request).not.toHaveBeenCalled()

    const { access, request } = portal()

    request
      .mockRejectedValueOnce({ statusCode: 403 })
      .mockRejectedValueOnce({ statusCode: 502 })
      .mockRejectedValue({ statusCode: 404 })
    expect(await access.read()).toEqual({ kind: 'signed-out' })
    await expect(access.read()).rejects.toThrow('could not be reached')
    expect(await access.read()).toEqual({ kind: 'off' })
    await expect(access.set(change)).rejects.toThrow('could not be reached')
    await expect(access.followDefault('inst_1', 'work')).rejects.toThrow('could not be reached')
  })

  it('renews a refused login once, and is signed out when that does not help', async () => {
    const { access, request } = portal('old', 'new')

    request.mockRejectedValueOnce({ statusCode: 401 }).mockResolvedValueOnce({ accounts: [], agents: [] })
    expect(await access.read()).toEqual({ accounts: [], agents: [], kind: 'access' })
    expect(request.mock.calls.map(([, { bearer }]) => bearer)).toEqual(['old', 'new'])
    request.mockRejectedValue({ statusCode: 401 })
    expect(await access.read()).toEqual({ kind: 'signed-out' })
    expect(await portal('same').access.agentsAt(['https://box.test', 'https://other.test'])).toEqual(['cloud_1', null])
  })

  it('keeps what a broken answer says out of the error, and one odd profile name out of the way', async () => {
    const { access, request } = portal()

    request.mockRejectedValueOnce(new Error('Invalid JSON from https://portal.test: {"mailbox":"ceo@example.org"'))
    await expect(access.read()).rejects.not.toThrow('ceo@example.org')
    request.mockResolvedValueOnce({
      accounts: [],
      agents: [{ ...agent, profiles: [profile, { ...profile, profile: 'My Bot' }] }]
    })
    expect(await access.read()).toMatchObject({ agents: [{ profiles: [{ profile: 'default' }] }] })
  })

  it('rejects incomplete permissions and unknown write results instead of guessing', async () => {
    const { access, request } = portal()
    const incomplete = { ...profile, accounts: { acct_1: { read: true } } }

    request
      .mockResolvedValueOnce({ accounts: [account], agents: [{ ...agent, profiles: [incomplete] }] })
      .mockResolvedValue({ applied: 'later' })
    await expect(access.read()).rejects.toThrow()
    await expect(access.set(change)).rejects.toThrow()
  })

  it('sends nothing for invalid paths, default following itself or watch without read', async () => {
    const { access, request } = portal()

    request.mockResolvedValue({ applied: 'now' })
    await expect(access.set({ ...change, agentId: '../requests' })).rejects.toThrow()
    await expect(access.set({ ...change, accountId: 'acct_1?extra' })).rejects.toThrow()
    await expect(access.followDefault('inst_1', '..')).rejects.toThrow()
    await expect(access.followDefault('inst_1', 'default')).rejects.toThrow()
    await expect(access.set({ ...change, permissions: { ...permissions, read: false } })).rejects.toThrow()
    expect(request).not.toHaveBeenCalled()
  })
})
