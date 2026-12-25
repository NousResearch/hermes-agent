import { expect, it, vi } from 'vitest'

import { createPortalConnectorRules } from './portal-connector-rules'
import type { PortalPersonDeps } from './portal-person-request'

const url = 'https://portal.test/api/v1/connectors/policy'
const grants = { accounts: [], agents: [{ id: 'inst_1' }] }
const gmail = { agentId: 'inst_1', connector: 'gmail' }
const tools = { ...gmail, disabledTools: ['GMAIL_SEND_EMAIL'], expectedRevision: 'r1' }

/** A Portal refusal as the transport reports it. */
const refusal = (statusCode: number, body: { detail?: string; error?: string }) =>
  Object.assign(new Error(`${statusCode}: ${JSON.stringify(body)}`), { body: JSON.stringify(body), statusCode })

function portal(...logins: (null | string)[]) {
  const request = vi.fn<PortalPersonDeps['request']>()
  const accessToken = vi.fn(async () => (logins.length > 1 ? logins.shift()! : logins[0]))

  return {
    accessToken,
    request,
    rules: createPortalConnectorRules({ accessToken, portalBaseUrl: () => 'https://portal.test', request })
  }
}

const writes = (request: ReturnType<typeof portal>['request']) =>
  request.mock.calls.filter(([, options]) => options.method === 'PUT')

it('saves one app’s tools and names no other app, renewing a refused login once', async () => {
  const { request, rules } = portal('old', 'new')
  const body = { expectedRevision: 'r1', scope: 'member', tools: { gmail: ['GMAIL_SEND_EMAIL'] } }

  request
    .mockResolvedValueOnce(grants)
    .mockRejectedValueOnce(refusal(401, { error: 'invalid_token' }))
    .mockResolvedValueOnce({ effective: {}, revision: 'r2' })
  expect(await rules.saveTools(tools)).toEqual({ kind: 'saved', revision: 'r2' })
  expect(writes(request)).toEqual([
    [url, { bearer: 'old', body, method: 'PUT' }],
    [url, { bearer: 'new', body, method: 'PUT' }]
  ])
})

it('writes nothing for an agent of someone else, and stays with the login it checked', async () => {
  const other = portal('person')

  other.request.mockResolvedValue({ accounts: [], agents: [{ id: 'inst_9' }] })
  expect(await other.rules.saveTools(tools)).toEqual({ kind: 'not-yours' })
  expect(await other.rules.turnAppOn(gmail)).toEqual({ kind: 'not-yours' })
  expect(writes(other.request)).toEqual([])

  // The person signs in as B between the check and the write.
  const { request, rules } = portal('A', 'B')

  request.mockResolvedValueOnce(grants).mockResolvedValueOnce({ revision: 'r2' })
  await rules.saveTools(tools)
  expect(request.mock.calls.map(([, { bearer }]) => bearer)).toEqual(['A', 'A'])
})

it.each([
  [{ mode: 'deny', disabledConnectors: ['gmail', 'slack'], tools: {} }, { disabledConnectors: ['slack'] }],
  [{ mode: 'allow', connectors: ['slack'], tools: {} }, { connectors: ['slack', 'gmail'] }],
  [{ mode: 'deny-all' }, { connectors: ['gmail'] }],
  [{ mode: 'unrestricted' }, { disabledConnectors: [] }]
])('turns one app on and leaves the others as the Portal has them (%j)', async (own, list) => {
  const { request, rules } = portal('person')
  const org = { body: { mode: 'deny', disabledConnectors: ['notion'], tools: {} }, kind: 'org', revision: 'org' }

  request
    .mockResolvedValueOnce(grants)
    .mockResolvedValueOnce({ layers: [org, { body: own, kind: 'member', revision: 'r1' }] })
    .mockResolvedValueOnce({ revision: 'r2' })
  expect(await rules.turnAppOn(gmail)).toEqual({ kind: 'saved', revision: 'r2' })
  expect(writes(request)).toEqual([
    [url, { bearer: 'person', body: { ...list, expectedRevision: 'r1', scope: 'member' }, method: 'PUT' }]
  ])
})

it('tells changed rules from every other refusal, and never repeats what the Portal answered', async () => {
  const { request, rules } = portal('person')
  const failed = /^Nous Portal did not save the connector rules\.$/

  request.mockResolvedValueOnce(grants).mockRejectedValueOnce(refusal(409, { error: 'policy_changed' }))
  expect(await rules.saveTools(tools)).toEqual({ kind: 'conflict' })
  request.mockResolvedValueOnce(grants).mockRejectedValueOnce(refusal(409, { error: 'org_required' }))
  await expect(rules.saveTools(tools)).rejects.toThrow(failed)
  request.mockResolvedValueOnce(grants).mockRejectedValueOnce(refusal(403, { detail: 'ceo@example.org' }))
  await expect(rules.saveTools(tools)).rejects.toThrow(failed)
  await expect(portal(null).rules.saveTools(tools)).rejects.toThrow(failed)
})
