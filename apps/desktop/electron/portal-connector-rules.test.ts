import { expect, it, vi } from 'vitest'

import { createPortalConnectorRules } from './portal-connector-rules'
import type { PortalPersonDeps } from './portal-person-request'

const url = 'https://portal.test/api/v1/connectors/policy'
const tools = { connector: 'gmail', disabledTools: ['GMAIL_SEND_EMAIL'], expectedRevision: 'r1' }

function portal(token: null | string = 'person', renewed = token) {
  const request = vi.fn<PortalPersonDeps['request']>()
  const rules = createPortalConnectorRules({
    accessToken: async options => (options?.forceRefresh ? renewed : token),
    portalBaseUrl: () => 'https://portal.test',
    request
  })

  return { request, rules }
}

it('saves one app’s tools with the person’s login, renewed once, and names no other app', async () => {
  const { request, rules } = portal('old', 'new')
  const body = { expectedRevision: 'r1', scope: 'member', tools: { gmail: ['GMAIL_SEND_EMAIL'] } }

  request.mockRejectedValueOnce({ statusCode: 401 }).mockResolvedValueOnce({ effective: {}, revision: 'r2' })
  expect(await rules.saveTools(tools)).toEqual({ kind: 'saved', revision: 'r2' })
  expect(request.mock.calls).toEqual([
    [url, { bearer: 'old', body, method: 'PUT' }],
    [url, { bearer: 'new', body, method: 'PUT' }]
  ])
})

it.each([
  [{ mode: 'deny', disabledConnectors: ['gmail', 'slack'], tools: {} }, { disabledConnectors: ['slack'] }],
  [{ mode: 'allow', connectors: ['slack'], tools: {} }, { connectors: ['slack', 'gmail'] }],
  [{ mode: 'deny-all' }, { connectors: ['gmail'] }],
  [{ mode: 'unrestricted' }, { disabledConnectors: [] }]
])('turns one app on and leaves the others as the Portal has them (%j)', async (own, list) => {
  const { request, rules } = portal()
  const org = { body: { mode: 'deny', disabledConnectors: ['notion'], tools: {} }, kind: 'org', revision: 'org' }

  request
    .mockResolvedValueOnce({ layers: [org, { body: own, kind: 'member', revision: 'r1' }] })
    .mockResolvedValueOnce({ revision: 'r2' })
  expect(await rules.turnAppOn('gmail')).toEqual({ kind: 'saved', revision: 'r2' })
  expect(request).toHaveBeenLastCalledWith(url, {
    bearer: 'person',
    body: { ...list, expectedRevision: 'r1', scope: 'member' },
    method: 'PUT'
  })
})

it('tells a conflict from a failure, and never repeats what the Portal answered', async () => {
  const { request, rules } = portal()

  request.mockRejectedValueOnce({ statusCode: 409 })
  expect(await rules.saveTools(tools)).toEqual({ kind: 'conflict' })
  request.mockRejectedValueOnce(Object.assign(new Error('403: {"detail":"ceo@example.org"}'), { statusCode: 403 }))
  await expect(rules.saveTools(tools)).rejects.toThrow(/^Nous Portal did not save the connector rules\.$/)
  await expect(portal(null).rules.saveTools(tools)).rejects.toThrow('did not save')
})
