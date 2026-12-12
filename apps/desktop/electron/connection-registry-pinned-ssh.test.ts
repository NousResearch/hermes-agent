/**
 * An SSH connection pinned to one remote profile (`remoteProfile`) runs that
 * profile for every scope it dials, while its inventory lists every profile on
 * the host. The union roster and the plugin route inventory must show it as
 * ONE bot: an extra `default` row routed onto the pinned bot duplicated it in
 * the Bots list, claimed its identity through the alias index (titling it
 * "Default"), and wrote its title/hidden edits into the pinned bot's profile.
 */

import { expect, it } from 'vitest'

import { buildAgentRoster } from './connection-registry'
import { buildRegistryProfileRoutes } from './plugin-profile-routes'

const ssh = (id: string, remoteProfile?: string) => ({
  id,
  kind: 'ssh' as const,
  label: `Example ${id}`,
  host: 'example-host',
  ...(remoteProfile ? { remoteProfile } : {})
})

it('lists a pinned source as one agent carrying the pinned profile metadata', () => {
  const botMeta = { display_name: 'Bot A', ui_meta: { 'hermes-bots': { title: 'Bot A' } } }

  const roster = buildAgentRoster([
    {
      connection: ssh('box', 'bot-a'),
      profiles: ['default', 'bot-a'],
      profileMetadata: { default: { display_name: 'Root' }, 'bot-a': botMeta }
    }
  ])

  expect(roster).toEqual([
    {
      connectionId: 'box',
      connectionKind: 'ssh',
      connectionLabel: 'Example box',
      profile: 'default',
      targetProfile: 'bot-a',
      handle: 'default',
      profileMetadata: botMeta
    }
  ])
  // An unreachable pinned source still contributes no rows.
  expect(buildAgentRoster([{ connection: ssh('box', 'bot-a'), profiles: null, error: 'unreachable' }])).toEqual([])
})

it('publishes one route for a pinned source, so no other row can alias onto its bot', () => {
  const source = ssh('box', 'bot-a')

  const routes = buildRegistryProfileRoutes({
    agents: buildAgentRoster([{ connection: source, profiles: ['default', 'bot-a'] }]),
    sources: [source]
  })

  expect(routes).toEqual([{ connectionId: 'box', mode: 'remote', profile: 'default', targetProfile: 'bot-a' }])
})

it('collapses same-install rows by the profile the backend serves', () => {
  const inventory = ['default', 'bot-a', 'bot-b']

  const rows = (roster: ReturnType<typeof buildAgentRoster>) =>
    roster.map(agent => `${agent.connectionId}/${agent.profile}->${agent.targetProfile}`).sort()

  // Two connections pinned to different profiles of one host are two bots.
  expect(
    rows(
      buildAgentRoster([
        { connection: ssh('box-a', 'bot-a'), profiles: inventory, installId: 'aaa' },
        { connection: ssh('box-b', 'bot-b'), profiles: inventory, installId: 'aaa' }
      ])
    )
  ).toEqual(['box-a/default->bot-a', 'box-b/default->bot-b'])

  // An unpinned connection's `bot-a` and the pinned connection are one bot.
  expect(
    rows(
      buildAgentRoster([
        { connection: ssh('box'), profiles: inventory, installId: 'aaa' },
        { connection: ssh('box-a', 'bot-a'), profiles: inventory, installId: 'aaa' }
      ])
    )
  ).toEqual(['box/bot-a->bot-a', 'box/bot-b->bot-b', 'box/default->default'])
})
