// @vitest-environment jsdom
import { expect, it, vi } from 'vitest'

import { createBrowserConnectionBridge } from './browser-connection'
import type { BrowserSavedConnections } from './browser-saved-connections'

it('leaves a tool-only SSH machine out of the Webapp roster and never relays to it', async () => {
  const ssh = { agentExec: true, kind: 'ssh' as const, tokenPreview: null, tokenSet: false }
  const rosterAgents = vi.fn(async () => [])
  const relays = {
    gateways: async () => [
      { ...ssh, id: 'box', label: 'Work Box' },
      { ...ssh, agentToolsOnly: true, id: 'hass', label: 'hass' }
    ],
    localLabel: () => 'Hub',
    rosterAgents
  } as unknown as BrowserSavedConnections

  const bridge = createBrowserConnectionBridge({
    api: async <T>() => ({ profiles: [{ name: 'default' }] }) as T,
    bootstrap: { authRequired: false, basePath: '', token: 'token' } as never,
    relays
  })
  const roster = await bridge.getAgentRoster!()

  expect(roster.sources.map(source => source.connectionId)).toEqual(['local', 'box'])
  expect(rosterAgents.mock.calls).toEqual([['box']])
})
