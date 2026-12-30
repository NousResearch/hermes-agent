/**
 * The cloud-agent registry (createCloudAgentRegistry): portal-confirmed dashboard URL → agent
 * bindings persisted per normalized URL, earlier on-disk formats, and the dashboard URL policy.
 */

import { expect, test } from 'vitest'

import { cloudDashboardUrlAllowed, createCloudAgentRegistry } from './cloud-agent-auth'
import { AGENT_URL, memoryIo } from './cloud-agent-auth.test-helpers'

// --- registry ---

test('registry: bindings persist per normalized dashboard URL across restarts; replaceAll/forget/clear persist too', () => {
  const disk = memoryIo()
  const first = createCloudAgentRegistry(disk.io, url => url.replace(/\/+$/, ''))

  expect(
    first.replaceAll({
      [AGENT_URL]: { agentId: 'agt_1', confirmedAt: 5 },
      'https://agent-2.cloud.example.test': { agentId: 'agt_2', confirmedAt: 5 }
    })
  ).toEqual([])

  const restarted = createCloudAgentRegistry(disk.io, url => url.replace(/\/+$/, ''))
  expect(restarted.agentIdFor(`${AGENT_URL}/`)).toBe('agt_1')
  expect(restarted.bindingFor(AGENT_URL)).toEqual({ agentId: 'agt_1', confirmedAt: 5 })
  expect(restarted.urls().sort()).toEqual([AGENT_URL, 'https://agent-2.cloud.example.test'])
  expect(JSON.parse(disk.text())).toMatchObject({ version: 2 })
  expect(createCloudAgentRegistry(memoryIo('not json').io, u => u).agentIdFor(AGENT_URL)).toBeNull()

  // A snapshot reports what it dropped or re-bound.
  expect(
    restarted.replaceAll({
      [AGENT_URL]: { agentId: 'agt_1b', confirmedAt: 6 },
      'https://agent-3.cloud.example.test': { agentId: 'agt_3', confirmedAt: 6 }
    })
  ).toEqual([AGENT_URL, 'https://agent-2.cloud.example.test'])

  restarted.forget(AGENT_URL)
  expect(createCloudAgentRegistry(disk.io, u => u).urls()).toEqual(['https://agent-3.cloud.example.test'])
  restarted.clear()
  expect(createCloudAgentRegistry(disk.io, u => u).urls()).toEqual([])
})

test('registry: earlier on-disk formats read as unconfirmed rows', () => {
  for (const legacy of [
    { [AGENT_URL]: 'agt_old' },
    { orgId: 'org_a', agents: { [AGENT_URL]: 'agt_old' } },
    // Unversioned object rows are not trusted as confirmed either.
    { orgId: 'org_a', agents: { [AGENT_URL]: { agentId: 'agt_old', confirmedAt: 123 } } }
  ]) {
    const registry = createCloudAgentRegistry(memoryIo(JSON.stringify(legacy)).io, u => u)
    expect(registry.bindingFor(AGENT_URL)).toEqual({ agentId: 'agt_old', confirmedAt: 0 })
  }
})

test('dashboard URL policy: https only, plus plain http on loopback for the local portal stand-in', () => {
  expect(cloudDashboardUrlAllowed('https://agent.example.test')).toBe(true)
  expect(cloudDashboardUrlAllowed('http://127.0.0.1:9119')).toBe(true)
  expect(cloudDashboardUrlAllowed('http://localhost:9119')).toBe(true)
  expect(cloudDashboardUrlAllowed('http://agent.example.test')).toBe(false)
  expect(cloudDashboardUrlAllowed('file:///etc/passwd')).toBe(false)
  expect(cloudDashboardUrlAllowed('not a url')).toBe(false)
  expect(cloudDashboardUrlAllowed('')).toBe(false)
})
