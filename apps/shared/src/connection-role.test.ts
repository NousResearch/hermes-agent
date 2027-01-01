import { expect, it } from 'vitest'

import { isAgentToolsOnlyConnection } from './connection-role'

it('recognizes only SSH rows annotated agentToolsOnly', () => {
  expect(isAgentToolsOnlyConnection({ kind: 'ssh', agentToolsOnly: true })).toBe(true)
  expect(isAgentToolsOnlyConnection({ kind: 'ssh', agentToolsOnly: false })).toBe(false)
  expect(isAgentToolsOnlyConnection({ kind: 'remote', agentToolsOnly: true })).toBe(false)
  expect(isAgentToolsOnlyConnection({ kind: 'ssh' })).toBe(false)
  expect(isAgentToolsOnlyConnection(null)).toBe(false)
})
