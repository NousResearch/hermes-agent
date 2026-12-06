import { expect, it } from 'vitest'

import { machineState } from './new-agent-offers'

it('reads a deferred Hermes Cloud machine as offline, not Connected, and leaves other sources as the roster found them', () => {
  const roster = {
    sources: [
      { connectionId: 'night-owl', kind: 'cloud', reachable: true, error: 'connect-on-demand' },
      { connectionId: 'studio', kind: 'cloud', reachable: true },
      { connectionId: 'box', kind: 'ssh', reachable: true, error: 'connect-on-demand' },
      { connectionId: 'vps', kind: 'remote', reachable: false }
    ]
  }

  expect(machineState('night-owl', false, 'open', roster)).toBe('closed')
  expect(machineState('studio', false, 'open', roster)).toBe('open')
  expect(machineState('box', false, 'open', roster)).toBe('open')
  expect(machineState('vps', false, 'open', roster)).toBe('closed')
  // The window's own machine reads its socket.
  expect(machineState('night-owl', true, 'connecting', roster)).toBe('connecting')
})
