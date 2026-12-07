import { expect, it } from 'vitest'

import { machineState } from './new-agent-offers'

it('reads a sleeping (deferred) Hermes Cloud machine as available, like any reachable source, and leaves other sources as the roster found them', () => {
  const roster = {
    sources: [
      { connectionId: 'night-owl', kind: 'cloud', reachable: true, error: 'connect-on-demand' },
      { connectionId: 'studio', kind: 'cloud', reachable: true },
      { connectionId: 'box', kind: 'ssh', reachable: true, error: 'connect-on-demand' },
      { connectionId: 'vps', kind: 'remote', reachable: false }
    ]
  }

  expect(machineState('night-owl', false, 'open', roster)).toBe('open')
  expect(machineState('studio', false, 'open', roster)).toBe('open')
  expect(machineState('box', false, 'open', roster)).toBe('open')
  expect(machineState('vps', false, 'open', roster)).toBe('closed')
  // The window's own machine reads its socket.
  expect(machineState('night-owl', true, 'connecting', roster)).toBe('connecting')
})

it('shows sleeping auto-saved and adopted Cloud rows alike: Connected, woken by use', () => {
  // The roster asks neither (connect-on-demand) and seeds each with its default agent.
  const roster = {
    sources: [
      { connectionId: 'auto', kind: 'cloud', reachable: true, error: 'connect-on-demand' },
      { connectionId: 'mine', kind: 'remote', reachable: true, error: 'connect-on-demand' }
    ]
  }

  expect(machineState('auto', false, 'open', roster)).toBe('open')
  expect(machineState('mine', false, 'open', roster)).toBe('open')
})
