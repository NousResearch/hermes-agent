import { expect, it } from 'vitest'

import { machineState } from '@/store/machine-status'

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

// A Cloud machine as the window's own (primary) whose pass this Nous login is refused: parked on the
// Sign in again prompt, it reads available like any waiting Cloud machine, never "Loading…" forever.
it("the window's Cloud machine waiting on a Nous sign-in reads available, not loading", () => {
  const roster = { sources: [{ connectionId: 'night-owl', kind: 'remote', needsSignIn: true, reachable: true }] }

  expect(machineState('night-owl', true, 'idle', roster)).toBe('open')
  // A hand-added OAuth row needing its own sign-in reads unreachable: its own state stands.
  const handAdded = { sources: [{ connectionId: 'vps', kind: 'remote', needsSignIn: true, reachable: false }] }
  expect(machineState('vps', true, 'idle', handAdded)).toBe('idle')
})

// Right after boot, before any roster: the window's Cloud machine renders from its saved row as
// available (Connected), never "Loading…" until the roster's next refresh.
it("the window's saved Cloud machine reads available before any roster, but shows a live dial", () => {
  expect(machineState('night-owl', true, 'idle', null, { cloud: true, failed: false })).toBe('open')
  expect(machineState('night-owl', true, 'closed', { sources: [] }, { cloud: true, failed: false })).toBe('open')
  expect(machineState('night-owl', true, 'connecting', null, { cloud: true, failed: false })).toBe('connecting')
  // A hand-added row (no machine link) keeps its own state.
  expect(machineState('vps', true, 'idle', null)).toBe('idle')
})
