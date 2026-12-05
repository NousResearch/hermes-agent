import { describe, expect, it } from 'vitest'

import { en } from '@/i18n/en'

import { statusBarGatewayHealth } from './gateway-health-pill'

const copy = {
  backend: en.shell.statusbar.backend,
  checking: en.shell.statusbar.gatewayChecking,
  connecting: en.shell.statusbar.gatewayConnecting,
  messagingDegraded: en.shell.statusbar.messagingDegraded,
  messagingStopped: en.shell.statusbar.messagingStopped,
  needsSetup: en.shell.statusbar.gatewayNeedsSetup,
  offline: en.shell.statusbar.gatewayOffline,
  ready: en.shell.statusbar.gatewayReady,
  restarting: en.shell.statusbar.gatewayRestarting,
  stopped: en.shell.statusbar.backendStopped,
  unavailable: en.shell.statusbar.gatewayUnavailable,
  unreachable: en.shell.statusbar.backendUnreachable,
  unreachableTitle: en.shell.statusbar.backendUnreachableTitle
}

const inferenceReady = {
  checksDisagree: false,
  ready: true,
  reason: null,
  source: 'runtime_check' as const
}

const openReady = {
  connectionState: 'open',
  copy,
  inferenceStatus: inferenceReady
}

describe('statusBarGatewayHealth', () => {
  it('does not paint Gateway ready when the serve socket is up and messaging is down', () => {
    const pill = statusBarGatewayHealth({
      ...openReady,
      messagingRunning: false,
      messagingState: 'stopped',
      platforms: {}
    })

    expect(`${pill.label} ${pill.detail}`).not.toBe('Gateway ready')
    expect(pill.label).toBe(copy.backend)
    expect(pill.detail).toBe(copy.messagingStopped)
    expect(pill.degraded).toBe(true)
  })

  it('stays backend-ready when messaging was never configured, and names a down platform while the process is up', () => {
    const quiet = statusBarGatewayHealth({
      ...openReady,
      messagingRunning: false,
      messagingState: null,
      platforms: {}
    })

    expect(`${quiet.label} ${quiet.detail}`).toBe(`${copy.backend} ${copy.ready}`)
    expect(quiet.degraded).toBe(false)

    const discordDown = statusBarGatewayHealth({
      ...openReady,
      messagingRunning: true,
      messagingState: 'running',
      platforms: { discord: { state: 'fatal' } }
    })

    expect(discordDown.detail).toBe(copy.messagingDegraded('discord'))
    expect(discordDown.degraded).toBe(true)
  })

  it("names the owning profile when another profile's platform is the one down", () => {
    const pill = statusBarGatewayHealth({
      ...openReady,
      messagingRunning: true,
      messagingState: 'running',
      platforms: { telegram: { state: 'connected' }, 'workhorse:whatsapp': { state: 'fatal' } }
    })

    expect(pill.detail).toBe(copy.messagingDegraded('workhorse:whatsapp'))
  })

  it("names the active profile's planned sandbox state instead of offline", () => {
    const pill = statusBarGatewayHealth({
      connectionState: 'closed',
      copy,
      inferenceStatus: null,
      transition: 'Restarting the sandbox to add outside…'
    })

    expect(pill.detail).toBe('Restarting the sandbox to add outside…')
    expect(statusBarGatewayHealth({ connectionState: 'closed', copy, inferenceStatus: null }).detail).toBe(copy.offline)
  })

  it('distinguishes a live backend with a dropped socket from a stopped backend (#164424)', () => {
    for (const connectionState of ['idle', 'closed', 'error'] as const) {
      const alive = statusBarGatewayHealth({
        backendLiveness: { heartbeatAgeSeconds: 5, pid: 6468, state: 'alive' },
        connectionState,
        copy,
        inferenceStatus: null
      })

      expect(alive.label).toBe(copy.backend)
      expect(alive.detail).toBe(copy.unreachable)
      expect(alive.detail).not.toBe(copy.offline)
      expect(alive.degraded).toBe(true)
      expect(alive.title).toBe(copy.unreachableTitle)

      const stopped = statusBarGatewayHealth({
        backendLiveness: { pid: 6468, state: 'stopped' },
        connectionState,
        copy,
        inferenceStatus: null
      })

      expect(stopped.detail).toBe(copy.stopped)
      expect(stopped.degraded).toBe(false)
      expect(stopped.title).toBeUndefined()

      const unknown = statusBarGatewayHealth({
        backendLiveness: { state: 'unknown' },
        connectionState,
        copy,
        inferenceStatus: null
      })

      expect(unknown.detail).toBe(copy.offline)
      expect(unknown.degraded).toBe(false)
    }

    // While actively dialing or restarting, keep the active transition label.
    const connecting = statusBarGatewayHealth({
      backendLiveness: { pid: 6468, state: 'alive' },
      connectionState: 'connecting',
      copy,
      inferenceStatus: null
    })

    expect(connecting.detail).toBe(copy.connecting)
  })
})
