import { describe, expect, test } from 'vitest'

import type { RegisteredDevice } from './account-sync'
import {
  classifyTask,
  deviceSupports,
  isEligibleWorker,
  selectRouteCandidates,
  taskCapabilitiesFor,
  type TaskCapability
} from './task-capabilities'

function device(overrides: Partial<RegisteredDevice> = {}): RegisteredDevice {
  return {
    device_id: 'dev-1',
    user_id: 'user-1',
    device_name: 'Workstation',
    platform: 'windows',
    app_version: '2.0.6',
    capabilities: {},
    status: 'online',
    last_seen_at: 1_000,
    created_at: 0,
    control_enabled: false,
    ...overrides
  }
}

describe('taskCapabilitiesFor', () => {
  test('a desktop advertises every capability', () => {
    expect(taskCapabilitiesFor({ platform: 'windows', capabilities: {} })).toEqual([
      'chat',
      'web_search',
      'files',
      'shell',
      'browser',
      'docker'
    ])
    expect(taskCapabilitiesFor({ platform: 'linux', capabilities: {} })).toContain('docker')
    expect(taskCapabilitiesFor({ platform: 'macos', capabilities: {} })).toContain('shell')
  })

  test('a phone keeps chat and web search but nothing that needs a computer', () => {
    for (const platform of ['android', 'ios']) {
      const caps = taskCapabilitiesFor({ platform, capabilities: {} })
      expect(caps).toEqual(['chat', 'web_search'])
      expect(caps).not.toContain('shell')
      expect(caps).not.toContain('files')
      expect(caps).not.toContain('browser')
      expect(caps).not.toContain('docker')
    }
  })

  test('an explicit task_capabilities list narrows or widens the platform default', () => {
    // A desktop with no container runtime must not be offered docker work.
    const noDocker = taskCapabilitiesFor({
      platform: 'linux',
      capabilities: { task_capabilities: ['chat', 'web_search', 'files', 'shell', 'browser'] }
    })
    expect(noDocker).not.toContain('docker')

    // A phone with a files provider can take file work.
    const withFiles = taskCapabilitiesFor({ platform: 'android', capabilities: { task_capabilities: ['files'] } })
    expect(withFiles).toEqual(['chat', 'web_search', 'files'])
  })

  test('chat can never be advertised away', () => {
    const caps = taskCapabilitiesFor({ platform: 'android', capabilities: { task_capabilities: ['docker'] } })
    expect(caps).toContain('chat')
    expect(caps).toContain('docker')
  })
})

describe('classifyTask', () => {
  test('an ordinary message needs only what every surface has', () => {
    expect(classifyTask({ text: 'hello, what can you do?' })).toEqual(['chat', 'web_search'])
  })

  test('container and build intent is classified, not guessed at', () => {
    expect(classifyTask({ text: 'build the docker image for me' })).toContain('docker')
    expect(classifyTask({ text: 'run pnpm install and the tests' })).toContain('shell')
    expect(classifyTask({ text: 'open this url and screenshot it' })).toContain('browser')
    expect(classifyTask({ text: 'edit the file src/app/index.ts' })).toContain('files')
    expect(classifyTask({ text: 'search the web for the latest news' })).toContain('web_search')
  })

  test('a casual mention does not drag a phone task to another computer', () => {
    // Over-classifying is the expensive mistake: it ships work to a desktop the
    // user did not ask to use. Ambiguous text stays local.
    const caps = classifyTask({ text: 'thanks, that helped a lot' })
    expect(caps).toEqual(['chat', 'web_search'])
    expect(caps).not.toContain('shell')
    expect(caps).not.toContain('docker')
  })

  test('a declared capability always wins over the heuristic', () => {
    expect(classifyTask({ text: 'hi', declared: ['docker'] })).toContain('docker')
  })

  test('an unknown declared value is dropped rather than trusted', () => {
    const caps = classifyTask({ text: 'hi', declared: ['root' as TaskCapability] })
    expect(caps).toEqual(['chat', 'web_search'])
  })
})

describe('deviceSupports', () => {
  test('missing capability is false, not an error', () => {
    const phone = { platform: 'android', capabilities: {} }
    expect(deviceSupports(phone, ['chat'])).toBe(true)
    expect(deviceSupports(phone, ['chat', 'shell'])).toBe(false)
  })
})

describe('isEligibleWorker', () => {
  test('consent, liveness and revocation each gate on their own', () => {
    expect(isEligibleWorker(device({ control_enabled: true }))).toBe(true)
    expect(isEligibleWorker(device())).toBe(false)
    expect(isEligibleWorker(device({ control_enabled: true, status: 'offline' }))).toBe(false)
    expect(isEligibleWorker(device({ control_enabled: true, revoked: true }))).toBe(false)
  })

  test('worker_trusted is the same opt-in expressed as a capability', () => {
    expect(isEligibleWorker(device({ capabilities: { worker_trusted: true } }))).toBe(true)
    expect(isEligibleWorker(device({ status: 'offline', capabilities: { worker_trusted: true } }))).toBe(false)
  })

  test('being a desktop is never by itself consent', () => {
    expect(isEligibleWorker(device({ platform: 'macos' }))).toBe(false)
  })
})

describe('selectRouteCandidates', () => {
  const required: TaskCapability[] = ['chat', 'shell']

  test('excludes self, offline, revoked, unconsented and incapable devices', () => {
    const devices = [
      device({ device_id: 'self' }),
      device({ device_id: 'offline', status: 'offline', control_enabled: true }),
      device({ device_id: 'revoked', control_enabled: true, revoked: true }),
      device({ device_id: 'no-consent' }),
      device({ device_id: 'no-shell', control_enabled: true, capabilities: { task_capabilities: ['chat', 'web_search'] } }),
      device({ device_id: 'winner', control_enabled: true })
    ]
    expect(selectRouteCandidates(devices, required, 'self').map(c => c.device.device_id)).toEqual(['winner'])
  })

  test('ordering is deterministic so two routers pick the same worker', () => {
    const a = device({ device_id: 'a', control_enabled: true, last_seen_at: 5 })
    const b = device({ device_id: 'b', control_enabled: true, last_seen_at: 5 })
    const first = selectRouteCandidates([a, b], required, 'self').map(c => c.device.device_id)
    const second = selectRouteCandidates([b, a], required, 'self').map(c => c.device.device_id)
    expect(first).toEqual(second)
  })

  test('explicit consent outranks worker_trusted, and recency breaks the tie', () => {
    const trusted = device({ device_id: 'trusted', capabilities: { worker_trusted: true }, last_seen_at: 99 })
    const enabled = device({ device_id: 'enabled', control_enabled: true, last_seen_at: 1 })
    expect(selectRouteCandidates([trusted, enabled], required, 'self')[0].device.device_id).toBe('enabled')
  })

  test('an empty registry yields no candidates rather than throwing', () => {
    expect(selectRouteCandidates([], required, 'self')).toEqual([])
  })
})
