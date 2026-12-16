import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'

import type * as GatewayStore from './gateway'
import { $primaryGatewayRoute } from './gateway-primary-route'
import { $profileRemoteOverrides } from './profile-remote-override'
import { instructionDraftSlot } from './project-instruction-drafts'
import { concreteInstructionsConnection } from './project-instruction-owner'
import { loadProjectInstructions, projectInstructionsOwner } from './project-instructions'

const { requestGatewayForAgent } = vi.hoisted(() => ({ requestGatewayForAgent: vi.fn() }))

vi.mock('./gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent
}))

const override = { host: 'box.example', url: 'https://box.example' }

function setup({ primary, overrides = {} }: { primary: 'local' | 'remote'; overrides?: Record<string, unknown> }) {
  $apiRequestScope.set({ connectionId: null, profile: null })
  $apiRequestLocalMode.set(primary === 'local')
  $primaryGatewayRoute.set({ connectionId: null, mode: primary })
  $profileRemoteOverrides.set(overrides as never)
}

// The draft store's key for an owner: equal keys share unsaved text, different keys never do.
const storage = (route: null | string, profile: string) =>
  instructionDraftSlot(projectInstructionsOwner(route, profile), 'p', '/x')!.key

afterEach(() => {
  setup({ primary: 'local' })
  vi.clearAllMocks()
})

describe('project instructions owner identity', () => {
  it("a per-profile override is one owner whether reached by the legacy route or an explicit 'local'", () => {
    setup({ overrides: { work: override }, primary: 'local' })

    // Classic window (no id) and the agents rail ('local', which Electron delegates to the override).
    expect(storage(null, 'work')).toBe(storage('local', 'work'))
    // Not this machine's agent of another name, nor the same name on another registry machine.
    expect(storage('local', 'work')).not.toBe(storage('local', 'home'))
    expect(storage('local', 'work')).not.toBe(storage('box', 'work'))
    expect(storage(null, 'home')).toBe(storage('local', 'home'))

    // Under a global remote the same override still wins over the forced-local 'local'.
    setup({ overrides: { work: override }, primary: 'remote' })
    expect(storage(null, 'work')).toBe(storage('local', 'work'))
  })

  it("under a global remote the legacy route is the remote, while 'local' stays this machine", () => {
    setup({ primary: 'remote' })

    expect(storage(null, 'work')).not.toBe(storage('local', 'work'))
    expect(storage(null, 'work')).not.toBe(storage('box', 'work'))

    setup({ primary: 'local' })
    expect(storage(null, 'work')).toBe(storage('local', 'work'))
  })

  it('requests keep the routing token the owner was handed, not its storage identity', async () => {
    setup({ overrides: { work: override }, primary: 'local' })
    requestGatewayForAgent.mockResolvedValue({ conflict: false, folders: [] })

    await loadProjectInstructions('p', projectInstructionsOwner('local', 'work'))
    await loadProjectInstructions('p', projectInstructionsOwner(null, 'work'))

    expect(requestGatewayForAgent.mock.calls.map(call => call[0])).toEqual(['local', null])
  })

  it('a resolved identity resolves to itself, so the lifecycle forgets the owner the dialog pinned', () => {
    for (const primary of ['local', 'remote'] as const) {
      setup({ overrides: { work: override }, primary })

      for (const route of [null, 'local', 'box']) {
        for (const profile of ['work', 'home']) {
          const once = concreteInstructionsConnection(route, profile)
          expect(concreteInstructionsConnection(once, profile)).toBe(once)
        }
      }
    }
  })
})
