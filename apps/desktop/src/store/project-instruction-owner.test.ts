import { afterEach, describe, expect, it, vi } from 'vitest'

import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'

import type * as GatewayStore from './gateway'
import { $primaryGatewayRoute } from './gateway-primary-route'
import { gatewayState } from './gateway-registry-state'
import { $profileRemoteOverrides } from './profile-remote-override'
import {
  forgetRouteInstructionDrafts,
  instructionDraftSlot,
  keepInstructionDraft,
  readInstructionDraft
} from './project-instruction-drafts'
import { concreteInstructionsConnection } from './project-instruction-owner'
import { setRouteFacts } from './project-instruction-route.fixture'
import { loadProjectInstructions, projectInstructionsOwner } from './project-instructions'

const { requestGatewayForAgent } = vi.hoisted(() => ({ requestGatewayForAgent: vi.fn() }))

vi.mock('./gateway', async importOriginal => ({
  ...(await importOriginal<typeof GatewayStore>()),
  requestGatewayForAgent
}))

const override = { host: 'box.example', url: 'https://box.example' }

function setup({
  globalRemote,
  localEntries = {},
  overrides = {},
  primary
}: {
  globalRemote?: boolean
  localEntries?: Record<string, true>
  overrides?: Record<string, unknown>
  primary: 'local' | 'remote'
}) {
  $apiRequestScope.set({ connectionId: null, profile: null })
  $apiRequestLocalMode.set(primary === 'local')
  $primaryGatewayRoute.set({ connectionId: null, mode: primary })
  $profileRemoteOverrides.set(overrides as never)
  setRouteFacts({ globalRemote, localEntries })
  gatewayState().primaryProfile = 'default'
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

  it('under a plugin-launched primary, an untagged local profile keeps its drafts when the primary moves', () => {
    const launched = { ...override, launcher: { plugin: 'sandbox' } }
    setup({ overrides: { default: launched }, primary: 'remote' })

    // Electron pools every other profile on this computer (resolveProfileBackendRoute).
    expect(storage(null, 'notes')).toBe(storage('local', 'notes'))
    // A profile with no entry of its own under a plain remote primary override still rides it, and
    // so does its explicit 'local': Electron delegates that to the same legacy route.
    setup({ overrides: { default: override }, primary: 'remote' })
    expect(storage('local', 'notes')).toBe(storage(null, 'notes'))
    expect(storage(null, 'notes')).not.toBe(storage(null, 'default'))
    setup({ overrides: { default: launched }, primary: 'remote' })

    const slot = instructionDraftSlot(projectInstructionsOwner(null, 'notes'), 'p', '/x')
    const draft = { base: { content: '', revision: 'r1' }, content: 'unsaved' }
    keepInstructionDraft(slot, draft)
    forgetRouteInstructionDrafts({ primary: true })

    // The editor on the moved legacy route stops, but the files it was written against stayed here.
    expect(readInstructionDraft(instructionDraftSlot(projectInstructionsOwner('local', 'notes'), 'p', '/x'))).toEqual(draft)
  })

  it('a stored local entry stays this machine under a primary override, never under a global remote', () => {
    setup({ localEntries: { notes: true }, overrides: { default: override }, primary: 'remote' })

    expect(storage(null, 'notes')).toBe(storage('local', 'notes'))
    // No entry of its own: it rides the primary's remote (#88296), reached by either token.
    expect(storage(null, 'work')).toBe(storage('local', 'work'))
    expect(storage('local', 'work')).not.toBe(storage('local', 'notes'))

    // One remote host serves every profile: the entry does not keep it here.
    setup({ globalRemote: true, localEntries: { notes: true }, overrides: { default: override }, primary: 'remote' })
    expect(storage(null, 'notes')).not.toBe(storage('local', 'notes'))
    setup({ localEntries: { notes: true }, primary: 'remote' })
    expect(storage(null, 'notes')).not.toBe(storage('local', 'notes'))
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
