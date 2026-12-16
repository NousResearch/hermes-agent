import { afterEach, describe, expect, it } from 'vitest'

import { $apiRequestLocalMode, $apiRequestScope } from '@/api/client'

import { $primaryGatewayRoute } from './gateway-primary-route'
import { $profileRemoteOverrides, $profileRouteFacts } from './profile-remote-override'
import {
  forgetRouteInstructionDrafts,
  instructionDraftSlot,
  keepInstructionDraft,
  liveInstructionSlot,
  onInstructionOwnerLost,
  readInstructionDraft
} from './project-instruction-drafts'
import { projectInstructionsOwner } from './project-instructions'

const override = { host: 'box.example', url: 'https://box.example' }

function setup(primary: 'local' | 'remote', overrides: string[] = []) {
  $apiRequestScope.set({ connectionId: null, profile: null })
  $apiRequestLocalMode.set(primary === 'local')
  $primaryGatewayRoute.set({ connectionId: null, mode: primary })
  $profileRemoteOverrides.set(Object.fromEntries(overrides.map(profile => [profile, override])) as never)
  $profileRouteFacts.set({ globalRemote: false, localEntries: {}, sshOverrides: {} })
}

// An editor as the dialog opens one: the owner (pinned now, under the current routing) and its slot.
// `null` is the classic window's untagged route, 'local' the rail's "This device", other ids registry.
function open(route: null | string, profile: string, content?: string) {
  const owner = projectInstructionsOwner(route, profile)
  const slot = instructionDraftSlot(owner, 'p1', '/repo')

  if (content !== undefined) {
    keepInstructionDraft(slot, { base: { content: '', revision: 'r1' }, content })
  }

  return { owner, slot }
}

const reopen = (route: null | string, profile: string) => readInstructionDraft(open(route, profile).slot)?.content

afterEach(() => {
  // Every untagged identity these cases write is forgotten before the next one.
  for (const profile of ['work', 'default', 'ops']) {
    forgetRouteInstructionDrafts({ primary: true, profile })
  }

  setup('local')
})

describe('untagged route changes', () => {
  it("a profile override moving (Settings or a plugin's setProfileBackend) ends that agent's drafts there, nothing else", () => {
    setup('local')
    // Written against this machine before `work` had an override: this machine's files.
    const before = open(null, 'work', 'this machine, before the override')
    setup('local', ['work'])
    const classic = open(null, 'work', 'written for A')
    const rail = open('local', 'work')
    const registry = open('box', 'work', 'registry work')
    const home = open('local', 'home', 'home agent')
    const aborted: string[] = []

    for (const [name, editor] of Object.entries({ classic, home, rail, registry })) {
      onInstructionOwnerLost(editor.owner, () => aborted.push(name))
    }

    // The classic window and the rail reach the same override agent: one draft.
    expect(readInstructionDraft(rail.slot)?.content).toBe('written for A')

    forgetRouteInstructionDrafts({ profile: 'work' })

    // Endpoint B never reopens A's text, from either surface, and A's editors and requests stop.
    expect(reopen(null, 'work')).toBeUndefined()
    expect(reopen('local', 'work')).toBeUndefined()
    expect([classic.slot, rail.slot, before.slot].map(liveInstructionSlot)).toEqual([false, false, false])
    expect(aborted.sort()).toEqual(['classic', 'rail'])
    // A registry agent of the same name and another local agent are untouched.
    expect(liveInstructionSlot(registry.slot) && liveInstructionSlot(home.slot)).toBe(true)
    expect([reopen('box', 'work'), reopen('local', 'home')]).toEqual(['registry work', 'home agent'])
    // This machine's draft of `work` survives (its files did not move) for when the override goes.
    setup('local')
    expect(reopen(null, 'work')).toBe('this machine, before the override')
  })

  it("the primary profile's override moving ends the remote primary's drafts, keeping subprofile overrides and this machine", () => {
    setup('remote', ['default', 'ops'])
    // `notes` keeps a stored local entry, so Electron pools it here (resolveProfileBackendRoute).
    $profileRouteFacts.set({ globalRemote: false, localEntries: { notes: true }, sshOverrides: {} })
    const primary = open(null, 'default', 'primary agent on A')
    const sub = open(null, 'work', 'work through the primary on A')
    const ops = open(null, 'ops', 'ops on its own override')
    const local = open('local', 'notes', 'notes on this machine')
    const registry = open('box', 'work', 'registry work')
    expect(new Set([primary, sub, ops, local].map(({ owner }) => owner.connectionId)).size).toBe(4)

    forgetRouteInstructionDrafts({ primary: true, profile: 'default' })

    expect([reopen(null, 'default'), reopen(null, 'work')]).toEqual([undefined, undefined])
    expect(liveInstructionSlot(primary.slot) || liveInstructionSlot(sub.slot)).toBe(false)
    expect([reopen(null, 'ops'), reopen('local', 'notes'), reopen('box', 'work')]).toEqual([
      'ops on its own override',
      'notes on this machine',
      'registry work'
    ])
    expect([ops, local, registry].every(({ slot }) => liveInstructionSlot(slot))).toBe(true)
  })

  it("the primary profile's override arriving stops an explicit 'local' editor Electron delegates to it", () => {
    setup('local')
    // `notes` keeps a stored local entry, so Electron pools it here whatever the primary does.
    $profileRouteFacts.set({ globalRemote: false, localEntries: { notes: true }, sshOverrides: {} })
    const rail = open('local', 'work', 'work on this machine')
    const pinned = open('local', 'notes', 'notes on this machine')

    forgetRouteInstructionDrafts({ primary: true, profile: 'default' })
    setup('remote', ['default'])
    $profileRouteFacts.set({ globalRemote: false, localEntries: { notes: true }, sshOverrides: {} })

    // resolveRegistryLocalRoute delegates 'local' to the legacy route, now the remote primary: the
    // old editor stops and the new one never reopens this machine's text there.
    expect([liveInstructionSlot(rail.slot), liveInstructionSlot(pinned.slot)]).toEqual([false, true])
    expect(reopen('local', 'work')).toBeUndefined()
    expect(reopen('local', 'notes')).toBe('notes on this machine')
    // Its draft stays for when the primary is local again: those files did not move.
    setup('local')
    expect(reopen('local', 'work')).toBe('work on this machine')
  })

  it('an app-wide mode move stops untagged editors on this machine but keeps its drafts and explicit editors', () => {
    setup('remote', ['ops'])
    open(null, 'work', 'work on the old remote')
    setup('local', ['ops'])
    const classic = open(null, 'work', 'work on this machine')
    const rail = open('local', 'work')
    const ops = open(null, 'ops', 'ops on its own override')

    forgetRouteInstructionDrafts({})

    // The untagged editor would now reach the new primary; the explicit one still reaches this machine.
    expect(liveInstructionSlot(classic.slot)).toBe(false)
    expect(liveInstructionSlot(rail.slot) && liveInstructionSlot(ops.slot)).toBe(true)
    expect(reopen('local', 'work')).toBe('work on this machine')
    expect(reopen(null, 'ops')).toBe('ops on its own override')
    // Back on a remote primary: the old remote's text never comes back.
    setup('remote', ['ops'])
    expect(reopen(null, 'work')).toBeUndefined()
  })
})
