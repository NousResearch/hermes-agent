import { describe, expect, it } from 'vitest'

import {
  forgetRouteInstructionDrafts,
  instructionDraftSlot,
  keepInstructionDraft,
  liveInstructionSlot,
  onInstructionOwnerLost,
  readInstructionDraft
} from './project-instruction-drafts'

const draft = (content: string) => ({ base: { content: '', revision: 'r1' }, content })

function seed(connectionId: null | string, profile: string, content: string) {
  const slot = instructionDraftSlot({ connectionId, profile }, 'p1', '/repo')
  keepInstructionDraft(slot, draft(content))

  return slot
}

const reopen = (connectionId: null | string, profile: string) =>
  readInstructionDraft(instructionDraftSlot({ connectionId, profile }, 'p1', '/repo'))?.content

describe('untagged route changes', () => {
  it("a profile override moving A to B ends that agent's untagged drafts and requests, nothing else", () => {
    const untagged = seed(null, 'work', 'written for A')
    const local = seed('local', 'work', 'this machine')
    seed('conn-x', 'work', 'registry work')
    seed(null, 'other', 'other agent')
    const aborted: string[] = []
    onInstructionOwnerLost({ connectionId: null, profile: 'work' }, () => aborted.push('untagged'))
    onInstructionOwnerLost({ connectionId: 'local', profile: 'work' }, () => aborted.push('local'))
    onInstructionOwnerLost({ connectionId: 'conn-x', profile: 'work' }, () => aborted.push('registry'))

    forgetRouteInstructionDrafts({ profile: 'work' })

    // Same key, other endpoint: B never sees A's text, and A's open editor and request stop.
    expect(reopen(null, 'work')).toBeUndefined()
    expect(liveInstructionSlot(untagged)).toBe(false)
    // An explicit local editor shares the rerouted pool, so it stops; its draft is this machine's.
    expect(liveInstructionSlot(local)).toBe(false)
    expect(reopen('local', 'work')).toBe('this machine')
    expect(aborted.sort()).toEqual(['local', 'untagged'])
    expect(reopen('conn-x', 'work')).toBe('registry work')
    expect(reopen(null, 'other')).toBe('other agent')
  })

  it('an app-wide mode move spares profiles on their own override, across successive moves', () => {
    seed(null, 'default', 'global route')
    const pinned = seed(null, 'pinned', 'own override')
    seed('local', 'default', 'this machine')

    // 'pinned' had no override at the first move, then gained one before the second.
    forgetRouteInstructionDrafts({})
    seed(null, 'pinned', 'own override, after the first move')
    forgetRouteInstructionDrafts({ keep: ['pinned'] })

    expect(reopen(null, 'default')).toBeUndefined()
    expect(reopen(null, 'pinned')).toBe('own override, after the first move')
    expect(liveInstructionSlot(pinned)).toBe(false)
    expect(reopen('local', 'default')).toBe('this machine')
  })
})
