import { describe, expect, it } from 'vitest'

import { BUNDLED_LOCALES } from '@/i18n'
import type { ChatMessage } from '@/lib/chat-messages'
import { makeSessionInfo } from '@/test/session-info'
import type { SessionInfo } from '@/types/hermes'

import { portalBranchCopyFor } from './portal-branch-copy'
import {
  branchDisplayTitle,
  groupPortalBranches,
  isDelegatedSubagent,
  visibleBranchesForCluster
} from './portal-branch-groups'

const makeChat = (id: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  makeSessionInfo({ id, profile: 'default', source: 'desktop', title: id, ...overrides })

const makeBranch = (id: string, parentId: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  makeChat(id, { _branched_from: parentId, parent_session_id: parentId, ...overrides })

describe('groupPortalBranches', () => {
  it('groups user-created branches under their parent and excludes delegated subagents', () => {
    const parent = makeChat('parent', { last_active: 100, title: 'API design' })
    const branch1 = makeBranch('b1', 'parent', { last_active: 90, title: 'Try GraphQL' })
    const branch2 = makeBranch('b2', 'parent', { last_active: 80, title: 'Try gRPC' })
    const subagentBySource = makeChat('sub-1', { parent_session_id: 'parent', source: 'subagent' })
    const subagentInternal = makeChat('sub-2', { is_internal_child: true, parent_session_id: 'parent' })
    const sibling = makeChat('other', { last_active: 70, title: 'Other chat' })

    expect(isDelegatedSubagent(subagentBySource)).toBe(true)
    expect(isDelegatedSubagent(subagentInternal)).toBe(true)
    expect(isDelegatedSubagent(branch1)).toBe(false)

    const clusters = groupPortalBranches([parent, branch1, subagentBySource, branch2, subagentInternal, sibling])

    expect(clusters.map(c => ({ branches: c.branches.map(b => b.id), parent: c.parent.id }))).toEqual([
      { branches: ['b1', 'b2'], parent: 'parent' },
      { branches: [], parent: 'other' }
    ])
  })

  it('nests a branch of a branch under its own parent, depth-first, never above it', () => {
    const root = makeChat('root', { last_active: 10, title: 'Trip planner' })
    const packing = makeBranch('packing', 'root', { last_active: 30, title: 'Packing list' })
    const carryOn = makeBranch('carry-on', 'packing', { last_active: 90, title: 'Carry-on only' })
    const budget = makeBranch('budget', 'root', { last_active: 60, title: 'Budget' })
    // The same id under another profile, a branch of that profile's own chat.
    const workRoot = makeChat('work-root', { last_active: 5, profile: 'work' })
    const twin = makeBranch('carry-on', 'work-root', { last_active: 85, profile: 'work' })

    // The caller lists rows freshest first, so the grandchild comes before its own parent.
    const clusters = groupPortalBranches([carryOn, twin, budget, packing, root, workRoot])
    const cluster = clusters.find(c => c.parent.id === 'root')!

    expect(cluster.parent.id).toBe('root')
    expect(
      cluster.branches.map(b => [b.id, cluster.nesting.get(b.id)?.depth, cluster.nesting.get(b.id)?.parent.id])
    ).toEqual([
      ['budget', 1, 'root'],
      ['packing', 1, 'root'],
      ['carry-on', 2, 'packing']
    ])

    // Collapsed to one row with the grandchild open, its own parent stays visible above it.
    const shown = visibleBranchesForCluster(cluster.branches, false, row => row.id === 'carry-on', cluster.nesting, 1)

    expect(shown.visible.map(b => b.id)).toEqual(['budget', 'packing', 'carry-on'])
    expect(shown.hiddenCount).toBe(0)
  })

  it('pulls the parent row in as search context when only a branch matches search', () => {
    const parent = makeChat('parent', { last_active: 100, title: 'Auth migration' })
    const branch = makeBranch('b1', 'parent', { last_active: 90, title: 'Check OAuth PKCE' })

    const clusters = groupPortalBranches([branch], {
      contextSessions: [parent, branch],
      preserveOrder: true,
      searching: true
    })

    expect(clusters).toHaveLength(1)
    expect(clusters[0].parent.id).toBe('parent')
    expect(clusters[0].searchContextParent).toBe(true)
    expect(clusters[0].branches.map(b => b.id)).toEqual(['b1'])
  })

  it('resolves branches against a compressed parent lineage root within the same owner', () => {
    const tip = makeChat('parent-tip', { _lineage_root_id: 'parent-root', profile: 'work' })
    const branchSameProfile = makeBranch('b-work', 'parent-root', { profile: 'work' })
    const branchOtherProfile = makeBranch('b-other', 'parent-root', { profile: 'default' })

    const clusters = groupPortalBranches([tip, branchSameProfile, branchOtherProfile])

    expect(clusters.map(c => ({ branches: c.branches.map(b => b.id), parent: c.parent.id }))).toEqual([
      { branches: ['b-work'], parent: 'parent-tip' },
      { branches: [], parent: 'b-other' }
    ])
  })

  it('keeps cluster position and standalone rows isolated across gateways that share session ids', () => {
    const aParent = makeChat('p', { connection_id: 'gw-a', last_active: 400, title: 'A parent' })
    const other = makeChat('other', { connection_id: 'gw-a', last_active: 300, title: 'Other' })
    const aBranch = makeBranch('shared-b', 'p', { connection_id: 'gw-a', last_active: 200, title: 'A branch' })
    const bStandalone = makeChat('shared-b', { connection_id: 'gw-b', last_active: 150, title: 'B standalone' })
    const bParent = makeChat('p', { connection_id: 'gw-b', last_active: 100, title: 'B parent' })

    const clusters = groupPortalBranches([aParent, other, aBranch, bStandalone, bParent])

    expect(
      clusters.map(c => ({
        branches: c.branches.map(b => `${b.connection_id}:${b.id}`),
        parent: `${c.parent.connection_id}:${c.parent.id}`
      }))
    ).toEqual([
      { branches: ['gw-a:shared-b'], parent: 'gw-a:p' },
      { branches: [], parent: 'gw-a:other' },
      { branches: [], parent: 'gw-b:shared-b' },
      { branches: [], parent: 'gw-b:p' }
    ])
  })
})

describe('visibleBranchesForCluster', () => {
  it('shows the first 2 branches initially and always keeps an active hidden branch visible', () => {
    const branches = ['b1', 'b2', 'b3', 'b4', 'b5'].map((id, i) => makeBranch(id, 'parent', { last_active: 50 - i }))

    const collapsedNoneActive = visibleBranchesForCluster(branches, false, () => false)

    expect(collapsedNoneActive.visible.map(b => b.id)).toEqual(['b1', 'b2'])
    expect(collapsedNoneActive.hiddenCount).toBe(3)

    const collapsedFourthActive = visibleBranchesForCluster(branches, false, row => row.id === 'b4')

    expect(collapsedFourthActive.visible.map(b => b.id)).toEqual(['b1', 'b2', 'b4'])
    expect(collapsedFourthActive.hiddenCount).toBe(2)

    const expanded = visibleBranchesForCluster(branches, true, () => false)

    expect(expanded.visible.map(b => b.id)).toEqual(['b1', 'b2', 'b3', 'b4', 'b5'])
    expect(expanded.hiddenCount).toBe(0)
  })
})

describe('branchDisplayTitle', () => {
  const parent = makeChat('parent', { preview: 'Parent first prompt', title: 'Auth refactor' })

  it('names a branch by its first new user message when no explicit user rename exists', () => {
    const derivedLineage = makeBranch('b1', 'parent', {
      first_branch_message: 'Try passkeys instead of magic links',
      preview: 'Parent first prompt',
      title: 'Auth refactor #2',
      title_source: 'derived'
    })

    expect(branchDisplayTitle(derivedLineage, parent)).toBe('Try passkeys instead of magic links')

    const distinctPreview = makeBranch('b2', 'parent', {
      preview: 'Compare Redis session store',
      title: 'draft: branch #1'
    })

    expect(branchDisplayTitle(distinctPreview, parent)).toBe('Compare Redis session store')

    const liveMessages: ChatMessage[] = [
      { id: 'u1', parts: [{ text: 'Parent first prompt', type: 'text' }], role: 'user', timestamp: 100 },
      { id: 'a1', parts: [{ text: 'Parent reply', type: 'text' }], role: 'assistant', timestamp: 110 },
      { id: 'u2', parts: [{ text: 'Switch to SQLite WAL mode', type: 'text' }], role: 'user', timestamp: 210 }
    ]
    const fromLive = makeBranch('b3', 'parent', {
      fork_message_count: 2,
      preview: 'Parent first prompt',
      started_at: 200,
      title: 'Auth refactor #3',
      title_source: 'derived'
    })

    expect(branchDisplayTitle(fromLive, parent, liveMessages)).toBe('Switch to SQLite WAL mode')

    const withToolCalls: ChatMessage[] = [
      { id: 'u1', parts: [{ text: 'Parent opening', type: 'text' }], role: 'user', rowId: 10, timestamp: 300 },
      {
        id: 'a1',
        parts: [
          { args: {}, argsText: '{}', toolCallId: 'tc1', toolName: 'read_file', type: 'tool-call' },
          { text: 'Parent tool-backed reply', type: 'text' }
        ],
        role: 'assistant',
        rowId: 14,
        timestamp: 301
      },
      {
        id: 'u2',
        parts: [{ text: 'First new prompt after tool parent', type: 'text' }],
        role: 'user',
        rowId: 15,
        timestamp: 302
      }
    ]
    const seededAfterTools = makeBranch('b4', 'parent', {
      fork_after_row_id: 14,
      preview: 'Parent opening',
      started_at: 299,
      title: 'Auth refactor #4',
      title_source: 'derived'
    })

    expect(branchDisplayTitle(seededAfterTools, parent, withToolCalls)).toBe('First new prompt after tool parent')
  })

  it('keeps an explicit user rename over the first new user message', () => {
    const renamed = makeBranch('b1', 'parent', {
      first_branch_message: 'Try passkeys instead',
      title: 'Passkey experiment',
      title_source: 'user'
    })

    expect(branchDisplayTitle(renamed, parent)).toBe('Passkey experiment')
  })
})

describe('portalBranchCopyFor', () => {
  it('provides localized branch copy across every bundled locale', () => {
    for (const locale of BUNDLED_LOCALES) {
      const copy = portalBranchCopyFor(locale)

      expect(copy.moreBranches(1).length).toBeGreaterThan(0)
      expect(copy.moreBranches(3).length).toBeGreaterThan(0)
      expect(copy.branchOf('Parent')).toContain('Parent')
      expect(copy.openParentChat('Parent')).toContain('Parent')
      expect(copy.untitledChat.length).toBeGreaterThan(0)
    }

    expect(portalBranchCopyFor('en').moreBranches(1)).toBe('1 more branch')
    expect(portalBranchCopyFor('en').moreBranches(3)).toBe('3 more branches')
  })
})
