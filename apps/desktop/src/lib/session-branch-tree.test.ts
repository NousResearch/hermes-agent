import { describe, expect, it } from 'vitest'

import type { SessionInfo } from '@/types/hermes'

import { makeSessionInfo } from '../test/session-info'

import { branchDescendantIds, branchTreeKey, flattenSessionsWithBranches, forkParentId } from './session-branch-tree'

const session = (id: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  makeSessionInfo({ id, message_count: 1, source: 'cli', title: id, ...overrides })

const fork = (id: string, parentId: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  session(id, { _branched_from: parentId, parent_session_id: parentId, ...overrides })

const reset = (id: string, parentId: string, overrides: Partial<SessionInfo> = {}): SessionInfo =>
  session(id, { _reset_from: parentId, parent_session_id: parentId, ...overrides })

describe('forkParentId', () => {
  it('returns undefined for /new and idle/daily reset lineage', () => {
    expect(forkParentId(reset('next', 'prev'))).toBeUndefined()
  })

  it('returns the branch parent for a genuine /branch fork', () => {
    expect(forkParentId(fork('branch', 'parent'))).toBe('parent')
  })

  it('falls back to parent_session_id for legacy/optimistic forks without the marker', () => {
    expect(forkParentId(session('branch', { parent_session_id: 'parent' }))).toBe('parent')
  })
})

describe('flattenSessionsWithBranches', () => {
  it('nests branch rows under their parent with tree stems', () => {
    const parent = session('parent', { last_active: 20 })
    const branchA = fork('branch-a', 'parent', { last_active: 15 })
    const branchB = fork('branch-b', 'parent', { last_active: 10 })

    expect(flattenSessionsWithBranches([parent, branchA, branchB])).toEqual([
      { session: parent },
      { branchStem: '├─ ', session: branchA },
      { branchStem: '└─ ', session: branchB }
    ])
  })

  it('follows a compressed parent via lineage root id', () => {
    const tip = session('tip', { _lineage_root_id: 'root', last_active: 30 })
    const branch = fork('branch', 'root', { last_active: 10 })

    expect(flattenSessionsWithBranches([tip, branch])).toEqual([
      { session: tip },
      { branchStem: '└─ ', session: branch }
    ])
  })

  it('collapses a stale compression tip into its continuation instead of nesting it (#82290)', () => {
    // Old tip (#3) and its continuation (#4) both survived in the store. They
    // share one lineage root, so they are one conversation: a single row for
    // the live tip, no └─ stem.
    const oldTip = session('old-tip', { _lineage_root_id: 'root', last_active: 100, started_at: 50 })

    const continuation = session('continuation', {
      _lineage_root_id: 'root',
      last_active: 100,
      parent_session_id: 'old-tip',
      started_at: 100
    })

    expect(flattenSessionsWithBranches([oldTip, continuation])).toEqual([{ session: continuation }])
    expect(flattenSessionsWithBranches([continuation, oldTip], { preserveOrder: true })).toEqual([
      { session: continuation }
    ])
  })

  it('collapses the lineage root row once its continuation carries the root id', () => {
    const root = session('root', { last_active: 40 })

    const continuation = session('continuation', {
      _lineage_root_id: 'root',
      last_active: 60,
      parent_session_id: 'root'
    })

    const branch = session('branch', { last_active: 50, parent_session_id: 'root' })

    expect(flattenSessionsWithBranches([root, continuation, branch])).toEqual([
      { session: continuation },
      { branchStem: '└─ ', session: branch }
    ])
  })

  it('nests a branch of a collapsed stale tip under the live tip', () => {
    const oldTip = session('old-tip', { _lineage_root_id: 'root', last_active: 30 })
    const tip = session('tip', { _lineage_root_id: 'root', last_active: 90, parent_session_id: 'old-tip' })
    const branch = session('branch', { last_active: 70, parent_session_id: 'old-tip' })

    expect(flattenSessionsWithBranches([oldTip, tip, branch])).toEqual([
      { session: tip },
      { branchStem: '└─ ', session: branch }
    ])
  })

  it('keeps same-lineage ids from different profiles apart', () => {
    const work = session('tip', { _lineage_root_id: 'root', last_active: 20, profile: 'work' })
    const home = session('tip-home', { _lineage_root_id: 'root', last_active: 10, profile: 'home' })

    expect(flattenSessionsWithBranches([work, home]).map(e => e.session.id)).toEqual(['tip', 'tip-home'])
  })

  it('still nests a real branch of a compressed conversation under the live tip', () => {
    const oldTip = session('old-tip', { _lineage_root_id: 'root', last_active: 30 })
    const tip = session('tip', { _lineage_root_id: 'root', last_active: 90, parent_session_id: 'old-tip' })
    const branch = session('branch', { last_active: 70, parent_session_id: 'tip' })

    expect(flattenSessionsWithBranches([oldTip, tip, branch])).toEqual([
      { session: tip },
      { branchStem: '└─ ', session: branch }
    ])
  })

  it('keeps orphan branches at the top level when the parent is missing', () => {
    const branch = fork('branch', 'missing')

    expect(flattenSessionsWithBranches([branch])).toEqual([{ session: branch }])
  })

  it('re-sorts roots by group recency by default (pinned-style jumps without preserveOrder)', () => {
    // Stale important chat first in the caller's array; a recently-active
    // background task second. Default path must lift the fresher root — that
    // is what was scrambling the Pinned section before preserveOrder.
    const important = session('important', { last_active: 10 })
    const background = session('background', { last_active: 99 })

    expect(flattenSessionsWithBranches([important, background]).map(e => e.session.id)).toEqual([
      'background',
      'important'
    ])
  })

  it("preserveOrder keeps the caller's root order even when activity is newer lower down", () => {
    const important = session('important', { last_active: 10 })
    const background = session('background', { last_active: 99 })
    const branch = fork('branch', 'important', { last_active: 50 })

    expect(
      flattenSessionsWithBranches([important, background, branch], { preserveOrder: true }).map(e => ({
        id: e.session.id,
        stem: e.branchStem
      }))
    ).toEqual([
      { id: 'important', stem: undefined },
      { id: 'branch', stem: '└─ ' },
      { id: 'background', stem: undefined }
    ])
  })

  it('renders /new and idle/daily resets as siblings, not nested branches', () => {
    const first = session('first', { last_active: 10 })
    const second = reset('second', 'first', { last_active: 20 })
    const third = reset('third', 'second', { last_active: 30 })

    expect(
      flattenSessionsWithBranches([first, second, third]).map(e => ({ id: e.session.id, stem: e.branchStem }))
    ).toEqual([
      { id: 'third', stem: undefined },
      { id: 'second', stem: undefined },
      { id: 'first', stem: undefined }
    ])
  })

  it('still nests a genuine fork when a reset sibling shares the same parent_session_id', () => {
    const parent = session('parent', { last_active: 10 })
    const branch = fork('branch', 'parent', { last_active: 15 })
    const nextTopic = reset('next', 'parent', { last_active: 20 })

    expect(
      flattenSessionsWithBranches([parent, branch, nextTopic]).map(e => ({ id: e.session.id, stem: e.branchStem }))
    ).toEqual([
      { id: 'next', stem: undefined },
      { id: 'parent', stem: undefined },
      { id: 'branch', stem: '└─ ' }
    ])
  })

  it('nests a parent_session_id-only row (optimistic / legacy fork) when _reset_from is absent', () => {
    const parent = session('parent', { last_active: 20 })
    const branch = session('branch', { last_active: 10, parent_session_id: 'parent' })

    expect(flattenSessionsWithBranches([parent, branch])).toEqual([
      { session: parent },
      { branchStem: '└─ ', session: branch }
    ])
  })
})

describe('branch subtree collapse', () => {
  const tree = () => {
    const parent = session('parent', { last_active: 30 })
    const branchA = fork('branch-a', 'parent', { last_active: 20 })
    const branchB = fork('branch-b', 'parent', { last_active: 10 })
    const grandchild = fork('grandchild', 'branch-a', { last_active: 15 })

    return { branchA, branchB, grandchild, parent }
  }

  it('reports each parent subtree and keeps every row open by default', () => {
    const { branchA, branchB, grandchild, parent } = tree()

    const entries = flattenSessionsWithBranches([parent, branchA, branchB, grandchild], {
      collapsedBranches: new Set()
    })

    expect(entries.map(entry => entry.session.id)).toEqual(['parent', 'branch-a', 'grandchild', 'branch-b'])
    expect(entries[0].branch).toEqual({ count: 3, key: 'default::parent', open: true })
    expect(entries[1].branch).toEqual({ count: 1, key: 'default::branch-a', open: true })
    expect(entries[2].branch).toBeUndefined()
  })

  it('folds the whole subtree of one parent and leaves its siblings visible', () => {
    const { branchA, branchB, grandchild, parent } = tree()

    const entries = flattenSessionsWithBranches([parent, branchA, branchB, grandchild], {
      collapsedBranches: new Set(['default::parent'])
    })

    expect(entries).toEqual([{ branch: { count: 3, key: 'default::parent', open: false }, session: parent }])
  })

  it('folds a nested parent without hiding its own sibling', () => {
    const { branchA, branchB, grandchild, parent } = tree()

    const entries = flattenSessionsWithBranches([parent, branchA, branchB, grandchild], {
      collapsedBranches: new Set([branchTreeKey(branchA)])
    })

    expect(entries.map(entry => entry.session.id)).toEqual(['parent', 'branch-a', 'branch-b'])
    expect(entries[1].branch).toEqual({ count: 1, key: 'default::branch-a', open: false })
  })

  it('keys a folded subtree by profile so twins never share the state', () => {
    const workParent = session('work-parent', { last_active: 20, profile: 'work' })
    const workChild = fork('work-child', 'work-parent', { last_active: 10, profile: 'work' })
    const homeParent = session('home-parent', { last_active: 15, profile: 'home' })
    const homeChild = fork('home-child', 'home-parent', { last_active: 5, profile: 'home' })

    const entries = flattenSessionsWithBranches([workParent, workChild, homeParent, homeChild], {
      collapsedBranches: new Set(['work::work-parent'])
    })

    expect(entries.map(entry => entry.session.id)).toEqual(['work-parent', 'home-parent', 'home-child'])
    expect(entries[0].branch).toEqual({ count: 1, key: 'work::work-parent', open: false })
    expect(entries[1].branch).toEqual({ count: 1, key: 'home::home-parent', open: true })
  })

  it('ignores a folded key on a row with no children', () => {
    const leaf = session('leaf')

    expect(flattenSessionsWithBranches([leaf], { collapsedBranches: new Set([branchTreeKey(leaf)]) })).toEqual([
      { session: leaf }
    ])
  })
})

describe('branchDescendantIds', () => {
  it('lists the whole subtree, each child before its own children', () => {
    const parent = session('parent')
    const branchA = fork('branch-a', 'parent')
    const branchB = fork('branch-b', 'parent')
    const grandchild = fork('grandchild', 'branch-a')

    expect(branchDescendantIds([parent, branchA, branchB, grandchild], 'parent')).toEqual([
      'branch-a',
      'branch-b',
      'grandchild'
    ])
  })

  it('returns the durable lineage root of a compressed child', () => {
    const parent = session('parent')
    const child = fork('child-tip', 'parent', { _lineage_root_id: 'child-root' })

    expect(branchDescendantIds([parent, child], 'parent')).toEqual(['child-root'])
  })

  it('follows a child that names a compressed-away ancestor', () => {
    const tip = session('parent-tip', { _lineage_root_id: 'parent-root' })
    const child = fork('child', 'parent-root', { _lineage_root_id: 'child-root' })
    const grandchild = fork('grandchild', 'child')

    expect(branchDescendantIds([tip, child, grandchild], 'parent-tip')).toEqual(['child-root', 'grandchild'])
  })

  it('treats a reset row as a new conversation, not a descendant', () => {
    const parent = session('parent')
    const resetChild = reset('next', 'parent')
    const forkChild = fork('fork', 'parent')

    expect(branchDescendantIds([parent, resetChild, forkChild], 'parent')).toEqual(['fork'])
  })

  it('scopes the walk to the clicked profile when twins share parent and child ids', () => {
    const defaultParent = session('shared-parent', { profile: 'default' })
    const defaultChild = fork('shared-child', 'shared-parent', { profile: 'default' })
    const defaultGrandchild = fork('default-grandchild', 'shared-child', { profile: 'default' })
    const workParent = session('shared-parent', { profile: 'work' })
    const workChild = fork('shared-child', 'shared-parent', { profile: 'work' })
    const workGrandchild = fork('work-grandchild', 'shared-child', { profile: 'work' })

    // The same conversations also surface through the archived, cron and
    // messaging slices the sidebar merges into its branch rows; the twin rows
    // there used to overwrite the clicked profile's id mapping.
    const archivedWorkChild = fork('archive-twin', 'shared-parent', { archived: true, profile: 'work' })
    const cronWorkChild = fork('cron-twin', 'shared-parent', { profile: 'work', source: 'cron' })
    const messagingWorkChild = fork('telegram-twin', 'shared-child', { profile: 'work', source: 'telegram' })

    const rows = [
      defaultParent,
      defaultChild,
      defaultGrandchild,
      workParent,
      workChild,
      workGrandchild,
      archivedWorkChild,
      cronWorkChild,
      messagingWorkChild
    ]

    expect(branchDescendantIds(rows, 'shared-parent', 'default')).toEqual(['shared-child', 'default-grandchild'])
    expect(branchDescendantIds(rows, 'shared-parent', 'work')).toEqual([
      'shared-child',
      'archive-twin',
      'cron-twin',
      'work-grandchild',
      'telegram-twin'
    ])
    // Without the clicked row's profile a bare id naming two profiles must not
    // guess one — that guess is what selected the other profile's subtree.
    expect(branchDescendantIds(rows, 'shared-parent')).toEqual([])
  })

  it('resolves a compression alias a child names through _lineage_ids', () => {
    const parent = session('parent', { _lineage_ids: ['parent-old'], _lineage_root_id: 'parent-root' })
    const child = fork('child', 'parent-old')

    expect(branchDescendantIds([parent, child], 'parent-root')).toEqual(['child'])
  })

  it('stops on a parent cycle without repeating a row', () => {
    const parent = session('parent')
    const child = fork('child', 'parent')
    const loop = session('parent', { _branched_from: 'child' })

    expect(branchDescendantIds([parent, child, loop], 'parent')).toEqual(['child'])
  })
})

describe('flattenSessionsWithBranches keepOpenFor', () => {
  it('shows the ancestor chain of a selected descendant even inside a folded subtree', () => {
    const parent = session('parent')
    const child = fork('child', 'parent')
    const key = branchTreeKey(parent)

    const kept = flattenSessionsWithBranches([parent, child], {
      collapsedBranches: new Set([key]),
      keepOpenFor: new Set(['child'])
    })

    expect(kept.map(entry => entry.session.id)).toEqual(['parent', 'child'])
    expect(kept[0].branch?.open).toBe(true)

    const folded = flattenSessionsWithBranches([parent, child], {
      collapsedBranches: new Set([key]),
      keepOpenFor: new Set(['elsewhere'])
    })

    expect(folded.map(entry => entry.session.id)).toEqual(['parent'])
  })
})
