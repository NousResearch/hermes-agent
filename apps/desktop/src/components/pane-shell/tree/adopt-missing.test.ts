// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { DEFAULT_TREE } from '@/app/contrib/layout-presets'
import { registry } from '@/contrib/registry'

import { allPaneIds, findGroupOfPane, group, split } from './model'
import { $dismissedPanes, $layoutTree, adoptContributedPanes, applyTree, declareDefaultTree } from './store'

const QUAD_LIKE_TREE = split('column', [
  split('row', [group(['sessions', 'files'], { id: 'grp-sessions' }), group(['workspace'], { id: 'grp-main' })]),
  split('row', [group(['terminal'], { id: 'grp-terminal' }), group(['review'], { id: 'grp-review' })])
])

const disposers: (() => void)[] = []

beforeEach(() => {
  window.localStorage.clear()
  $layoutTree.set(null)
  $dismissedPanes.set(new Set())

  for (const [id, data] of [
    ['sessions', { dock: { pane: 'workspace', pos: 'left' }, placement: 'left' }],
    ['bots', { dock: { pane: 'sessions', pos: 'center' }, placement: 'left' }],
    ['workspace', { placement: 'main', uncloseable: true }],
    ['portal-overview', { dock: { pane: 'workspace', pos: 'right' }, placement: 'right', uncloseable: true }],
    ['files', { dock: { pane: 'workspace', pos: 'right' }, placement: 'right' }],
    ['review', { placement: 'right' }],
    ['terminal', { placement: 'bottom' }],
    ['plugin-workspace:hermes-bots:screen:ops', { dock: { pane: 'portal-overview', pos: 'center' }, placement: 'right' }]
  ] as const) {
    disposers.push(registry.register({ area: 'panes', data, id, render: () => null, title: id }))
  }
})

afterEach(() => {
  disposers.splice(0).forEach(dispose => dispose())
  $layoutTree.set(null)
  $dismissedPanes.set(new Set())
})

describe('adoptMissingPanes keeps non-left panes out of sessions', () => {
  it('does not re-insert dismissed default tools into sessions on declareDefaultTree', () => {
    $dismissedPanes.set(new Set(['terminal', 'review']))
    $layoutTree.set(
      split('row', [
        group(['sessions'], { id: 'grp-sessions' }),
        group(['workspace'], { id: 'grp-main' }),
        group(['portal-overview', 'files'], { id: 'grp-right' })
      ])
    )

    declareDefaultTree(DEFAULT_TREE)

    const tree = $layoutTree.get()!
    expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
    expect(allPaneIds(tree)).not.toContain('terminal')
    expect(allPaneIds(tree)).not.toContain('review')
  })

  it('places an undismissed missing right-side tool on the right instead of into sessions', () => {
    $layoutTree.set(
      split('row', [
        group(['sessions'], { id: 'grp-sessions' }),
        group(['workspace'], { id: 'grp-main' }),
        group(['files'], { id: 'grp-files' })
      ])
    )

    declareDefaultTree(DEFAULT_TREE)

    const tree = $layoutTree.get()!
    expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
    expect(findGroupOfPane(tree, 'review')?.id).toBe(findGroupOfPane(tree, 'files')?.id)
    expect(findGroupOfPane(tree, 'terminal')?.id).not.toBe(findGroupOfPane(tree, 'sessions')?.id)
  })

  it('keeps standalone portal-overview and its docked plugin pane out of sessions when applying a preset', () => {
    $layoutTree.set(
      split('row', [
        group(['sessions'], { id: 'grp-sessions' }),
        group(['workspace'], { id: 'grp-main' }),
        group(['portal-overview', 'plugin-workspace:hermes-bots:screen:ops'], { id: 'grp-overview' })
      ])
    )

    applyTree(DEFAULT_TREE, 'default')

    const tree = $layoutTree.get()!
    expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions'])
    const overviewGroup = findGroupOfPane(tree, 'portal-overview')!
    expect(overviewGroup.id).not.toBe(findGroupOfPane(tree, 'sessions')?.id)
    expect(findGroupOfPane(tree, 'plugin-workspace:hermes-bots:screen:ops')?.id).toBe(overviewGroup.id)
  })

  it('does not pull portal-overview into sessions when a preset stacks files with sessions', () => {
    $layoutTree.set(
      split('row', [
        group(['sessions'], { id: 'grp-sessions' }),
        group(['workspace'], { id: 'grp-main' }),
        group(['portal-overview', 'files', 'review', 'terminal'], { id: 'grp-right' })
      ])
    )

    applyTree(QUAD_LIKE_TREE, 'quad')

    const tree = $layoutTree.get()!
    expect(findGroupOfPane(tree, 'sessions')?.panes).not.toContain('portal-overview')
    expect(findGroupOfPane(tree, 'portal-overview')?.id).not.toBe(findGroupOfPane(tree, 'sessions')?.id)
  })

  it('still adopts left-placement panes into the sessions group', () => {
    $layoutTree.set(
      split('row', [
        group(['sessions', 'bots'], { id: 'grp-sessions' }),
        group(['workspace'], { id: 'grp-main' })
      ])
    )

    applyTree(DEFAULT_TREE, 'default')

    expect(findGroupOfPane($layoutTree.get()!, 'bots')?.id).toBe(findGroupOfPane($layoutTree.get()!, 'sessions')?.id)
  })

  it('keeps non-left panes out of sessions during live adoptContributedPanes (center dock and placement match)', () => {
    disposers.push(
      registry.register({
        area: 'panes',
        data: { dock: { pane: 'files', pos: 'center' }, placement: 'right' },
        id: 'plugin-workspace:hermes-bots:screen:docked-to-files',
        render: () => null,
        title: 'Docked to files'
      })
    )
    $layoutTree.set(
      split('row', [
        group(['sessions', 'files'], { id: 'grp-sessions' }),
        group(['workspace'], { id: 'grp-main' })
      ])
    )

    adoptContributedPanes()

    const tree = $layoutTree.get()!
    const sessionsId = findGroupOfPane(tree, 'sessions')?.id
    expect(findGroupOfPane(tree, 'sessions')?.panes).toEqual(['sessions', 'files', 'bots'])
    expect(findGroupOfPane(tree, 'plugin-workspace:hermes-bots:screen:docked-to-files')?.id).not.toBe(sessionsId)
    expect(findGroupOfPane(tree, 'review')?.id).not.toBe(sessionsId)
    expect(findGroupOfPane(tree, 'portal-overview')?.id).not.toBe(sessionsId)
  })
})
