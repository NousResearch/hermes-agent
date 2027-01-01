// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { registry } from '@/contrib/registry'

import { group } from './model'
import { $layoutTree, tabStripVisibleForGroup, treeTabCloseTargets } from './store'

const disposers: (() => void)[] = []

afterEach(() => {
  disposers.splice(0).forEach(dispose => dispose())
  $layoutTree.set(null)
})

/** How many registered panes are looked at to answer for one strip of `tabs` tabs. */
function panesReadFor(tabs: number, ask: (paneIds: string[]) => void): number {
  let reads = 0
  const ids = Array.from({ length: tabs }, (_, index) => `session-tile:${tabs}-${index}`)

  disposers.push(
    registry.registerMany(
      ids.map(id => ({
        area: 'panes',
        data: { placement: 'main' },
        get id() {
          reads += 1

          return id
        },
        render: () => null,
        title: id
      }))
    )
  )
  $layoutTree.set(group(ids, { active: ids[0], id: 'g-main' }))
  reads = 0
  ask(ids)

  const answered = reads
  disposers.splice(0).forEach(dispose => dispose())

  return answered
}

it('answers for a tab strip with work that grows in step with its tabs, not faster', () => {
  const questions = [
    (ids: string[]) =>
      expect(treeTabCloseTargets(ids[0]!)).toEqual({ all: ids.length, others: ids.length - 1, right: ids.length - 1 }),
    (ids: string[]) => expect(tabStripVisibleForGroup(group(ids, { active: ids[0], id: 'g-main' }))).toBe(true)
  ]

  for (const ask of questions) {
    expect(panesReadFor(200, ask)).toBeLessThanOrEqual(panesReadFor(20, ask) * 10)
  }
})
