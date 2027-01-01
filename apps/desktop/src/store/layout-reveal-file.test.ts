// @vitest-environment jsdom
import { afterEach, expect, it } from 'vitest'

import { findGroupOfPane, group } from '@/components/pane-shell/tree/model'
import { $layoutTree } from '@/components/pane-shell/tree/store'

import { $revealInTreeRequest, FILES_PANE_ID, revealFileInTree } from './layout'

afterEach(() => {
  $layoutTree.set(null)
  $revealInTreeRequest.set(null)
})

it('"Reveal in side bar" brings the Files tab to the front of its group', () => {
  // Files shares a group with Review, and Review is the tab on top.
  $layoutTree.set(group([FILES_PANE_ID, 'review'], { active: 'review', id: 'right' }))

  revealFileInTree('/w/src/a.ts')

  expect(findGroupOfPane($layoutTree.get()!, FILES_PANE_ID)?.active).toBe(FILES_PANE_ID)
  expect($revealInTreeRequest.get()).toBe('/w/src/a.ts')
})
