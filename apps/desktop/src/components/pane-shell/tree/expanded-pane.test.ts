import { afterEach, beforeEach, expect, it } from 'vitest'

import { $narrowOverlayPaneIds } from '../narrow-overlay-state'

import { $expandedPane, toggleExpandedPane, watchExpandedPane } from './expanded-pane'
import { group, setActivePane, split } from './model'
import { $dismissedPanes, $hiddenTreePanes, $layoutTree, $narrowViewport, setTreePaneHidden } from './store'

const isPage = (id: string) => id.startsWith('page')
const landed = () => new Promise(resolve => setTimeout(resolve))
let stop = () => {}

beforeEach(() => {
  $hiddenTreePanes.set(new Set())
  $dismissedPanes.set(new Set())
  $narrowViewport.set(false)
  $narrowOverlayPaneIds.set(new Set())
  $layoutTree.set(
    split('row', [group(['workspace']), group(['page-1', 'page-2', 'files'], { active: 'page-1', id: 'side' })])
  )
  stop = watchExpandedPane()
  toggleExpandedPane('page-1', isPage)
})

afterEach(() => {
  stop()
  $expandedPane.set(null)
  $layoutTree.set(null)
})

const front = async (id: string) => {
  $layoutTree.set(setActivePane($layoutTree.get()!, 'side', id))
  await landed()
}

it('never touches the layout, and the same button restores', () => {
  const tree = $layoutTree.get()
  expect($expandedPane.get()).toBe('page-1')
  toggleExpandedPane('page-1', isPage)
  expect($expandedPane.get()).toBeNull()
  expect($layoutTree.get()).toBe(tree)
})

it('follows its strip to another page, and restores for a pane of another kind', async () => {
  await front('page-2')
  expect($expandedPane.get()).toBe('page-2')
  await front('files')
  expect($expandedPane.get()).toBeNull()
})

it('restores when its pane leaves the screen or the window turns narrow', async () => {
  setTreePaneHidden('page-1', true)
  await landed()
  expect($expandedPane.get()).toBeNull()

  setTreePaneHidden('page-1', false)
  await front('page-1')
  toggleExpandedPane('page-1', isPage)
  $narrowViewport.set(true)
  await landed()
  expect($expandedPane.get()).toBeNull()
})

it('follows the tabs of a sheet in a narrow window, which the tree does not', async () => {
  $expandedPane.set(null)
  $narrowViewport.set(true)
  $narrowOverlayPaneIds.set(new Set(['page-1']))
  toggleExpandedPane('page-1', isPage)

  $narrowOverlayPaneIds.set(new Set(['page-2']))
  await landed()
  expect($expandedPane.get()).toBe('page-2')

  $narrowOverlayPaneIds.set(new Set())
  await landed()
  expect($expandedPane.get()).toBeNull()
})

it('follows a sheet to a page that stands in another zone of the side', async () => {
  $expandedPane.set(null)
  $layoutTree.set(split('row', [group(['workspace']), group(['page-1']), group(['page-2'])]))
  $narrowViewport.set(true)
  $narrowOverlayPaneIds.set(new Set(['page-1', 'page-2']))
  toggleExpandedPane('page-1', isPage)

  $narrowOverlayPaneIds.set(new Set(['page-2', 'page-1']))
  await landed()
  expect($expandedPane.get()).toBe('page-2')
})
