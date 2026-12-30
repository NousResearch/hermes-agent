// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { act, cleanup, render } from '@testing-library/react'
import { afterEach, beforeAll, expect, it } from 'vitest'

import { paneMirror } from '@/app/chat/pane-mirror'
import { group, split } from '@/components/pane-shell/tree/model'
import { $activeTreeGroup, declareDefaultTree, watchContributedPanes } from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'
import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId } from '@/store/session'
import { $focusedStoredSessionId } from '@/store/session-focus'
import { $removedSessionIds, tombstoneSessions, untombstoneSessions } from '@/store/session-removal'
import { $sessionTiles, closeSessionTile, focusOpenSession, openSessionTile } from '@/store/session-states'

import { useRevealWhenSelected } from './portal-reveal'

afterEach(() => {
  cleanup()
  $sessionTiles.get().forEach(tile => closeSessionTile(tile.storedSessionId))
  $selectedStoredSessionId.set(null)
  $activeGatewayProfile.set('default')
})

/** jsdom has no layout: give the sidebar list and the row the boxes a real 300px-tall list
 *  would have, with the row starting `rowTop` px below the list's top edge. */
function place(list: HTMLElement, row: HTMLElement, rowTop: number) {
  const rect = (top: number, height: number) => ({ top, bottom: top + height, height }) as DOMRect

  list.getBoundingClientRect = () => rect(100, 300)
  row.getBoundingClientRect = () => rect(100 + rowTop - list.scrollTop, 40)
}

function Row({ selected }: { selected: boolean }) {
  const ref = useRevealWhenSelected<HTMLDivElement>(selected)

  return <div data-testid="row" ref={ref} />
}

function Sidebar({ selected }: { selected: boolean }) {
  return (
    <div data-testid="outer" style={{ overflowY: 'auto' }}>
      <div data-testid="list" style={{ overflowY: 'auto' }}>
        <Row selected={selected} />
      </div>
    </div>
  )
}

function mount(rowTop: number) {
  const view = render(<Sidebar selected={false} />)
  const list = view.getByTestId('list')
  place(list, view.getByTestId('row'), rowTop)

  return { list, outer: view.getByTestId('outer'), select: () => view.rerender(<Sidebar selected />) }
}

// HADESK-469: a new agent sorts below the fold, and opening its chat left its selected row there.
it('scrolls only the sidebar list to bring a newly selected row below the fold into view', () => {
  const { list, outer, select } = mount(500)

  select()

  // Centred, so the list shrinking a little as the new chat loads cannot hide it again.
  expect(list.scrollTop).toBe(370)
  expect(outer.scrollTop).toBe(0)
})

it('leaves the list where it is when the selected row is already visible', () => {
  const { list, select } = mount(120)

  select()

  expect(list.scrollTop).toBe(0)
})

// App-lifetime watchers with no unsubscribe: once per file, like the app installs them.
beforeAll(() => {
  registry.register({
    area: 'panes',
    data: { placement: 'main', uncloseable: true },
    id: 'workspace',
    render: () => null,
    title: 'Chat'
  })
  watchContributedPanes()
  paneMirror({
    anchor: tile => tile.anchor,
    close: closeSessionTile,
    dir: tile => tile.dir,
    key: tile => tile.storedSessionId,
    minWidth: '20rem',
    prefix: 'session-tile',
    render: () => null,
    source: $sessionTiles,
    title: id => id
  })()
})

interface Selection {
  focused: null | string
  profile: string
  removed: ReadonlySet<string>
}

/** Two tabs as the app holds them: `top-chat` in main, `low-chat` in a tab over it. The row under test
 *  is the top agent's, 500px out of view, selected while `isSelected` holds. */
function mountTabs(isSelected: (selection: Selection) => boolean) {
  declareDefaultTree(split('row', [group(['sessions'], { id: 'sidebar' }), group(['workspace'], { id: 'main' })]))
  $selectedStoredSessionId.set('top-chat')
  $activeTreeGroup.set('main')
  openSessionTile('low-chat', 'center')
  focusOpenSession('low-chat')

  function Agents() {
    const focused = useStore($focusedStoredSessionId)
    const profile = useStore($activeGatewayProfile)
    const removed = useStore($removedSessionIds)

    return <Sidebar selected={isSelected({ focused, profile, removed })} />
  }

  const view = render(<Agents />)
  const list = view.getByTestId('list')
  place(list, view.getByTestId('row'), 500)

  return list
}

it('keeps the list still when a closed tab leaves another agent in front, and still follows a chosen chat', () => {
  const list = mountTabs(({ focused }) => focused === 'top-chat')
  expect($focusedStoredSessionId.get()).toBe('low-chat')

  act(() => closeSessionTile('low-chat'))
  expect($focusedStoredSessionId.get()).toBe('top-chat')
  expect(list.scrollTop).toBe(0)

  act(() => {
    openSessionTile('low-chat', 'center')
    focusOpenSession('low-chat')
  })
  act(() => void focusOpenSession('top-chat'))
  expect($focusedStoredSessionId.get()).toBe('top-chat')
  expect(list.scrollTop).toBe(370)
})

// The archived chat's row goes first: a tab that never recorded its owner (opened from ⌘K) then falls
// back to the window's agent while it is still in front, and closes only after the backend answered.
it('keeps the list still while the chat in front is being archived', () => {
  const list = mountTabs(({ focused, removed }) => focused === 'top-chat' || removed.has('low-chat'))

  act(() => tombstoneSessions(['low-chat'], 'default'))
  expect($focusedStoredSessionId.get()).toBe('low-chat')
  expect(list.scrollTop).toBe(0)

  act(() => closeSessionTile('low-chat'))
  expect(list.scrollTop).toBe(0)
  untombstoneSessions(['low-chat'], 'default')
})

it('reveals an agent picked for a new draft after a tab close left a draft in front', () => {
  const list = mountTabs(({ focused, profile }) => !focused && profile === 'writer')
  act(() => $selectedStoredSessionId.set(null))
  act(() => void focusOpenSession('low-chat'))
  expect($focusedStoredSessionId.get()).toBe('low-chat')

  act(() => closeSessionTile('low-chat'))
  expect($focusedStoredSessionId.get()).toBeNull()

  act(() => $activeGatewayProfile.set('writer'))
  expect(list.scrollTop).toBe(370)
})
