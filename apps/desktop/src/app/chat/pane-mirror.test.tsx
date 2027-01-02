import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { useState } from 'react'
import { afterEach, describe, expect, it } from 'vitest'

import { group, split } from '@/components/pane-shell/tree/model'
import { renameTreePane } from '@/components/pane-shell/tree/rename-pane'
import { $layoutTree, adoptContributedPanes } from '@/components/pane-shell/tree/store'
import { ContribRender } from '@/contrib/react/boundary'
import { useContributions } from '@/contrib/react/use-contributions'
import { registry } from '@/contrib/registry'

import { paneMirror } from './pane-mirror'

const $tiles = atom([{ id: 'a' }])
const $title = atom('First')

/** The real consumer shape: a contribution's `render` is passed as a prop and
 *  mounted via `createElement(render)`, so its identity IS the component type. */
function PaneHost() {
  const panes = useContributions('panes').filter(pane => pane.id.startsWith('probe:'))

  return <>{panes.map(pane => (pane.render ? <ContribRender key={pane.id} render={pane.render} /> : null))}</>
}

function StatefulBody() {
  const [count, setCount] = useState(0)

  return (
    <button onClick={() => setCount(value => value + 1)} type="button">
      count {count}
    </button>
  )
}

const PROBE_ID = 'probe:a'

afterEach(() => {
  cleanup()
  // The mirror owns the registration; emptying the source disposes it so the
  // global registry never leaks a probe pane into another test file.
  act(() => $tiles.set([]))
})

describe('paneMirror', () => {
  it('keeps the pane body mounted across a title/chrome re-register', () => {
    paneMirror({
      source: $tiles,
      also: [$title],
      close: () => undefined,
      key: tile => tile.id,
      minWidth: '20rem',
      prefix: 'probe',
      render: () => <StatefulBody />,
      title: () => $title.get()
    })()

    render(<PaneHost />)

    // State inside the pane body — the thing a remount destroys.
    fireEvent.click(screen.getByRole('button', { name: 'count 0' }))
    expect(screen.getByRole('button', { name: 'count 1' })).toBeTruthy()

    const before = registry.getArea('panes').find(pane => pane.id === PROBE_ID)
    expect(before?.title).toBe('First')

    // A title refresh re-registers the same contribution id.
    act(() => $title.set('Renamed'))

    const after = registry.getArea('panes').find(pane => pane.id === PROBE_ID)
    expect(after?.title).toBe('Renamed')
    // Invariant: the arrow handed to the registry is the SAME component type,
    // so ContribRender re-renders the existing body instead of remounting it.
    expect(after?.render).toBe(before?.render)
    expect(screen.getByRole('button', { name: 'count 1' })).toBeTruthy()
  })

  it('keeps the split sizes when a pane gets a new id', () => {
    const $chats = atom([{ id: 'old' }])

    $layoutTree.set(
      split('row', [group(['workspace'], { id: 'main' }), group(['chat:old'], { id: 'side' })], [0.5, 0.5])
    )
    const stop = registry.subscribe(adoptContributedPanes)
    paneMirror({
      source: $chats,
      close: () => undefined,
      key: tile => tile.id,
      minWidth: '20rem',
      prefix: 'chat',
      render: () => null,
      title: () => 'Chat'
    })()

    // What rekeySessionTile does: the tree first, then the tile list.
    renameTreePane('chat:old', 'chat:new')
    $chats.set([{ id: 'new' }])

    expect($layoutTree.get()).toMatchObject({
      children: [{ id: 'main' }, { id: 'side', panes: ['chat:new'] }],
      weights: [0.5, 0.5]
    })
    $chats.set([])
    stop()
    $layoutTree.set(null)
  })
})
