// @vitest-environment jsdom
import { cleanup, render } from '@testing-library/react'
import { afterEach, expect, it } from 'vitest'

import { useRevealWhenSelected } from './portal-reveal'

afterEach(cleanup)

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
