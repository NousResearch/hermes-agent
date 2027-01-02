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

/** An agent's card: its own row at the list's top, its open chat `chatTop` px below that edge. */
function mountAgentWithChat(chatTop: number, scrolledTo: number) {
  function Card({ open }: { open: boolean }) {
    return (
      <div data-testid="list" style={{ overflowY: 'auto' }}>
        <div data-slot="agent-group">
          <Row selected={open} />
          <div data-session-key="chat">
            <button aria-current={open ? 'page' : undefined} data-testid="chat" type="button" />
          </div>
        </div>
      </div>
    )
  }

  const view = render(<Card open={false} />)
  const list = view.getByTestId('list')
  place(list, view.getByTestId('row'), 0)
  place(list, view.getByTestId('chat'), chatTop)
  list.scrollTop = scrolledTo

  return { list, openChat: () => view.rerender(<Card open />) }
}

// HADESK-1256: the agent's row is far above a chat clicked in the middle of its long list.
it.each([
  ['in full', 2100],
  ['in part, at the edge', 2280]
])('leaves the list where it is when the opened chat is on screen %s', (_part, chatTop) => {
  const { list, openChat } = mountAgentWithChat(chatTop, 2000)

  openChat()

  expect(list.scrollTop).toBe(2000)
})

it('goes to the opened chat, not the agent row, when it was opened from elsewhere', () => {
  const { list, openChat } = mountAgentWithChat(4000, 2000)

  openChat()

  expect(list.scrollTop).toBe(3870)
})
