import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { registry } from '@/contrib/registry'
import { stubResizeObserver } from '@/test/jsdom'

import { group, split } from '../model'
import { $hiddenTreePanes, $layoutTree } from '../store'

import { TreeSplit } from './tree-split'

// A page split above or below the chat nests the chat in a column SECTION. The
// section had no floor of its own, so the pages beside it squeezed the chat
// (declared 22vw) to nothing. The section must carry its children's floors.

beforeAll(() => {
  stubResizeObserver()
  vi.stubGlobal('CSS', { ...globalThis.CSS, escape: (value: string) => value })
})

const disposers: (() => void)[] = []

beforeEach(() => {
  window.localStorage.clear()
  $hiddenTreePanes.set(new Set())

  for (const [id, data] of [
    ['workspace', { placement: 'main', minWidth: '22vw', uncloseable: true }],
    ['route-tile:/capabilities', { minWidth: '22rem' }],
    ['route-tile:/connections', { minWidth: '22rem' }],
    ['route-tile:/library', { minWidth: '22rem' }]
  ] as const) {
    disposers.push(
      registry.register({
        area: 'panes',
        data,
        id,
        render: () => null,
        title: id
      })
    )
  }
})

afterEach(() => {
  cleanup()
  $layoutTree.set(null)
  disposers.splice(0).forEach(dispose => dispose())
})

function mount(section: ReturnType<typeof split>) {
  const tree = split('row', [group(['route-tile:/connections'], { id: 'grp-connections' }), section], undefined, 'row')

  $layoutTree.set(tree)

  const { container } = render(
    <MemoryRouter>
      <TreeSplit node={tree} root rootRow />
    </MemoryRouter>
  )

  // The split-child wrapper the row sizes is the section's parent element.
  return (splitId: string) => container.querySelector<HTMLElement>(`[data-tree-split="${splitId}"]`)?.parentElement
}

describe('a section nested across the row', () => {
  it("floors the chat's column at the widest of its panes", () => {
    const sectionWrapper = mount(
      split(
        'column',
        [group(['route-tile:/capabilities'], { id: 'grp-top' }), group(['workspace'], { id: 'grp-main' })],
        undefined,
        'col'
      )
    )

    expect(sectionWrapper('col')?.style.minWidth).toBe('max(22rem, 22vw)')
  })

  it('floors a row nested in that column at the sum of its panes', () => {
    const sectionWrapper = mount(
      split(
        'column',
        [
          split(
            'row',
            [group(['workspace'], { id: 'grp-main' }), group(['route-tile:/library'], { id: 'grp-lib' })],
            undefined,
            'inner'
          ),
          group(['route-tile:/capabilities'], { id: 'grp-bottom' })
        ],
        undefined,
        'col'
      )
    )

    expect(sectionWrapper('col')?.style.minWidth).toBe('max(calc(22vw + 22rem), 22rem)')
  })

  it('counts a minimized zone as its strip, not its panes', () => {
    const sectionWrapper = mount(
      split(
        'column',
        [
          split(
            'row',
            [
              group(['route-tile:/library'], { id: 'grp-lib', minimized: true }),
              group(['route-tile:/capabilities'], { id: 'grp-cap', minimized: true })
            ],
            undefined,
            'inner'
          ),
          group(['workspace'], { id: 'grp-main' })
        ],
        undefined,
        'col'
      )
    )

    expect(sectionWrapper('col')?.style.minWidth).toBe('max(calc(1.75rem + 1.75rem), 22vw)')
  })
})
