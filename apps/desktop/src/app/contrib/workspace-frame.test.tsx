import { cleanup, render } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { ContribWiringContext } from './context'
import type { WiringApi } from './types'
import { WorkspaceFrame } from './workspace-frame'

/**
 * The persistent xterm host is a root-level `position: fixed; z-index: 4` layer.
 * The workspace frame it chases is a stacking context of its own
 * (`[data-slot='layout-cover']`, `isolation: isolate`), so a host mounted as a
 * shell SIBLING of the frame paints over everything inside it — including the
 * tree's z-40 drop sheets, which is exactly how the right-hand panel's drop
 * target disappeared under the open terminal. The host must therefore be a frame
 * CHILD (below the sheets, above the z-0 pane bodies).
 */

const api = { terminalHost: <div data-persistent-terminal="" /> } as unknown as WiringApi

beforeEach(() => {
  stubResizeObserver()
  stubMenuDomApis()
})

afterEach(cleanup)

describe('workspace frame', () => {
  it('mounts the persistent terminal host inside the isolated frame', () => {
    const { container } = render(
      <MemoryRouter>
        <ContribWiringContext.Provider value={api}>
          <WorkspaceFrame />
        </ContribWiringContext.Provider>
      </MemoryRouter>
    )

    const cover = container.querySelector('[data-slot="layout-cover"]')
    const host = container.querySelector('[data-persistent-terminal]')

    expect(cover).toBeTruthy()
    expect(host).toBeTruthy()
    expect(cover!.contains(host!)).toBe(true)
    // The frame holds the tree too — the host shares the tree's stacking context.
    expect(cover!.querySelector('[data-slot="layout-tree"]')?.contains(host!)).toBe(false)
  })
})
