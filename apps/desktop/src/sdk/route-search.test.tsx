import { act, cleanup, render } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, describe, expect, it } from 'vitest'

import { useRouteSearchParams } from './route-search'

let seen = ''
let location = { pathname: '', search: '' }
let update: ReturnType<typeof useRouteSearchParams>[1] = () => undefined

function Page({ path }: { path: string }) {
  const [params, set] = useRouteSearchParams(path)
  seen = params.toString()
  update = set
  location = useLocation()

  return null
}

afterEach(() => {
  cleanup()
  seen = ''
})

describe('useRouteSearchParams', () => {
  it("reads and consumes the page's own params", () => {
    render(
      <MemoryRouter initialEntries={['/kanban?board=ops&task=t_1a2b3c4d&keep=1']}>
        <Page path="/kanban" />
      </MemoryRouter>
    )

    expect(seen).toBe('board=ops&task=t_1a2b3c4d&keep=1')

    act(() =>
      update(params => {
        params.delete('board')
        params.delete('task')
      })
    )

    expect(location).toMatchObject({ pathname: '/kanban', search: '?keep=1' })
  })

  it("never reads or rewrites another route's params (a side-tile copy of the page)", () => {
    render(
      <MemoryRouter initialEntries={['/capabilities?board=ops&task=t_1a2b3c4d']}>
        <Page path="/kanban" />
      </MemoryRouter>
    )

    expect(seen).toBe('')

    act(() => update(params => params.delete('task')))

    expect(location).toMatchObject({ pathname: '/capabilities', search: '?board=ops&task=t_1a2b3c4d' })
  })

  it('degrades to empty params outside a router', () => {
    function Bare() {
      seen = useRouteSearchParams('/kanban')[0].toString()

      return null
    }

    expect(() => render(<Bare />)).not.toThrow()
    expect(seen).toBe('')
  })
})
