import { act, cleanup, render, screen } from '@testing-library/react'
import { createMemoryRouter, RouterProvider } from 'react-router'
import { afterEach, expect, it } from 'vitest'

import { useSurfaceLocation } from './use-surface-location'

afterEach(cleanup)

it('follows the URL for the primary chat and never redraws a tab for it', async () => {
  let tabDraws = 0

  const Surface = ({ primary }: { primary: boolean }) => {
    const { pathname } = useSurfaceLocation(primary)
    tabDraws += primary ? 0 : 1

    return <output>{pathname}</output>
  }

  // One element across navigations, like a kept-alive pane: only a subscription can redraw it.
  const router = createMemoryRouter([
    {
      element: (
        <>
          <Surface primary />
          <Surface primary={false} />
        </>
      ),
      path: '*'
    }
  ])

  render(<RouterProvider router={router} />)
  const before = tabDraws
  await act(() => router.navigate('/chat-b'))

  expect(screen.getAllByRole('status').map(node => node.textContent)).toEqual(['/chat-b', '/'])
  expect(tabDraws).toBe(before)
})
