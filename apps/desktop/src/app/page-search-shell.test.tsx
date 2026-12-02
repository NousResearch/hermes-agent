import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import { PageSearchShell } from './page-search-shell'

afterEach(cleanup)

it('drops the trailing action to its own right-aligned row on narrow screens only', () => {
  render(
    <PageSearchShell
      activeTab="skills"
      onTabChange={vi.fn()}
      searchHidden
      searchTrailingAction={<span>profile-scope</span>}
      tabs={[
        { id: 'skills', label: 'Skills' },
        { id: 'plugins', label: 'Plugins' }
      ]}
      tabsAlign="start"
    >
      <div>body</div>
    </PageSearchShell>
  )

  const trailing = screen.getByText('profile-scope').parentElement as HTMLElement
  const header = trailing.parentElement as HTMLElement

  // Wide screens keep the single-row grid exactly as before.
  expect(header.className).toContain('grid-cols-[minmax(0,1fr)_auto_auto]')
  // Narrow screens collapse the grid and move the trailing cell under the tabs.
  expect(header.className).toContain('max-md:grid-cols-1')
  expect(trailing.className).toContain('max-md:col-start-1')
  expect(trailing.className).toContain('max-md:row-start-2')
  expect(trailing.className).toContain('justify-end')
})
