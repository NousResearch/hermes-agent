import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { queryClient } from '@/lib/query-client'
import type { SkillInfo } from '@/types/hermes'

import { parseCatalog } from './catalog-data'
import stock from './provider-fixtures/official-stock.json'
import { SkillCatalog } from './skill-catalog'
import { $catalogCardView } from './store'

// Stock rendering: passes unchanged on pristine upstream eb729a5699 with only this test, its fixture and its snapshot added.
const profile = { connectionId: 'local', profile: 'alice' }
const api = vi.fn()

beforeEach(() => {
  queryClient.clear()
  $catalogCardView.set(true)
  queryClient.setQueryData(
    ['public-catalog', 'skills'],
    parseCatalog('skills', [
      {
        name: 'Public skill',
        category: 'work',
        source: 'github',
        author: 'Public author',
        description: 'Public bytes'
      },
      { name: 'Bundled skill', category: 'work', source: 'built-in', description: 'Bundled bytes' }
    ])
  )
  api.mockReset().mockResolvedValue(stock)
  window.hermesDesktop = { api } as unknown as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  queryClient.clear()
})

const states = ['never-used', 'signed-out', 'flag-off', 'previously-disabled']

async function frozen(state: string, sourceRail = false) {
  const skills: SkillInfo[] =
    state === 'previously-disabled'
      ? [
          {
            name: 'Local remainder',
            description: 'Disabled provider local bytes',
            category: 'work',
            enabled: true,
            provenance: 'agent'
          }
        ]
      : []

  const view = render(
    <QueryClientProvider client={queryClient}>
      <SkillCatalog
        profile={profile}
        renderInstalledAction={() => <button>Local action</button>}
        renderInstalledDetail={() => <p>Local details</p>}
        skills={skills}
      />
    </QueryClientProvider>
  )

  await waitFor(() => expect(api).toHaveBeenCalledTimes(1))

  if (sourceRail) {
    fireEvent.click(screen.getByRole('button', { name: 'Source' }))
  }

  // React useId values depend only on the suite's mount counter, not page semantics.
  const html = view.container.innerHTML.replace(/_r_[^"\s]*/g, 'REACT_ID')
  expect(html).toMatchSnapshot()
  expect(api.mock.calls.map(([request]) => request)).toEqual([
    { path: '/api/skills/hub/official', connectionId: 'local', profile: 'alice', priority: 'foreground' }
  ])
}

it.each(states)('frozen redesigned stock page: %s', state => frozen(state))

it.each(states)('frozen redesigned stock list: %s', async state => {
  $catalogCardView.set(false)
  await frozen(state)
})

it.each(states)('frozen redesigned stock source rail: %s', state => frozen(state, true))
