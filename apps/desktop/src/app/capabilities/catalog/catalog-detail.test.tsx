import { cleanup, render } from '@testing-library/react'
import { afterEach, describe, expect, it } from 'vitest'

import { parseCatalog } from './catalog-data'
import { CatalogDetail } from './catalog-detail'

afterEach(cleanup)

const row = {
  name: 'google-meet',
  tier: 'official',
  description: 'Google Meet for Hermes.',
  repo: 'https://github.com/NousResearch/hermes-official-plugins'
}

function knownIssuesBanner(extra: Record<string, unknown>) {
  const [entry] = parseCatalog('plugins', [{ ...row, ...extra }])
  const { container } = render(<CatalogDetail dialog={false} entry={entry} kind="plugins" related={[]} />)

  return container.querySelector('[data-catalog-known-issues]') as HTMLElement | null
}

describe('CatalogDetail known issues', () => {
  it('warns with each of the feed entry’s known issues before install', () => {
    const banner = knownIssuesBanner({ knownIssues: ['A bot leaves when the turn ends', ''] })

    expect(banner?.getAttribute('role')).toBe('alert')
    expect([...(banner?.querySelectorAll('p') ?? [])].map(p => p.textContent)).toEqual([
      'Known issue: A bot leaves when the turn ends'
    ])
  })

  it('shows no banner for an entry without known issues', () => {
    expect(knownIssuesBanner({})).toBeNull()
  })
})
