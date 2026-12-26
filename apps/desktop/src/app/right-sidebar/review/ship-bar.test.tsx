import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $reviewFiles, $reviewScope, $reviewShipInfo } from '@/store/review'

import { PrChecksRow } from './pr-checks-row'
import { ReviewShipBar } from './ship-bar'

const file = (path: string): HermesReviewFile => ({
  added: 1,
  path,
  removed: 0,
  staged: false,
  status: 'M'
})

function renderBar() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <PrChecksRow />
      <ReviewShipBar />
    </I18nProvider>
  )
}

describe('ReviewShipBar', () => {
  beforeEach(() => {
    $reviewFiles.set([file('a.ts')])
    $reviewShipInfo.set({ ghReady: false, pr: null })
    $reviewScope.set('uncommitted')
  })

  afterEach(() => {
    cleanup()
    $reviewFiles.set([])
    $reviewScope.set('uncommitted')
  })

  it('renders the commit bar for the uncommitted scope', () => {
    renderBar()

    expect(screen.getByText('Commit')).toBeTruthy()
  })

  it('renders a read-only note for the branch scope (no working-tree actions)', () => {
    $reviewScope.set('branch')

    const { container } = renderBar()

    // The bar itself must be gone (no Commit button), replaced by the note
    // explaining why — not silently vanishing.
    expect(screen.queryByText('Commit')).toBeNull()
    expect(screen.getByText(/Read-only view/)).toBeTruthy()
    expect(container.firstChild).not.toBeNull()
  })

  it('shows the PR checks on a clean tree, failing ones linked to their logs, without the commit bar', () => {
    $reviewFiles.set([])
    $reviewShipInfo.set({
      ghReady: true,
      localSha: 'c'.repeat(40),
      pr: {
        branch: 'feat/clean',
        checks: [
          { conclusion: 'SUCCESS', kind: 'run', name: 'lint', state: '', status: 'COMPLETED', url: 'https://x/1' },
          { conclusion: 'FAILURE', kind: 'run', name: 'tests', state: '', status: 'COMPLETED', url: 'https://x/2' }
        ],
        headSha: 'c'.repeat(40),
        number: 42,
        state: 'OPEN',
        url: 'https://github.com/o/r/pull/42'
      }
    })

    renderBar()

    expect(screen.getByText('1 of 2 checks failed')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Open the tests log' })).toBeTruthy()
    expect(screen.queryByText('Commit')).toBeNull()
  })

  it('renders nothing for the uncommitted scope when there are no files', () => {
    $reviewFiles.set([])

    const { container } = renderBar()

    expect(container.firstChild).toBeNull()
  })
})
