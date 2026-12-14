// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { HermesReviewFile } from '@/global'
import { I18nProvider } from '@/i18n'
import { $reviewFiles, $reviewIsRepo, $reviewLoading, $reviewScope, $reviewSelectedPath } from '@/store/review'
import { $reviewTestsOnly } from '@/store/review-tests'
import { $currentCwd } from '@/store/session'

import { ReviewPane } from './index'

const file = (path: string, status = 'M'): HermesReviewFile => ({ added: 2, path, removed: 1, staged: false, status })

// The fix-and-delete case from a real edit: the function changed, one check went with it.
const DIFFS: Record<string, string> = {
  'src/math.py': '@@ -1,2 +1,2 @@\n def add(a, b):\n-    return a - b\n+    return a + b\n',
  'tests/test_math.py':
    '@@ -1,4 +1,3 @@\n def test_add():\n     assert add(1, 2) == 3\n-    assert add(-1, 1) == 0\n',
  // Fixture rename only: same checks, new identifier.
  'tests/test_fixture.py':
    '@@ -1,2 +1,2 @@\n-def test_total(numbers):\n-    assert total(numbers) == 6\n+def test_total(values):\n+    assert total(values) == 6\n'
}

function renderPane() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewPane />
    </I18nProvider>
  )
}

describe('ReviewPane changed tests', () => {
  beforeEach(() => {
    window.hermesDesktop = {
      git: { review: { diff: async (_cwd: string, path: string) => DIFFS[path] ?? '' } }
    } as never
    $currentCwd.set('/repo')
    $reviewScope.set('uncommitted')
    $reviewIsRepo.set(true)
    $reviewLoading.set(false)
    $reviewSelectedPath.set(null)
    $reviewFiles.set([file('src/math.py'), file('tests/test_math.py'), file('tests/test_fixture.py')])
  })

  afterEach(() => {
    cleanup()
    $reviewFiles.set([])
    $reviewTestsOnly.set(false)
    delete (window as { hermesDesktop?: unknown }).hermesDesktop
  })

  it('points at the deleted assertion, leaves the fixture rename unflagged, and filters to tests', async () => {
    const { container } = renderPane()

    await waitFor(() => expect(container.querySelectorAll('[data-slot="review-test-flag"]')).toHaveLength(1))

    expect(screen.getByRole('img', { name: '1 assertion removed' })).toBeTruthy()
    expect(container.querySelector('[data-slot="review-tests-summary"]')?.textContent).toBe(
      '2 test files changed · 1 to check'
    )

    fireEvent.click(screen.getByRole('button', { name: 'Show only test changes' }))

    // Rows animate out, so the non-test file leaves on the next frames.
    await waitFor(() => expect(screen.queryByText('math.py')).toBeNull())
    expect(screen.getByText('test_math.py')).toBeTruthy()
    expect(screen.getByText('test_fixture.py')).toBeTruthy()
  })

  it('labels the selected file’s flags as heuristics above its raw diff', async () => {
    $reviewSelectedPath.set('tests/test_math.py')
    const { container } = renderPane()

    await waitFor(() => expect(container.querySelector('[data-slot="review-test-signals"]')).not.toBeNull())

    expect(container.querySelector('[data-slot="review-test-signals"]')?.textContent).toBe(
      '1 assertion removedHeuristic flags, not a test result. Open the diff to judge.'
    )
  })
})
