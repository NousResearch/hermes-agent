// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it } from 'vitest'

import type { HermesPrMergePolicy } from '@/global'
import { I18nProvider } from '@/i18n'
import { $prMergePolicy } from '@/store/pr-automation'
import { $reviewShipInfo } from '@/store/review'

import { ReviewPrAutomation } from './pr-automation'

const policy = (overrides: Partial<NonNullable<HermesPrMergePolicy['pr']>> = {}, autoMergeAllowed = true) => ({
  ghReady: true,
  pr: {
    autoMerge: null,
    baseRef: 'main',
    canDisable: false,
    canEnable: true,
    headSha: '3f1c2a9b7d4e5f60',
    isDraft: false,
    mergeState: 'BLOCKED',
    number: 42,
    state: 'OPEN',
    url: 'https://github.com/acme/widgets/pull/42',
    ...overrides
  },
  repo: { autoMergeAllowed, mergeQueue: false, methods: ['SQUASH' as const], nameWithOwner: 'acme/widgets' }
})

function renderSection() {
  return render(
    <I18nProvider configClient={null} initialLocale="en">
      <ReviewPrAutomation />
    </I18nProvider>
  )
}

describe('ReviewPrAutomation merge when ready', () => {
  beforeEach(() => {
    $reviewShipInfo.set({
      ghReady: true,
      pr: { number: 42, state: 'OPEN', url: 'https://github.com/acme/widgets/pull/42' }
    })
  })

  afterEach(() => {
    cleanup()
    $reviewShipInfo.set({ ghReady: false, pr: null })
    $prMergePolicy.set({ ghReady: false, pr: null, repo: null })
  })

  it('does not reopen the confirm dialog after auto-merge turns on and is later cancelled', () => {
    renderSection()
    act(() => $prMergePolicy.set(policy()))
    fireEvent.click(screen.getByText('Merge when ready'))
    expect(screen.getByText('Merge when ready?')).toBeTruthy()

    act(() => $prMergePolicy.set(policy({ autoMerge: { enabledBy: 'you', method: 'SQUASH' }, canDisable: true })))
    expect(screen.getByText(/Auto-merge on · Squash · 3f1c2a9/)).toBeTruthy()

    act(() => $prMergePolicy.set(policy()))
    expect(screen.getByText('Merge when ready')).toBeTruthy()
    expect(screen.queryByText('Merge when ready?')).toBeNull()
  })

  it('a repository that disallows auto-merge says so and offers no request', () => {
    renderSection()
    act(() => $prMergePolicy.set(policy({ canEnable: false }, false)))

    expect(screen.getByText('This repository does not allow auto-merge')).toBeTruthy()
    expect((screen.getByText('Merge when ready').closest('button') as HTMLButtonElement).disabled).toBe(true)
  })
})
