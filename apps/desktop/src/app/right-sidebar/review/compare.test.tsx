// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { requestComposerInsert } from '@/app/chat/composer/focus'
import { I18nProvider } from '@/i18n'
import { $reviewScopeCwd, clearReviewPin } from '@/store/review'
import {
  $reviewPin,
  $reviewPinDrift,
  $reviewTurnRecords,
  MAX_REVIEW_TURN_RECORDS,
  type ReviewTargetPin,
  type ReviewTurnRecord
} from '@/store/review-range'
import { $currentCwd } from '@/store/session'

import { ReviewCompareMenu, ReviewPinBanner } from './compare'

vi.mock('@/app/chat/composer/focus', () => ({ requestComposerInsert: vi.fn() }))
vi.mock('@/lib/oneshot', () => ({ requestOneShot: vi.fn() }))
vi.mock('@/store/coding-status', () => ({ refreshRepoStatus: vi.fn(), repoStatusForCwd: () => ({ get: () => null }) }))

const id = (n: number) => String(n % 10).repeat(40)

beforeEach(() => {
  ;(window as unknown as { hermesDesktop?: unknown }).hermesDesktop = {
    git: {
      review: {
        diff: vi.fn(async () => ''),
        list: vi.fn(async () => ({ base: null, files: [] })),
        // A chosen base is two real commits: nothing outside the repository is named.
        rangeAccess: vi.fn(async (_cwd: string, spec: string) => {
          const [base, head] = spec.split('..')

          return { base, head, objects: null }
        })
      }
    }
  }
  $reviewScopeCwd.set(null)
  $currentCwd.set('/repo')
  $reviewTurnRecords.set([])
  clearReviewPin()
})

afterEach(() => {
  cleanup()
  clearReviewPin()
  delete (window as unknown as { hermesDesktop?: unknown }).hermesDesktop
})

describe('the compare menu', () => {
  it('reaches every retained turn of the repository, the oldest included', async () => {
    const records: ReviewTurnRecord[] = Array.from({ length: MAX_REVIEW_TURN_RECORDS }, (_, i) => ({
      cwd: '/repo',
      end: { head: 'h', tree: `e${i}`.padEnd(40, 'f') },
      id: `turn-${i + 1}`,
      owner: null,
      prompt: `prompt ${i + 1}`,
      runtimeId: 'rt',
      start: { head: 'h', tree: `s${i}`.padEnd(40, 'f') },
      startedAt: i
    }))

    $reviewTurnRecords.set(records)
    render(
      <I18nProvider>
        <ReviewCompareMenu onChooseBase={() => undefined} />
      </I18nProvider>
    )

    fireEvent.pointerDown(screen.getByRole('button', { name: 'Compare…' }), { button: 0, ctrlKey: false })
    const items = (await screen.findAllByRole('menuitem')).filter(item => item.hasAttribute('data-turn-id'))

    expect(items).toHaveLength(MAX_REVIEW_TURN_RECORDS)
    fireEvent.click(screen.getByRole('menuitem', { name: 'prompt 1' }))
    expect($reviewPin.get()).toMatchObject({ kind: 'turn', turnId: 'turn-1' })
  })
})

describe('a pinned base', () => {
  const pin: ReviewTargetPin = {
    base: id(1),
    cwd: '/repo',
    head: id(8),
    kind: 'target',
    mode: 'mergeBase',
    owner: null,
    ref: 'release/1.2',
    target: id(2)
  }

  const mount = () =>
    render(
      <I18nProvider>
        <ReviewPinBanner />
      </I18nProvider>
    )

  it('discloses a moved merge base and tip while the ref is unchanged, and asks about the pinned tip', async () => {
    $reviewPin.set(pin)
    $reviewPinDrift.set({ gone: false, head: id(9), sha: id(5), target: id(2) })
    mount()

    const drift = screen.getByRole('status')
    expect(drift.textContent).toContain(`merge base with release/1.2 is now ${id(5).slice(0, 7)}`)
    expect(drift.textContent).toContain(`HEAD has moved to ${id(9).slice(0, 7)}`)
    expect(screen.getByRole('button', { name: 'Use new base' })).toBeTruthy()
    expect(screen.getByText(`${id(1).slice(0, 7)} → ${id(8).slice(0, 7)}`, { exact: false })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Ask the agent to review' }))
    await vi.waitFor(() => expect(requestComposerInsert).toHaveBeenCalled())
    const prompt = vi.mocked(requestComposerInsert).mock.calls.at(-1)?.[0] ?? ''
    expect(prompt).toContain(
      `\`git -C '/repo' --no-optional-locks diff --no-ext-diff --no-textconv ${id(1)} ${id(8)}\``
    )
    expect(prompt).not.toContain('GIT_ALTERNATE_OBJECT_DIRECTORIES')
  })

  it('offers to take in new commits when only HEAD moved', () => {
    $reviewPin.set(pin)
    $reviewPinDrift.set({ gone: false, head: id(9), sha: id(1), target: id(2) })
    mount()

    expect(screen.getByRole('status').textContent).not.toContain('merge base')
    expect(screen.getByRole('button', { name: 'Include new commits' })).toBeTruthy()
  })
})
