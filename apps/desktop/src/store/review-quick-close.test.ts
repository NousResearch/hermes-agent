// @vitest-environment jsdom
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { toggleDeveloperToolPanel } from '@/app/redesign/developer-tool-panel'
import { group, split } from '@/components/pane-shell/tree/model'
import {
  $layoutTree,
  activateTreePane,
  bindPaneVisibility,
  isPaneVisible,
  revealTreePane
} from '@/components/pane-shell/tree/store'
import { registry } from '@/contrib/registry'

import { bindDesktopMetrics, captureDesktopMetricsGate, resetDesktopMetricsForTests } from './desktop-metrics'
import { immediateMetricsLocks, setMetricsGate } from './desktop-metrics-test-locks'
import { $overviewOpen, closeOverviewPane, openOverviewPane, OVERVIEW_PANE_ID } from './overview-pane'
import { $reviewOpen, closeReview, openReviewFor, toggleReview } from './review'
import { $shellChoice } from './shell-variant'

const START = Date.UTC(2026, 11, 27, 12, 0, 0)
let quickCloses: unknown[] = []
let stopPanes = () => {}

const wait = (ms: number) => vi.setSystemTime(Date.now() + ms)
const settle = () => new Promise(resolve => setTimeout(resolve, 0))

// The redesigned shell with its real side panel: Overview and Review as tabs beside the chat.
beforeEach(async () => {
  immediateMetricsLocks()
  vi.useFakeTimers({ toFake: ['Date'] })
  vi.setSystemTime(START)
  window.localStorage.clear()
  resetDesktopMetricsForTests()
  quickCloses = []
  $shellChoice.set(true)
  stopPanes = registry.registerMany(
    [OVERVIEW_PANE_ID, 'review'].map(id => ({ id, area: 'panes', data: { placement: 'right' }, render: () => null }))
  )
  $layoutTree.set(
    split('row', [group(['sessions']), group(['workspace']), group([OVERVIEW_PANE_ID, 'review'], { id: 'side' })])
  )
  bindPaneVisibility(OVERVIEW_PANE_ID, $overviewOpen, closeOverviewPane, openOverviewPane)
  bindPaneVisibility('review', $reviewOpen, closeReview, () => openReviewFor(null))
  await setMetricsGate(captureDesktopMetricsGate, 'on')
  bindDesktopMetrics(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'shared_metrics.desktop_dislike') {
      quickCloses.push(params)
    }

    return { ok: true } as never
  })
})

afterEach(() => {
  stopPanes()
  closeReview()
  closeOverviewPane()
  resetDesktopMetricsForTests()
  $layoutTree.set(null)
  $shellChoice.set(null)
  vi.useRealTimers()
})

it('a Review read for a while is not a quick close because its tab was picked again just before', async () => {
  toggleReview()
  wait(60_000)
  activateTreePane('side', 'review')
  wait(1000)
  toggleReview()
  await settle()

  expect($reviewOpen.get()).toBe(false)
  expect(quickCloses).toEqual([])

  // Opened and shut at once still counts.
  toggleReview()
  wait(1000)
  toggleReview()
  await settle()

  expect(quickCloses).toEqual([{ signal: 'quick_close', target: 'review_pane' }])
})

it('hiding the side panel right after showing it is not a quick close of the Review inside it', async () => {
  openReviewFor(null)
  revealTreePane('review')
  wait(60_000)
  toggleDeveloperToolPanel()
  wait(60_000)
  toggleDeveloperToolPanel()
  expect(isPaneVisible('review')).toBe(true)
  wait(1000)
  toggleDeveloperToolPanel()
  await settle()

  expect($reviewOpen.get()).toBe(false)
  expect(quickCloses).toEqual([])
})
