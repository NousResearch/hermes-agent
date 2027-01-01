import { act, cleanup, render, screen } from '@testing-library/react'
import { frameData, MotionGlobalConfig } from 'motion/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { $previewStatusBySession } from '@/store/preview-status'
import { $shellChoice } from '@/store/shell-variant'

import { ComposerStatusStack } from './index'

const PAUSED = 'data-renderer-animations-paused'
const tray = () => window.document.querySelector<HTMLElement>('[data-slot="composer-status-stack"]')
const FRAME_MS = 20

/** Play *ms* of animation, one frame at a time. The animation clock moves only here, so a slow machine
 *  takes longer to draw the frames but always draws the same ones. */
async function play(ms: number) {
  for (let played = 0; played < ms; played += FRAME_MS) {
    await act(async () => {
      frameData.timestamp += FRAME_MS
      await new Promise(resolve => requestAnimationFrame(resolve))
    })
  }
}

function mountWithOutputs() {
  $previewStatusBySession.set({
    owner: [
      { cwd: '/work', id: 'index', label: 'index.html', target: '/work/site/index.html' },
      { cwd: '/work', id: 'status', label: 'status.html', target: '/work/site/status.html' }
    ]
  })
  render(
    <MemoryRouter initialEntries={['/settings']}>
      <ComposerStatusStack queue={null} sessionId="owner" />
    </MemoryRouter>
  )
}

function dismiss(label: string) {
  const row = screen.getByText(label).closest('.status-row')!
  act(() => (row.querySelector('button[aria-label="Dismiss"]') as HTMLButtonElement).click())
}

beforeEach(() => {
  MotionGlobalConfig.useManualTiming = true
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $previewStatusBySession.set({})
  $shellChoice.set(null)
  MotionGlobalConfig.useManualTiming = false
  window.document.documentElement.removeAttribute(PAUSED)
})

it('folds the redesign tray away after its last output is dismissed, keeping the other output until then', async () => {
  mountWithOutputs()

  dismiss('index.html')
  expect(screen.queryByText('index.html')).toBeNull()
  expect(screen.getByText('status.html')).toBeTruthy()

  dismiss('status.html')
  // Mid-fold: the tray is still on screen, shrinking toward the composer.
  await play(80)
  const opacity = Number(tray()?.style.opacity)
  expect(opacity).toBeGreaterThan(0)
  expect(opacity).toBeLessThan(1)

  await play(600)
  expect(tray()).toBeNull()
})

it('drops the tray at once when the app pauses animations', async () => {
  window.document.documentElement.setAttribute(PAUSED, '')
  mountWithOutputs()

  dismiss('index.html')
  dismiss('status.html')
  // No frame has played: the tray left in the same render.
  expect(tray()).toBeNull()
})
