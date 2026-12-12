import { act, cleanup, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it } from 'vitest'

import { $previewStatusBySession } from '@/store/preview-status'
import { $shellChoice } from '@/store/shell-variant'

import { ComposerStatusStack } from './index'

const PAUSED = 'data-renderer-animations-paused'
const tray = () => window.document.querySelector('[data-slot="composer-status-stack"]')
const settle = (ms: number) => act(() => new Promise(resolve => setTimeout(resolve, ms)))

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

beforeEach(() => $shellChoice.set(true))

afterEach(() => {
  cleanup()
  $previewStatusBySession.set({})
  $shellChoice.set(null)
  window.document.documentElement.removeAttribute(PAUSED)
})

it('folds the redesign tray away after its last output is dismissed, keeping the other output until then', async () => {
  mountWithOutputs()

  dismiss('index.html')
  expect(screen.queryByText('index.html')).toBeNull()
  expect(screen.getByText('status.html')).toBeTruthy()

  dismiss('status.html')
  // Mid-fold: the tray is still on screen, shrinking toward the composer.
  await settle(80)
  expect(tray()).not.toBeNull()

  await settle(600)
  expect(tray()).toBeNull()
})

it('drops the tray at once when the app pauses animations', async () => {
  window.document.documentElement.setAttribute(PAUSED, '')
  mountWithOutputs()

  dismiss('index.html')
  dismiss('status.html')
  await settle(80)
  expect(tray()).toBeNull()
})
