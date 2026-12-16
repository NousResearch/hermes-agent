import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { RequestWindowResponse } from '@/types/hermes'

import { SpendWindow } from './spend-window'
import { emptyBucket } from './window'

const mocks = vi.hoisted(() => ({ getRequestWindow: vi.fn() }))

vi.mock('@/hermes', () => ({ getRequestWindow: mocks.getRequestWindow }))

const answered = (): RequestWindowResponse => ({
  by_kind: { auxiliary: emptyBucket(), child: emptyBucket(), main: { ...emptyBucket(), requests: 1 } },
  end: 2_000,
  providers: ['p-1'],
  rows: [
    {
      api_calls: 1,
      cache_read_tokens: 0,
      cache_write_tokens: 0,
      estimated_usd: null,
      input_tokens: 1,
      kind: 'main',
      model: 'm',
      observed_usd: null,
      output_tokens: 0,
      provider: 'p-1',
      reasoning_tokens: 0,
      recorded_at: 1_500,
      source: 'cli',
      task: ''
    }
  ],
  sources: ['cli'],
  start: 1_000,
  total: { ...emptyBucket(), requests: 1 },
  unrecorded: { replies: 0, sessions: 0 }
})

const exportButton = () => screen.getByRole('button', { name: 'Export' }) as HTMLButtonElement

afterEach(() => {
  cleanup()
  mocks.getRequestWindow.mockReset()
})

it('refuses to export an answer to a question the screen no longer asks', async () => {
  mocks.getRequestWindow.mockResolvedValue(answered())
  const view = render(<SpendWindow scopes={[{ connectionId: 'local', profile: 'default' }]} />)

  await waitFor(() => expect(exportButton().disabled).toBe(false))

  // Another agent's window is loading: the rows on hand answer the old scope.
  mocks.getRequestWindow.mockReturnValue(new Promise(() => {}))
  view.rerender(<SpendWindow scopes={[{ connectionId: 'local', profile: 'research' }]} />)
  await waitFor(() => expect(mocks.getRequestWindow).toHaveBeenCalledTimes(2))
  expect(exportButton().disabled).toBe(true)
})

it('refuses to export while the bounds on screen are invalid', async () => {
  mocks.getRequestWindow.mockResolvedValue(answered())
  render(<SpendWindow scopes={[]} />)

  await waitFor(() => expect(exportButton().disabled).toBe(false))
  fireEvent.change(screen.getByLabelText('To'), { target: { value: '2000-01-01T00:00' } })
  expect(exportButton().disabled).toBe(true)
})
