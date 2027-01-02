import { fireEvent, render, screen } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

import { LibraryHistory } from './library-history'
import type { ItemHistoryView } from './use-item-index'

const view = (change: Partial<ItemHistoryView> = {}): ItemHistoryView => ({
  chats: 30,
  more: true,
  loading: false,
  progress: null,
  failed: false,
  failedOp: null,
  unread: 0,
  loadOlder: vi.fn(async () => undefined),
  retry: vi.fn(async () => undefined),
  ...change
})

it('retries a failed refresh instead of looking one page further', () => {
  const retry = vi.fn(async () => undefined)
  const loadOlder = vi.fn(async () => undefined)

  render(
    <LibraryHistory
      checkedAt={1}
      history={view({ failed: true, failedOp: 'refresh', loadOlder, retry })}
      loading={false}
      onRetry={vi.fn()}
    />
  )

  fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

  expect(retry).toHaveBeenCalledTimes(1)
  expect(loadOlder).not.toHaveBeenCalled()
})
