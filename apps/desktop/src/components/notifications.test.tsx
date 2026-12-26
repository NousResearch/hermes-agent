import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearNotifications, notify } from '@/store/notifications'
import { stubResizeObserver } from '@/test/jsdom'

import { InlineNotice, NotificationStack } from './notifications'

beforeAll(stubResizeObserver)

describe('toast titles', () => {
  beforeEach(() => {
    clearNotifications()
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
  })

  it.each(['default', 'bottom-right'] as const)(
    'caps the %s toast stack at one back edge and keeps older notifications reachable',
    async placement => {
      for (let index = 0; index < 7; index++) {
        notify({ id: `notice-${index}`, message: `Notice ${index}`, placement, durationMs: 0 })
      }

      render(<NotificationStack />)
      expect(screen.getAllByRole('status')).toHaveLength(1)
      expect(document.querySelectorAll('[data-slot="card-stack-edge"]')).toHaveLength(1)
      fireEvent.click(screen.getByRole('button', { name: /Show.*6/ }))
      expect(screen.getByText('Notice 0')).toBeTruthy()
      expect(screen.getAllByRole('status')).toHaveLength(7)
      fireEvent.click(screen.getAllByRole('button', { name: /Dismiss/ })[0])
      await waitFor(() => expect(screen.queryByText('Notice 6')).toBeNull())
    }
  )

  it('keeps Details collapsed and an action click dismissing its own toast by default', async () => {
    const onClick = vi.fn()
    notify({ action: { label: 'Retry', onClick }, detail: 'stack trace', kind: 'error', message: 'It failed' })
    render(<NotificationStack />)

    expect(screen.getByText('Details').closest('details')?.open).toBe(false)
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(screen.queryByText('It failed')).toBeNull())
    expect(onClick).toHaveBeenCalledOnce()
  })
})

// The shell sets user-select: none on <body>; only [data-selectable-text] opts back in (styles.css).
describe('error text people copy into a bug report', () => {
  afterEach(() => {
    cleanup()
    clearNotifications()
  })

  it('keeps a toast title, message and inline notice selectable, but not their buttons', () => {
    notify({
      durationMs: 0,
      id: 'err',
      kind: 'error',
      message: 'ECONNREFUSED 127.0.0.1:9119',
      title: 'Gateway unreachable'
    })
    render(
      <>
        <NotificationStack />
        <InlineNotice kind="error" title="Save failed">
          disk full
        </InlineNotice>
      </>
    )

    for (const text of ['Gateway unreachable', 'ECONNREFUSED 127.0.0.1:9119', 'Save failed', 'disk full']) {
      expect(screen.getByText(text).closest('[data-selectable-text="true"]'), text).not.toBeNull()
    }

    expect(screen.getByRole('button', { name: /Dismiss/ }).closest('[data-selectable-text="true"]')).toBeNull()
  })
})
