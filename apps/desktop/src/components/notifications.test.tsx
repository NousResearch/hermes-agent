import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { clearNotifications, type NotificationKind, notify } from '@/store/notifications'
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

// A plugin can send any string as `kind` through the SDK notify door. Names that
// live on Object.prototype ('constructor', 'toString', '__proto__') are the trap:
// a plain lookup finds them, so a `??` fallback never fires and `icon` is missing.
describe('unsupported notification kinds', () => {
  const kinds = ['ok', 'constructor', 'toString', 'hasOwnProperty', '__proto__']

  beforeEach(() => {
    clearNotifications()
  })

  afterEach(() => {
    cleanup()
    clearNotifications()
  })

  it.each(kinds)('renders a %s toast with the info look instead of crashing the stack', kind => {
    notify({ durationMs: 0, id: `odd-${kind}`, kind: kind as NotificationKind, message: `Odd ${kind}` })

    render(<NotificationStack />)

    expect(screen.getByText(`Odd ${kind}`)).toBeTruthy()
    expect(screen.getByRole('status').querySelector('svg')).toBeTruthy()
  })

  it.each(kinds)('renders an inline %s notice with the info look', kind => {
    render(<InlineNotice kind={kind as NotificationKind}>Inline {kind}</InlineNotice>)

    expect(screen.getByText(`Inline ${kind}`)).toBeTruthy()
    expect(screen.getByRole('status').querySelector('svg')).toBeTruthy()
  })
})
