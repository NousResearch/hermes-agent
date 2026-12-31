// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import type * as React from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'

import { PortalPrimaryActions } from './portal-actions'

function wrap(ui: React.ReactNode) {
  return render(
    <MemoryRouter>
      <I18nProvider configClient={null} initialLocale="en">
        {ui}
      </I18nProvider>
    </MemoryRouter>
  )
}

const base = {
  busy: false,
  canSteer: false,
  canSubmit: true,
  cardWaiting: false,
  disabled: false,
  onQueue: vi.fn(),
  onStartConversation: vi.fn(),
  onStop: vi.fn()
}

beforeEach(() => {
  $shellChoice.set(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

describe('PortalPrimaryActions', () => {
  it('offers Queue while a run is live and there is text to park', () => {
    wrap(<PortalPrimaryActions {...base} busy hasComposerPayload />)

    const queue = screen.getByRole('button', { name: 'Queue message' })

    fireEvent.click(queue)
    expect(base.onQueue).toHaveBeenCalledTimes(1)
  })

  it('sends on a click while a run is live, and offers the choices instead of sending on a hold', async () => {
    vi.useFakeTimers()

    const onSteer = vi.fn()
    const onSubmit = vi.fn((event: React.FormEvent) => event.preventDefault())

    wrap(
      <form onSubmit={onSubmit}>
        <PortalPrimaryActions {...base} busy busyAction="queue" canSteer hasComposerPayload onSteer={onSteer} />
      </form>
    )

    const send = screen.getByRole('button', { name: 'Queue message' })
    const press = { button: 0, isPrimary: true, pointerType: 'mouse' }

    fireEvent.pointerDown(send, press)
    fireEvent.pointerUp(send, press)
    fireEvent.click(send, { detail: 1 })
    expect(onSubmit).toHaveBeenCalledTimes(1)

    fireEvent.pointerDown(send, press)
    act(() => void vi.advanceTimersByTime(500))
    vi.useRealTimers()
    fireEvent.pointerUp(send, press)
    fireEvent.click(send, { detail: 1 })

    const items = (await screen.findAllByRole('menuitem')).map(item => item.textContent)
    expect(items).toEqual(['Steer the current run', 'Queue message', 'Stop'])
    expect(onSubmit).toHaveBeenCalledTimes(1)

    fireEvent.click(screen.getByRole('menuitem', { name: 'Steer the current run' }))
    expect(onSteer).toHaveBeenCalledTimes(1)
  })
})
