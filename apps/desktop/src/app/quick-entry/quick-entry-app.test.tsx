/** Regression coverage for #77429: native picker options must paint a readable surface. */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { QuickEntryStatePush } from '@/store/quick-entry'

import { QuickEntryApp } from './quick-entry-app'

const initialHermesDesktop = window.hermesDesktop

describe('QuickEntryApp', () => {
  let pushState: ((payload: QuickEntryStatePush) => void) | undefined

  beforeEach(() => {
    pushState = undefined
    window.hermesDesktop = {
      quickEntry: {
        dismiss: vi.fn(),
        onShown: vi.fn(() => vi.fn()),
        onState: vi.fn(callback => {
          pushState = callback

          return vi.fn()
        }),
        onLateResult: vi.fn(() => vi.fn()),
        submit: vi.fn()
      }
    } as never
  })

  afterEach(() => {
    cleanup()
    window.hermesDesktop = initialHermesDesktop
    vi.restoreAllMocks()
  })

  it('sends once under StrictMode and ignores a capture across blur and reactivation', async () => {
    let shown!: () => void
    let finish!: (value: unknown) => void
    const releaseWindow = vi.fn()
    const submit = vi.fn(async () => ({ ok: true }))
    Object.assign(window.hermesDesktop!.quickEntry!, {
      captureWindow: () =>
        new Promise(resolve => {
          finish = resolve
        }),
      listWindows: async () => ({ ok: true, windows: [{ id: 'one', label: 'Invoice' }] }),
      onShown: (fn: () => void) => {
        shown = fn
      },
      releaseWindow,
      submit
    })
    render(
      <StrictMode>
        <QuickEntryApp />
      </StrictMode>
    )
    act(() => pushState?.({ connected: true, sessions: [] }))
    fireEvent.click(screen.getByRole('button'))
    fireEvent.click(await screen.findByRole('option', { name: 'Invoice' }))
    act(() => {
      window.dispatchEvent(new Event('blur'))
      shown()
    })
    await act(async () => finish({ ok: true, attachmentId: 'late' }))
    expect(releaseWindow).toHaveBeenCalledWith('late')
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'review' } })
    await act(async () => {
      fireEvent.keyDown(input, { key: 'Enter' })
    })
    expect(submit).toHaveBeenCalledExactlyOnceWith({ target: 'current', text: 'review' })
  })

  it('uses the primary locale for the picker and an expired capture without resetting the draft', async () => {
    Object.assign(window.hermesDesktop!.quickEntry!, {
      listWindows: async () => ({ ok: true, windows: [] }),
      submit: async () => ({ code: 'window-expired', ok: false, message: 'That window capture expired.' })
    })
    render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, sessions: [] }))
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'review' } })
    act(() => pushState?.({ connected: true, locale: 'ja', sessions: [] }))
    expect(screen.getByRole('button').textContent).toBe('ウィンドウ…')
    await act(async () => {
      fireEvent.keyDown(input, { key: 'Enter' })
    })
    expect(screen.getByRole('alert').textContent).toContain('キャプチャの有効期限')
    expect((input as HTMLInputElement).value).toBe('review')
  })

  it('paints every native target option with matching theme foreground and background tokens', () => {
    render(<QuickEntryApp />)

    act(() => {
      pushState?.({
        connected: true,
        sessions: [{ id: 'session-1', title: 'A recent session' }]
      })
    })

    const options = screen.getAllByRole('option') as HTMLOptionElement[]
    expect(options).toHaveLength(3)

    for (const option of options) {
      expect(option.style.color).toBe('var(--ui-text-primary, var(--foreground))')
      expect(option.style.backgroundColor).toBe('var(--ui-bg-elevated, var(--background))')
    }
  })
})
