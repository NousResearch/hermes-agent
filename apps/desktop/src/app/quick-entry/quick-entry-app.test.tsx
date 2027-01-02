/** Regression coverage for #77429: native picker options must paint a readable surface. */

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { QuickEntryStatePush } from '@/store/quick-entry'

import { QuickEntryApp } from './quick-entry-app'

const initialHermesDesktop = window.hermesDesktop

describe('QuickEntryApp', () => {
  let pushState: ((payload: QuickEntryStatePush) => void) | undefined
  let submit: ReturnType<typeof vi.fn>

  beforeEach(() => {
    pushState = undefined
    submit = vi.fn()
    window.hermesDesktop = {
      quickEntry: {
        dismiss: vi.fn(),
        onShown: vi.fn(() => vi.fn()),
        onState: vi.fn(callback => {
          pushState = callback

          return vi.fn()
        }),
        onLateResult: vi.fn(() => vi.fn()),
        submit
      }
    } as never
  })

  afterEach(() => {
    cleanup()
    window.hermesDesktop = initialHermesDesktop
    vi.restoreAllMocks()
  })

  it('requires a fresh Enter to pick a replacement window and another to send the preview', async () => {
    const captureWindow = vi
      .fn()
      .mockResolvedValueOnce({ ok: false, reason: 'unavailable' })
      .mockResolvedValueOnce({ ok: true, attachmentId: 'image', label: 'Notes', preview: 'preview' })
    const submit = vi.fn(async () => ({ ok: true }))
    Object.assign(window.hermesDesktop!.quickEntry!, {
      captureWindow,
      listWindows: vi
        .fn()
        .mockResolvedValueOnce({ ok: true, windows: [{ id: 'one', label: 'Calendar' }] })
        .mockResolvedValueOnce({ ok: true, windows: [{ id: 'two', label: 'Notes' }] }),
      releaseWindow: vi.fn(),
      submit
    })
    render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, sessions: [] }))
    const draft = screen.getByRole('textbox')
    fireEvent.change(draft, { target: { value: 'review' } })
    fireEvent.click(screen.getByRole('button'))
    await screen.findByRole('option', { name: 'Calendar' })
    const search = screen.getByRole('textbox')
    fireEvent.keyDown(search, { key: 'Enter' })
    const replacement = await screen.findByRole('option', { name: 'Notes' })
    const held = { key: 'Enter', repeat: true }
    // Native buttons need preventDefault, not just an early return from the input handler.
    expect(fireEvent.keyDown(replacement, held)).toBe(false)
    fireEvent.keyDown(search, held)
    expect(captureWindow).toHaveBeenCalledTimes(1)
    await act(async () => {
      fireEvent.keyDown(search, { key: 'Enter' })
    })
    expect(captureWindow.mock.calls).toEqual([['one'], ['two']])
    fireEvent.keyDown(draft, held)
    fireEvent.keyDown(draft, { key: 'Enter', shiftKey: true })
    fireEvent.keyDown(draft, { key: 'Enter', isComposing: true })
    expect(submit).not.toHaveBeenCalled()
    await act(async () => {
      fireEvent.keyDown(draft, { key: 'Enter' })
    })
    expect(submit).toHaveBeenCalledExactlyOnceWith({ target: 'current', text: 'review', windowAttachment: 'image' })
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

  it('retires the open target picker when Quick Entry hides or disconnects', () => {
    render(<QuickEntryApp />)
    const shown = vi.mocked(window.hermesDesktop!.quickEntry!.onShown).mock.calls[0][0]
    act(() => pushState?.({ connected: true, sessions: [] }))

    // The open popup belongs to the select itself. jsdom cannot inspect :open.
    const original = screen.getByRole('combobox')
    original.focus()
    act(() => {
      window.dispatchEvent(new Event('blur'))
    })
    expect(original.isConnected).toBe(false)
    const hidden = screen.getByRole('combobox')
    act(() => shown())
    expect(hidden.isConnected).toBe(false)

    const reopened = screen.getByRole('combobox')
    reopened.focus()
    act(() => pushState?.({ connected: false, sessions: [] }))
    expect(reopened.isConnected).toBe(false)
    expect((screen.getByRole('combobox') as HTMLSelectElement).disabled).toBe(true)
  })

  it('lets Escape close the target picker before dismissing the draft', () => {
    render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, sessions: [] }))
    const input = screen.getByRole('textbox') as HTMLInputElement
    fireEvent.change(input, { target: { value: 'keep me' } })

    const escape = { key: 'Escape' }
    expect(fireEvent.keyDown(screen.getAllByRole('option')[0], escape)).toBe(true)
    expect(window.hermesDesktop!.quickEntry!.dismiss).not.toHaveBeenCalled()
    expect(input.value).toBe('keep me')

    fireEvent.keyDown(screen.getByRole('combobox'), escape)
    expect(window.hermesDesktop!.quickEntry!.dismiss).toHaveBeenCalledOnce()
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

  it('paints a failed submit with the theme destructive token', async () => {
    submit.mockResolvedValueOnce({
      message: 'The gateway went away.',
      ok: false
    })

    render(<QuickEntryApp />)

    act(() => {
      pushState?.({ connected: true, sessions: [] })
    })

    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'ship it' } })
    fireEvent.keyDown(input, { key: 'Enter' })

    await waitFor(() => {
      expect(screen.getByRole('alert').style.color).toBe('var(--dt-destructive)')
    })
  })
})
