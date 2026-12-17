/** Regression coverage for #77429: native picker options must paint a readable surface. */

import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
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

  it('selects a region of the picked window; Escape keeps the whole window and sends nothing', async () => {
    const cropWindow = vi.fn(async () => ({
      attachmentId: 'region',
      label: 'Mail',
      ok: true,
      preview: 'small',
      region: { height: 300, width: 800 }
    }))
    const setRegionMode = vi.fn(async () => {})
    const submit = vi.fn(async () => ({ ok: true }))
    Object.assign(window.hermesDesktop!.quickEntry!, {
      captureWindow: async () => ({ ok: true, attachmentId: 'full', label: 'Mail', preview: 'preview' }),
      cropWindow,
      inspectWindow: async () => ({ height: 1200, ok: true, preview: 'large', width: 1600 }),
      listWindows: async () => ({ ok: true, windows: [{ id: 'one', label: 'Mail' }] }),
      releaseWindow: vi.fn(),
      setRegionMode,
      submit
    })
    vi.spyOn(HTMLElement.prototype, 'getBoundingClientRect').mockReturnValue({
      bottom: 100,
      height: 100,
      left: 0,
      right: 200,
      top: 0,
      width: 200,
      x: 0,
      y: 0,
      toJSON: () => ({})
    })
    const { container } = render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, sessions: [] }))
    fireEvent.change(screen.getByRole('textbox'), { target: { value: 'what is this' } })
    fireEvent.click(screen.getByRole('button'))
    fireEvent.click(await screen.findByRole('option', { name: 'Mail' }))
    fireEvent.click(await screen.findByRole('button', { name: 'Region…' }))
    const regionImage = () =>
      waitFor(() => {
        const image = container.querySelector<HTMLImageElement>('[data-slot="quick-entry-region-select"] img')
        if (!image) {
          throw Error('no region preview yet')
        }
        return image
      })
    expect(await regionImage()).toBeTruthy()
    const selector = container.querySelector('[data-slot="quick-entry-region-select"]')!
    expect(setRegionMode).toHaveBeenLastCalledWith(true)

    fireEvent.keyDown(selector, { key: 'Escape' })
    expect(setRegionMode).toHaveBeenLastCalledWith(false)
    expect(cropWindow).not.toHaveBeenCalled()
    expect(submit).not.toHaveBeenCalled()
    expect(screen.getByRole('button', { name: 'Region…' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Region…' }))
    const surface = (await regionImage()).parentElement!
    fireEvent.pointerDown(surface, { clientX: 50, clientY: 50, pointerId: 1 })
    fireEvent.pointerMove(surface, { clientX: 150, clientY: 75, pointerId: 1 })
    fireEvent.pointerUp(surface, { pointerId: 1 })
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Attach region' }))
    })
    expect(cropWindow).toHaveBeenCalledExactlyOnceWith('full', { height: 0.25, width: 0.5, x: 0.25, y: 0.5 })
    expect(screen.getByText('Mail · 800×300')).toBeTruthy()
    await act(async () => {
      fireEvent.keyDown(screen.getByRole('textbox'), { key: 'Enter' })
    })
    expect(submit).toHaveBeenCalledExactlyOnceWith({
      target: 'current',
      text: 'what is this',
      windowAttachment: 'region'
    })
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
