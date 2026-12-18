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

  it('holds Enter until every file of a drop has been staged', async () => {
    const pending: ((value: unknown) => void)[] = []
    const submit = vi.fn(async () => ({ ok: true }))
    Object.assign(window.hermesDesktop!, { getPathForFile: (file: File) => `/docs/${file.name}` })
    Object.assign(window.hermesDesktop!.quickEntry!, {
      stageFile: vi.fn(() => new Promise(resolve => pending.push(resolve))),
      submit
    })
    const { container } = render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, current: { agent: 'work', chat: 'alpha', machine: 'local' }, sessions: [] }))
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'summarize' } })
    const files = [new File([], 'a.pdf'), new File([], 'b.pdf')]
    fireEvent.drop(input, { dataTransfer: { files } })
    const enter = () => act(async () => void fireEvent.keyDown(input, { key: 'Enter' }))
    await enter()
    await act(async () => pending[0]({ id: 'a', label: 'a.pdf' }))
    // One file staged, the other still pending: Enter must not send a partial drop.
    await enter()
    expect(submit).not.toHaveBeenCalled()
    await act(async () => pending[1]({ id: 'b', label: 'b.pdf' }))
    // Files sit in their own sideways-scrolling row, never squeezed by the target picker.
    const row = container.querySelector<HTMLElement>('[data-slot=quick-entry-files]')!
    expect(row.querySelectorAll('[data-slot=quick-entry-file] button')).toHaveLength(2)
    expect(row.querySelector('select')).toBeNull()
    expect(row.style.overflowX).toBe('auto')
    await enter()
    expect(submit).toHaveBeenCalledExactlyOnceWith(
      expect.objectContaining({ fileAttachments: ['a', 'b'], target: 'current', text: 'summarize' })
    )
  })

  it('keeps the file handles of a retained draft across a hide and releases them on dismiss', async () => {
    let shown!: () => void
    let refuse!: (value: unknown) => void
    const releaseFile = vi.fn()
    const submit = vi.fn(() => new Promise(resolve => (refuse = resolve)))
    Object.assign(window.hermesDesktop!, { getPathForFile: () => '/docs/report.pdf' })
    Object.assign(window.hermesDesktop!.quickEntry!, {
      onShown: (fn: () => void) => {
        shown = fn
      },
      releaseFile,
      stageFile: async () => ({ id: 'held', label: 'report.pdf' }),
      submit
    })
    render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, current: { agent: 'work', chat: 'alpha', machine: 'local' }, sessions: [] }))
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'summarize' } })
    await act(async () => void fireEvent.drop(input, { dataTransfer: { files: [new File([], 'report.pdf')] } }))
    await act(async () => void fireEvent.keyDown(input, { key: 'Enter' }))
    // Clicked away mid-send; the send is refused while hidden; summoned again.
    act(() => {
      window.dispatchEvent(new Event('blur'))
    })
    await act(async () => refuse({ code: 'submit-rejected', ok: false, retryable: true }))
    act(() => shown())
    expect(screen.getAllByRole('button', { name: /report\.pdf/ })).toHaveLength(1)
    expect(releaseFile).not.toHaveBeenCalled()
    // Escape discards the draft: its handle is released in main.
    act(() => void fireEvent.keyDown(input, { key: 'Escape' }))
    expect(releaseFile).toHaveBeenCalledExactlyOnceWith('held')
  })

  it('releases the sent file handles only once the send is accepted, even after a blur', async () => {
    let accept!: (value: unknown) => void
    const releaseFile = vi.fn()
    Object.assign(window.hermesDesktop!, { getPathForFile: () => '/docs/report.pdf' })
    Object.assign(window.hermesDesktop!.quickEntry!, {
      releaseFile,
      stageFile: async () => ({ id: 'held', label: 'report.pdf' }),
      submit: vi.fn(() => new Promise(resolve => (accept = resolve)))
    })
    render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, current: { agent: 'work', chat: 'alpha', machine: 'local' }, sessions: [] }))
    const input = screen.getByRole('textbox')
    fireEvent.change(input, { target: { value: 'summarize' } })
    await act(async () => void fireEvent.drop(input, { dataTransfer: { files: [new File([], 'report.pdf')] } }))
    await act(async () => void fireEvent.keyDown(input, { key: 'Enter' }))
    act(() => {
      window.dispatchEvent(new Event('blur'))
    })
    expect(releaseFile).not.toHaveBeenCalled()
    await act(async () => accept({ ok: true }))
    expect(releaseFile).toHaveBeenCalledExactlyOnceWith('held')
  })

  it.each(['reopen', 'switch chat'])('releases an unfinished file drop on %s', async action => {
    let shown!: () => void
    let finish!: (value: unknown) => void
    const releaseFile = vi.fn()
    const stageFile = vi.fn(
      () =>
        new Promise(resolve => {
          finish = resolve
        })
    )
    Object.assign(window.hermesDesktop!, { getPathForFile: () => '/docs/report.pdf' })
    Object.assign(window.hermesDesktop!.quickEntry!, {
      onShown: (fn: () => void) => {
        shown = fn
      },
      releaseFile,
      stageFile
    })
    const { container } = render(<QuickEntryApp />)
    const select = (chat: string) =>
      pushState?.({ connected: true, current: { agent: 'work', chat, machine: 'local' }, sessions: [] })
    act(() => select('alpha'))
    fireEvent.drop(screen.getByRole('textbox'), { dataTransfer: { files: [new File([], 'report.pdf')] } })
    expect(stageFile).toHaveBeenCalledOnce()
    act(() => {
      if (action === 'reopen') {
        window.dispatchEvent(new Event('blur'))
        shown()
      } else {
        select('bravo')
      }
    })
    await act(async () => finish({ id: 'held', label: 'report.pdf' }))
    expect(releaseFile).toHaveBeenCalledExactlyOnceWith('held')
    expect(container.querySelector('[data-slot=quick-entry-file]')).toBeNull()
    expect(window.hermesDesktop!.quickEntry!.submit).not.toHaveBeenCalled()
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
