/** Regression coverage for #77429: native picker options must paint a readable surface. */

import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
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

  it('attaches a pasted file as a removable chip and sends it with the prompt', async () => {
    const submit = vi.fn(async () => ({ ok: true }))
    const notes = new File(['# notes'], 'notes.md', { type: 'text/markdown' })

    window.hermesDesktop = {
      getPathForFile: () => '/Users/me/notes.md',
      quickEntry: { ...window.hermesDesktop?.quickEntry, submit }
    } as never

    render(<QuickEntryApp />)
    act(() => pushState?.({ connected: true, sessions: [] }))

    const input = screen.getByLabelText('Quick Entry')

    await act(async () => {
      fireEvent.paste(input, {
        clipboardData: {
          files: [notes],
          getData: () => 'notes.md',
          items: [{ getAsFile: () => notes, kind: 'file', type: notes.type, webkitGetAsEntry: () => null }]
        }
      })
      await new Promise(resolve => setTimeout(resolve, 0))
    })

    expect(screen.getByRole('listitem').textContent).toContain('notes.md')
    // The Finder file NAME that rides along as text is not typed into the input.
    expect((input as HTMLInputElement).value).toBe('')

    act(() => {
      fireEvent.keyDown(input, { key: 'Enter' })
    })

    expect(submit).toHaveBeenCalledWith({
      attachments: [{ kind: 'file', label: 'notes.md', path: '/Users/me/notes.md' }],
      target: 'current',
      text: ''
    })

    act(() => {
      fireEvent.click(screen.getByRole('button', { name: 'Remove notes.md' }))
    })
  })
})
