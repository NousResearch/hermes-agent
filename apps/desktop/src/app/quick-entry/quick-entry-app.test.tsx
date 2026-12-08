/** Regression coverage for #77429: native picker options must paint a readable surface. */

import { act, cleanup, render, screen } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { QuickEntryShownPayload, QuickEntryStatePush } from '@/store/quick-entry'

import { QuickEntryApp } from './quick-entry-app'

const initialHermesDesktop = window.hermesDesktop

describe('QuickEntryApp', () => {
  let pushState: ((payload: QuickEntryStatePush) => void) | undefined
  let shown: ((payload?: QuickEntryShownPayload) => void) | undefined

  beforeEach(() => {
    pushState = undefined
    shown = undefined
    window.hermesDesktop = {
      quickEntry: {
        dismiss: vi.fn(),
        onShown: vi.fn(callback => {
          shown = callback

          return vi.fn()
        }),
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

  it('opens on the saved default target and resets to it on every summon', async () => {
    const getSettings = vi.fn().mockResolvedValue({
      defaultTarget: 'new',
      enabled: true,
      error: null,
      registered: true,
      shortcut: 'Alt+Space'
    })

    window.hermesDesktop = {
      quickEntry: { ...window.hermesDesktop?.quickEntry, getSettings }
    } as never

    render(<QuickEntryApp />)

    await act(async () => {
      pushState?.({ connected: true, sessions: [{ id: 'session-1', title: 'A recent session' }] })
      await Promise.resolve()
    })

    const picker = screen.getByLabelText('Target session') as HTMLSelectElement
    expect(picker.value).toBe('new')

    act(() => shown?.({ defaultTarget: 'current' }))
    expect(picker.value).toBe('current')
  })
})
