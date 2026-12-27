// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { I18nProvider } from '@/i18n'

import { PortalDictationStrip } from './portal-dictation-strip'

function wrapper({ children }: { children: ReactNode }) {
  return (
    <I18nProvider configClient={null} initialLocale="en">
      {children}
    </I18nProvider>
  )
}

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  window.window.document.body
    .querySelectorAll('[data-slot="tooltip-content"], [role="menu"]')
    .forEach(node => node.remove())
})

describe('PortalDictationStrip', () => {
  it('cancels a recording on Escape', () => {
    const cancel = vi.fn()

    render(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 3, levelStore: atom(0.2), status: 'recording' }}
        cancel={cancel}
        onStop={vi.fn()}
        onStopAndSend={vi.fn()}
      />,
      { wrapper }
    )

    act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })))

    expect(cancel).toHaveBeenCalledTimes(1)
  })

  it('leaves Escape to an open tooltip or menu first', () => {
    const cancel = vi.fn()
    const view = render(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 3, levelStore: atom(0.2), status: 'recording' }}
        cancel={cancel}
        onStop={vi.fn()}
        onStopAndSend={vi.fn()}
      />,
      { wrapper }
    )

    const tooltip = window.document.createElement('div')
    tooltip.dataset.slot = 'tooltip-content'
    window.window.document.body.appendChild(tooltip)

    act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })))
    expect(cancel).not.toHaveBeenCalled()

    tooltip.remove()
    const menu = window.document.createElement('div')
    menu.setAttribute('role', 'menu')
    window.window.document.body.appendChild(menu)

    act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })))
    expect(cancel).not.toHaveBeenCalled()

    menu.remove()
    expect(view.container.querySelector('[data-status="recording"]')).toBeTruthy()
  })

  it('does not cancel a transcription, whose × is disabled', () => {
    const cancel = vi.fn()

    render(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 3, levelStore: atom(0), status: 'transcribing' }}
        cancel={cancel}
        onStop={vi.fn()}
        onStopAndSend={vi.fn()}
      />,
      { wrapper }
    )

    act(() => void window.dispatchEvent(new KeyboardEvent('keydown', { key: 'Escape' })))

    expect(cancel).not.toHaveBeenCalled()
    expect((screen.getByRole('button', { name: 'Cancel dictation' }) as HTMLButtonElement).disabled).toBe(true)
  })

  it('spans a wide lane with bars instead of leaving its left side empty (#167878)', async () => {
    const contentWidth = 826 // an 838px lane inside its 6px side padding

    // A delivering observer, installed before a fresh module graph builds the shared one.
    vi.stubGlobal(
      'ResizeObserver',
      class {
        constructor(private readonly callback: ResizeObserverCallback) {}

        observe(target: Element) {
          this.callback(
            [{ contentRect: { width: contentWidth }, target } as unknown as ResizeObserverEntry],
            this as never
          )
        }

        unobserve() {}

        disconnect() {}
      }
    )
    vi.resetModules()
    const { I18nProvider: FreshI18n } = await import('@/i18n')
    const { PortalDictationStrip: FreshStrip } = await import('./portal-dictation-strip')

    const view = render(
      <FreshI18n configClient={null} initialLocale="en">
        <FreshStrip
          activity={{ elapsedSeconds: 1, levelStore: atom(0.5), status: 'recording' }}
          cancel={vi.fn()}
          onStop={vi.fn()}
          onStopAndSend={vi.fn()}
        />
      </FreshI18n>
    )

    const bars = view.container.querySelectorAll('.portal-dictation-wave-bar').length

    // 3px bars on a 6px pitch: the row covers the lane's whole content box.
    expect(bars * 6 - 3).toBeGreaterThanOrEqual(contentWidth)
  })

  it('keeps the three explicit controls working', () => {
    const cancel = vi.fn()
    const onStop = vi.fn()
    const onStopAndSend = vi.fn()

    render(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 65, levelStore: atom(0.4), status: 'recording' }}
        cancel={cancel}
        onStop={onStop}
        onStopAndSend={onStopAndSend}
      />,
      { wrapper }
    )

    expect(screen.getByText('1:05')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Stop dictation' }))
    fireEvent.click(screen.getByRole('button', { name: 'Stop and send' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel dictation' }))

    expect(onStop).toHaveBeenCalledTimes(1)
    expect(onStopAndSend).toHaveBeenCalledTimes(1)
    expect(cancel).toHaveBeenCalledTimes(1)
  })

  it('keeps every control and the timer, all disabled, through recording → transcribing', () => {
    const levelStore = atom(0.4)
    const props = { cancel: vi.fn(), onStop: vi.fn(), onStopAndSend: vi.fn() }
    const view = render(
      <PortalDictationStrip activity={{ elapsedSeconds: 3, levelStore, status: 'recording' }} {...props} />,
      { wrapper }
    )
    const names = () => screen.getAllByRole('button').map(button => button.getAttribute('aria-label'))
    const recording = names()

    expect(recording).toHaveLength(3)

    view.rerender(
      <PortalDictationStrip activity={{ elapsedSeconds: 3, levelStore, status: 'transcribing' }} {...props} />
    )

    expect(names()).toEqual(recording)
    expect(screen.getAllByRole('button').every(button => (button as HTMLButtonElement).disabled)).toBe(true)
    expect(screen.getByText('0:03')).toBeTruthy()
  })
})
