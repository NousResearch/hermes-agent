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

  it('shows the live STT partial in the lane instead of the waveform', () => {
    const { rerender } = render(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 3, levelStore: atom(0.2), partial: '', status: 'recording' }}
        cancel={vi.fn()}
        onStop={vi.fn()}
        onStopAndSend={vi.fn()}
      />,
      { wrapper }
    )

    expect(window.document.querySelector('[data-slot="portal-dictation-waveform"]')).not.toBeNull()
    expect(window.document.querySelector('[data-slot="portal-dictation-partial"]')).toBeNull()

    rerender(
      <I18nProvider configClient={null} initialLocale="en">
        <PortalDictationStrip
          activity={{
            elapsedSeconds: 8,
            levelStore: atom(0.2),
            partial: 'This is my longer and more deliberate time.',
            status: 'recording'
          }}
          cancel={vi.fn()}
          onStop={vi.fn()}
          onStopAndSend={vi.fn()}
        />
      </I18nProvider>
    )

    const lane = window.document.querySelector('[data-slot="portal-dictation-partial"]')

    expect(lane?.textContent).toBe('This is my longer and more deliberate time.')
    expect(window.document.querySelector('[data-slot="portal-dictation-waveform"]')).toBeNull()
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

  it('fills the strip with the dense 76-bar waveform (Yuna parity)', () => {
    const view = render(
      <PortalDictationStrip
        activity={{ elapsedSeconds: 1, levelStore: atom(0.9), status: 'recording' }}
        cancel={vi.fn()}
        onStop={vi.fn()}
        onStopAndSend={vi.fn()}
      />,
      { wrapper }
    )

    const strip = view.container.querySelector('[data-slot="portal-dictation-strip"]')

    expect(strip?.classList.contains('portal-composer-strip')).toBe(true)
    expect(view.container.querySelectorAll('.portal-dictation-wave-bar')).toHaveLength(76)
    // Stop-and-send is the brand-blue circle, not a flat ghost button.
    expect(screen.getByRole('button', { name: 'Stop and send' }).className).toContain('portal-composer-send')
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

  it('pins × / lane / timer / ■ / ↑ in place through recording → transcribing', () => {
    const levelStore = atom(0.4)
    const props = { cancel: vi.fn(), onStop: vi.fn(), onStopAndSend: vi.fn() }
    const view = render(
      <PortalDictationStrip activity={{ elapsedSeconds: 3, levelStore, status: 'recording' }} {...props} />,
      { wrapper }
    )
    const strip = view.container.querySelector<HTMLElement>('[data-slot="portal-dictation-strip"]')

    expect(strip).toBeTruthy()

    const layout = () => ({
      buttons: [...strip!.querySelectorAll('button')].map(button => ({
        className: button.className,
        disabled: button.disabled,
        name: button.getAttribute('aria-label')
      })),
      laneIndex: [...strip!.children].findIndex(child => child.classList.contains('portal-dictation-lane')),
      lanes: strip!.querySelectorAll('.portal-dictation-lane').length,
      timer: strip!.querySelector('[data-slot="portal-dictation-timer"]')?.textContent
    })
    const recording = layout()

    // Recording: the waveform IS the flexible lane, not a bare SVG beside the timer.
    expect(recording.laneIndex).toBeGreaterThan(-1)
    expect(recording.lanes).toBe(1)

    view.rerender(
      <PortalDictationStrip activity={{ elapsedSeconds: 3, levelStore, status: 'transcribing' }} {...props} />
    )
    const transcribing = layout()

    // Only the lane's content swaps: its box (and therefore the timer and both 36px actions)
    // keeps the same slot, and every action keeps the exact classes/size it had while recording.
    expect(transcribing.laneIndex).toBe(recording.laneIndex)
    expect(transcribing.lanes).toBe(1)
    expect(transcribing.timer).toBe(recording.timer)
    expect(transcribing.buttons.map(button => [button.name, button.className])).toEqual(
      recording.buttons.map(button => [button.name, button.className])
    )
    expect(transcribing.buttons).toHaveLength(3)
    expect(transcribing.buttons.every(button => button.disabled)).toBe(true)
    expect(
      strip!.querySelector('[data-slot="portal-dictation-processing"]')?.classList.contains('portal-dictation-lane')
    ).toBe(true)
  })
})
