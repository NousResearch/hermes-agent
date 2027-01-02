// @vitest-environment jsdom
import { cleanup, fireEvent, render, waitFor } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'

import { DirectiveContent } from './directive-content'

const desktopWindow = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const PNG = 'data:image/png;base64,iVBORw0KGgo='

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
  delete desktopWindow.hermesDesktop
})

function installBridge(readFileDataUrl: (path: string) => Promise<unknown>) {
  const openExternal = vi.fn().mockResolvedValue(undefined)

  desktopWindow.hermesDesktop = { openExternal, readFileDataUrl } as unknown as Window['hermesDesktop']

  return openExternal
}

// A sent attachment must be the thing itself, or at least open it. A video,
// audio clip or picker-chosen image arrives as `@file:`, and an unreadable
// `@image:` used to leave a placeholder pulsing forever: a reloaded turn showed
// a label you could not click, preview or copy.
describe('a sent attachment in the transcript', () => {
  it('plays, pauses and resumes one bounded score read, then closes audio when hidden', async () => {
    const read = vi.fn(async () => 'data:audio/midi;base64,TVRoZAAAAAYAAAABAeBNVHJrAAAADQCQPGSDYIA8AAD/LwA=')
    installBridge(read)
    const start = vi.fn()
    const stop = vi.fn()
    const close = vi.fn()
    vi.stubGlobal('AudioContext', class {
      currentTime = 0
      resume = vi.fn()
      close = close
      createOscillator = () => ({ connect: (node: unknown) => node, frequency: {}, start, stop })
      createGain = () => ({
        connect: vi.fn(),
        gain: { setValueAtTime: vi.fn(), linearRampToValueAtTime: vi.fn(), setTargetAtTime: vi.fn() }
      })
    })
    const renderScore = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <DirectiveContent text="@file:/work/song.mid" />
      </PaneVisibleContext.Provider>
    )
    const view = render(renderScore(true))
    fireEvent.click(view.getByRole('button', { name: 'Play MIDI' }))
    fireEvent.click(await view.findByRole('button', { name: 'Pause MIDI' }))
    expect(stop).toHaveBeenCalledWith()
    fireEvent.click(view.getByRole('button', { name: 'Play MIDI' }))
    await waitFor(() => expect(start).toHaveBeenCalledTimes(2))
    expect(read).toHaveBeenCalledTimes(1)
    expect(read).toHaveBeenCalledWith('/work/song.mid', { maxBytes: 16 * 1024 * 1024 })
    view.rerender(renderScore(false))
    expect(close).toHaveBeenCalledOnce()
  })

  it('reads a MIDI attachment only on Play and leaves the file available if it is not a score', async () => {
    const read = vi.fn(async () => 'data:application/octet-stream;base64,SGVsbG8=')
    installBridge(read)
    const view = render(<DirectiveContent text="@file:/work/cities.MID" />)

    expect(read).not.toHaveBeenCalled()
    fireEvent.click(view.getByRole('button', { name: 'Play MIDI' }))
    expect((await view.findByRole('status')).textContent).toBe('Audio playback is unavailable.')
    expect(read).toHaveBeenCalledTimes(1)
    expect(view.getByText('cities.MID')).toBeTruthy()
  })

  it('renders local Windows drive URLs inline', async () => {
    const read = vi.fn(async () => PNG)
    installBridge(read)
    const { container } = render(<DirectiveContent text="@image:file://C:/work/chart.png" />)

    expect(read).toHaveBeenCalledTimes(1)
    await waitFor(() => expect(container.querySelector('img')?.getAttribute('src')).toBe(PNG))
  })

  it('leaves network image refs as clickable chips without reading them', () => {
    const read = vi.fn()
    const open = installBridge(read)
    const { container } = render(<DirectiveContent text="@image:file://nas/share/chart.png" />)

    expect(read).not.toHaveBeenCalled()
    fireEvent.click(container.querySelector('[data-slot="aui_directive-chip"]')!)
    expect(open).toHaveBeenCalledTimes(1)
  })

  it('shows an image or video sent as a file ref as the media itself, not a chip', async () => {
    installBridge(async () => PNG)
    const { container } = render(
      <DirectiveContent text="@file:/home/u/Pictures/shot.png @file:/home/u/Videos/clip.mp4" />
    )

    await waitFor(() => expect(container.querySelector('[data-slot="aui_directive-image"] img')).not.toBeNull())
    await waitFor(() => expect(container.querySelector('video')?.getAttribute('src')).toBeTruthy())
    expect(container.querySelector('[data-slot="aui_directive-chip"]')).toBeNull()
  })

  it('opens a non-media file ref when clicked, and an unreadable image falls back to that open chip', async () => {
    const openExternal = installBridge(async () => ({ code: 'ENOENT', error: 'missing' }))
    const { container } = render(<DirectiveContent text="@file:/home/u/report.pdf @image:/home/u/gone.png" />)

    const chips = await waitFor(() => {
      const found = container.querySelectorAll<HTMLElement>('[role="button"][data-slot="aui_directive-chip"]')
      expect(found).toHaveLength(2)

      return found
    })

    expect(container.querySelector('.animate-pulse')).toBeNull()
    chips.forEach(chip => fireEvent.click(chip))
    expect(openExternal).toHaveBeenCalledTimes(2)
    expect(openExternal.mock.calls.map(([href]) => href)).toEqual([
      expect.stringContaining('report.pdf'),
      expect.stringContaining('gone.png')
    ])
  })
})
