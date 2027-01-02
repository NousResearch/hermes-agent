// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { PaneVisibleContext } from '@/components/pane-shell/pane-visibility'
import { installBrowserDesktopBridge } from '@/lib/browser-desktop-bridge'
import { normalizeOrLocalPreviewTarget } from '@/lib/local-preview'
import { MidiWebAudioPlayer } from '@/lib/midi-player'
import { classifyLocalPreviewFile } from '@/lib/preview-file-target'
import { $connection } from '@/store/session'
import { clearWebappSession, seedWebappSession } from '@/test/webapp-session'

import { LocalFilePreview } from './preview-file'
import { PreviewMidi } from './preview-midi'

function sampleMidiBytes(durationTicks = 480, extraTempoChange = false): Uint8Array {
  const vlq = (n: number): number[] => {
    const out = [n & 0x7f]
    let rem = n >> 7

    while (rem > 0) {
      out.push((rem & 0x7f) | 0x80)
      rem >>= 7
    }

    return out.reverse()
  }

  const track = [
    0x00, 0xff, 0x03, 0x04, 0x4b, 0x65, 0x79, 0x73, // Track name "Keys"
    0x00, 0xff, 0x51, 0x03, 0x07, 0xa1, 0x20, // 120 BPM
    0x00, 0xff, 0x58, 0x04, 0x04, 0x02, 0x18, 0x08, // 4/4
    0x00, 0xff, 0x59, 0x02, 0x00, 0x00, // C major
    0x00, 0xc0, 0x00, // Acoustic Grand Piano
    0x00, 0x90, 0x3c, 0x64,
    0x00, 0x90, 0x40, 0x60,
    0x00, 0x90, 0x43, 0x5a,
    ...(extraTempoChange ? [...vlq(240), 0xff, 0x51, 0x03, 0x0f, 0x42, 0x40] : []),
    ...vlq(extraTempoChange ? Math.max(1, durationTicks - 240) : durationTicks),
    0x80, 0x3c, 0x00,
    0x00, 0x80, 0x40, 0x00,
    0x00, 0x80, 0x43, 0x00,
    0x00, 0xff, 0x2f, 0x00
  ]
  const len = track.length
  return new Uint8Array([
    0x4d, 0x54, 0x68, 0x64, 0x00, 0x00, 0x00, 0x06, 0x00, 0x00, 0x00, 0x01, 0x01, 0xe0,
    0x4d, 0x54, 0x72, 0x6b, (len >>> 24) & 0xff, (len >>> 16) & 0xff, (len >>> 8) & 0xff, len & 0xff,
    ...track
  ])
}

afterEach(() => {
  cleanup()
  $connection.set(null)
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
})

describe('PreviewMidi', () => {
  it('routes a binary MIDI target to playback and rejects oversized files before reading', async () => {
    const path = '/tmp/notes.MIDI'
    const bytes = sampleMidiBytes()
    vi.stubGlobal('requestAnimationFrame', (callback: FrameRequestCallback) => window.setTimeout(() => callback(Date.now()), 0))
    vi.stubGlobal('cancelAnimationFrame', window.clearTimeout)
    const readFileDataUrl = vi.fn(async () => 'data:application/octet-stream;base64,' + btoa(String.fromCharCode(...bytes)))
    $connection.set({ mode: 'local' } as never)
    vi.stubGlobal('window', { ...window, hermesDesktop: { readFileDataUrl } })
    const target = { kind: 'file' as const, binary: true, path, source: path, url: 'file://' + path, ...classifyLocalPreviewFile(path) }
    const view = render(<LocalFilePreview reloadKey={0} target={{ ...target, byteSize: 17 * 1024 * 1024 }} />)
    expect(await screen.findByTestId('file-history-trigger')).toBeTruthy()
    expect(readFileDataUrl).not.toHaveBeenCalled()
    view.rerender(<LocalFilePreview reloadKey={0} target={target} />)
    expect(await screen.findByLabelText('Play MIDI')).toBeTruthy()
    expect(readFileDataUrl).toHaveBeenCalledWith(path, { maxBytes: 16 * 1024 * 1024 })
    expect(screen.getByTestId('file-history-trigger')).toBeTruthy()
  })

  it('opens a MapInfo .mid table as text and rechecks the bytes on reload', async () => {
    const path = '/tmp/cities.MID'
    const text = '"Paris",1'
    const readFileText = vi.fn(async () => ({ binary: false, byteSize: text.length, path, text, truncated: false }))
    const readFileDataUrl = vi.fn(async () => 'data:audio/midi;base64,' + btoa(text))
    vi.stubGlobal('hermesDesktop', { readFileDataUrl, readFileText })
    const target = { kind: 'file' as const, path, source: path, url: 'file://' + path, ...classifyLocalPreviewFile(path) }
    const view = render(<LocalFilePreview reloadKey={0} target={target} />)

    expect(await screen.findByRole('button', { name: 'Edit' })).toBeTruthy()
    expect(readFileText).toHaveBeenCalledWith(path)
    readFileDataUrl.mockResolvedValue('data:audio/midi;base64,' + btoa(String.fromCharCode(...sampleMidiBytes())))
    view.rerender(<LocalFilePreview reloadKey={1} target={target} />)
    expect(await screen.findByLabelText('Play MIDI')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
    expect(readFileText).toHaveBeenCalledTimes(1)
  })

  it('reads confirmed MapInfo text without the data URL limit and recognizes a replacement score', async () => {
    const path = '/tmp/cities.mid'
    const byteSize = 2 * 1024 * 1024
    const readFileText = vi.fn()
      .mockResolvedValueOnce({ binary: false, byteSize, path, text: 'Paris,1', truncated: false })
      .mockResolvedValueOnce({ binary: true, byteSize: 35, path, text: '', truncated: false })
    const readFileDataUrl = vi.fn(async () => 'data:audio/midi;base64,' + btoa(String.fromCharCode(...sampleMidiBytes())))
    vi.stubGlobal('hermesDesktop', { readFileDataUrl, readFileText })
    const target = {
      kind: 'file' as const, path, source: path, url: 'file://' + path,
      ...classifyLocalPreviewFile(path), binary: false, byteSize
    }
    const view = render(<LocalFilePreview reloadKey={0} target={target} />)
    expect(await screen.findByRole('button', { name: 'Edit' })).toBeTruthy()
    expect(readFileDataUrl).not.toHaveBeenCalled()
    view.rerender(<LocalFilePreview reloadKey={1} target={target} />)
    expect(await screen.findByLabelText('Play MIDI')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
  })

  it('keeps the large text preview opt-in for a MapInfo table above the score limit', async () => {
    const path = '/tmp/cities.mid'
    const byteSize = 17 * 1024 * 1024
    const readFileText = vi.fn(async () => ({ binary: false, byteSize, path, text: 'Paris,1', truncated: false }))
    const readFileDataUrl = vi.fn()
    vi.stubGlobal('hermesDesktop', { readFileDataUrl, readFileText })
    const target = {
      kind: 'file' as const, path, source: path, url: 'file://' + path,
      ...classifyLocalPreviewFile(path), binary: false, byteSize, large: true
    }
    const view = render(<LocalFilePreview reloadKey={0} target={target} />)

    const show = await screen.findByRole('button', { name: 'Preview anyway' })
    expect(readFileText).not.toHaveBeenCalled()
    fireEvent.click(show)
    await screen.findByText(/Paris/)
    expect(readFileText).toHaveBeenCalledWith(path, { full: true })
    expect(readFileDataUrl).not.toHaveBeenCalled()
    expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()

    readFileText.mockResolvedValue({ binary: true, byteSize: 35, path, text: 'MThd', truncated: false })
    readFileDataUrl.mockResolvedValue('data:audio/midi;base64,' + btoa(String.fromCharCode(...sampleMidiBytes())))
    view.rerender(<LocalFilePreview reloadKey={1} target={target} />)
    expect(await screen.findByLabelText('Play MIDI')).toBeTruthy()
    expect(screen.queryByText('MThd')).toBeNull()
  })

  it('opens a remote MapInfo table through the text route after an Electron 413', async () => {
    const path = '/remote/cities.mid'
    const api = vi.fn(async (request: { path: string }) => {
      if (request.path.startsWith('/api/fs/read-data-url')) {
        throw new Error("Error invoking remote method 'hermes:api': Error: 413: File too large")
      }
      const full = request.path.includes('full=1')
      return { binary: false, byteSize: 17 * 1024 * 1024, path, text: full ? 'Paris,1' : '', truncated: !full }
    })
    vi.stubGlobal('hermesDesktop', { api })
    $connection.set({ mode: 'remote', profile: 'remote-work' } as never)
    const target = await normalizeOrLocalPreviewTarget(path)
    render(<LocalFilePreview reloadKey={0} target={target!} />)
    fireEvent.click(await screen.findByRole('button', { name: 'Preview anyway' }))
    expect(await screen.findByText(/Paris/)).toBeTruthy()
  })

  it.each([
    ['cities.mid', 413, false, 'Preview anyway'],
    ['score.mid', 413, true, 'Preview unavailable'],
    ['score.midi', 413, true, 'Preview unavailable'],
    ['private.mid', 403, false, 'Preview unavailable']
  ] as const)('handles %s when the data URL route returns %i', async (name, status, binary, expected) => {
    seedWebappSession('test-token')
    const reads: string[] = []
    const path = '/work/' + name
    vi.stubGlobal('fetch', async (url: URL) => {
      if (url.pathname === '/api/fs/read-data-url') {
        return Response.json({ detail: 'Read refused' }, { status })
      }
      if (url.pathname === '/api/fs/read-text') {
        const full = url.searchParams.get('full') === '1'
        reads.push(full ? 'full' : 'preview')
        return Response.json({ binary, byteSize: 17 * 1024 * 1024, path, text: binary ? 'MThd' : 'Paris,1', truncated: !full })
      }
      return Response.json({})
    })

    try {
      expect(installBrowserDesktopBridge()).toBe(true)
      $connection.set(await window.hermesDesktop.getConnection('default'))
      const target = await normalizeOrLocalPreviewTarget(path)
      render(<LocalFilePreview reloadKey={0} target={target!} />)

      const action = await screen.findByText(expected)
      if (expected === 'Preview anyway') {
        expect(reads).toEqual(['preview'])
        fireEvent.click(action)
        await screen.findByText(/Paris/)
        expect(reads).toEqual(['preview', 'full'])
      } else {
        expect(reads).toEqual(name === 'score.mid' ? ['preview'] : [])
      }
      expect(screen.queryByRole('button', { name: 'Edit' })).toBeNull()
    } finally {
      clearWebappSession()
      Reflect.deleteProperty(window, 'hermesDesktop')
      window.document.documentElement.removeAttribute('data-hermes-desktop-host')
    }
  })

  it.each([['file.mid', 'MThd'], ['file.mid', 'bad\0data'], ['file.midi', 'text']])(
    'keeps malformed or binary %s bytes out of the text editor',
    async (path, data) => {
      const readFileText = vi.fn()
      vi.stubGlobal('hermesDesktop', { readFileDataUrl: async () => 'data:audio/midi;base64,' + btoa(data), readFileText })
      const target = { kind: 'file' as const, path, source: path, url: 'file://' + path, ...classifyLocalPreviewFile(path) }
      render(<LocalFilePreview reloadKey={0} target={target} />)

      expect(await screen.findByText('Unable to preview MIDI file')).toBeTruthy()
      expect(readFileText).not.toHaveBeenCalled()
    }
  )

  it('keeps one volume control for a single playable track and follows tempo on seek', () => {
    render(<PreviewMidi bytes={sampleMidiBytes(480, true)} label="chord.mid" />)

    expect(screen.getByLabelText('Play MIDI')).toBeTruthy()
    expect(screen.getByLabelText('Stop MIDI')).toBeTruthy()
    expect(screen.getByLabelText('Mute MIDI')).toBeTruthy()
    expect(screen.getByText('SMF 0')).toBeTruthy()
    expect(screen.getByText('120 BPM')).toBeTruthy()
    fireEvent.change(screen.getByRole('slider'), { target: { value: '0.5' } })
    expect(screen.getByText('60 BPM')).toBeTruthy()
    expect(screen.getByText('4/4')).toBeTruthy()
    expect(screen.getByText('C major')).toBeTruthy()
    expect(screen.getByText('3 notes')).toBeTruthy()
    expect(screen.getByText('Keys')).toBeTruthy()
    expect(screen.getByText('Acoustic Grand Piano')).toBeTruthy()

    expect(screen.queryByLabelText('Mute Keys')).toBeNull()
    expect(screen.queryByLabelText('Solo Keys')).toBeNull()
    fireEvent.click(screen.getByLabelText('Mute MIDI'))
    expect(screen.getByLabelText('Mute MIDI').getAttribute('aria-pressed')).toBe('true')
  })

  it('seeks one second per arrow and clamps to the ends', () => {
    render(<PreviewMidi bytes={sampleMidiBytes(1440)} label="phrase.mid" />)
    const slider = screen.getByRole('slider') as HTMLInputElement
    fireEvent.keyDown(slider, { key: 'ArrowRight' })
    expect(slider.valueAsNumber).toBe(1)
    fireEvent.keyDown(slider, { key: 'ArrowRight' })
    expect(slider.valueAsNumber).toBe(1.5)
    expect(screen.getByText('C major')).toBeTruthy()
    fireEvent.keyDown(slider, { key: 'ArrowLeft' })
    expect(slider.valueAsNumber).toBe(0.5)
  })

  it('pauses a hidden pane and leaves playback paused when revealed', async () => {
    const bytes = sampleMidiBytes()
    const pane = (visible: boolean) => (
      <PaneVisibleContext.Provider value={visible}>
        <PreviewMidi bytes={bytes} label="chord.mid" />
      </PaneVisibleContext.Provider>
    )
    vi.spyOn(MidiWebAudioPlayer.prototype, 'play').mockResolvedValue(true)
    const pause = vi.spyOn(MidiWebAudioPlayer.prototype, 'pause')
    const view = render(pane(true))
    fireEvent.click(screen.getByLabelText('Play MIDI'))
    await screen.findByLabelText('Pause MIDI')
    view.rerender(pane(false))
    expect(pause).toHaveBeenCalledTimes(1)
    view.rerender(pane(true))
    expect(screen.getByLabelText('Play MIDI')).toBeTruthy()
  })

  it('exposes per-track controls for a multitrack score', () => {
    const first = sampleMidiBytes()
    const second = first.slice(14)
    second.set(new TextEncoder().encode('Bass'), 12)
    const bytes = new Uint8Array([...first, ...second])
    bytes[9] = 1
    bytes[11] = 2
    render(<PreviewMidi bytes={bytes} label="mix.mid" />)

    const mute = screen.getByRole('button', { name: 'Mute Keys' })
    const solo = screen.getByRole('button', { name: 'Solo Bass' })
    fireEvent.click(mute)
    fireEvent.click(solo)
    expect(mute.getAttribute('aria-pressed')).toBe('true')
    expect(solo.getAttribute('aria-pressed')).toBe('true')
    fireEvent.click(screen.getByLabelText('Solo Keys'))
    expect(solo.getAttribute('aria-pressed')).toBe('false')
  })

  it('shows a noninteractive empty state for a conductor-only score', () => {
    const bytes = new Uint8Array([...sampleMidiBytes().slice(0, 18), 0, 0, 0, 4, 0, 255, 47, 0])
    render(<PreviewMidi bytes={bytes} label="tempo.mid" />)
    expect(screen.getByText('No notes in this MIDI file')).toBeTruthy()
    expect(screen.queryByRole('slider')).toBeNull()
  })

  it('right-aligns the octave labels in the clear space beyond the black keys', () => {
    const labels: Array<{ align: string; x: number }> = []
    const keys: number[] = []
    const ctx = new Proxy({
      textAlign: 'start',
      measureText: () => ({ width: 14 }),
      fillText(text: string, x: number) {
        if (/^C-?\d$/.test(text)) {
          labels.push({ align: this.textAlign, x })
        }
      },
      fillRect(x: number, y: number, width: number) {
        if (x === 0 && y > 0) {
          keys.push(width)
        }
      }
    }, { get: (obj, key) => Reflect.get(obj, key) ?? vi.fn() })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D)
    render(<PreviewMidi bytes={sampleMidiBytes()} label="chord.mid" />)

    expect(labels.length).toBeGreaterThan(0)
    for (const label of labels) {
      expect(label.align).toBe('right')
      expect(label.x - 14).toBeGreaterThan(Math.min(...keys))
      expect(label.x).toBeLessThan(Math.max(...keys))
    }
  })

  it('keeps the virtualized canvas viewport-sized even for a 10-minute MIDI at max zoom', () => {
    // 10 minutes at 120 BPM (480 PPQN) = 600s * 960 ticks/s = 576,000 ticks
    const paint = vi.fn()
    const ctx = new Proxy({ fill: paint, measureText: () => ({ width: 8 }) }, { get: (obj, key) => Reflect.get(obj, key) ?? vi.fn() })
    vi.spyOn(HTMLCanvasElement.prototype, 'getContext').mockReturnValue(ctx as unknown as CanvasRenderingContext2D)
    const { container } = render(<PreviewMidi bytes={sampleMidiBytes(576_000)} label="symphony.mid" />)
    const zoomIn = screen.getByLabelText('Zoom in piano roll')
    const scroller = screen.getByRole('img').parentElement!.parentElement!.parentElement!
    scroller.scrollLeft = 1680
    fireEvent.scroll(scroller)

    for (let i = 0; i < 12 && !zoomIn.hasAttribute('disabled'); i += 1) {
      fireEvent.click(zoomIn)
    }

    expect(zoomIn.hasAttribute('disabled')).toBe(true)
    expect(scroller.scrollLeft).toBe(60 * 320)
    const canvas = container.querySelector('canvas')
    expect(paint).toHaveBeenCalled()
    expect(canvas!.width).toBeGreaterThan(300)
    // Backing dimensions stay strictly bounded by viewport (well below Chromium's 16,384 / 32,767 px limit)
    expect(canvas!.width).toBeLessThanOrEqual(4096)
    expect(canvas!.height).toBeLessThanOrEqual(4096)
  })

  it('keeps the entire timeline within the browser scroll limit for maximum deltas', () => {
    render(<PreviewMidi bytes={sampleMidiBytes(0x0fffffff)} label="long.mid" />)
    const zoomIn = screen.getByLabelText('Zoom in piano roll') as HTMLButtonElement
    for (let i = 0; i < 12 && !zoomIn.disabled; i++) {
      fireEvent.click(zoomIn)
    }
    const timeline = screen.getByRole('img').parentElement!.parentElement!
    expect(parseFloat(timeline.style.width)).toBeLessThan(33_554_428)
    expect(zoomIn.disabled).toBe(true)
  })

  it('shows the count and pitch range of the notes kept in the preview', () => {
    const header = sampleMidiBytes().slice(0, 22)
    const track = [0, 0x90, 60, 100, 1, 60, 0]
    for (let i = 1; i < 100_000; i++) {
      track.push(1, 60, 100, 1, 60, 0)
    }
    track.push(0x8f, 0, 84, 100, 1, 84, 0, 0, 0xff, 0x2f, 0)
    new DataView(header.buffer).setUint32(18, track.length)
    render(<PreviewMidi bytes={new Uint8Array([...header, ...track])} label="capped.mid" />)
    expect(screen.getByText('100000 notes')).toBeTruthy()
    expect(Number(screen.getByRole('slider').getAttribute('max'))).toBeCloseTo(199999 / 960, 8)
    expect(screen.getByText('C4–C4')).toBeTruthy()
  })

  it('discloses a partial file while keeping the available notes playable', () => {
    const bytes = sampleMidiBytes().slice(0, -4)
    render(<PreviewMidi bytes={bytes} label="partial.mid" />)
    expect(screen.getByRole('status').textContent).toMatch(/may be incomplete/)
    expect(screen.getByLabelText('Play MIDI')).toBeTruthy()
  })

  it('shows a graceful error state on invalid MIDI bytes', () => {
    render(<PreviewMidi bytes={new Uint8Array([0x00, 0x01, 0x02])} label="broken.mid" />)
    expect(screen.getByText('Unable to preview MIDI file')).toBeTruthy()
    expect(screen.getByText(/missing MThd header/i)).toBeTruthy()
  })
})
