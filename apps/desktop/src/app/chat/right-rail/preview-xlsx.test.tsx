import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { DesktopFileMissingError } from '@/lib/desktop-fs'
import type { XlsxWorkbook } from '@/lib/xlsx-preview-model'
import type { PreviewTarget } from '@/store/preview'
import { $connection } from '@/store/session'

import { XlsxPreview } from './preview-xlsx'

const mocks = vi.hoisted(() => ({ read: vi.fn(), missing: vi.fn() }))
vi.mock('@/lib/desktop-fs', () => ({
  readDesktopFileDataUrl: mocks.read,
  desktopFsCacheKey: (connection: unknown) => JSON.stringify(connection),
  DesktopFileMissingError: class DesktopFileMissingError extends Error {
    constructor(result: { message: string }) {
      super(result.message)
    }
  }
}))
vi.mock('@/store/session', () => ({ $connection: atom({ id: 'local' }) }))
vi.mock('@/store/preview', () => ({ markPreviewTabMissing: mocks.missing }))
vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      preview: {
        xlsxLoading: 'Loading workbook',
        xlsxError: 'Workbook error',
        xlsxLimits: 'Cached formula values only; no charts, images, conditional formats, links or macros.',
        xlsxSheets: 'Sheets',
        xlsxNoSheets: 'No sheets',
        xlsxTimeout: 'Workbook timed out',
        missingTitle: 'File missing',
        missingBody: (label: string) => `Missing ${label}`
      },
      common: { close: 'Close' }
    }
  })
}))

class TestWorker {
  static instances: TestWorker[] = []
  onmessage: ((event: MessageEvent) => void) | null = null
  onerror: ((event: ErrorEvent) => void) | null = null
  postMessage = vi.fn()
  terminate = vi.fn()
  constructor(
    public url: URL,
    public options: WorkerOptions
  ) {
    TestWorker.instances.push(this)
  }
  reply(data: unknown) {
    this.onmessage?.({ data } as MessageEvent)
  }
}

const target: PreviewTarget = {
  kind: 'file',
  label: 'Book.xlsx',
  path: '/Book.xlsx',
  source: '/Book.xlsx',
  url: 'file:///Book.xlsx'
}

const workbook: XlsxWorkbook = {
  warnings: [],
  sheets: [
    {
      name: 'First',
      rowHeights: [25, 40],
      columnWidths: [70, 130],
      merges: [],
      cells: [
        {
          row: 1,
          column: 1,
          text: '<img src=x onerror=alert(1)>',
          style: { backgroundColor: '#ff0000', color: '#123456', fontWeight: 'bold' },
          formula: '1+1'
        }
      ]
    }
  ]
}

async function loaded(model = workbook, props = {}) {
  const view = render(<XlsxPreview reloadKey={0} sessionId="session-a" target={target} {...props} />)
  await waitFor(() => expect(TestWorker.instances).toHaveLength(1))
  act(() => TestWorker.instances[0].reply({ ok: true, workbook: model }))

  return view
}

beforeEach(() => {
  TestWorker.instances = []
  $connection.set({ id: 'local' } as never)
  mocks.read.mockReset().mockResolvedValue('data:application/octet-stream;base64,UEs=')
  mocks.missing.mockReset()
  vi.stubGlobal('Worker', TestWorker)
  vi.stubGlobal(
    'ResizeObserver',
    class {
      observe() {}
      disconnect() {}
    }
  )
  vi.spyOn(HTMLElement.prototype, 'clientWidth', 'get').mockReturnValue(300)
  vi.spyOn(HTMLElement.prototype, 'clientHeight', 'get').mockReturnValue(200)
})
afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  vi.unstubAllGlobals()
  vi.useRealTimers()
})

describe('XlsxPreview', () => {
  it('refuses dense geometry before mounting an excessive number of visible cells', async () => {
    await loaded({
      warnings: [],
      sheets: [
        {
          name: 'Dense',
          rowHeights: Array(10001).fill(0.001),
          columnWidths: [24],
          merges: [],
          cells: Array.from({ length: 10001 }, (_, row) => ({ row, column: 0, text: String(row), style: {} }))
        }
      ]
    })
    expect(screen.queryAllByRole('cell')).toHaveLength(0)
    expect(screen.getByText('Workbook error')).toBeTruthy()
  })

  it('applies Excel vertical alignment to block cells while preserving wrapping and horizontal alignment', async () => {
    const sheet = workbook.sheets[0]
    await loaded({
      warnings: [],
      sheets: [
        {
          ...sheet,
          cells: [
            {
              ...sheet.cells[0],
              text: 'Wrapped text',
              style: { verticalAlign: 'middle', textAlign: 'right', whiteSpace: 'pre-wrap' }
            }
          ]
        }
      ]
    })
    const cell = screen.getByRole('cell')
    expect(cell.style.display).toBe('flex')
    expect(cell.style.justifyContent).toBe('center')
    expect(cell.style.textAlign).toBe('right')
    expect(cell.style.whiteSpace).toBe('pre-wrap')
  })

  it('clears the worker deadline when unmounted during parsing', async () => {
    vi.useFakeTimers()
    const view = render(<XlsxPreview reloadKey={0} target={target} />)
    await act(async () => {
      await Promise.resolve()
    })
    view.unmount()
    expect(TestWorker.instances[0].terminate).toHaveBeenCalledTimes(1)
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each([false, true])(
    'discards stale filesystem reads without creating workers or tombstoning the new target (missing=%s)',
    async missing => {
      let complete!: (value: string) => void
      let reject!: (reason: Error) => void
      mocks.read.mockReturnValueOnce(
        new Promise<string>((resolve, fail) => {
          complete = resolve
          reject = fail
        })
      )
      const view = render(<XlsxPreview reloadKey={0} target={target} />)
      view.rerender(
        <XlsxPreview
          reloadKey={0}
          target={{
            ...target,
            path: '/Other.xlsx',
            url: 'file:///Other.xlsx',
            dataUrl: 'data:application/octet-stream;base64,UEs='
          }}
        />
      )
      await act(async () => {
        if (missing) {
          reject(new DesktopFileMissingError({ ok: false, error: 'ENOENT', message: '/Book.xlsx' }))
        } else {
          complete('data:application/octet-stream;base64,UEs=')
        }

        await Promise.resolve()
      })
      expect(TestWorker.instances).toHaveLength(1)
      expect(mocks.missing).not.toHaveBeenCalled()
      view.unmount()
      expect(TestWorker.instances[0].terminate).toHaveBeenCalledTimes(1)
    }
  )

  it('prefers supplied data URLs and decodes escaped base64 without reading the path', async () => {
    await loaded(workbook, { target: { ...target, dataUrl: 'data:application/octet-stream;base64,UEs%3D' } })
    expect(mocks.read).not.toHaveBeenCalled()
    expect([...new Uint8Array(TestWorker.instances[0].postMessage.mock.calls[0][0])]).toEqual([80, 75])
  })

  it('shows an explicit empty-workbook state rather than a blank viewport', async () => {
    await loaded({ warnings: [], sheets: [] })
    expect(screen.getByText('No sheets')).toBeTruthy()
    expect(screen.queryByRole('table')).toBeNull()
  })

  it('handles worker transport crashes without leaving a loading state or timer', async () => {
    vi.useFakeTimers()
    render(<XlsxPreview reloadKey={0} target={target} />)
    await act(async () => {
      await Promise.resolve()
    })
    const worker = TestWorker.instances[0]
    act(() => worker.onerror?.({ message: 'Worker crashed', preventDefault: vi.fn() } as unknown as ErrorEvent))
    expect(screen.getByText('Worker crashed')).toBeTruthy()
    expect(worker.terminate).toHaveBeenCalledTimes(1)
    expect(vi.getTimerCount()).toBe(0)
  })

  it.each([false, true])(
    'handles filesystem errors and tombstones only confirmed missing files (missing=%s)',
    async missing => {
      mocks.read.mockRejectedValue(
        missing
          ? new DesktopFileMissingError({ ok: false, error: 'ENOENT', message: '/Book.xlsx' })
          : new Error('Permission denied')
      )
      render(<XlsxPreview reloadKey={0} target={target} />)
      expect(await screen.findByText(missing ? 'File missing' : 'Workbook error')).toBeTruthy()

      if (missing) {
        expect(mocks.missing).toHaveBeenCalledWith(target.url)
      } else {
        expect(mocks.missing).not.toHaveBeenCalled()
      }

      expect(TestWorker.instances).toHaveLength(0)
    }
  )

  it('terminates parsing after 20 seconds and never accepts a late success', async () => {
    vi.useFakeTimers()
    render(<XlsxPreview reloadKey={0} target={target} />)
    await act(async () => {
      await Promise.resolve()
    })
    const worker = TestWorker.instances[0]
    const lateMessage = worker.onmessage!
    act(() => vi.advanceTimersByTime(19_999))
    expect(worker.terminate).not.toHaveBeenCalled()
    act(() => vi.advanceTimersByTime(1))
    expect(worker.terminate).toHaveBeenCalledTimes(1)
    expect(screen.getByText('Workbook timed out')).toBeTruthy()
    act(() => lateMessage({ data: { ok: true, workbook } } as MessageEvent))
    expect(screen.queryByRole('cell')).toBeNull()
    expect(vi.getTimerCount()).toBe(0)
  })

  it('surfaces worker parse failures as an error with a working close action', async () => {
    const close = vi.fn()
    render(<XlsxPreview onClose={close} reloadKey={0} target={target} />)
    await waitFor(() => expect(TestWorker.instances).toHaveLength(1))
    act(() => TestWorker.instances[0].reply({ ok: false, error: 'Invalid ZIP' }))
    expect(screen.getByText('Workbook error')).toBeTruthy()
    expect(screen.getByText('Invalid ZIP')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Close' }))
    expect(close).toHaveBeenCalledTimes(1)
    expect(TestWorker.instances[0].terminate).toHaveBeenCalledTimes(1)
  })

  it('terminates the old worker on ownership changes and ignores its late message', async () => {
    const view = render(<XlsxPreview reloadKey={0} sessionId="session-a" target={target} />)
    await waitFor(() => expect(TestWorker.instances).toHaveLength(1))
    const old = TestWorker.instances[0]
    const lateMessage = old.onmessage!
    act(() => $connection.set({ id: 'remote' } as never))
    await waitFor(() => expect(TestWorker.instances).toHaveLength(2))
    expect(old.terminate).toHaveBeenCalledTimes(1)
    act(() => lateMessage({ data: { ok: true, workbook } } as MessageEvent))
    expect(screen.queryByRole('cell')).toBeNull()
    act(() => TestWorker.instances[1].reply({ ok: true, workbook }))
    expect(screen.getByRole('cell')).toBeTruthy()
    view.rerender(<XlsxPreview reloadKey={1} sessionId="session-b" target={target} />)
    await waitFor(() => expect(TestWorker.instances).toHaveLength(3))
    expect(mocks.read).toHaveBeenLastCalledWith('/Book.xlsx', { sessionId: 'session-b' })
    view.unmount()
    expect(TestWorker.instances[2].terminate).toHaveBeenCalledTimes(1)
  })

  it('switches sheet tabs with independent geometry and resets the scroll position', async () => {
    const model = {
      warnings: ['Unsupported drawing'],
      sheets: [
        workbook.sheets[0],
        { ...workbook.sheets[0], name: 'Second', rowHeights: [10, 15], columnWidths: [20, 35] }
      ]
    }

    const { container } = await loaded(model)
    const first = screen.getByRole('tab', { name: 'First' })
    const second = screen.getByRole('tab', { name: 'Second' })
    expect(first.getAttribute('aria-selected')).toBe('true')
    expect(second.tabIndex).toBe(-1)
    fireEvent.scroll(container.querySelector('[data-xlsx-viewport]')!, { target: { scrollTop: 500, scrollLeft: 500 } })
    fireEvent.click(second)
    expect(screen.getByRole('cell').style.top).toBe('10px')
    expect(screen.getByRole('cell').style.left).toBe('20px')
    expect(second.getAttribute('aria-selected')).toBe('true')
    fireEvent.click(first)
    const viewport = container.querySelector('[data-xlsx-viewport]')!
    expect(viewport.scrollTop).toBe(0)
    expect(viewport.scrollLeft).toBe(0)
    fireEvent.keyDown(first, { key: 'ArrowRight' })
    expect(window.document.activeElement).toBe(second)
    expect(screen.getByText('Unsupported drawing')).toBeTruthy()
  })

  it('windows both axes while retaining merged anchors that span into the viewport', async () => {
    const sheet = {
      name: 'Large',
      rowHeights: Array.from({ length: 120 }, (_, i) => (i % 2 ? 30 : 20)),
      columnWidths: Array.from({ length: 80 }, (_, i) => (i % 2 ? 70 : 50)),
      merges: [{ top: 0, left: 0, bottom: 30, right: 10 }],
      cells: Array.from({ length: 120 * 80 }, (_, i) => ({
        row: Math.floor(i / 80),
        column: i % 80,
        text: `r${Math.floor(i / 80)}c${i % 80}`,
        style: {}
      }))
    }

    const { container } = await loaded({ warnings: [], sheets: [sheet] })
    expect(screen.queryAllByRole('cell').length).toBeLessThan(150)
    expect(screen.queryByText('r100c70')).toBeNull()
    const viewport = container.querySelector('[data-xlsx-viewport]') as HTMLElement
    expect(viewport.style.backgroundColor).toBe('rgb(255, 255, 255)')
    expect(viewport.style.color).toBe('rgb(0, 0, 0)')
    fireEvent.scroll(viewport, { target: { scrollTop: 400, scrollLeft: 500 } })
    expect(screen.getByText('r22c12')).toBeTruthy()
    expect(screen.queryByText('r1c1')).toBeNull()
    const merged = screen.getByText('r0c0')
    expect(merged.style.top).toBe('0px')
    expect(merged.style.left).toBe('0px')
    expect(merged.style.width).toBe('650px')
    expect(merged.style.height).toBe('770px')
    expect(merged.getAttribute('aria-rowspan')).toBe('31')
    expect(merged.getAttribute('aria-colspan')).toBe('11')
    expect(merged.closest('[role="row"]')).not.toBeNull()
    expect(screen.getAllByRole('cell').length).toBeLessThan(150)
  })

  it('reads session-owned bytes in a module worker and renders exact styled geometry as inert text', async () => {
    const { container } = await loaded()
    expect(mocks.read).toHaveBeenCalledWith('/Book.xlsx', { sessionId: 'session-a' })
    const worker = TestWorker.instances[0]
    expect(worker.options).toEqual({ type: 'module' })
    expect(worker.url.pathname).toMatch(/\/src\/lib\/xlsx-preview.worker.ts$/)
    expect(worker.postMessage.mock.calls[0][0]).toBeInstanceOf(ArrayBuffer)
    expect([...new Uint8Array(worker.postMessage.mock.calls[0][0])]).toEqual([80, 75])
    const cell = screen.getByRole('cell') as HTMLElement
    expect(cell.textContent).toBe('<img src=x onerror=alert(1)>')
    expect(cell.style.left).toBe('70px')
    expect(cell.style.top).toBe('25px')
    expect(cell.style.width).toBe('130px')
    expect(cell.style.height).toBe('40px')
    expect(cell.style.backgroundColor).toBe('rgb(255, 0, 0)')
    expect(cell.style.color).toBe('rgb(18, 52, 86)')
    expect(container.querySelector('img, a, script, input, [contenteditable]')).toBeNull()
    expect(worker.terminate).toHaveBeenCalledTimes(1)
    expect(screen.getByText(/Cached formula values/).closest('details')?.open).toBe(false)
  })
})
