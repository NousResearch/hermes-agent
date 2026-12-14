// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, describe, expect, it, vi } from 'vitest'

import type * as ReportExport from '@/lib/report-export'

import { ReportExportMenu } from './report-export-menu'

const api = vi.hoisted(() => ({ exportReport: vi.fn(), notify: vi.fn(), preflightReportExport: vi.fn() }))

vi.mock('@/lib/report-export', async importOriginal => ({
  ...(await importOriginal<typeof ReportExport>()),
  exportReport: api.exportReport,
  preflightReportExport: api.preflightReportExport
}))
vi.mock('@/store/notifications', () => ({ notify: api.notify, notifyError: vi.fn() }))

// Radix menus use pointer capture and scrollIntoView; jsdom has neither.
beforeAll(() => {
  Element.prototype.hasPointerCapture ??= () => false
  Element.prototype.releasePointerCapture ??= () => undefined
  Element.prototype.scrollIntoView ??= () => undefined
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

const open = () =>
  fireEvent.pointerDown(screen.getByTestId('report-export-trigger'), { button: 0, ctrlKey: false, pointerType: 'mouse' })

describe('ReportExportMenu', () => {
  it('names a missing converter before export and exports the text shown when the menu opened', async () => {
    api.preflightReportExport.mockResolvedValue({
      docx: { available: true },
      md: { available: true },
      pdf: { available: false, reason: 'libreoffice_missing' }
    })
    api.exportReport.mockResolvedValue({
      formats: { docx: { available: true }, md: { available: true }, pdf: { available: false, reason: 'libreoffice_missing' } },
      out_dir: '/r/report-export',
      outputs: { docx: { path: '/r/report-export/report.docx', verified: true }, md: { path: '/r/report-export/report.md', verified: true } }
    })
    const view = render(<ReportExportMenu filePath="/r/report.md" text="approved text" />)

    open()
    expect(await screen.findByText('LibreOffice is not installed')).toBeTruthy()
    expect(screen.getByText('PDF (.pdf)').closest('[role="menuitemcheckbox"]')?.getAttribute('aria-disabled')).toBe('true')

    view.rerender(<ReportExportMenu filePath="/r/report.md" text="edited after opening" />)
    await act(async () => {
      fireEvent.click(screen.getByText('Export 2 formats'))
    })

    await waitFor(() => expect(api.notify).toHaveBeenCalled())
    expect(api.exportReport).toHaveBeenCalledWith('/r/report.md', 'approved text', ['md', 'docx'], undefined)
    const toast = api.notify.mock.calls[0][0]
    expect(toast.kind).toBe('warning')
    expect(toast.message).toContain('report.md, report.docx in report-export')
    expect(toast.message).toContain('PDF (.pdf) (LibreOffice is not installed)')
  })

  it('names only real reasons: unrequested formats the gateway did not judge are not "unknown"', async () => {
    api.preflightReportExport.mockResolvedValue({
      docx: { available: true },
      md: { available: true },
      pdf: { available: false, reason: 'libreoffice_missing' }
    })
    // The gateway answers only for the formats it was asked to write.
    api.exportReport.mockResolvedValue({
      formats: { md: { available: true } },
      out_dir: '/r/report-export',
      outputs: { md: { path: '/r/report-export/report.md', verified: true } }
    })
    render(<ReportExportMenu filePath="/r/report.md" text="approved text" />)

    open()
    await screen.findByText('LibreOffice is not installed')
    fireEvent.click(screen.getByText('Word (.docx)'))
    await act(async () => {
      fireEvent.click(screen.getByText('Export 1 format'))
    })

    await waitFor(() => expect(api.notify).toHaveBeenCalled())
    expect(api.exportReport).toHaveBeenCalledWith('/r/report.md', 'approved text', ['md'], undefined)
    const message = api.notify.mock.calls[0][0].message as string
    expect(message).toContain('PDF (.pdf) (LibreOffice is not installed)')
    expect(message).not.toContain('Word')
    expect(message).not.toContain('unknown')
  })

  it('tells an older backend apart from a failed check', async () => {
    api.preflightReportExport.mockRejectedValue(Object.assign(new Error('404: Not Found'), { status: 404 }))
    render(<ReportExportMenu filePath="/r/report.md" text="x" />)

    open()
    expect(await screen.findByText('This backend cannot export reports. Update Hermes to enable it.')).toBeTruthy()
    expect(screen.queryByTestId('report-export-run')).toBeNull()
  })
})
