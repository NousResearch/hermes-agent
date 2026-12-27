import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'

import { PreviewPane } from './preview-pane'

const PNG = 'data:image/png;base64,iVBORw0KGgo='

const html = {
  dataUrl: `data:text/html;base64,${btoa('<p>Report</p>')}`,
  kind: 'file' as const,
  label: 'report.html',
  path: '/srv/report.html',
  previewKind: 'html' as const,
  source: '/srv/report.html',
  url: 'file:///srv/report.html'
}

const image = { ...html, dataUrl: PNG, label: 'chart.png', path: '/srv/chart.png', previewKind: 'image' as const, source: '/srv/chart.png', url: 'file:///srv/chart.png' }

const saveGatewayFile = vi.fn(async () => ({ saved: true }))
const bridge = window.hermesDesktop

beforeEach(() => {
  window.hermesDesktop = { ...bridge, saveGatewayFile } as unknown as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  window.hermesDesktop = bridge
  $connection.set(null)
  saveGatewayFile.mockClear()
})

it.each([html, image])('saves $label from a remote gateway', async target => {
  $connection.set({ mode: 'remote' } as HermesConnection)
  render(<PreviewPane tabId={`file:${target.url}`} target={target} />)

  fireEvent.click(await screen.findByRole('button', { name: 'Download' }))

  await waitFor(() =>
    expect(saveGatewayFile).toHaveBeenCalledWith(expect.objectContaining({ path: target.path, suggestedName: target.label }))
  )
})

it('offers no download for a file that is already on this computer', () => {
  $connection.set({ mode: 'local' } as HermesConnection)
  render(<PreviewPane tabId={`file:${html.url}`} target={html} />)

  expect(screen.queryByRole('button', { name: 'Download' })).toBeNull()
})
