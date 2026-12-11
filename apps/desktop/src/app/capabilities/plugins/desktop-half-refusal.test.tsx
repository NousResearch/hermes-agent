// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { PluginRecord } from '@/contrib/plugins-store'

import { DesktopHalfRefusalNotice } from './desktop-half-mismatch'

const record: PluginRecord = {
  file: '/home/u/desktop-plugins/xpanel/plugin.js',
  id: 'xpanel',
  kind: 'disk',
  name: 'XPanel',
  packageName: 'xpanel',
  packageVersion: '2.0.0',
  status: 'loaded'
}

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

it("names a refused update of the app's copy in the detail sheet, and nothing when there is none", async () => {
  const report = vi.fn(async () => ({
    published: [],
    refused: [{ name: 'xpanel', reason: 'desktop/escape is a link' }]
  }))
  vi.stubGlobal('hermesDesktop', { reconcileDesktopPluginsReport: report })

  render(<DesktopHalfRefusalNotice desktop={record} />)

  expect(
    await screen.findByText(
      "The app kept its copy of XPanel: the package's new desktop half was refused (desktop/escape is a link)"
    )
  ).toBeTruthy()

  cleanup()
  report.mockResolvedValue({ published: [], refused: [] })
  render(<DesktopHalfRefusalNotice desktop={record} />)
  await vi.waitFor(() => expect(report).toHaveBeenCalledTimes(2))
  expect(screen.queryByRole('status')).toBeNull()
})
