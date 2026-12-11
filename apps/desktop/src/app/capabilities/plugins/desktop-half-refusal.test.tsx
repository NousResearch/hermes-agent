// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { PluginRecord } from '@/contrib/plugins-store'
import type { AgentPluginRow } from '@/store/agent-plugins'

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

it('asks again when an update moves the package while the sheet stays open', async () => {
  const report = vi.fn(async () => ({ published: [], refused: [] as { name: string; reason: string }[] }))
  vi.stubGlobal('hermesDesktop', { reconcileDesktopPluginsReport: report })
  const agent = {
    has_desktop_half: true,
    key: 'xpanel',
    name: 'xpanel',
    status: 'enabled',
    version: '2.0.0'
  } as AgentPluginRow

  const view = render(<DesktopHalfRefusalNotice agent={agent} desktop={record} />)
  await vi.waitFor(() => expect(report).toHaveBeenCalledTimes(1))
  expect(screen.queryByRole('status')).toBeNull()

  // The agent's package updated to a half this app refuses; the same sheet re-asks and names it.
  report.mockResolvedValue({ published: [], refused: [{ name: 'xpanel', reason: 'desktop/escape is a link' }] })
  view.rerender(<DesktopHalfRefusalNotice agent={{ ...agent, version: '2.1.0' }} desktop={record} />)

  expect(await screen.findByRole('status')).toBeTruthy()
})
