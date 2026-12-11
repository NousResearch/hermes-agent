// @vitest-environment jsdom
import { cleanup, render, screen } from '@testing-library/react'
import { afterEach, expect, it, vi } from 'vitest'

import type { PluginRecord } from '@/contrib/plugins-store'
import type { AgentPluginRow } from '@/store/agent-plugins'

import { DesktopHalfMismatchNotice, DesktopHalfRefusalNotice } from './desktop-half-mismatch'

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

it('withholds "Use vX in the app" for the refused package, and still offers another agent\'s', async () => {
  const refused = { name: 'xpanel', profile: 'work', reason: 'desktop/escape is a link' }
  const report = vi.fn(async () => ({ published: [], refused: [refused] }))
  vi.stubGlobal('hermesDesktop', { adoptDesktopHalf: vi.fn(), reconcileDesktopPluginsReport: report })
  const row = (version: string) =>
    ({ has_desktop_half: true, key: 'xpanel', name: 'xpanel', status: 'enabled', version }) as AgentPluginRow

  // work's v2.1.0 is the update the app refused: its copy would only be refused again.
  render(<DesktopHalfMismatchNotice agent={row('2.1.0')} agentLabel="work" desktop={record} profile="work" />)
  await vi.waitFor(() => expect(report).toHaveBeenCalled())
  await vi.waitFor(() =>
    expect((screen.getByRole('button', { name: 'Use v2.1.0 in the app' }) as HTMLButtonElement).disabled).toBe(true)
  )
  expect(screen.getByText('work has v2.1.0 · the app is running v2.0.0')).toBeTruthy()

  // The default agent's v1.0.0 was not refused, so switching to it stays on offer.
  cleanup()
  render(
    <DesktopHalfMismatchNotice agent={row('1.0.0')} agentLabel="Hermes (default)" desktop={record} profile="default" />
  )
  await vi.waitFor(() => expect(report).toHaveBeenCalledTimes(2))
  expect((screen.getByRole('button', { name: 'Use v1.0.0 in the app' }) as HTMLButtonElement).disabled).toBe(false)
})

it('asks one reconcile for every notice on a page, and none for a row with nothing to act on', async () => {
  let finish: (value: { published: string[]; refused: [] }) => void = () => undefined
  const report = vi.fn(() => new Promise<{ published: string[]; refused: [] }>(resolve => (finish = resolve)))
  vi.stubGlobal('hermesDesktop', { adoptDesktopHalf: vi.fn(), reconcileDesktopPluginsReport: report })
  const row = (version: string) =>
    ({ has_desktop_half: true, key: 'xpanel', name: 'xpanel', status: 'enabled', version }) as AgentPluginRow

  render(
    <>
      <DesktopHalfMismatchNotice agent={row('2.1.0')} agentLabel="work" desktop={record} profile="work" />
      <DesktopHalfMismatchNotice agent={row('2.0.0')} agentLabel="Hermes" desktop={record} profile="default" />
      <DesktopHalfRefusalNotice agent={row('2.1.0')} desktop={record} />
    </>
  )
  await vi.waitFor(() => expect(report).toHaveBeenCalledTimes(1))
  finish({ published: [], refused: [] })
  await vi.waitFor(() => expect(screen.getByRole('button', { name: 'Use v2.1.0 in the app' })).toBeTruthy())
  expect(report).toHaveBeenCalledTimes(1)
})
