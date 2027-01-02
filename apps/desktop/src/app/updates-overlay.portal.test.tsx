import { act, cleanup, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopUpdateCommit, DesktopUpdateStatus } from '@/global'
import { I18nProvider } from '@/i18n/context'
import { en } from '@/i18n/en'
import { $shellChoice } from '@/store/shell-variant'
import {
  $updateApply,
  $updateOverlayOpen,
  $updateOverlayTarget,
  $updateStatus,
  resetUpdateApplyState
} from '@/store/updates'
import { mapBackendCheck } from '@/store/updates-backend-check'

import { UpdatesOverlay } from './updates-overlay'

const commits = ['feat: clearer names', 'fix: faster start'].map((summary, index): DesktopUpdateCommit => ({
  sha: `${index}abc`,
  summary,
  author: 'a',
  at: 1
}))

beforeEach((): void => {
  $shellChoice.set(true)
})

afterEach((): void => {
  cleanup()
  vi.unstubAllGlobals()
  vi.restoreAllMocks()
  $shellChoice.set(false)
  $updateOverlayOpen.set(false)
  $updateStatus.set(null)
  resetUpdateApplyState()
})

async function open(source?: string): Promise<void> {
  $updateStatus.set({ behind: 2, commits, mechanism: 'posix-handoff', source, supported: true, targetSha: 'f00' })
  $updateOverlayTarget.set('client')
  $updateOverlayOpen.set(true)
  await act(async (): Promise<void> => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
      </I18nProvider>
    )
  })
}

it('pitches an update in the redesign as the changes it really brings, numbered, with Update now and Maybe later', async () => {
  await open()

  const dialog = screen.getByRole('dialog')
  const rows = within(dialog).getAllByRole('listitem')
  expect(rows.length).toBeGreaterThan(0)
  expect(rows[0].textContent).toContain('01')
  expect(within(dialog).getByRole('button', { name: en.updates.updateNow })).toBeTruthy()
  expect(within(dialog).getByRole('button', { name: en.updates.maybeLater })).toBeTruthy()
})

it('shows the whole error of a failed check in a scrolling, selectable box, and lets the dialog body scroll', async () => {
  const traceback = [
    'Traceback (most recent call last):',
    ...Array.from({ length: 40 }, (_, i) => `  line ${i}`),
    'yaml.ScannerError: bad config.yaml'
  ].join('\n')
  $updateStatus.set({ behind: 0, commits: [], error: traceback, message: 'Update check failed', supported: true })
  $updateOverlayTarget.set('client')
  $updateOverlayOpen.set(true)
  await act(async (): Promise<void> => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
      </I18nProvider>
    )
  })

  const dialog = screen.getByRole('dialog')
  const box = within(dialog).getByText(/yaml\.ScannerError: bad config\.yaml/)
  expect(box.textContent).toContain('Traceback (most recent call last):')
  expect(box.getAttribute('data-selectable-text')).toBe('true')
  expect(box.className).toContain('overflow-auto')
  expect(box.className).toMatch(/max-h-/)
  // The dialog body (DialogContent's scroll container) keeps scrolling instead of clipping.
  const body = box.closest<HTMLElement>('.min-h-0.grid')
  expect(body?.className).toContain('overflow-y-auto')
  expect(body?.className).not.toContain('overflow-hidden')
})

it('shows Restart to update in the redesign pitch when a packaged update is already pre-staged', async () => {
  $updateStatus.set({
    commits,
    mechanism: 'electron-updater',
    preparedVersion: '0.24.0',
    prestageStatus: 'ready',
    prestageSupported: true,
    supported: true,
    updateAvailable: true
  })
  $updateOverlayTarget.set('client')
  $updateOverlayOpen.set(true)
  await act(async (): Promise<void> => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
      </I18nProvider>
    )
  })

  const dialog = screen.getByRole('dialog')
  expect(within(dialog).getByRole('button', { name: en.updates.restartToUpdate })).toBeTruthy()
})

it('shows each updater stage the install has reached, the newest under way', async () => {
  $updateApply.set({
    applying: true,
    stage: 'pull',
    message: 'Pulling',
    percent: 40,
    error: null,
    command: null,
    log: [
      { stage: 'fetch', message: 'Fetched', at: 1 },
      { stage: 'pull', message: 'Pulling', at: 2 }
    ]
  })
  await open()

  const rows = within(screen.getByRole('dialog')).getAllByRole('listitem')
  expect(rows.map(row => row.textContent)).toEqual([
    `${en.updates.stages.fetch}Fetched`,
    `${en.updates.stages.pull}Pulling`
  ])
  expect(rows[1].hasAttribute('data-current')).toBe(true)
  expect(rows[0].hasAttribute('data-current')).toBe(false)
})

it('renders parsed release notes, version, and release notes link for an App Installer update', async () => {
  const body = [
    '## Highlights',
    '- **Desktop:** Hermes tells you when a restart is needed ([#167519](https://x/pull/167519)).',
    '- **Faster startup on Windows** — Cuts cold launch work in half.'
  ].join('\n')
  const fetchMock = vi.fn(async () => new Response(JSON.stringify({ body }), { status: 200 }))
  vi.stubGlobal('fetch', fetchMock)

  $updateStatus.set({
    channel: 'stable',
    commits: [],
    latestTag: '2026.8429.1051.0',
    mechanism: 'app-installer',
    releaseTag: 'v9.9.1',
    supported: true,
    updateAvailable: true
  })
  $updateOverlayTarget.set('client')
  $updateOverlayOpen.set(true)
  await act(async (): Promise<void> => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
      </I18nProvider>
    )
  })

  const dialog = screen.getByRole('dialog')
  const rows = await within(dialog).findAllByRole('listitem')
  expect(rows).toHaveLength(2)
  expect(rows[0].textContent).toContain('01')
  expect(rows[0].textContent).toContain('Desktop: Hermes tells you when a restart is needed')
  expect(rows[1].textContent).toContain('02')
  expect(rows[1].textContent).toContain('Faster startup on Windows')
  expect(dialog.textContent).not.toContain(en.updates.changeLogFallbackItem)
  expect(within(dialog).getByText(en.updates.availableBodyRelease('v9.9.1'))).toBeTruthy()
  const link = within(dialog).getByRole('link', { name: en.updates.releaseNotes })
  expect(link.getAttribute('href')).toBe('https://github.com/NousResearch/hermes-agent/releases/tag/v9.9.1')
  expect(fetchMock).toHaveBeenCalledTimes(1)
  expect(fetchMock).toHaveBeenCalledWith(
    'https://api.github.com/repos/NousResearch/hermes-agent/releases/tags/v9.9.1',
    expect.anything()
  )
})

it('falls back to the generic update item when fetching App Installer release notes fails', async () => {
  const fetchMock = vi.fn(async () => new Response(JSON.stringify({ message: 'error' }), { status: 500 }))
  vi.stubGlobal('fetch', fetchMock)

  $updateStatus.set({
    channel: 'stable',
    commits: [],
    latestTag: '2026.8429.1051.0',
    mechanism: 'app-installer',
    releaseTag: 'v9.9.2',
    supported: true,
    updateAvailable: true
  })
  $updateOverlayTarget.set('client')
  $updateOverlayOpen.set(true)
  await act(async (): Promise<void> => {
    render(
      <I18nProvider configClient={null} initialLocale="en">
        <UpdatesOverlay />
      </I18nProvider>
    )
  })

  const dialog = screen.getByRole('dialog')
  const rows = await within(dialog).findAllByRole('listitem')
  expect(rows).toHaveLength(1)
  expect(rows[0].textContent).toContain('01')
  expect(rows[0].textContent).toContain(en.updates.changeLogFallbackItem)
  expect(fetchMock).toHaveBeenCalledTimes(1)
})

it('fetches latest release notes for an untagged Microsoft Store update and fails open on HTTP 500', async () => {
  let fakeNow = Date.now() + 11 * 60_000
  vi.spyOn(Date, 'now').mockImplementation(() => fakeNow)

  const body = ['## Highlights', '- **Store-safe release notes** — Loaded from latest.'].join('\n')
  const fetchMock = vi
    .fn<typeof fetch>()
    .mockResolvedValueOnce(new Response(JSON.stringify({ body }), { status: 200 }))
    .mockResolvedValueOnce(new Response(JSON.stringify({ message: 'error' }), { status: 500 }))
  vi.stubGlobal('fetch', fetchMock)

  const openStore = async (): Promise<void> => {
    $updateStatus.set({
      channel: 'stable',
      commits: [],
      mechanism: 'microsoft-store',
      supported: true,
      updateAvailable: true
    })
    $updateOverlayTarget.set('client')
    $updateOverlayOpen.set(true)
    await act(async (): Promise<void> => {
      render(
        <I18nProvider configClient={null} initialLocale="en">
          <UpdatesOverlay />
        </I18nProvider>
      )
    })
  }

  await openStore()
  const dialog = screen.getByRole('dialog')
  const rows = await within(dialog).findAllByRole('listitem')
  expect(rows).toHaveLength(1)
  expect(rows[0].textContent).toContain('Store-safe release notes')
  expect(dialog.textContent).not.toContain(en.updates.changeLogFallbackItem)
  expect(within(dialog).getByText(en.updates.availableBodyAppInstaller)).toBeTruthy()
  const link = within(dialog).getByRole('link', { name: en.updates.releaseNotes })
  expect(link.getAttribute('href')).toBe('https://github.com/NousResearch/hermes-agent/releases/latest')
  expect(fetchMock).toHaveBeenNthCalledWith(
    1,
    'https://api.github.com/repos/NousResearch/hermes-agent/releases/latest',
    expect.anything()
  )

  cleanup()
  $updateOverlayOpen.set(false)
  $updateStatus.set(null)
  fakeNow += 11 * 60_000

  await openStore()
  const retryDialog = screen.getByRole('dialog')
  const retryRows = await within(retryDialog).findAllByRole('listitem')
  expect(retryRows).toHaveLength(1)
  expect(retryRows[0].textContent).toContain('01')
  expect(retryRows[0].textContent).toContain(en.updates.changeLogFallbackItem)
  expect(within(retryDialog).getByText(en.updates.availableBodyAppInstaller)).toBeTruthy()
  expect(fetchMock).toHaveBeenCalledTimes(2)
})

describe('canary update notes', () => {
  const release = 'https://github.com/NousResearch/hermes-agent/releases/tag/'
  let clock = Date.now() + 60 * 60_000

  const canary = (releaseTag: string): DesktopUpdateStatus => ({
    channel: 'canary',
    commits: [],
    mechanism: 'electron-updater',
    releaseTag,
    supported: true,
    updateAvailable: true
  })

  /** GitHub with one merge from after every build, and `reply` for the release lookup. */
  function stubGitHub(reply: (url: string) => Response) {
    // Past the notes' cache, so each test reads its own replies.
    clock += 60 * 60_000
    vi.spyOn(Date, 'now').mockReturnValue(clock)

    const fetchMock = vi.fn(async (url: string | URL | Request) =>
      String(url).includes('/pulls?')
        ? new Response(
            JSON.stringify([
              { title: 'After the build', merged_at: '2026-12-18T05:00:00Z', merge_commit_sha: 'aaaaaaa1' }
            ])
          )
        : reply(String(url))
    )
    vi.stubGlobal('fetch', fetchMock)

    return fetchMock
  }

  async function show(status: DesktopUpdateStatus): Promise<{ link: null | string; rows: (null | string)[] }> {
    cleanup()
    $updateStatus.set(status)
    $updateOverlayTarget.set('client')
    $updateOverlayOpen.set(true)
    await act(async (): Promise<void> => {
      render(
        <I18nProvider configClient={null} initialLocale="en">
          <UpdatesOverlay />
        </I18nProvider>
      )
    })

    return await read()
  }

  async function read(): Promise<{ link: null | string; rows: (null | string)[] }> {
    const dialog = screen.getByRole('dialog')
    const rows = await within(dialog).findAllByRole('listitem')
    const link = within(dialog).queryByRole('link', { name: en.updates.releaseNotes })

    return { link: link?.getAttribute('href') ?? null, rows: rows.map(row => row.textContent) }
  }

  const generic = [`${en.updates.changeLogFallbackItem}01`]
  const tag = 'canary.20261218T030303Z-v1.0.0'

  it.each([
    ['published notes', { body: '## Highlights\n- In the build' }, 200, ['In the build01'], release + tag],
    ['an empty release', { body: '' }, 200, generic, release + tag],
    ['a missing release', { message: 'Not Found' }, 404, generic, null],
    ['a failed lookup', { message: 'error' }, 500, generic, release + tag]
  ])(
    'never pitches a later merge, and links the release unless it is missing: %s',
    async (_case, body, status, rows, link) => {
      stubGitHub(() => new Response(JSON.stringify(body), { status }))

      await expect(show(canary(tag))).resolves.toEqual({ link, rows })
    }
  )

  it('never pitches a later merge for a backend canary whose commits are unknown', async () => {
    stubGitHub(() => new Response('{}', { status: 404 }))

    const status = mapBackendCheck({
      behind: -1,
      can_apply: true,
      channel: 'canary',
      commits: [],
      current_version: '1.0.5',
      install_method: 'git',
      message: null,
      source_version: '1.0.6',
      update_available: true,
      update_command: null
    })

    expect((await show(status)).rows).toEqual(generic)
  })

  it('keeps the link hidden when a missing release is reopened, and shows it for the next one', async () => {
    const next = 'canary.20261219T030303Z-v1.0.0'

    const fetchMock = stubGitHub(url =>
      url.endsWith(tag)
        ? new Response('{}', { status: 404 })
        : new Response(JSON.stringify({ body: '## Highlights\n- Next build' }))
    )

    expect((await show(canary(tag))).link).toBeNull()
    expect((await show(canary(tag))).link).toBeNull()
    expect(fetchMock).toHaveBeenCalledTimes(1)

    await act(async (): Promise<void> => $updateStatus.set(canary(next)))
    await expect(read()).resolves.toEqual({ link: release + next, rows: ['Next build01'] })
  })
})

it('names the configured repository and branch in the redesign pitch', async () => {
  await open('someone/fork@dev-test')
  expect(within(screen.getByRole('dialog')).getByText('someone/fork@dev-test')).toBeTruthy()
})
