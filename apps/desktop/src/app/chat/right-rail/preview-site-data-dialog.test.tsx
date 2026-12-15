// @vitest-environment jsdom
import { cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { HermesConnection } from '@/global'
import { $connection } from '@/store/session'

import { PreviewSiteDataDialog } from './preview-site-data-dialog'

const mocks = vi.hoisted(() => ({ config: {} as Record<string, unknown>, notify: vi.fn() }))

vi.mock('@/app/hooks/use-config-record', () => ({ useHermesConfigRecord: () => ({ data: mocks.config }) }))
vi.mock('@/store/notifications', () => ({ notify: (...args: unknown[]) => mocks.notify(...args) }))

const desktop = window as unknown as { hermesDesktop?: Window['hermesDesktop'] }
const inspect = vi.fn()
const clear = vi.fn()

beforeEach(() => {
  desktop.hermesDesktop = { clearPreviewSiteData: clear, inspectPreviewSiteData: inspect } as unknown as Window['hermesDesktop']
  $connection.set({ mode: 'local' } as HermesConnection)
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  delete desktop.hermesDesktop
  $connection.set(null)
  mocks.config = {}
})

function open(onCleared = vi.fn()) {
  render(<PreviewSiteDataDialog onCleared={onCleared} onClose={vi.fn()} open profile="work" url="https://mail.test/inbox?x=1" />)

  return onCleared
}

describe('PreviewSiteDataDialog', () => {
  it('tells browser cookies, imported sign-ins and vault logins apart, and that a re-import restores the site', async () => {
    mocks.config = { browser: { use_real_profile: true } }
    inspect.mockResolvedValue({ host: 'mail.test', cookies: 3, imported: 2, excluded: false })
    open()

    expect(await screen.findByText(/3 cookies from this site.*2 of them came from your browser sign-in import/)).toBeTruthy()
    expect(screen.getByText(/Credential Vault are not removed/)).toBeTruthy()
    expect(screen.getByText(/next re-import signs this site back in/)).toBeTruthy()
    expect(screen.getByText(/Only work's Browser tab is affected/)).toBeTruthy()
    expect(inspect).toHaveBeenCalledWith({ profile: 'work', url: 'https://mail.test/inbox?x=1' })
  })

  it('clears the site with the keep-out choice and reloads the page', async () => {
    mocks.config = { browser: { use_real_profile: true } }
    inspect.mockResolvedValue({ host: 'mail.test', cookies: 1, imported: 1, excluded: false })
    clear.mockResolvedValue({ host: 'mail.test', cleared: 1, excluded: true })
    const onCleared = open()

    fireEvent.click(await screen.findByRole('checkbox'))
    expect(screen.getByText(/kept out of browser sign-in imports/)).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Clear site data' }))

    await waitFor(() => expect(onCleared).toHaveBeenCalled())
    expect(clear).toHaveBeenCalledWith({ exclude: true, profile: 'work', url: 'https://mail.test/inbox?x=1' })
    expect(mocks.notify).toHaveBeenCalledWith(expect.objectContaining({ title: 'Cleared mail.test' }))
  })

  it('offers no keep-out choice when import is off, and says nothing will sign the site back in', async () => {
    inspect.mockResolvedValue({ host: 'mail.test', cookies: 1, imported: 0, excluded: false })
    open()

    expect(await screen.findByText(/import is off, so nothing signs this site back in/)).toBeTruthy()
    expect(screen.queryByRole('checkbox')).toBeNull()
  })
})
