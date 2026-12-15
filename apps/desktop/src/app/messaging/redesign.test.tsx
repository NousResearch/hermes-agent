// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, Route, Routes, useLocation, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $changeEventsAvailable } from '@/store/live-sync'
import { $settingsScopeOverride } from '@/store/settings-scope'
import { $shellChoice } from '@/store/shell-variant'
import type { MessagingCatalogPlatform, MessagingPlatformInfo } from '@/types/hermes'

import { clampMessagingFilter } from './portal-list'

import { MessagingView } from './index'

const getMessagingPlatforms = vi.fn()
const updateMessagingPlatform = vi.fn()
const getPairing = vi.fn()
const approvePairing = vi.fn()
const revokePairing = vi.fn()
const runGatewayRestart = vi.fn()
const watchGatewayRestartOutcome = vi.fn()
const startTelegramOnboarding = vi.fn()
const getTelegramOnboardingStatus = vi.fn()
const applyTelegramOnboarding = vi.fn()
const installMessagingCatalogPlatform = vi.fn()
const getRelayLinks = vi.fn()
const checkDiscordBot = vi.fn()

vi.mock('@/hermes', () => ({
  profileScopeKey: (scope: unknown) => JSON.stringify(scope ?? null),
  checkDiscordBot: (profile?: null | string) => checkDiscordBot(profile),
  approvePairing: (platformId: string, requestId: string, profile?: null | string) =>
    approvePairing(platformId, requestId, profile),
  getMessagingPlatforms: (profile?: null | string) => getMessagingPlatforms(profile),
  getPairing: (profile?: null | string) => getPairing(profile),
  getRelayLinks: (profile?: null | string) => getRelayLinks(profile),
  getRelayLinkState: vi.fn(async () => ({ status: 'waiting' })),
  requestRelayLink: vi.fn(async () => ({})),
  unlinkRelayAccount: vi.fn(async () => ({ ok: true })),
  installMessagingCatalogPlatform: (name: string, profile?: null | string) =>
    installMessagingCatalogPlatform(name, profile),
  getProfiles: vi.fn(async () => ({ profiles: [] })),
  revokePairing: (platformId: string, userId: string, profile?: null | string) =>
    revokePairing(platformId, userId, profile),
  setApiRequestProfile: vi.fn(),
  applyTelegramOnboarding: (pairingId: string, ids: string[], profile?: null | string) =>
    applyTelegramOnboarding(pairingId, ids, profile),
  cancelTelegramOnboarding: vi.fn(async () => ({ ok: true })),
  getTelegramOnboardingStatus: (pairingId: string, profile?: null | string) =>
    getTelegramOnboardingStatus(pairingId, profile),
  startTelegramOnboarding: (botName?: string, profile?: null | string) => startTelegramOnboarding(botName, profile),
  updateMessagingPlatform: (id: string, body: unknown, profile?: null | string) =>
    updateMessagingPlatform(id, body, profile)
}))

vi.mock('qrcode', () => ({ toDataURL: vi.fn(async () => 'data:image/png;base64,QR') }))
vi.mock('@/store/gateway', () => ({
  $gateway: { get: () => null, subscribe: () => () => {} },
  ensureGatewayForAgent: vi.fn(async () => undefined),
  ensureGatewayForProfile: vi.fn(async () => undefined),
  openGatewayForProfile: vi.fn(async () => undefined)
}))
vi.mock('@/lib/query-client', () => ({ invalidateProfileScopedQueries: vi.fn() }))
vi.mock('@/store/starmap', () => ({ reloadOpenStarmapGraph: vi.fn(), resetStarmapGraph: vi.fn() }))
vi.mock('@/lib/external-link', () => ({ openExternalLink: vi.fn(), openLink: vi.fn() }))
vi.mock('@/store/notifications', () => ({ notify: vi.fn(), notifyError: vi.fn() }))
vi.mock('@/store/system-actions', async () => {
  const { atom } = await import('nanostores')

  return {
    $gatewayRestarting: atom(false),
    runGatewayRestart: () => runGatewayRestart(),
    watchGatewayRestartOutcome: () => watchGatewayRestartOutcome()
  }
})

function platform(patch: Partial<MessagingPlatformInfo> = {}): MessagingPlatformInfo {
  return {
    configured: false,
    description: 'A platform.',
    docs_url: '',
    enabled: false,
    env_vars: [],
    gateway_running: true,
    id: 'teams',
    name: 'Microsoft Teams',
    state: 'disabled',
    ...patch
  }
}

const qqbot: MessagingCatalogPlatform = {
  badge: 'official',
  blocked: '',
  blocked_reason: '',
  disclosure: '',
  install_command: 'hermes plugins install qqbot',
  name: 'qqbot',
  summary: 'QQ Bot messaging platform.',
  title: 'qqbot'
}

function Nav() {
  const navigate = useNavigate()
  const location = useLocation()

  return (
    <>
      <button onClick={() => navigate(-1)} type="button">
        History back
      </button>
      <span data-testid="route-search">{`${useLocation().pathname}${useLocation().search}`}</span>
      {location.pathname === '/nowhere' ? <span>Elsewhere</span> : null}
    </>
  )
}

async function renderMessaging(entry = '/connections?tab=messaging') {
  $shellChoice.set(true)
  await act(async () => {
    render(
      <MemoryRouter initialEntries={[entry]}>
        <Nav />
        <Routes>
          <Route element={<MessagingView embedded />} path="/connections" />
        </Routes>
      </MemoryRouter>
    )
  })
}

beforeEach(() => {
  $settingsScopeOverride.set(null)
  updateMessagingPlatform.mockResolvedValue({ ok: true, platform: 'teams' })
  getPairing.mockResolvedValue({ approved: [], pending: [] })
  getRelayLinks.mockResolvedValue({ managed_by: 'connector', platforms: [] })
  runGatewayRestart.mockResolvedValue(true)
  watchGatewayRestartOutcome.mockResolvedValue(true)
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $changeEventsAvailable.set(false)
  vi.clearAllMocks()
})

describe('Messaging redesign list', () => {
  it('renders Set up, Not set up and Available to install, hiding empty sections', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [
        { ...createCatalog('feishu', 'Feishu'), badge: 'verified' as const }
      ],
      platforms: [
        platform({ configured: true, enabled: true, id: 'telegram', name: 'Telegram', state: 'connected' }),
        platform({ id: 'matrix', name: 'Matrix' })
      ]
    })

    await renderMessaging()

    expect(await screen.findByRole('heading', { name: 'Set up' })).toBeTruthy()
    expect(screen.getByRole('heading', { name: 'Not set up' })).toBeTruthy()
    expect(screen.getByRole('heading', { name: 'Available to install' })).toBeTruthy()
    expect(within(rowFor('Telegram')).getByText('Connected')).toBeTruthy()
    expect(within(rowFor('Feishu')).getByText('Verified')).toBeTruthy()

    // A Not set up row is only its name, description and Set up action — no status chip.
    const matrix = rowFor('Matrix')
    expect(within(matrix).getByText('A platform.')).toBeTruthy()
    expect(within(matrix).getByRole('button', { name: 'Set up' })).toBeTruthy()
    expect(within(matrix).queryByRole('button', { name: 'Manage' })).toBeNull()
    expect(within(matrix).queryByText('Needs setup')).toBeNull()
    expect(matrix.querySelector('.msg-chip')).toBeNull()
    expect((matrix.closest('section') as HTMLElement).querySelector('h2')?.textContent).toBe('Not set up')
  })

  it('keeps status chips on Set up rows, including Needs setup for a configured platform missing values', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [
        platform({ configured: true, enabled: true, id: 'telegram', name: 'Telegram', state: 'connected' }),
        platform({ configured: true, enabled: true, id: 'discord', name: 'Discord', state: 'pending_restart' }),
        platform({ configured: true, enabled: true, id: 'slack', name: 'Slack', state: 'startup_failed' }),
        platform({ configured: true, enabled: true, id: 'teams', name: 'Microsoft Teams', state: 'not_configured' }),
        platform({
          configured: false,
          id: 'signal',
          name: 'Signal',
          relay_exclusive: true,
          state: 'disabled'
        }),
        platform({ id: 'matrix', name: 'Matrix' })
      ]
    })

    await renderMessaging()

    expect(await screen.findByRole('heading', { name: 'Set up' })).toBeTruthy()
    expect(within(rowFor('Telegram')).getByText('Connected')).toBeTruthy()
    expect(within(rowFor('Discord')).getByText('Restart needed')).toBeTruthy()
    expect(within(rowFor('Slack')).getByText('Startup failed')).toBeTruthy()
    expect(within(rowFor('Microsoft Teams')).getByText('Needs setup')).toBeTruthy()
    expect(within(rowFor('Signal')).getByText('Team Gateway')).toBeTruthy()

    const teamsSection = rowFor('Microsoft Teams').closest('section') as HTMLElement

    expect(teamsSection.querySelector('h2')?.textContent).toBe('Set up')
    expect(within(rowFor('Matrix')).queryByText('Needs setup')).toBeNull()
  })

  it('keeps the Official and Verified badges on Available to install rows', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [qqbot, { ...createCatalog('feishu', 'Feishu'), badge: 'verified' as const }],
      platforms: [platform({ configured: true, enabled: true, id: 'telegram', name: 'Telegram', state: 'connected' })]
    })

    await renderMessaging()

    expect(await screen.findByRole('heading', { name: 'Available to install' })).toBeTruthy()
    expect(within(rowFor('qqbot')).getByText('Official')).toBeTruthy()
    expect(within(rowFor('Feishu')).getByText('Verified')).toBeTruthy()
  })

  it('hides an empty section entirely', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ configured: true, enabled: true, state: 'connected' })]
    })

    await renderMessaging()

    expect(await screen.findByRole('heading', { name: 'Set up' })).toBeTruthy()
    expect(screen.queryByRole('heading', { name: 'Not set up' })).toBeNull()
    expect(screen.queryByRole('heading', { name: 'Available to install' })).toBeNull()
  })

  it('shows the pairing count as a "1 waiting" chip beside the platform', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ configured: true, enabled: true, state: 'connected' })]
    })
    getPairing.mockResolvedValue({
      approved: [],
      pending: [{ platform: 'teams', request_id: 'req-1', user_id: '7', user_name: 'Bee' }]
    })

    await renderMessaging()

    expect(await screen.findByText('1 waiting')).toBeTruthy()
  })

  it('offers the status filter only with two or more statuses, and filters with counts', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [
        platform({ configured: true, enabled: true, id: 'discord', name: 'Discord', state: 'connected' }),
        platform({ configured: true, enabled: true, id: 'slack', name: 'Slack', state: 'startup_failed' }),
        platform({ configured: true, enabled: false, id: 'teams', name: 'Microsoft Teams' })
      ]
    })

    await renderMessaging()

    const trigger = await screen.findByRole('button', { name: /Filter/ })
    fireEvent.click(trigger)

    const errors = await screen.findByRole('radio', { name: /Errors/ })
    expect(within(errors).getByText('1')).toBeTruthy()
    expect(within(screen.getByRole('radio', { name: /Connected/ })).getByText('1')).toBeTruthy()
    expect(within(screen.getByRole('radio', { name: /Inactive/ })).getByText('1')).toBeTruthy()

    fireEvent.click(errors)

    expect(within(rowFor('Slack')).getByRole('button', { name: 'Manage' })).toBeTruthy()
    expect(screen.queryByText('Discord')).toBeNull()
  })

  it('keeps a live 2-tone filter and clamps a stale one back to All so the list never traps', () => {
    const connected = platform({ configured: true, enabled: true, id: 'discord', name: 'Discord', state: 'connected' })
    const failed = platform({ configured: true, enabled: true, id: 'slack', name: 'Slack', state: 'startup_failed' })

    // Two tones present: the Filter menu is live and keeps Errors.
    expect(clampMessagingFilter('bad', [connected, failed])).toBe('bad')

    // One tone remains: the Filter button hides, so the list must fall back to All (and keep
    // Available to install visible) instead of stranding the user on the removed tone.
    expect(clampMessagingFilter('bad', [failed])).toBe('all')
    expect(clampMessagingFilter('bad', [connected])).toBe('all')
  })

  it('hides the filter when every platform shares one status', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ configured: true, enabled: true, state: 'connected' })]
    })

    await renderMessaging()

    expect(await screen.findByRole('heading', { name: 'Set up' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: /Filter/ })).toBeNull()
  })

  it('labels an unconfigured Team Gateway platform and keeps configured status chips', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [
        platform({
          configured: false,
          enabled: false,
          id: 'telegram',
          name: 'Telegram',
          relay_exclusive: true,
          state: 'disabled'
        }),
        platform({
          configured: true,
          enabled: true,
          gateway_running: false,
          id: 'discord',
          name: 'Discord',
          state: 'gateway_stopped'
        }),
        platform({ configured: true, enabled: true, id: 'slack', name: 'Slack', state: 'disconnected' }),
        platform({ configured: true, enabled: true, id: 'teams', name: 'Microsoft Teams', state: 'starting' }),
        platform({ configured: true, enabled: false, id: 'signal', name: 'Signal', state: 'disabled' })
      ]
    })

    await renderMessaging()

    const relayRow = screen.getByText('Telegram', { selector: '.conn-app-name' }).closest('.msg-app-row') as HTMLElement

    expect(within(relayRow).getByText('Team Gateway')).toBeTruthy()
    expect(within(relayRow).queryByText('Needs setup')).toBeNull()
    expect(within(relayRow).getByRole('button', { name: 'Manage' })).toBeTruthy()
    expect(within(relayRow.closest('section') as HTMLElement).getByRole('heading', { name: 'Set up' })).toBeTruthy()

    const chipTone = (name: string, label: string) => {
      const chip = within(rowFor(name)).getByText(label).closest('.msg-chip')

      expect(chip?.getAttribute('data-tone')).toBeTruthy()
      return chip?.getAttribute('data-tone')
    }

    expect(chipTone('Discord', 'Messaging gateway stopped')).toBe('warn')
    expect(chipTone('Slack', 'Disconnected')).toBe('warn')
    expect(chipTone('Microsoft Teams', 'Starting')).toBe('warn')
    expect(chipTone('Signal', 'Disabled')).toBe('neutral')
  })
})

function rowFor(name: string): HTMLElement {
  return screen.getByText(name, { selector: '.conn-app-name' }).closest('.msg-app-row') as HTMLElement
}

function createCatalog(name: string, title: string): MessagingCatalogPlatform {
  return { ...qqbot, name, title, summary: `${title} messaging platform.` }
}

describe('Messaging redesign platform sheet', () => {
  it('opens the 640px sheet from a row, syncs ?platform=, and Back closes it', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ configured: true, enabled: true, id: 'telegram', name: 'Telegram', state: 'connected' })]
    })

    await renderMessaging()

    fireEvent.click(await screen.findByRole('button', { name: /Manage/ }))

    expect(await screen.findByRole('heading', { name: 'Telegram' })).toBeTruthy()
    expect(screen.getByTestId('route-search').textContent).toBe('/connections?tab=messaging&platform=telegram')

    fireEvent.click(screen.getByText('History back'))

    await waitFor(() => expect(screen.queryByRole('heading', { name: 'Telegram' })).toBeNull())
    expect(screen.getByTestId('route-search').textContent).toBe('/connections?tab=messaging')
  })

  it('reopens the sheet from a refreshed ?platform= URL', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ configured: true, enabled: true, id: 'telegram', name: 'Telegram', state: 'connected' })]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    expect(await screen.findByRole('heading', { name: 'Telegram' })).toBeTruthy()
    expect(screen.getByText('Turn on Telegram')).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Disable Telegram' })).toBeTruthy()
  })

  it('puts the Enable switch first and saves with a reason while there is nothing to save', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ enabled: true, id: 'telegram', name: 'Telegram', state: 'not_configured' })]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    const toggle = await screen.findByRole('switch', { name: 'Disable Telegram' })
    await act(async () => {
      fireEvent.click(toggle)
    })
    await waitFor(() =>
      expect(updateMessagingPlatform).toHaveBeenCalledWith('telegram', { enabled: false }, 'default')
    )

    expect(screen.getByText('No changes to save')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Save changes' }).hasAttribute('disabled')).toBe(true)
  })

  it('says Unsaved changes and enables Save when a credential is edited', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [
        platform({
          env_vars: [
            {
              advanced: false,
              description: 'Bot token',
              is_password: true,
              is_set: false,
              key: 'TEAMS_TOKEN',
              prompt: 'Token',
              redacted_value: null,
              required: true,
              url: null
            }
          ]
        })
      ]
    })

    await renderMessaging('/connections?tab=messaging&platform=teams')

    fireEvent.change(await screen.findByLabelText('Token'), { target: { value: 'secret-1' } })
    expect(screen.getByText('Unsaved changes')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Save changes' }).hasAttribute('disabled')).toBe(false)
  })

  it('shows the restart banner inside the open sheet after a save the gateway could not apply', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [
        platform({ configured: true, enabled: true, id: 'telegram', name: 'Telegram', state: 'connected' })
      ]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    const sheet = await screen.findByRole('dialog', { name: 'Telegram' })

    await act(async () => {
      fireEvent.click(within(sheet).getByRole('switch', { name: 'Disable Telegram' }))
    })

    await waitFor(() =>
      expect(updateMessagingPlatform).toHaveBeenCalledWith('telegram', { enabled: false }, 'default')
    )

    expect(await within(sheet).findByText(/Saved\. Restart/)).toBeTruthy()

    const restart = within(sheet).getByRole('button', { name: 'Restart now' })

    await act(async () => {
      fireEvent.click(restart)
    })

    await waitFor(() => expect(runGatewayRestart).toHaveBeenCalled())
  })

  it('keeps section headings sentence-case', async () => {
    getMessagingPlatforms.mockResolvedValue({ available: [], platforms: [platform()] })

    await renderMessaging('/connections?tab=messaging&platform=teams')

    expect(await screen.findByRole('heading', { name: 'Get your credentials' })).toBeTruthy()
    expect(screen.getByRole('heading', { name: 'Required' })).toBeTruthy()
    expect(screen.queryByText('GET YOUR CREDENTIALS')).toBeNull()
  })

  it('keeps the title, status and × on one row, with no logo in the sheet header', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ configured: true, id: 'telegram', name: 'Telegram', state: 'connected' })]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    const sheet = await screen.findByRole('dialog', { name: 'Telegram' })
    const title = within(sheet).getByRole('heading', { name: 'Telegram' })
    const row = title.closest('.msg-sheet-titlerow') as HTMLElement

    expect(row).toBeTruthy()
    expect(within(row).getByRole('button', { name: 'Close' })).toBeTruthy()
    expect(sheet.querySelector('.msg-sheet-logo')).toBeNull()
  })

  it('puts Quick setup above its card like every other section head', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ id: 'telegram', name: 'Telegram', state: 'not_configured' })]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    const sheet = await screen.findByRole('dialog', { name: 'Telegram' })
    const head = within(sheet).getByRole('heading', { name: /Quick setup/ })
    const section = head.closest('[data-sheet-section="quick-setup"]') as HTMLElement
    const card = section.querySelector('.msg-sheet-card') as HTMLElement

    expect(head.parentElement).toBe(section)
    expect(card).toBeTruthy()
    expect(card.contains(head)).toBe(false)
  })
})

describe('Messaging redesign flows', () => {
  it('runs the Telegram QR pairing and applies from the sheet', async () => {
    startTelegramOnboarding.mockResolvedValue({
      deep_link: 'https://t.me/BotFather?start=abc',
      expires_at: new Date(Date.now() + 600_000).toISOString(),
      pairing_id: 'pair-1',
      qr_payload: 'tg://pair',
      suggested_username: 'hermes_bot'
    })
    getTelegramOnboardingStatus.mockResolvedValue({
      bot_username: 'hermes_bot',
      expires_at: new Date(Date.now() + 600_000).toISOString(),
      owner_user_id: '8792111505',
      status: 'ready'
    })
    applyTelegramOnboarding.mockResolvedValue({ ok: true, platform: 'telegram', restart_started: true })
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ id: 'telegram', name: 'Telegram', state: 'not_configured' })]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: /Create with QR/ }))
    })
    await waitFor(() => expect(startTelegramOnboarding).toHaveBeenCalledWith(undefined, 'default'))

    const save = await screen.findByRole('button', { name: /Save and restart/ }, { timeout: 4000 })

    await act(async () => {
      fireEvent.click(save)
    })

    await waitFor(() =>
      expect(applyTelegramOnboarding).toHaveBeenCalledWith('pair-1', ['8792111505'], 'default')
    )
    await waitFor(() => expect(watchGatewayRestartOutcome).toHaveBeenCalled())
  })

  it('approves a pending request from the sheet', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ id: 'telegram', name: 'Telegram', state: 'connected' })]
    })
    getPairing.mockResolvedValue({
      approved: [],
      pending: [{ platform: 'telegram', request_id: 'req-1', user_id: '7712345', user_name: 'Bee' }]
    })
    approvePairing.mockResolvedValue({ ok: true, user: { user_id: '7712345', user_name: 'Bee' } })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    await act(async () => {
      fireEvent.click(await screen.findByRole('button', { name: 'Approve' }))
    })

    await waitFor(() => expect(approvePairing).toHaveBeenCalledWith('telegram', 'req-1', 'default'))
  })

  it('revokes an approved user only after the destructive confirmation', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform({ id: 'telegram', name: 'Telegram', state: 'connected' })]
    })
    getPairing.mockResolvedValue({
      approved: [{ platform: 'telegram', user_id: '42', user_name: 'Ada' }],
      pending: []
    })
    revokePairing.mockResolvedValue({ ok: true })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    fireEvent.click(await screen.findByRole('button', { name: 'Revoke Ada' }))

    const dialog = await screen.findByRole('dialog', { name: 'Revoke access' })
    expect(revokePairing).not.toHaveBeenCalled()
    fireEvent.click(within(dialog).getByRole('button', { name: 'Revoke' }))

    await waitFor(() => expect(revokePairing).toHaveBeenCalledWith('telegram', '42', 'default'))
  })

  it('shows Team Gateway without a Save footer', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [
        platform({
          configured: true,
          enabled: true,
          id: 'telegram',
          name: 'Telegram',
          relay_exclusive: true,
          relay_fronted: true,
          state: 'connected'
        })
      ]
    })

    await renderMessaging('/connections?tab=messaging&platform=telegram')

    expect(await screen.findByRole('heading', { name: 'Team Gateway' })).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Save changes' })).toBeNull()
  })

  it('opens a catalog row and installs from the sheet footer', async () => {
    $settingsScopeOverride.set(null)
    getMessagingPlatforms.mockResolvedValue({ available: [qqbot], platforms: [platform()] })
    installMessagingCatalogPlatform.mockResolvedValue({ ok: true, platforms: ['qqbot'], plugin_name: 'qqbot' })

    await renderMessaging()

    fireEvent.click(await screen.findByRole('button', { name: 'Install' }))

    expect(await screen.findByRole('heading', { name: 'qqbot' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeTruthy()

    getMessagingPlatforms.mockResolvedValue({
      available: [],
      platforms: [platform(), platform({ id: 'qqbot', name: 'QQ Bot' })]
    })
    fireEvent.click(await screen.findByRole('button', { name: 'Install' }))

    await waitFor(() => expect(installMessagingCatalogPlatform).toHaveBeenCalledWith('qqbot', 'default'))
    expect(await screen.findByRole('heading', { name: 'QQ Bot' })).toBeTruthy()
  })

  it('checks the saved Discord bot from the Discord setup sheet', async () => {
    $settingsScopeOverride.set('discord_test')
    checkDiscordBot.mockResolvedValue({
      app_id: '123',
      bot_name: 'Portal Bot',
      bot_settings_url: 'https://discord.com/developers/applications/123/bot',
      invite_url: 'https://discord.com/oauth2/authorize?client_id=123',
      message_content: true,
      owners: [],
      server_count: 1,
      server_members: true
    })
    getMessagingPlatforms.mockResolvedValue({
      platforms: [
        platform({
          configured: true,
          env_vars: [
            {
              advanced: false,
              description: 'Bot token',
              is_password: true,
              is_set: true,
              key: 'DISCORD_BOT_TOKEN',
              prompt: 'Bot token',
              redacted_value: '••••••',
              required: true,
              url: null
            }
          ],
          id: 'discord',
          name: 'Discord'
        })
      ]
    })

    await renderMessaging('/connections?tab=messaging&platform=discord')

    fireEvent.click(await screen.findByRole('button', { name: 'Check bot' }))
    expect(checkDiscordBot).toHaveBeenCalledWith('discord_test')
    expect(await screen.findByText('Portal Bot')).toBeTruthy()
    expect(screen.getByText('Message Content Intent is on.')).toBeTruthy()
  })

  it('explains a lazily-blocked catalog install and keeps Install out of the footer', async () => {
    getMessagingPlatforms.mockResolvedValue({
      available: [{ ...qqbot, blocked: 'lazy_installs_off', blocked_reason: 'off' }],
      platforms: [platform()]
    })

    await renderMessaging()

    fireEvent.click(await screen.findByRole('button', { name: 'Install' }))

    expect(await screen.findByText(/security\.allow_lazy_installs/)).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Install' })).toBeNull()
    expect(screen.getByRole('button', { name: 'Cancel' })).toBeTruthy()
  })
})

describe('Messaging redesign install dedupe', () => {
  it('never duplicates the catalog row while its install is in flight', async () => {
    getMessagingPlatforms.mockResolvedValue({ available: [qqbot], platforms: [platform()] })
    installMessagingCatalogPlatform.mockImplementation(() => new Promise(() => {}))

    await renderMessaging()

    fireEvent.click(await screen.findByRole('button', { name: 'Install' }))
    expect(await screen.findByRole('heading', { name: 'qqbot' })).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Install' }))
    fireEvent.click(screen.getByRole('button', { name: 'Cancel' }))

    await waitFor(() => expect(screen.queryByRole('heading', { name: 'qqbot' })).toBeNull())
    expect(screen.getAllByRole('button', { name: 'Install' })).toHaveLength(1)
  })
})
