// @vitest-environment jsdom
import { QueryClient, QueryClientProvider, useQuery } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { ReactNode } from 'react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { BrowserRealProfilePanel } from './browser-real-profile-panel'
import { describeResolved } from './real-profile-pickers'

// Radix Select calls scrollIntoView / pointer-capture APIs jsdom lacks.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const mocks = vi.hoisted(() => ({
  available: true,
  blocker: undefined as 'no_default_browser' | 'no_profile' | undefined,
  cache: vi.fn(),
  claim: vi.fn(),
  release: vi.fn(),
  candidates: vi.fn(),
  loadedConfig: {} as Record<string, unknown>,
  notify: vi.fn(),
  notifyError: vi.fn(),
  save: vi.fn(),
  sync: vi.fn()
}))

vi.mock('@/hermes', () => ({
  getBrowserRealProfile: (profile?: unknown) => mocks.candidates(profile),
  saveHermesConfigRecord: (config: Record<string, unknown>, profile?: unknown) => mocks.save(config, profile)
}))

const pickerCopy = {
  browserLabel: 'Browser',
  browserDescription: 'Which installed browser the agent borrows logins from.',
  profileLabel: 'Browser profile',
  profileDescription: 'Which profile inside that browser.',
  systemDefault: 'System default',
  systemDefaultNamed: (browser: string) => `System default (${browser})`,
  lastUsed: 'Last used',
  lastUsedNamed: (profile: string) => `Last used (${profile})`,
  notInstalled: 'Not installed',
  noProfile: 'Never launched',
  noAccess: 'No access',
  noAccessHelp: (browser: string) => `Cannot read ${browser}`,
  failedLoad: 'Could not list browsers on this machine',
  browsingAs: (target: string) => `Browsing as ${target}`
}

vi.mock('@/i18n', () => ({
  useI18n: () => ({
    t: {
      settings: {
        toolsets: {
          browserRealProfile: {
            label: 'Use My Real Browser Profile',
            description: 'Copies your browser profile into a managed snapshot.',
            enabledTitle: 'Real-profile browsing on',
            enabledMessage: 'New sessions use the snapshot.',
            disabledTitle: 'Real-profile browsing off',
            disabledMessage: 'Snapshot will be deleted.',
            failedSave: 'Could not save the real-profile setting',
            unavailable: 'Not available: no default Chromium where Hermes runs.',
            unavailableNoProfile: 'Not available yet: open that browser once to create its profile.',
            importingSignins: 'Importing sign-ins…',
            picker: pickerCopy
          }
        }
      }
    }
  })
}))

vi.mock('@/store/notifications', () => ({
  notify: (...args: unknown[]) => mocks.notify(...args),
  notifyError: (...args: unknown[]) => mocks.notifyError(...args)
}))

vi.mock('@/lib/preview-signins', () => ({
  claimPreviewSigninsSync: (...args: unknown[]) => {
    mocks.claim(...args)

    return mocks.release
  },
  syncPreviewSignins: (...args: unknown[]) => mocks.sync(...args)
}))

vi.mock('../hooks/use-host-support', () => ({
  useHostScopedQuery: (root: string, profile: unknown, fetch: (scope?: unknown) => Promise<unknown>) =>
    useQuery({ queryFn: () => fetch(profile), queryKey: [root, profile] }),
  useHostSupport: () => ({
    configFile: true,
    realBrowserProfile: mocks.available,
    realBrowserProfileBlocker: mocks.blocker
  })
}))

vi.mock('../hooks/use-config-record', () => ({
  hermesConfigCacheWriter: () => (config: Record<string, unknown>) => mocks.cache(config),
  useHermesConfigRecord: () => ({ data: mocks.loadedConfig })
}))

/** Two browsers, one uninstalled — the shape the picker has to survive. */
function candidatesFixture(overrides: Record<string, unknown> = {}) {
  return {
    supported: true,
    platform: 'Linux',
    detected_default: 'brave',
    detected_unsupported_channel: false,
    resolved_browser: 'brave',
    resolved_profile: 'Profile 1',
    pinned_browser: null,
    pinned_profile: null,
    error: null,
    browsers: [
      {
        key: 'chrome',
        label: 'Google Chrome',
        installed: false,
        has_profile: false,
        is_system_default: false,
        data_dir: '',
        profiles: []
      },
      {
        key: 'brave',
        label: 'Brave',
        installed: true,
        has_profile: true,
        is_system_default: true,
        data_dir: '/home/u/.config/BraveSoftware/Brave-Browser',
        profiles: [
          { directory: 'Profile 1', name: 'Me', last_used: true },
          { directory: 'Profile 2', name: 'Personal', last_used: false }
        ]
      }
    ],
    ...overrides
  }
}

function renderPanel(ui: ReactNode) {
  const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  return render(<QueryClientProvider client={queryClient}>{ui}</QueryClientProvider>)
}

const toggleOn = { browser: { use_real_profile: true } }

describe('BrowserRealProfilePanel', () => {
  beforeEach(() => {
    mocks.loadedConfig = { browser: { allow_private_urls: false }, model: { provider: 'nous' } }
    mocks.save.mockResolvedValue({ ok: true })
    mocks.candidates.mockResolvedValue(candidatesFixture())
    mocks.sync.mockResolvedValue(null)
  })

  afterEach(() => {
    cleanup()
    vi.clearAllMocks()
    mocks.available = true
    mocks.blocker = undefined
  })

  it('is off, with the reason, where Hermes runs with no default Chromium (a cloud agent)', () => {
    mocks.available = false
    mocks.candidates.mockRejectedValue(new Error('older backend'))
    renderPanel(<BrowserRealProfilePanel />)

    expect(screen.getByRole('switch', { name: 'Use My Real Browser Profile' })).toHaveProperty('disabled', true)
    expect(screen.getByText('Not available: no default Chromium where Hermes runs.')).toBeTruthy()
  })

  it('says to open the browser once when it is installed but has no profile yet', () => {
    mocks.available = false
    mocks.candidates.mockRejectedValue(new Error('older backend'))
    mocks.blocker = 'no_profile'
    renderPanel(<BrowserRealProfilePanel />)

    expect(screen.getByRole('switch', { name: 'Use My Real Browser Profile' })).toHaveProperty('disabled', true)
    expect(screen.getByText('Not available yet: open that browser once to create its profile.')).toBeTruthy()
  })

  it('still lets a switch that is already on be turned off there', async () => {
    mocks.available = false
    mocks.loadedConfig = { browser: { use_real_profile: true } }
    renderPanel(<BrowserRealProfilePanel />)
    const toggle = screen.getByRole('switch', { name: 'Use My Real Browser Profile' })

    expect(toggle).toHaveProperty('disabled', false)
    await act(async () => {
      fireEvent.click(toggle)
    })
    expect(mocks.save).toHaveBeenCalledWith({ browser: { use_real_profile: false } }, undefined)
  })

  it('renders off for a config without the key and turns it on', async () => {
    renderPanel(<BrowserRealProfilePanel />)
    const toggle = screen.getByRole('switch', { name: 'Use My Real Browser Profile' })

    expect(toggle).toHaveProperty('ariaChecked', 'false')

    await act(async () => {
      fireEvent.click(toggle)
    })

    // Saves ONLY the toggled key (PUT deep-merges); the cache keeps the whole
    // merged record so sibling browser keys survive without a refetch.
    expect(mocks.save).toHaveBeenCalledWith({ browser: { use_real_profile: true } }, undefined)
    expect(mocks.cache).toHaveBeenCalledWith({
      browser: { allow_private_urls: false, use_real_profile: true },
      model: { provider: 'nous' }
    })
    expect(mocks.notify).toHaveBeenCalled()
  })

  it('turns an enabled toggle off', async () => {
    mocks.loadedConfig = toggleOn
    renderPanel(<BrowserRealProfilePanel />)
    const toggle = screen.getByRole('switch', { name: 'Use My Real Browser Profile' })

    expect(toggle).toHaveProperty('ariaChecked', 'true')

    await act(async () => {
      fireEvent.click(toggle)
    })
    expect(mocks.notify).toHaveBeenCalled()
  })

  it('rolls the optimistic cache write back when the save fails', async () => {
    mocks.save.mockRejectedValue(new Error('boom'))
    renderPanel(<BrowserRealProfilePanel />)

    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Use My Real Browser Profile' }))
    })

    // Last cache write restores the original record.
    expect(mocks.cache).toHaveBeenLastCalledWith(mocks.loadedConfig)
    expect(mocks.notifyError).toHaveBeenCalled()
  })

  it('offers an installed browser when the default one is not Chromium, so the switch can be turned on', async () => {
    mocks.available = false
    mocks.blocker = 'no_default_browser'
    mocks.candidates.mockResolvedValue(
      candidatesFixture({
        detected_default: null,
        resolved_browser: null,
        resolved_profile: null,
        error: 'Your default browser is not a supported Chromium browser. Pick one below.'
      })
    )
    renderPanel(<BrowserRealProfilePanel />)

    expect(await screen.findByText(/Pick one below/)).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Use My Real Browser Profile' })).toHaveProperty('disabled', true)

    fireEvent.click(screen.getByRole('combobox', { name: pickerCopy.browserLabel }))
    mocks.candidates.mockResolvedValue(candidatesFixture({ detected_default: null }))
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: /Brave/ }))
    })

    await waitFor(() =>
      expect(screen.getByRole('switch', { name: 'Use My Real Browser Profile' })).toHaveProperty('disabled', false)
    )
    // Choosing is not consenting: nothing is imported until the switch is on.
    expect(mocks.sync).not.toHaveBeenCalled()
  })

  it('re-imports the in-app sign-ins only after a new choice is saved', async () => {
    mocks.loadedConfig = toggleOn
    renderPanel(<BrowserRealProfilePanel />)

    fireEvent.click(await screen.findByRole('combobox', { name: pickerCopy.profileLabel }))
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: /Personal/ }))
    })

    expect(mocks.sync).toHaveBeenCalledTimes(1)
    expect(mocks.save.mock.invocationCallOrder[0]).toBeLessThan(mocks.sync.mock.invocationCallOrder[0])
  })

  it('shows the browser and profile pickers once enabled', async () => {
    mocks.loadedConfig = toggleOn
    renderPanel(<BrowserRealProfilePanel />)

    expect(await screen.findByText(pickerCopy.browserLabel)).toBeTruthy()
    expect(screen.getByText(pickerCopy.profileLabel)).toBeTruthy()
    // Names the identity a launch would actually use, not "your default browser".
    expect(screen.getByText(pickerCopy.browsingAs('Brave · Me'))).toBeTruthy()
  })

  it('writes real_profile_pin when a profile is chosen', async () => {
    mocks.loadedConfig = toggleOn
    renderPanel(<BrowserRealProfilePanel />)

    await screen.findByText(pickerCopy.profileLabel)

    fireEvent.click(screen.getAllByRole('combobox')[1])
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: /Personal/ }))
    })

    expect(mocks.save).toHaveBeenCalledWith(
      { browser: { real_profile_pin: 'Profile 2' } },
      undefined
    )
  })

  it('clears a stale profile pin when the browser changes', async () => {
    // A pin names a directory inside ONE browser's user-data dir; carrying
    // "Profile 2" from Brave to Chrome would fail closed on the next launch.
    mocks.loadedConfig = { browser: { use_real_profile: true, real_profile_pin: 'Profile 2' } }
    mocks.candidates.mockResolvedValue(
      candidatesFixture({
        browsers: [
          {
            key: 'chrome',
            label: 'Google Chrome',
            installed: true,
            has_profile: true,
            is_system_default: false,
            data_dir: '/home/u/.config/google-chrome',
            profiles: [{ directory: 'Default', name: 'Work', last_used: true }]
          }
        ]
      })
    )
    renderPanel(<BrowserRealProfilePanel />)

    await screen.findByText(pickerCopy.browserLabel)

    fireEvent.click(screen.getAllByRole('combobox')[0])
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: /Google Chrome/ }))
    })

    expect(mocks.save).toHaveBeenCalledWith(
      { browser: { real_profile_browser: 'chrome', real_profile_pin: '' } },
      undefined
    )
  })

  it('writes an empty string (not the sentinel) when reverting to the system default', async () => {
    mocks.loadedConfig = { browser: { use_real_profile: true, real_profile_browser: 'brave' } }
    renderPanel(<BrowserRealProfilePanel />)

    await screen.findByText(pickerCopy.browserLabel)

    fireEvent.click(screen.getAllByRole('combobox')[0])
    await act(async () => {
      fireEvent.click(await screen.findByRole('option', { name: /System default/ }))
    })

    // The config contract is "" = follow the OS default; the UI sentinel must
    // never reach config.yaml, where the resolver would reject it.
    expect(mocks.save).toHaveBeenCalledWith(
      { browser: { real_profile_browser: '', real_profile_pin: '' } },
      undefined
    )
  })

  it('surfaces the backend fail-closed error instead of silently ignoring it', async () => {
    mocks.loadedConfig = { browser: { use_real_profile: true, real_profile_pin: 'Profile 99' } }
    mocks.candidates.mockResolvedValue(
      candidatesFixture({
        pinned_profile: 'Profile 99',
        resolved_profile: null,
        error: "browser.real_profile_pin is set to 'Profile 99' but that profile does not exist."
      })
    )
    renderPanel(<BrowserRealProfilePanel />)

    // Two surfaces on purpose: the trigger keeps showing the pin the config
    // still holds, and the error explains why it isn't being honored.
    const shown = await screen.findAllByText(/Profile 99/)

    expect(shown.length).toBeGreaterThan(1)
    expect(shown.some(node => node.textContent?.includes('does not exist'))).toBe(true)
  })

  it('has no pickers on a machine with no browser to pick', async () => {
    mocks.available = false
    mocks.candidates.mockResolvedValue(
      candidatesFixture({ browsers: [], error: 'no browser', resolved_browser: null, resolved_profile: null })
    )
    renderPanel(<BrowserRealProfilePanel />)

    await waitFor(() => expect(mocks.candidates).toHaveBeenCalled())
    expect(screen.getByText('Not available: no default Chromium where Hermes runs.')).toBeTruthy()
    expect(screen.queryByText(pickerCopy.browserLabel)).toBeNull()
  })

  it('keeps the toggle usable when browser discovery fails', async () => {
    mocks.loadedConfig = toggleOn
    mocks.candidates.mockRejectedValue(new Error('probe failed'))
    renderPanel(<BrowserRealProfilePanel />)

    expect(await screen.findByText(pickerCopy.failedLoad)).toBeTruthy()
    expect(screen.getByRole('switch', { name: 'Use My Real Browser Profile' })).toBeTruthy()
  })

  it('names no identity, and offers no switch-on, from an answer for an earlier choice', async () => {
    mocks.loadedConfig = { browser: { use_real_profile: true, real_profile_pin: 'Profile 2' } }
    const view = renderPanel(<BrowserRealProfilePanel />)
    const toggle = () => screen.getByRole('switch', { name: 'Use My Real Browser Profile' })

    expect(await screen.findByText(pickerCopy.browserLabel)).toBeTruthy()
    expect(screen.queryByText(/Browsing as/)).toBeNull()
    expect(toggle()).toHaveProperty('disabled', false)
    view.unmount()

    mocks.loadedConfig = { browser: { real_profile_pin: 'Profile 2' } }
    renderPanel(<BrowserRealProfilePanel />)
    await screen.findByText(pickerCopy.browserLabel)
    expect(toggle()).toHaveProperty('disabled', true)
  })

  it('stops naming an identity once a newer choice is saved, even when no newer answer arrives', async () => {
    mocks.loadedConfig = toggleOn
    renderPanel(<BrowserRealProfilePanel />)
    expect(await screen.findByText(/Browsing as/)).toBeTruthy()

    mocks.candidates.mockRejectedValue(new Error('offline'))
    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Use My Real Browser Profile' }))
    })
    await waitFor(() => expect(mocks.candidates.mock.calls.length).toBeGreaterThan(1))
    // The saved keys are the same as before; only the answer's age says it may name the wrong profile.
    expect(screen.queryByText(/Browsing as/)).toBeNull()
  })

  it('claims a sign-in sync only when one follows, and releases it before a failed save rolls back', async () => {
    const pick = async () => {
      fireEvent.click(await screen.findByRole('combobox', { name: pickerCopy.profileLabel }))
      await act(async () => {
        fireEvent.click(await screen.findByRole('option', { name: /Personal/ }))
      })
    }

    const view = renderPanel(<BrowserRealProfilePanel />)
    await pick()
    expect(mocks.claim).not.toHaveBeenCalled()
    view.unmount()

    mocks.loadedConfig = toggleOn
    mocks.save.mockRejectedValue(new Error('boom'))
    renderPanel(<BrowserRealProfilePanel />)
    await pick()
    expect(mocks.claim).toHaveBeenCalledTimes(1)
    expect(mocks.release.mock.invocationCallOrder[0]).toBeLessThan(mocks.cache.mock.invocationCallOrder.at(-1)!)
  })

  it('leaves the cache to a page that saves through its own draft', async () => {
    const save = vi.fn().mockResolvedValue(undefined)
    renderPanel(<BrowserRealProfilePanel save={save} />)

    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Use My Real Browser Profile' }))
    })
    expect(save).toHaveBeenCalledWith({ use_real_profile: true })
    expect(mocks.save).not.toHaveBeenCalled()
    expect(mocks.cache).not.toHaveBeenCalled()
  })

  it('says why a browser whose files cannot be read is not offered', async () => {
    const data = candidatesFixture()
    Object.assign(data.browsers[0], { installed: true, access_denied: true })
    mocks.candidates.mockResolvedValue(data)
    renderPanel(<BrowserRealProfilePanel />)

    fireEvent.click(await screen.findByRole('combobox', { name: pickerCopy.browserLabel }))
    expect(await screen.findByRole('option', { name: /Google Chrome — No access/ })).toBeTruthy()
  })

  it('explains a problem in the row that fixes it, without the backend path', async () => {
    const row = (title: string) => screen.getByText(title).closest('[data-slot="settings-row"]')!
    const data = candidatesFixture({ resolved_profile: null, error: "'/home/u/.config/brave' cannot be read" })
    Object.assign(data.browsers.find(b => b.key === data.resolved_browser)!, { access_denied: true, profiles: [] })
    mocks.loadedConfig = toggleOn
    mocks.candidates.mockResolvedValue(data)
    const view = renderPanel(<BrowserRealProfilePanel />)

    await screen.findByText('Cannot read Brave')
    expect(row(pickerCopy.browserLabel).textContent).toContain('Cannot read Brave')
    expect(screen.queryByText(/\/home\/u/)).toBeNull()
    view.unmount()

    mocks.candidates.mockResolvedValue(candidatesFixture({ resolved_profile: null, error: 'bad pin' }))
    renderPanel(<BrowserRealProfilePanel />)
    await screen.findByText('bad pin')
    expect(row(pickerCopy.profileLabel).textContent).toContain('bad pin')
  })

  it('says sign-ins are importing while the controls are held', async () => {
    const slow = Promise.withResolvers<null>()
    mocks.sync.mockReturnValue(slow.promise)
    mocks.loadedConfig = { browser: {} }
    renderPanel(<BrowserRealProfilePanel />)
    await screen.findByText(pickerCopy.browserLabel)

    await act(async () => {
      fireEvent.click(screen.getByRole('switch', { name: 'Use My Real Browser Profile' }))
    })
    expect(screen.getByRole('status').textContent).toBe('Importing sign-ins…')

    await act(async () => slow.resolve(null))
    expect(screen.queryByRole('status')).toBeNull()
  })

  it('looks again, once, when the profile was changed outside Settings', async () => {
    const queryClient = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    const panel = () => (
      <QueryClientProvider client={queryClient}>
        <BrowserRealProfilePanel />
      </QueryClientProvider>
    )

    const toggle = () => screen.getByRole('switch', { name: 'Use My Real Browser Profile' })
    const { rerender } = render(panel())
    await waitFor(() => expect(toggle()).toHaveProperty('disabled', false))
    expect(mocks.candidates).toHaveBeenCalledTimes(1)

    mocks.candidates.mockResolvedValue(candidatesFixture({ pinned_profile: 'Profile 2', resolved_profile: 'Profile 2' }))
    mocks.loadedConfig = { browser: { real_profile_pin: 'Profile 2' } }
    rerender(panel())
    await waitFor(() => expect(mocks.candidates).toHaveBeenCalledTimes(2))
    await waitFor(() => expect(toggle()).toHaveProperty('disabled', false))

    // An answer that keeps disagreeing is asked for once, not in a loop.
    mocks.loadedConfig = { browser: { real_profile_pin: 'Profile 9' } }
    rerender(panel())
    await waitFor(() => expect(mocks.candidates).toHaveBeenCalledTimes(3))
    await act(async () => new Promise(resolve => setTimeout(resolve, 50)))
    expect(mocks.candidates).toHaveBeenCalledTimes(3)
  })

  it('scopes the discovery fetch to the panel profile', async () => {
    // Per-profile identities are the point: the Capabilities scope selector
    // configuring another profile must read THAT profile's resolution.
    mocks.loadedConfig = toggleOn
    renderPanel(<BrowserRealProfilePanel profile="omar" />)

    await waitFor(() => expect(mocks.candidates).toHaveBeenCalledWith('omar'))
  })
})

describe('describeResolved', () => {
  it('prefers display names over directory names', () => {
    expect(describeResolved(candidatesFixture() as never)).toBe('Brave · Me')
  })

  it('is null until both halves of the identity are known', () => {
    expect(describeResolved(undefined)).toBeNull()
    expect(describeResolved(candidatesFixture({ resolved_profile: null }) as never)).toBeNull()
    expect(describeResolved(candidatesFixture({ resolved_browser: null }) as never)).toBeNull()
  })

  it('falls back to raw keys when the browser reports no label', () => {
    const data = candidatesFixture({ resolved_browser: 'edge', resolved_profile: 'Profile 7' })

    expect(describeResolved(data as never)).toBe('edge · Profile 7')
  })
})
