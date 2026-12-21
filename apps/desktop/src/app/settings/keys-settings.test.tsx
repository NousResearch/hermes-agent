import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

import type { KeysView } from './keys-settings'
import { envVar } from './test-utils'

const getEnvVars = vi.fn()
const setEnvVar = vi.fn()
const deleteEnvVar = vi.fn()
const revealEnvVar = vi.fn()
const liveCredentialsChanged = vi.hoisted(() => vi.fn())

stubResizeObserver()

vi.mock('@/hermes', () => ({
  deleteEnvVar: (key: string, profile?: string) => deleteEnvVar(key, profile),
  getEnvVars: (profile?: null | string) => getEnvVars(profile),
  revealEnvVar: (key: string, profile?: string) => revealEnvVar(key, profile),
  setApiRequestProfile: () => undefined,
  setEnvVar: (key: string, value: string, profile?: string) => setEnvVar(key, value, profile)
}))

vi.mock('@/store/confirm', () => ({ confirm: async () => true }))
vi.mock('@/store/voice-live', () => ({ liveCredentialsChanged }))

// Load once at module scope so no test's 15s budget pays the heavy transform
// + import (the first-test timeout flake under CI load).
const { KeysSettings } = await import('./keys-settings')
const { $settingsScopeOverride } = await import('@/store/settings-scope')

beforeEach(() => {
  getEnvVars.mockResolvedValue({})
  Object.defineProperty(Element.prototype, 'scrollIntoView', {
    configurable: true,
    value: vi.fn()
  })
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
})

async function renderKeysSettings(view: KeysView, route = '/settings') {
  await act(async () => {
    render(
      <MemoryRouter initialEntries={[route]}>
        <KeysSettings view={view} />
      </MemoryRouter>
    )
  })
}

function DeepLinkButton({ target }: { target: string }) {
  const navigate = useNavigate()

  return (
    <button onClick={() => navigate(`/settings?tab=keys&key=${target}`)} type="button">
      Open key
    </button>
  )
}

describe('KeysSettings', () => {
  it('fetches env vars for the displayed profile (the concrete key, never null) when unscoped', async () => {
    // #90549 class: getEnvVars(null) targets the primary profile's env store,
    // so a non-default profile's Keys page would read (and edit) the wrong
    // profile. #118432: `undefined` is equally wrong — profileScoped() then
    // drops `?profile=` entirely and the backend falls back to the home it was
    // LAUNCHED under, which need not be the profile this page displays. Send
    // the concrete key the page names.
    await renderKeysSettings('tools')

    await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('default'))
  })

  it('lists tools and excludes settings / channel-managed credentials', async () => {
    getEnvVars.mockResolvedValue({
      BRAVE_SEARCH_API_KEY: envVar('tool', { description: 'Search the web with Brave.' }),
      FIRECRAWL_API_KEY: envVar('tool', { description: 'Crawl and extract websites.' }),
      GATEWAY_PROXY: envVar('setting', { description: 'Gateway reverse proxy.' }),
      TELEGRAM_BOT_TOKEN: envVar('messaging', {
        channel_managed: true,
        description: 'Telegram bot token.'
      })
    })

    await renderKeysSettings('tools')

    expect(screen.getByText('BRAVE SEARCH')).toBeTruthy()
    expect(screen.getByText('FIRECRAWL')).toBeTruthy()
    expect(screen.queryByText('GATEWAY PROXY')).toBeNull()
    expect(screen.queryByText('TELEGRAM BOT')).toBeNull()
    expect(screen.queryByRole('combobox')).toBeNull()
  })

  it('refreshes call readiness after saving or removing the ElevenLabs key', async () => {
    getEnvVars.mockResolvedValue({ ELEVENLABS_API_KEY: envVar('tool') })
    setEnvVar.mockResolvedValue({ ok: true })
    deleteEnvVar.mockResolvedValue({ ok: true })
    await renderKeysSettings('tools', '/settings?tab=keys&key=ELEVENLABS_API_KEY')

    fireEvent.change(await screen.findByPlaceholderText('Paste ELEVENLABS key'), { target: { value: 'fixture-key' } })
    expect(liveCredentialsChanged).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    await waitFor(() => expect(liveCredentialsChanged).toHaveBeenCalledOnce())
    expect(setEnvVar).toHaveBeenCalledWith('ELEVENLABS_API_KEY', 'fixture-key', 'default')
    fireEvent.focus(await screen.findByRole('textbox'))
    fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(liveCredentialsChanged).toHaveBeenCalledTimes(2))
    expect(deleteEnvVar).toHaveBeenCalledWith('ELEVENLABS_API_KEY', 'default')
  })

  it('shows the dedicated Realtime key even when only the speech key is configured', async () => {
    getEnvVars.mockResolvedValue({
      FISH_API_KEY: envVar('tool', { is_set: true }),
      FISH_REALTIME_API_KEY: envVar('tool')
    })
    render(
      <MemoryRouter initialEntries={['/settings?tab=keys']}>
        <KeysSettings view="tools" />
        <DeepLinkButton target="FISH_REALTIME_API_KEY" />
      </MemoryRouter>
    )

    expect(await screen.findByText('FISH')).toBeTruthy()
    expect(screen.getByText('Fish Audio Realtime')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open key' }))
    await waitFor(() => expect(screen.getByText('Fish Audio Realtime').closest('.setting-field-highlight')).toBeTruthy())
  })

  it('removing the plugin key does not invalidate Realtime credentials', async () => {
    getEnvVars.mockResolvedValue({ FISH_API_KEY: envVar('tool', { is_set: true }) })
    deleteEnvVar.mockResolvedValue({ ok: true })
    await renderKeysSettings('tools', '/settings?tab=keys&key=FISH_API_KEY')
    fireEvent.focus(await screen.findByRole('textbox'))
    fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))
    await waitFor(() => expect(deleteEnvVar).toHaveBeenCalledWith('FISH_API_KEY', 'default'))
    expect(liveCredentialsChanged).not.toHaveBeenCalled()
  })

  it('lists settings rows and excludes tools / channel-managed credentials', async () => {
    getEnvVars.mockResolvedValue({
      API_SERVER_TOKEN: envVar('setting', { description: 'Protect the local API server.' }),
      GATEWAY_PROXY: envVar('messaging', { description: 'Gateway reverse proxy address.' }),
      TELEGRAM_BOT_TOKEN: envVar('messaging', {
        channel_managed: true,
        description: 'Telegram bot token.'
      }),
      BRAVE_SEARCH_API_KEY: envVar('tool', { description: 'Search the web with Brave.' })
    })

    await renderKeysSettings('settings')

    expect(screen.getByText('API SERVER')).toBeTruthy()
    expect(screen.getByText('GATEWAY PROXY')).toBeTruthy()
    expect(screen.queryByText('TELEGRAM BOT')).toBeNull()
    expect(screen.queryByText('BRAVE SEARCH')).toBeNull()
  })

  it('expands and highlights a deep-linked credential card', async () => {
    getEnvVars.mockResolvedValue({
      BRAVE_SEARCH_API_KEY: envVar('tool', { description: 'Search the web with Brave.' }),
      FIRECRAWL_API_KEY: envVar('tool', { description: 'Crawl and extract websites.' })
    })

    render(
      <MemoryRouter initialEntries={['/settings?tab=keys']}>
        <KeysSettings view="tools" />
        <DeepLinkButton target="FIRECRAWL_API_KEY" />
      </MemoryRouter>
    )

    expect(await screen.findByText('BRAVE SEARCH')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Open key' }))

    await waitFor(() => {
      const target = globalThis.document.getElementById('credential-key-FIRECRAWL_API_KEY')
      expect(target?.classList).toContain('setting-field-highlight')
    })
    expect(screen.getByText('Crawl and extract websites.')).toBeTruthy()
  })

  it('drops an unsaved credential edit when the settings target switches profile', async () => {
    // Regression: `vars` is re-fetched when the shared "Applies to" target
    // changes, but the in-flight edit map was not reset with it. A value typed
    // while targeting profile-b survived the switch to profile-c, where the
    // still-live Save would persist it into the WRONG profile.
    $settingsScopeOverride.set('profile-b')
    getEnvVars.mockResolvedValue({
      WIDGET_API_KEY: envVar('tool', { description: 'Widget key.', is_set: true, redacted_value: '••••••' })
    })

    try {
      const { container } = render(
        <MemoryRouter initialEntries={['/settings']}>
          <KeysSettings view="tools" />
        </MemoryRouter>
      )

      expect(await screen.findByText('WIDGET')).toBeTruthy()
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-b'))

      // Open the field and type a value without saving it.
      fireEvent.focus(container.querySelector('input[readonly]') as HTMLInputElement)
      fireEvent.change(container.querySelector('input[type="password"]') as HTMLInputElement, {
        target: { value: 'typed-secret' }
      })

      expect(screen.getByDisplayValue('typed-secret')).toBeTruthy()

      // Re-target Settings at another profile. This is where the leak
      // manifested: the draft stayed live, so the (still-rendered) Save would
      // dispatch it through setEnvVar against the NEW target.
      await act(async () => {
        $settingsScopeOverride.set('profile-c')
      })
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-c'))

      // The draft belonged to the previous target: it is gone, and so is the
      // Save control that would have dispatched it — no path is left that can
      // write the stale value into the profile now being targeted.
      expect(screen.queryByDisplayValue('typed-secret')).toBeNull()
      expect(screen.queryByRole('button', { name: 'Save' })).toBeNull()
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
    }
  })

  it('lists custom rows and excludes every catalog category', async () => {
    getEnvVars.mockResolvedValue({
      MY_SERVICE_API_KEY: envVar('custom', { is_set: true, redacted_value: 'abc•••' }),
      MY_SERVICE_TOKEN: envVar('custom', { is_set: true, redacted_value: 'def•••' }),
      _TOKEN: envVar('custom', { is_set: true, redacted_value: 'ghi•••' }),
      BRAVE_SEARCH_API_KEY: envVar('tool'),
      API_SERVER_TOKEN: envVar('setting'),
      GATEWAY_PROXY: envVar('messaging')
    })

    await renderKeysSettings('custom')

    // A custom key's env var name is its only identity: no suffix stripping that merges
    // MY_SERVICE_API_KEY with MY_SERVICE_TOKEN or blanks `_TOKEN`.
    expect(screen.getByText('MY_SERVICE_API_KEY')).toBeTruthy()
    expect(screen.getByText('MY_SERVICE_TOKEN')).toBeTruthy()
    expect(screen.getByText('_TOKEN')).toBeTruthy()
    expect(screen.queryByText('BRAVE SEARCH')).toBeNull()
    expect(screen.queryByText('API SERVER')).toBeNull()
    expect(screen.queryByText('GATEWAY PROXY')).toBeNull()
  })

  it('refuses an invalid or already-present custom key name and says why', async () => {
    getEnvVars.mockResolvedValue({ WEATHER_API_KEY: envVar('tool', { is_set: true }) })
    await renderKeysSettings('custom')

    const input = screen.getByLabelText('Variable name')
    const add = screen.getByRole('button', { name: 'Add' })

    expect(add.hasAttribute('disabled')).toBe(true)

    fireEvent.change(input, { target: { value: '2bad name!' } })
    expect(screen.getByText(/start with a letter or underscore/)).toBeTruthy()
    expect(add.hasAttribute('disabled')).toBe(true)
    expect(input.getAttribute('aria-invalid')).toBe('true')

    // A spelling that differs only in case is refused: Windows folds env names to one variable.
    fireEvent.change(input, { target: { value: 'weather_api_key' } })
    expect(screen.getByText('A variable with this name already exists.')).toBeTruthy()
    expect(add.hasAttribute('disabled')).toBe(true)
  })

  it('adds a custom key for the selected profile through the env endpoint, then lists it as set', async () => {
    // The issue's contract: a name typed into the Custom form plus a value is
    // written via PUT /api/env scoped to the "Applies to" profile, and the row
    // then shows as a stored key with reveal / replace / remove controls.
    $settingsScopeOverride.set('profile-b')
    setEnvVar.mockResolvedValue({ ok: true })
    revealEnvVar.mockResolvedValue({ key: 'serviceToken', value: 'secret-value' })
    deleteEnvVar.mockResolvedValue({ ok: true })

    try {
      await renderKeysSettings('custom')
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-b'))

      fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: ' serviceToken ' } })
      fireEvent.click(screen.getByRole('button', { name: 'Add' }))

      // Spelled as typed, never upper-cased: env names are case-sensitive on POSIX.
      expect(await screen.findByText('serviceToken')).toBeTruthy()
      expect((screen.getByLabelText('Variable name') as HTMLInputElement).value).toBe('')
      // Nothing to expand on a custom row, so adding it leaves no open (undismissable) card state.
      expect(screen.getByText('serviceToken').closest('[data-setting]')?.hasAttribute('data-expanded')).toBe(false)

      // Adding a name alone writes nothing: the value is the save.
      expect(setEnvVar).not.toHaveBeenCalled()

      const editor = (await screen.findByPlaceholderText('Paste serviceToken key')) as HTMLInputElement

      expect(editor.type).toBe('password')
      fireEvent.change(editor, { target: { value: 'secret-value' } })
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      })

      expect(setEnvVar).toHaveBeenCalledWith('serviceToken', 'secret-value', 'profile-b')
      expect(liveCredentialsChanged).not.toHaveBeenCalled()

      // Stored now: masked, revealable for the same profile, and removable.
      await act(async () => {
        fireEvent.click(await screen.findByRole('button', { name: 'Reveal value' }))
      })
      expect(revealEnvVar).toHaveBeenCalledWith('serviceToken', 'profile-b')
      expect(screen.getByDisplayValue('secret-value')).toBeTruthy()

      // A revealed value stays selectable: focusing it does not swap in the editor.
      const stored = screen.getByDisplayValue('secret-value')

      fireEvent.focus(stored)
      expect(screen.getByDisplayValue('secret-value')).toBe(stored)

      fireEvent.click(screen.getByRole('button', { name: 'Hide value' }))
      expect(screen.queryByDisplayValue('secret-value')).toBeNull()
      fireEvent.focus(stored)
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
      })
      expect(deleteEnvVar).toHaveBeenCalledWith('serviceToken', 'profile-b')
      await waitFor(() => expect(screen.queryByText('serviceToken')).toBeNull())
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
    }
  })

  it('keeps a stored custom key with an empty value listed and its name taken', async () => {
    // GET /api/env reports `NAME=` as is_set: false, but the key is on disk: it is no draft.
    getEnvVars.mockResolvedValue({ EMPTY_TOKEN: envVar('custom', { is_set: false }) })
    await renderKeysSettings('custom')

    expect(screen.getByText('EMPTY_TOKEN')).toBeTruthy()

    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'empty_token' } })
    expect(screen.getByText('A variable with this name already exists.')).toBeTruthy()
  })

  it('offers Remove for a stored custom key with an empty value, never for an unsaved draft', async () => {
    deleteEnvVar.mockResolvedValue({ ok: true })
    getEnvVars.mockResolvedValue({ EMPTY_TOKEN: envVar('custom', { is_set: false }) })
    await renderKeysSettings('custom')

    // An unsaved draft is not on disk: there is nothing to remove, Esc discards it.
    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'draft_key' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))
    fireEvent.focus(await screen.findByPlaceholderText('Paste draft_key key'))
    expect(screen.queryByRole('button', { name: 'Remove' })).toBeNull()
    fireEvent.keyDown(screen.getByPlaceholderText('Paste draft_key key'), { key: 'Escape' })

    fireEvent.focus(screen.getByPlaceholderText('Paste EMPTY_TOKEN key'))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Remove' }))
    })
    expect(deleteEnvVar).toHaveBeenCalledWith('EMPTY_TOKEN', 'default')
    await waitFor(() => expect(screen.queryByText('EMPTY_TOKEN')).toBeNull())
  })

  it('drops an abandoned custom-key draft on Esc so the name can be added again', async () => {
    await renderKeysSettings('custom')

    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'typo_key' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))

    const editor = await screen.findByPlaceholderText('Paste typo_key key')

    fireEvent.keyDown(editor, { key: 'Escape' })

    await waitFor(() => expect(screen.queryByText('typo_key')).toBeNull())

    // Nothing was written, and the name is free again rather than blocked as "already exists".
    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'typo_key' } })
    expect(screen.queryByText('A variable with this name already exists.')).toBeNull()
    expect(screen.getByRole('button', { name: 'Add' }).hasAttribute('disabled')).toBe(false)
    expect(setEnvVar).not.toHaveBeenCalled()
  })

  it("ignores a reveal reply that lands after Applies to moved to another profile", async () => {
    // Both profiles hold the same name: the old profile's secret must not paint onto the new card.
    let answer: (value: { key: string; value: string }) => void = () => undefined

    revealEnvVar.mockImplementation(() => new Promise(resolve => (answer = resolve)))
    getEnvVars.mockResolvedValue({ SHARED_TOKEN: envVar('custom', { is_set: true, redacted_value: 'abc•••' }) })
    $settingsScopeOverride.set('profile-b')

    try {
      await renderKeysSettings('custom')
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-b'))
      fireEvent.click(await screen.findByRole('button', { name: 'Reveal value' }))
      expect(revealEnvVar).toHaveBeenCalledWith('SHARED_TOKEN', 'profile-b')

      await act(async () => {
        $settingsScopeOverride.set('profile-c')
      })
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-c'))
      await screen.findByRole('button', { name: 'Reveal value' })

      await act(async () => {
        answer({ key: 'SHARED_TOKEN', value: 'profile-b-secret' })
      })

      expect(screen.queryByDisplayValue('profile-b-secret')).toBeNull()
      expect(screen.getByRole('button', { name: 'Reveal value' })).toBeTruthy()
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
    }
  })
  it('a reveal or save that resolves after a newer write or a profile switch changes nothing', async () => {
    // Same profile: the reveal reply lands after a new value was saved, and must not repaint the old one.
    let answerReveal: (value: { key: string; value: string }) => void = () => undefined
    let answerSave: (value: { ok: boolean }) => void = () => undefined

    revealEnvVar.mockImplementation(() => new Promise(resolve => (answerReveal = resolve)))
    setEnvVar.mockResolvedValue({ ok: true })
    getEnvVars.mockResolvedValue({ SHARED_TOKEN: envVar('custom', { is_set: true, redacted_value: 'abc•••' }) })
    $settingsScopeOverride.set('profile-b')

    try {
      await renderKeysSettings('custom')
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-b'))
      fireEvent.click(await screen.findByRole('button', { name: 'Reveal value' }))
      fireEvent.focus(screen.getByDisplayValue('abc•••'))
      fireEvent.change(await screen.findByPlaceholderText('Paste SHARED_TOKEN key'), { target: { value: 'new-secret' } })
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      })
      expect(setEnvVar).toHaveBeenCalledWith('SHARED_TOKEN', 'new-secret', 'profile-b')
      await act(async () => {
        answerReveal({ key: 'SHARED_TOKEN', value: 'old-secret' })
      })
      expect(screen.queryByDisplayValue('old-secret')).toBeNull()

      // Across profiles: a save for profile-b that lands after the switch leaves profile-c's row alone.
      getEnvVars.mockResolvedValue({ SHARED_TOKEN: envVar('custom', { is_set: false }) })
      await act(async () => {
        $settingsScopeOverride.set('profile-c')
      })
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-c'))
      setEnvVar.mockImplementation(() => new Promise(resolve => (answerSave = resolve)))
      fireEvent.change(await screen.findByPlaceholderText('Paste SHARED_TOKEN key'), { target: { value: 'v1' } })
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      expect(setEnvVar).toHaveBeenCalledWith('SHARED_TOKEN', 'v1', 'profile-c')
      getEnvVars.mockResolvedValue({ SHARED_TOKEN: envVar('custom', { is_set: false }) })
      await act(async () => {
        $settingsScopeOverride.set('profile-b')
      })
      await waitFor(() => expect(getEnvVars).toHaveBeenLastCalledWith('profile-b'))
      await screen.findByPlaceholderText('Paste SHARED_TOKEN key')
      await act(async () => {
        answerSave({ ok: true })
      })
      // Still the unset row profile-b reported, not a stored key painted from profile-c's write.
      expect(screen.queryByRole('button', { name: 'Reveal value' })).toBeNull()
      expect(screen.getByPlaceholderText('Paste SHARED_TOKEN key')).toBeTruthy()
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
    }
  })
})
