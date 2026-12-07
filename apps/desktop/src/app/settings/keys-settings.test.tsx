import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { stubResizeObserver } from '@/test/jsdom'

import type { KeysView } from './keys-settings'
import { envVar } from './test-utils'

const getEnvVars = vi.fn()
const setEnvVar = vi.fn()
const deleteEnvVar = vi.fn()

stubResizeObserver()

vi.mock('@/hermes', () => ({
  deleteEnvVar: (key: string, profile?: string) => deleteEnvVar(key, profile),
  getEnvVars: (profile?: null | string) => getEnvVars(profile),
  revealEnvVar: vi.fn(),
  setApiRequestProfile: () => undefined,
  setEnvVar: (key: string, value: string, profile?: string) => setEnvVar(key, value, profile)
}))

vi.mock('@/store/confirm', () => ({ confirm: vi.fn().mockResolvedValue(true) }))

// Load once at module scope so no test's 15s budget pays the heavy transform
// + import (the first-test timeout flake under CI load).
const { KeysSettings } = await import('./keys-settings')
const { $settingsScopeOverride } = await import('@/store/settings-scope')
const { queryClient } = await import('@/lib/query-client')

// The ⌘K settings palette caches the env catalog under this key (see
// useSettingsSearchCatalog). Spelled out here on purpose: the test pins the
// exact key the palette reads, so a drifted constant can't pass vacuously.
const SEARCH_ENV_KEY = ['desktop-settings-search-env-vars']

function warmSearchEnvCache() {
  queryClient.setQueryData(SEARCH_ENV_KEY, {})
  expect(queryClient.getQueryState(SEARCH_ENV_KEY)?.isInvalidated).toBe(false)
}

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
  queryClient.removeQueries({ queryKey: SEARCH_ENV_KEY })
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

  it('lists custom rows and excludes every catalog category', async () => {
    getEnvVars.mockResolvedValue({
      MY_SERVICE_API_KEY: envVar('custom'),
      BRAVE_SEARCH_API_KEY: envVar('tool'),
      API_SERVER_TOKEN: envVar('setting'),
      GATEWAY_PROXY: envVar('messaging')
    })

    await renderKeysSettings('custom')

    expect(screen.getByText('MY_SERVICE_API_KEY')).toBeTruthy()
    expect(screen.queryByText('BRAVE SEARCH')).toBeNull()
    expect(screen.queryByText('API SERVER')).toBeNull()
    expect(screen.queryByText('GATEWAY PROXY')).toBeNull()
  })

  it('labels custom rows with their exact variable name', async () => {
    // A custom key is a name the user typed, not a catalog entry with a
    // friendly label: stripping the _KEY/_TOKEN suffix made MY_SERVICE_KEY and
    // MY_SERVICE_TOKEN render as two identical "MY SERVICE" rows.
    getEnvVars.mockResolvedValue({
      MY_SERVICE_KEY: envVar('custom', { is_set: true, redacted_value: 'abcd...wxyz' }),
      MY_SERVICE_TOKEN: envVar('custom', { is_set: true, redacted_value: 'efgh...stuv' })
    })

    await renderKeysSettings('custom')

    expect(screen.getByText('MY_SERVICE_KEY')).toBeTruthy()
    expect(screen.getByText('MY_SERVICE_TOKEN')).toBeTruthy()
    expect(screen.queryByText('MY SERVICE')).toBeNull()
  })

  it('rejects an invalid custom key name and keeps Add disabled', async () => {
    await renderKeysSettings('custom')

    // The label names the field and IS the accessible name — the action text
    // ("Add a custom key") sits in the caption above, so visible text and
    // accessible name agree instead of an aria-label overriding the label
    // (WCAG 2.5.3 Label in Name).
    const input = screen.getByLabelText('Variable name')
    const add = screen.getByRole('button', { name: 'Add' })

    expect(add.hasAttribute('disabled')).toBe(true)
    expect(screen.queryByText(/start with a letter or underscore/)).toBeNull()

    fireEvent.change(input, { target: { value: '2bad name!' } })

    expect(screen.getByText(/start with a letter or underscore/)).toBeTruthy()
    expect(add.hasAttribute('disabled')).toBe(true)
    // The reason is wired to the control, not merely painted beside it.
    expect(input.getAttribute('aria-invalid')).toBe('true')
    expect(input.getAttribute('aria-describedby')).toBe('settings-custom-key-feedback')
  })

  it('explains why Add is disabled when the variable name already exists', async () => {
    getEnvVars.mockResolvedValue({ WEATHER_API_KEY: envVar('custom', { is_set: true }) })
    await renderKeysSettings('custom')

    const input = screen.getByLabelText('Variable name')
    const add = screen.getByRole('button', { name: 'Add' })

    fireEvent.change(input, { target: { value: 'weather_api_key' } })

    expect(add.hasAttribute('disabled')).toBe(true)
    expect(screen.getByText('A variable with this name already exists.')).toBeTruthy()
    expect(input.getAttribute('aria-invalid')).toBe('true')
    expect(input.getAttribute('aria-describedby')).toBe('settings-custom-key-feedback')
  })

  it('adds a valid custom key: normalises case, registers the row, and opens it for editing', async () => {
    await renderKeysSettings('custom')

    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'my_service' } })

    const add = screen.getByRole('button', { name: 'Add' })

    expect(add.hasAttribute('disabled')).toBe(false)

    fireEvent.click(add)

    // The new row appears in the list, and the row's value editor is OPEN for
    // the new key: the editable (not read-only) paste-value input is mounted
    // and focused. Asserting on the row wrapper id would prove nothing — it
    // renders whether or not the editor is open.
    expect(await screen.findByText('MY_SERVICE')).toBeTruthy()

    const editor = (await screen.findByPlaceholderText('Paste MY_SERVICE key')) as HTMLInputElement

    expect(editor.readOnly).toBe(false)
    expect(globalThis.document.activeElement).toBe(editor)
    // The form resets.
    expect((screen.getByLabelText('Variable name') as HTMLInputElement).value).toBe('')
    // The pending row is local-only until a value is saved through the normal
    // credential save path — nothing hits the wire just for adding a name.
    expect(getEnvVars).toHaveBeenCalledTimes(1)
  })

  it('persists a new custom key through setEnvVar on save', async () => {
    setEnvVar.mockResolvedValue({ ok: true })
    await renderKeysSettings('custom')

    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'my_service' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))

    // Type the value into the freshly-opened editor and save it.
    const editor = (await screen.findByPlaceholderText('Paste MY_SERVICE key')) as HTMLInputElement

    fireEvent.change(editor, { target: { value: 'secret-value' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    // The central claim: the value reaches the real setEnvVar seam with the
    // resolved settings request-scope profile (the active one, here 'default').
    await waitFor(() => expect(setEnvVar).toHaveBeenCalledWith('MY_SERVICE', 'secret-value', 'default'))
  })

  it('ignores the IME commit Enter (keyCode 229, isComposing false) in the custom key name field', async () => {
    // Chromium/Electron can deliver the Enter that commits an IME candidate
    // after compositionend — isComposing is already false, only the legacy
    // keyCode 229 marks it. That keystroke must not add the key.
    await renderKeysSettings('custom')

    const input = screen.getByLabelText('Variable name')

    fireEvent.change(input, { target: { value: 'my_service' } })
    fireEvent.keyDown(input, { isComposing: false, key: 'Enter', keyCode: 229 })

    expect(screen.queryByText('MY_SERVICE')).toBeNull()
    expect((input as HTMLInputElement).value).toBe('my_service')

    // A real Enter still adds it.
    fireEvent.keyDown(input, { key: 'Enter', keyCode: 13 })
    expect(await screen.findByText('MY_SERVICE')).toBeTruthy()
  })

  it('invalidates the warm ⌘K settings search env cache when a custom key is saved', async () => {
    setEnvVar.mockResolvedValue({ ok: true })
    await renderKeysSettings('custom')
    warmSearchEnvCache()

    fireEvent.change(screen.getByLabelText('Variable name'), { target: { value: 'my_service' } })
    fireEvent.click(screen.getByRole('button', { name: 'Add' }))
    fireEvent.change(await screen.findByPlaceholderText('Paste MY_SERVICE key'), { target: { value: 'secret-value' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(setEnvVar).toHaveBeenCalledWith('MY_SERVICE', 'secret-value', 'default'))
    await waitFor(() => expect(queryClient.getQueryState(SEARCH_ENV_KEY)?.isInvalidated).toBe(true))
  })

  it('invalidates the warm ⌘K settings search env cache when a custom key is removed', async () => {
    deleteEnvVar.mockResolvedValue({ ok: true })
    getEnvVars.mockResolvedValue({
      MY_SERVICE_TOKEN: envVar('custom', { is_password: true, is_set: true, redacted_value: 'abcd...wxyz' })
    })

    const { container } = render(
      <MemoryRouter initialEntries={['/settings']}>
        <KeysSettings view="custom" />
      </MemoryRouter>
    )

    expect(await screen.findByText('MY_SERVICE_TOKEN')).toBeTruthy()
    warmSearchEnvCache()

    fireEvent.focus(container.querySelector('input[readonly]') as HTMLInputElement)
    fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))

    await waitFor(() => expect(deleteEnvVar).toHaveBeenCalledWith('MY_SERVICE_TOKEN', 'default'))
    await waitFor(() => expect(queryClient.getQueryState(SEARCH_ENV_KEY)?.isInvalidated).toBe(true))
  })

  it('offers Tools, Settings and Custom as sub-view tabs on the standalone redesign page', async () => {
    // The redesign hides the classic sidebar subnav, so these tabs are the
    // only on-page way to reach Tools & Keys › Custom there.
    const { $shellChoice } = await import('@/store/shell-variant')
    $shellChoice.set(true)
    const onViewChange = vi.fn()

    try {
      await act(async () => {
        render(
          <MemoryRouter initialEntries={['/settings?tab=keys']}>
            <KeysSettings onViewChange={onViewChange} showViewSwitcher view="tools" />
          </MemoryRouter>
        )
      })

      expect(screen.getAllByRole('tab').map(tab => tab.textContent)).toEqual(['Tools', 'Settings', 'Custom'])
      fireEvent.click(screen.getByRole('tab', { name: 'Custom' }))
      expect(onViewChange).toHaveBeenCalledWith('custom')
    } finally {
      $shellChoice.set(null)
    }
  })

  it('keeps the sub-view tabs off when the page does not ask for them (Agent Settings › Tools)', async () => {
    const { $shellChoice } = await import('@/store/shell-variant')
    $shellChoice.set(true)

    try {
      await renderKeysSettings('tools')
      expect(screen.queryAllByRole('tab')).toHaveLength(0)
    } finally {
      $shellChoice.set(null)
    }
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

  it('replaces and removes a set custom key in the selected "Applies to" profile', async () => {
    // Custom rows ride the same credential lifecycle as known keys, so the
    // shared settings scope must reach both the write and the delete — a
    // custom key edited for profile-b must never land in the active profile.
    $settingsScopeOverride.set('profile-b')
    setEnvVar.mockResolvedValue({ ok: true })
    deleteEnvVar.mockResolvedValue({ ok: true })
    getEnvVars.mockResolvedValue({
      MY_SERVICE_TOKEN: envVar('custom', { is_password: true, is_set: true, redacted_value: 'abcd...wxyz' })
    })

    try {
      const { container } = render(
        <MemoryRouter initialEntries={['/settings']}>
          <KeysSettings view="custom" />
        </MemoryRouter>
      )

      expect(await screen.findByText('MY_SERVICE_TOKEN')).toBeTruthy()
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-b'))

      // Set: shown masked and read-only until the user chooses to replace it.
      const masked = container.querySelector('input[readonly]') as HTMLInputElement

      expect(masked).toBeTruthy()
      expect(masked.value).not.toContain('secret')

      // Replace.
      fireEvent.focus(masked)
      fireEvent.change(container.querySelector('input[type="password"]') as HTMLInputElement, {
        target: { value: 'rotated-secret' }
      })
      fireEvent.click(screen.getByRole('button', { name: 'Save' }))
      await waitFor(() => expect(setEnvVar).toHaveBeenCalledWith('MY_SERVICE_TOKEN', 'rotated-secret', 'profile-b'))

      // Remove.
      fireEvent.focus(container.querySelector('input[readonly]') as HTMLInputElement)
      fireEvent.click(await screen.findByRole('button', { name: 'Remove' }))
      await waitFor(() => expect(deleteEnvVar).toHaveBeenCalledWith('MY_SERVICE_TOKEN', 'profile-b'))
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
    }
  })

  it('drops a pending custom key when the settings target switches profile', async () => {
    // A name added (but not yet saved) for profile-b is a draft of profile-b.
    // After re-targeting it must not linger as a row whose Save writes into
    // profile-c, and the add form must accept the same name again there.
    $settingsScopeOverride.set('profile-b')

    try {
      render(
        <MemoryRouter initialEntries={['/settings']}>
          <KeysSettings view="custom" />
        </MemoryRouter>
      )

      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-b'))
      fireEvent.change(await screen.findByLabelText('Variable name'), { target: { value: 'pending_key' } })
      fireEvent.click(screen.getByRole('button', { name: 'Add' }))
      expect(await screen.findByText('PENDING_KEY')).toBeTruthy()

      await act(async () => {
        $settingsScopeOverride.set('profile-c')
      })
      await waitFor(() => expect(getEnvVars).toHaveBeenCalledWith('profile-c'))

      await waitFor(() => expect(screen.queryByText('PENDING_KEY')).toBeNull())
      fireEvent.change(await screen.findByLabelText('Variable name'), { target: { value: 'pending_key' } })
      expect(screen.getByRole('button', { name: 'Add' }).hasAttribute('disabled')).toBe(false)
      expect(setEnvVar).not.toHaveBeenCalled()
    } finally {
      cleanup()
      $settingsScopeOverride.set(null)
    }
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
})
