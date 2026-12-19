// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { atom } from 'nanostores'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { type I18nContextValue, I18nProvider, useI18n } from '@/i18n'
import { $shellChoice } from '@/store/shell-variant'
import type { CustomEndpointsResponse } from '@/types/hermes'

const deleteCustomEndpoint = vi.fn()
const getCustomEndpoints = vi.fn()
const saveCustomEndpoint = vi.fn()
const validateCustomEndpoint = vi.fn()
const confirmMock = vi.fn()
const notify = vi.fn()
const notifyError = vi.fn()
const triggerHaptic = vi.fn()

vi.mock('@/store/profile', () => ({
  $activeGatewayProfile: atom('default'),
  $profileColors: atom({}),
  $profiles: atom([]),
  refreshProfiles: async () => {},
  normalizeProfileKey: (p: string | null) => p || 'default',
  profileLabel: (p: { display_name?: string; name: string }) => p.display_name || p.name
}))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  activateCustomEndpoint: vi.fn(),
  deleteCustomEndpoint: (...args: unknown[]) => deleteCustomEndpoint(...args),
  getCustomEndpoints: (...args: unknown[]) => getCustomEndpoints(...args),
  getProfiles: async () => ({ profiles: (await import('@/store/profile')).$profiles.get() }),
  saveCustomEndpoint: (...args: unknown[]) => saveCustomEndpoint(...args),
  setApiRequestProfile: vi.fn(),
  validateCustomEndpoint: (...args: unknown[]) => validateCustomEndpoint(...args)
}))
vi.mock('@/store/confirm', () => ({ confirm: (...args: unknown[]) => confirmMock(...args) }))
vi.mock('@/lib/haptics', () => ({ triggerHaptic: (...args: unknown[]) => triggerHaptic(...args) }))
vi.mock('@/store/notifications', () => ({
  notify: (...args: unknown[]) => notify(...args),
  notifyError: (...args: unknown[]) => notifyError(...args)
}))

// Load once at module scope so no test's 15s budget pays the heavy transform
// + import (the first-test timeout flake under CI load).
const { CustomEndpointsSettings } = await import('./custom-endpoints-settings')
const { $activeGatewayProfile, $profiles } = await import('@/store/profile')
const { $settingsScopeOverride } = await import('@/store/settings-scope')

const emptyResponse: CustomEndpointsResponse = {
  current: { base_url: '', model: '', provider: '' },
  endpoints: []
}

const savedResponse: CustomEndpointsResponse = {
  current: { base_url: 'http://profile-a.test/v1', model: 'model-a', provider: 'profile-a-endpoint' },
  endpoints: [
    {
      base_url: 'http://profile-a.test/v1',
      discover_models: true,
      has_api_key: false,
      id: 'profile-a-endpoint',
      is_current: true,
      model: 'model-a',
      models: ['model-a'],
      name: 'Profile A'
    }
  ],
  id: 'profile-a-endpoint',
  ok: true
}

const initialShellChoice = $shellChoice.get()

beforeEach(() => {
  $activeGatewayProfile.set('default')
  $settingsScopeOverride.set(null)
  $profiles.set([])
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $shellChoice.set(initialShellChoice)
  $settingsScopeOverride.set(null)
})

describe('CustomEndpointsSettings', () => {
  it('localizes endpoint editing on language changes without changing transport or draft identifiers', async () => {
    getCustomEndpoints.mockResolvedValue(emptyResponse)
    saveCustomEndpoint.mockResolvedValue(savedResponse)
    let language!: I18nContextValue

    function Surface() {
      language = useI18n()

      return <CustomEndpointsSettings />
    }

    render(
      <I18nProvider configClient={null} initialLocale="zh">
        <Surface />
      </I18nProvider>
    )
    await screen.findByText('暂无自定义端点')
    fireEvent.change(screen.getByRole('textbox', { name: '名称' }), { target: { value: 'Fixture Ω' } })
    fireEvent.change(screen.getByRole('textbox', { name: '端点 URL' }), { target: { value: 'http://fixture.test/v1' } })
    fireEvent.change(screen.getByRole('combobox', { name: '默认模型' }), { target: { value: 'fixture-model' } })
    fireEvent.click(screen.getByRole('button', { name: 'Responses API' }))
    await act(() => language.setLocale('zh-hant'))
    expect((screen.getByRole('textbox', { name: '名稱' }) as HTMLInputElement).value).toBe('Fixture Ω')
    expect(screen.getByText('API 模式')).toBeTruthy()
    expect(screen.getByRole('button', { name: '自動偵測' })).toBeTruthy()
    expect(saveCustomEndpoint).not.toHaveBeenCalled()
    fireEvent.click(screen.getByRole('button', { name: '儲存' }))
    expect(saveCustomEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({
        name: 'Fixture Ω',
        api_mode: 'codex_responses',
        base_url: 'http://fixture.test/v1',
        model: 'fixture-model'
      }),
      'default'
    )
  })

  it('translates its own copy in Korean while leaving protocol names and identifiers alone', async () => {
    getCustomEndpoints.mockResolvedValue(savedResponse)
    const { CustomEndpointsSettings } = await import('./custom-endpoints-settings')

    render(
      <I18nProvider configClient={null} initialLocale="ko">
        <CustomEndpointsSettings />
      </I18nProvider>
    )

    await screen.findByRole('textbox', { name: '이름' })

    expect(screen.getByText('API 모드')).toBeTruthy()
    expect(screen.getByRole('button', { name: '자동 감지' })).toBeTruthy()
    expect(screen.getByRole('textbox', { name: '엔드포인트 URL' })).toBeTruthy()
    expect(screen.getByRole('button', { name: '저장' })).toBeTruthy()

    // Wire-protocol names identify a transport rather than describing one, so they read
    // the same in every locale — as do the values the endpoint itself carries.
    expect(screen.getByRole('button', { name: 'Chat Completions' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Responses API' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Anthropic Messages' })).toBeTruthy()
    expect(screen.getByDisplayValue('http://profile-a.test/v1')).toBeTruthy()
    expect(screen.getByDisplayValue('model-a')).toBeTruthy()
  })

  it('sends the chosen API mode and discovered alias metadata on Save (#93622)', async () => {
    getCustomEndpoints.mockResolvedValue(emptyResponse)
    validateCustomEndpoint.mockResolvedValue({
      message: '',
      model_details: [
        { id: 'gpt-5.6-sol' },
        { canonical_model: 'gpt-5.6-sol', id: 'gpt-5.6-sol-high', reasoning_effort: 'high' }
      ],
      models: ['gpt-5.6-sol', 'gpt-5.6-sol-high'],
      ok: true,
      reachable: true,
      transport_checked: 'codex_responses'
    })
    saveCustomEndpoint.mockResolvedValue(savedResponse)

    render(<CustomEndpointsSettings />)

    await screen.findByText('No custom endpoints')
    fireEvent.change(screen.getByPlaceholderText('Axet Proxy'), { target: { value: 'Responses gateway' } })
    fireEvent.change(screen.getByPlaceholderText('http://127.0.0.1:8081/v1'), {
      target: { value: 'https://responses-gateway.example.com/v1' }
    })
    fireEvent.click(screen.getByRole('button', { name: 'Responses API' }))
    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Test' }))
    })
    fireEvent.change(screen.getByPlaceholderText('gpt-5.4'), { target: { value: 'gpt-5.6-sol-high' } })
    expect(
      screen.getByRole('button', { name: 'Test' }).compareDocumentPosition(screen.getByRole('button', { name: 'Save' })) &
        Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    expect(validateCustomEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({ api_mode: 'codex_responses' }),
      'default'
    )
    expect(notify).toHaveBeenCalledWith(expect.objectContaining({ kind: 'success' }))
    expect(saveCustomEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({
        api_mode: 'codex_responses',
        model: 'gpt-5.6-sol-high',
        model_details: expect.arrayContaining([
          expect.objectContaining({ canonical_model: 'gpt-5.6-sol', id: 'gpt-5.6-sol-high', reasoning_effort: 'high' })
        ]),
        models: ['gpt-5.6-sol', 'gpt-5.6-sol-high']
      }),
      'default'
    )
  })

  it('loads and saves endpoints for the Settings Applies-to profile, not only the active bot', async () => {
    $activeGatewayProfile.set('carousel-director')
    $settingsScopeOverride.set('content-studio')
    $profiles.set(
      ['carousel-director', 'content-studio'].map(name => ({
        name,
        has_env: false,
        is_default: false,
        model: null,
        path: '',
        provider: null,
        skill_count: 0
      }))
    )
    getCustomEndpoints.mockResolvedValue(emptyResponse)
    saveCustomEndpoint.mockResolvedValue(savedResponse)

    render(<CustomEndpointsSettings />)

    await waitFor(() => expect(getCustomEndpoints).toHaveBeenCalledWith('content-studio'))
    expect(screen.getByText('Applies to')).toBeTruthy()

    fireEvent.change(await screen.findByPlaceholderText('Axet Proxy'), { target: { value: 'Studio gateway' } })
    fireEvent.change(await screen.findByPlaceholderText('http://127.0.0.1:8081/v1'), {
      target: { value: 'https://studio.example.com/v1' }
    })
    fireEvent.change(await screen.findByPlaceholderText('gpt-5.4'), { target: { value: 'studio-model' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    expect(saveCustomEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({ name: 'Studio gateway' }),
      'content-studio'
    )
  })

  it('Saving a cleared Context field tells the backend to drop the stored override (HADESK-485)', async () => {
    getCustomEndpoints.mockResolvedValue({
      ...savedResponse,
      endpoints: [{ ...savedResponse.endpoints[0], context_length: 131072 }]
    })
    saveCustomEndpoint.mockResolvedValue(savedResponse)

    render(<CustomEndpointsSettings />)

    fireEvent.click(await screen.findByText('Profile A'))
    const context = screen.getByPlaceholderText<HTMLInputElement>('Auto')
    expect(context.value).toBe('131072')
    fireEvent.change(context, { target: { value: '' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    // Omitting the key means "unchanged" on the wire, which left the old pin on disk.
    expect(saveCustomEndpoint).toHaveBeenCalledWith(
      expect.objectContaining({ context_length: 0, id: 'profile-a-endpoint' }),
      'default'
    )
  })

  it('an unrelated save leaves a stored Context untouched', async () => {
    getCustomEndpoints.mockResolvedValue({
      ...savedResponse,
      endpoints: [{ ...savedResponse.endpoints[0], context_length: 65536 }]
    })
    saveCustomEndpoint.mockResolvedValue(savedResponse)

    render(<CustomEndpointsSettings />)

    fireEvent.click(await screen.findByText('Profile A'))
    fireEvent.change(screen.getByDisplayValue('Profile A'), { target: { value: 'Renamed' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(saveCustomEndpoint).toHaveBeenCalled())
    const [payload] = saveCustomEndpoint.mock.calls[0]
    expect(payload).toMatchObject({ name: 'Renamed' })
    expect(payload).not.toHaveProperty('context_length', expect.anything())
  })

  it('hydrates the API mode from a saved endpoint', async () => {
    getCustomEndpoints.mockResolvedValue({
      ...savedResponse,
      endpoints: [{ ...savedResponse.endpoints[0], api_mode: 'anthropic_messages' }]
    })

    render(<CustomEndpointsSettings />)

    await screen.findByText('Profile A')
    expect(screen.getByRole('button', { name: 'Anthropic Messages' }).getAttribute('aria-pressed')).toBe('true')
  })

  it('drops a pending save completion after its profile-scoped view unmounts', async () => {
    let resolveSave!: (value: CustomEndpointsResponse) => void
    saveCustomEndpoint.mockReturnValue(new Promise(resolve => (resolveSave = resolve)))
    getCustomEndpoints.mockResolvedValue(emptyResponse)
    const onConfigSaved = vi.fn()
    const onMainModelChanged = vi.fn()

    const view = render(
      <CustomEndpointsSettings onConfigSaved={onConfigSaved} onMainModelChanged={onMainModelChanged} />
    )

    await screen.findByText('No custom endpoints')
    fireEvent.change(screen.getByPlaceholderText('Axet Proxy'), { target: { value: 'Profile A' } })
    fireEvent.change(screen.getByPlaceholderText('http://127.0.0.1:8081/v1'), {
      target: { value: 'http://profile-a.test/v1' }
    })
    fireEvent.change(screen.getByPlaceholderText('gpt-5.4'), { target: { value: 'model-a' } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(saveCustomEndpoint).toHaveBeenCalledTimes(1)

    // SettingsView keys ProvidersSettings by the selected profile, so a profile
    // switch unmounts this instance while its already-routed write is pending.
    view.unmount()
    await act(async () => resolveSave(savedResponse))

    expect(onMainModelChanged).not.toHaveBeenCalled()
    expect(onConfigSaved).not.toHaveBeenCalled()
    expect(triggerHaptic).not.toHaveBeenCalled()
    expect(notify).not.toHaveBeenCalled()
    expect(notifyError).not.toHaveBeenCalled()
  })

  it('Test rewrites the URL field to the base that actually served /models (#65488)', async () => {
    getCustomEndpoints.mockResolvedValue(emptyResponse)
    validateCustomEndpoint.mockResolvedValue({
      ok: true,
      message: '',
      models: ['model-a'],
      resolved_base_url: 'http://h.test/v1'
    })
    render(<CustomEndpointsSettings onConfigSaved={vi.fn()} onMainModelChanged={vi.fn()} />)

    await screen.findByText('No custom endpoints')
    const urlInput = screen.getByPlaceholderText<HTMLInputElement>('http://127.0.0.1:8081/v1')
    fireEvent.change(urlInput, { target: { value: 'http://h.test' } })
    await act(async () => fireEvent.click(screen.getByRole('button', { name: 'Test' })))

    // Save stores form.baseUrl verbatim and chat POSTs {base_url}/chat/completions, so the
    // typed bare root would 404 every request even though the test looked green.
    expect(urlInput.value).toBe('http://h.test/v1')
  })
})

const endpointA = savedResponse.endpoints[0]

const endpointB: CustomEndpointsResponse['endpoints'][number] = {
  base_url: 'http://profile-b.test/v1',
  discover_models: true,
  has_api_key: false,
  id: 'profile-b-endpoint',
  is_current: false,
  model: 'model-b',
  models: ['model-b'],
  name: 'Profile B'
}

// Both presentations must offer the same way to add a second endpoint: the bug read the draft's
// Provider ID as "editing", so the editor stayed on Edit Endpoint and the add action vanished.
describe.each([
  { portal: true, shell: 'portal' },
  { portal: false, shell: 'classic' }
])('multiple custom endpoints ($shell shell)', ({ portal }) => {
  beforeEach(() => {
    $shellChoice.set(portal)
  })

  it('adds a second endpoint from the list action without taking over the active model', async () => {
    getCustomEndpoints.mockResolvedValue(savedResponse)
    saveCustomEndpoint.mockResolvedValue({
      ...savedResponse,
      endpoints: [endpointA, endpointB],
      id: endpointB.id
    })

    render(<CustomEndpointsSettings />)

    await screen.findByText('Profile A')
    expect(screen.getByText('Edit Endpoint')).toBeTruthy()

    // The list card's own action (the first "New endpoint" in the DOM: list header, not the editor).
    fireEvent.click(screen.getAllByRole('button', { name: 'New endpoint' })[0])

    expect(screen.getByText('Add Endpoint')).toBeTruthy()
    expect(screen.queryByText('Edit Endpoint')).toBeNull()
    expect(screen.getAllByRole('button', { name: 'New endpoint' })).toHaveLength(1)
    expect(screen.getByLabelText<HTMLInputElement>('API Key').placeholder).toBe('Optional')

    fireEvent.change(screen.getByPlaceholderText('axet-proxy'), {
      target: { value: endpointB.id }
    })

    // Typing a new endpoint's Provider ID must not flip the editor back into edit mode.
    expect(screen.getByText('Add Endpoint')).toBeTruthy()
    expect(screen.queryByText('Edit Endpoint')).toBeNull()
    expect(screen.getByLabelText<HTMLInputElement>('API Key').placeholder).toBe('Optional')
    expect(screen.getByRole('checkbox', { name: 'Use for new chats' }).getAttribute('data-state')).toBe('unchecked')

    fireEvent.change(screen.getByPlaceholderText('Axet Proxy'), { target: { value: 'Profile B' } })
    fireEvent.change(screen.getByPlaceholderText('http://127.0.0.1:8081/v1'), {
      target: { value: endpointB.base_url }
    })
    fireEvent.change(screen.getByPlaceholderText('gpt-5.4'), { target: { value: endpointB.model } })
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(saveCustomEndpoint).toHaveBeenCalledTimes(1))
    expect(saveCustomEndpoint.mock.calls[0][0]).toMatchObject({
      base_url: endpointB.base_url,
      id: endpointB.id,
      make_default: false,
      model: endpointB.model,
      name: 'Profile B'
    })

    await screen.findByText('Profile B')
    expect(screen.getByText('Profile A')).toBeTruthy()
    expect(screen.getByText('Profile B')).toBeTruthy()
    expect(screen.getByText('Edit Endpoint')).toBeTruthy()
  })

  it('clicking a saved endpoint row returns to Edit Endpoint and marks that row selected', async () => {
    getCustomEndpoints.mockResolvedValue({ ...savedResponse, endpoints: [endpointA, endpointB] })

    render(<CustomEndpointsSettings />)

    await screen.findByText('Profile A')
    fireEvent.click(screen.getAllByRole('button', { name: 'New endpoint' })[0])
    expect(screen.getByText('Add Endpoint')).toBeTruthy()

    fireEvent.click(screen.getByText('Profile B'))

    expect(screen.getByText('Edit Endpoint')).toBeTruthy()
    expect(screen.queryByText('Add Endpoint')).toBeNull()
    expect(screen.getByDisplayValue('Profile B')).toBeTruthy()
    expect(screen.getByText('Profile B').closest('[data-selected="true"]')).toBeTruthy()
    expect(screen.getByText('Profile A').closest('[data-selected="true"]')).toBeNull()
  })

  it('keeps Use for new chats unchecked after deleting the edited endpoint while another remains', async () => {
    confirmMock.mockResolvedValueOnce(true)
    getCustomEndpoints.mockResolvedValue({ ...savedResponse, endpoints: [endpointA, endpointB] })
    deleteCustomEndpoint.mockResolvedValueOnce({ ...savedResponse, endpoints: [endpointA] })

    render(<CustomEndpointsSettings />)

    await screen.findByText('Profile B')
    fireEvent.click(screen.getByText('Profile B'))
    fireEvent.change(screen.getByPlaceholderText('axet-proxy'), { target: { value: 'profile-b-renamed' } })

    const deleteButtons = screen.getAllByRole('button', { name: 'Delete endpoint' })
    fireEvent.click(deleteButtons[1])

    await waitFor(() => expect(deleteCustomEndpoint).toHaveBeenCalledWith(endpointB.id, 'default'))
    await screen.findByText('Add Endpoint')
    expect(screen.getByRole('checkbox', { name: 'Use for new chats' }).getAttribute('data-state')).toBe('unchecked')
  })

  it('preserves editingId on Save when Provider ID is cleared while still in Edit Endpoint mode', async () => {
    getCustomEndpoints.mockResolvedValue({ ...savedResponse, endpoints: [endpointA] })
    saveCustomEndpoint.mockResolvedValueOnce({ ...savedResponse, endpoints: [endpointA], id: endpointA.id, ok: true })

    render(<CustomEndpointsSettings />)

    await screen.findByText('Profile A')
    fireEvent.change(screen.getByPlaceholderText('axet-proxy'), { target: { value: '' } })
    expect(screen.getByText('Edit Endpoint')).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Save' }))

    await waitFor(() => expect(saveCustomEndpoint).toHaveBeenCalledTimes(1))
    expect(saveCustomEndpoint.mock.calls[0][0]).toMatchObject({ id: endpointA.id })
  })
})
