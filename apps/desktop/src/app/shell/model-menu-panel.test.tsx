import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { DropdownMenu, DropdownMenuContent } from '@/components/ui/dropdown-menu'
import { composerSpeed } from '@/store/composer-speed'
import { $customModels } from '@/store/custom-models'
import { $collapsedProviders, toggleCollapsedProvider } from '@/store/provider-collapse'
import { $activeSessionId, $currentModel, $currentProvider, setCurrentModelSource } from '@/store/session'

import { ModelMenuPanel } from './model-menu-panel'

// Radix calls these on open; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const getGlobalModelOptions = vi.fn()

vi.mock('@/hermes', () => ({
  getGlobalModelOptions: (...args: unknown[]) => getGlobalModelOptions(...args),
  setApiRequestProfile: vi.fn()
}))

// MoA presets now arrive as the catalog's virtual `moa` provider row (the same
// payload a remote gateway's model.options returns), not the /api/model/moa
// REST config.
const MOA_PROVIDER = { models: ['default', 'BeastMode'], name: 'Mixture of Agents', slug: 'moa' }

const DEEPSEEK_PROVIDER = {
  models: ['deepseek-v4-pro', 'deepseek-chat', 'deepseek-reasoner'],
  name: 'DeepSeek',
  slug: 'deepseek'
}

const GOOGLE_PROVIDER = {
  models: ['gemini-3.1-pro', 'gemini-2.5-flash', 'gemini-2.5-pro'],
  name: 'Google',
  slug: 'google'
}

const MOCK_PROVIDERS = [DEEPSEEK_PROVIDER, GOOGLE_PROVIDER, MOA_PROVIDER]

beforeEach(() => {
  $activeSessionId.set('runtime-1')
  $currentModel.set('')
  $currentProvider.set('')
  $collapsedProviders.set([])
  $customModels.set([])
  getGlobalModelOptions.mockResolvedValue({ providers: MOCK_PROVIDERS })
})

afterEach(async () => {
  cleanup()
  // Radix restores focus on the next task, before the jsdom realm is disposed.
  const { promise, resolve } = Promise.withResolvers<void>()
  setTimeout(resolve, 0)
  await promise
  vi.clearAllMocks()
})

function renderPanel(onSelectModel = vi.fn(), onFollowDefaultModel?: () => void) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const requestGateway = vi.fn(async (method: string, params?: Record<string, unknown>) => {
    if (method === 'model.options') {
      return getGlobalModelOptions(params)
    }

    throw new Error(`unexpected gateway method: ${method}`)
  })

  const content = render(
    <QueryClientProvider client={client}>
      <DropdownMenu open>
        <DropdownMenuContent>
          <ModelMenuPanel
            onFollowDefaultModel={onFollowDefaultModel}
            onSelectModel={onSelectModel}
            requestGateway={requestGateway as never}
          />
        </DropdownMenuContent>
      </DropdownMenu>
    </QueryClientProvider>
  )

  return { client, onSelectModel, content }
}

describe('ModelMenuPanel MoA presets', () => {
  // MoA lists as its own provider group ("Mixture of Agents"), sorted with the others.
  const presetRow = (content: ReturnType<typeof renderPanel>['content'], name: string) =>
    content.findByText((_, element) => element?.tagName === 'SPAN' && !element.querySelector('span') && element.textContent === name)

  it('lists the presets as a provider group, sorted with the other providers', async () => {
    const { content } = renderPanel()

    await content.findByText('Mixture of Agents')
    const text = content.baseElement.textContent ?? ''

    expect(text).not.toContain('MoA presets')
    const order = ['DeepSeek', 'Google', 'Mixture of Agents'].map(name => text.indexOf(name))
    expect([...order].sort((x, y) => x - y)).toEqual(order)
  })

  it('selecting a MoA preset switches PERSISTENTLY via onSelectModel (not the one-shot dispatch)', async () => {
    const { content, onSelectModel } = renderPanel()

    fireEvent.click(await presetRow(content, 'BeastMode'))

    // #54670: must route through the persistent model-switch path
    // i.e. onSelectModel with provider 'moa' (which session-scopes live-session
    // switches), NOT a one-shot command.dispatch that reverts after a turn.
    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({ model: 'BeastMode', provider: 'moa', sessionId: 'runtime-1' })
    })
  })

  it('renders presets from the catalog even before a session exists', async () => {
    $activeSessionId.set('')
    const { onSelectModel, content } = renderPanel()

    fireEvent.click(await presetRow(content, 'BeastMode'))

    // Pre-session picks are UI state shipped on the next session.create — the
    // row must not be disabled and must still route through onSelectModel.
    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({ model: 'BeastMode', provider: 'moa', sessionId: null })
    })
  })
})

describe('ModelMenuPanel current selection', () => {
  it('keeps the checkmark on the live SessionView model when a stale options response disagrees', async () => {
    $currentProvider.set('google')
    $currentModel.set('gemini-3.1-pro')
    getGlobalModelOptions.mockResolvedValue({
      model: 'deepseek-chat',
      provider: 'deepseek',
      providers: MOCK_PROVIDERS
    })

    const { content } = renderPanel()

    const currentRow = (await content.findByText(/Gemini 3\.1 Pro/i)).closest('[role="menuitem"]')
    const staleRow = content.getByText('DeepSeek Chat').closest('[role="menuitem"]')

    expect(currentRow?.querySelector('.codicon-check')).not.toBeNull()
    expect(staleRow?.querySelector('.codicon-check')).toBeNull()
  })

  // The checked row is ignored only while the chat really runs on it: with a backup answering during a
  // cooldown, clicking either model is a pick (#174389).
  it.each([
    { model: 'gemini-3.1-pro', name: /Gemini 3\.1 Pro/i, provider: 'google' },
    { model: 'deepseek-chat', name: 'DeepSeek Chat', provider: 'deepseek' }
  ])('honours a click on $model while a fallback is answering', async ({ model, name, provider }) => {
    $currentProvider.set('deepseek')
    $currentModel.set('deepseek-chat')
    getGlobalModelOptions.mockResolvedValue({
      model: 'gemini-3.1-pro',
      provider: 'google',
      providers: MOCK_PROVIDERS,
      serving_fallback: { model: 'deepseek-chat', provider: 'deepseek' }
    })
    const { content, onSelectModel } = renderPanel()
    const chosen = (await content.findByText(/Gemini 3\.1 Pro/i)).closest('[role="menuitem"]')

    expect(chosen?.querySelector('.codicon-check')).not.toBeNull()
    fireEvent.click(content.getByText(name).closest('[role="menuitem"]')!)
    await vi.waitFor(() => expect(onSelectModel).toHaveBeenCalledWith({ model, provider, sessionId: 'runtime-1' }))
  })
})

describe('ModelMenuPanel catalog refresh', () => {
  const builtIn = { ...DEEPSEEK_PROVIDER, models: ['deepseek-chat'] }
  const warning = /built[- ]in models.*unavailable/i

  it('warns when Refresh models returns built-ins for one provider until a retry loads live models', async () => {
    getGlobalModelOptions
      .mockResolvedValueOnce({ providers: [GOOGLE_PROVIDER, builtIn] })
      .mockResolvedValueOnce({ providers: [GOOGLE_PROVIDER, { ...builtIn, catalog_status: 'fallback' }] })
      .mockResolvedValue({ providers: [GOOGLE_PROVIDER, { ...DEEPSEEK_PROVIDER, models: ['deepseek-v4-pro'] }] })
    const { content } = renderPanel()
    const refresh = () => content.getByRole('menuitem', { name: /Refresh models/ })

    await content.findByText('DeepSeek Chat')
    expect(content.queryByText(warning)).toBeNull()

    fireEvent.click(refresh())
    await content.findByText(warning)
    expect(refresh().textContent).toContain('DeepSeek')
    expect(refresh().textContent).not.toContain('Google')
    expect(content.getByText('DeepSeek Chat').closest('[role="menuitem"]')).not.toBeNull()

    fireEvent.click(refresh())
    await content.findByText('DeepSeek V4 Pro')
    expect(content.queryByText('DeepSeek Chat')).toBeNull()
    expect(content.queryByText(warning)).toBeNull()
    expect(refresh().textContent).not.toContain('DeepSeek')
  })

  it('picks up live choices in an open menu without changing the active model', async () => {
    $currentProvider.set('deepseek')
    $currentModel.set('deepseek-chat')
    getGlobalModelOptions.mockResolvedValueOnce({ providers: [{ ...builtIn, catalog_status: 'pending' }] })
    const { content, onSelectModel } = renderPanel()
    await content.findByText('DeepSeek Chat')
    expect(content.queryByText(warning)).toBeNull()

    await content.findByText('DeepSeek V4 Pro', undefined, { timeout: 10_000 })
    const active = content.getByText('DeepSeek Chat').closest('[role="menuitem"]')
    expect(active?.querySelector('.codicon-check')).toBeTruthy()
    expect(onSelectModel).not.toHaveBeenCalled()
  })
})

describe('ModelMenuPanel search', () => {
  // The pinned current model must NOT ride along on a query it doesn't match:
  // it reads like the top result, so Enter/click picks the wrong model (the
  // "type grok, get fable" bug). Every surveyed picker (VS Code, Zed, Open
  // WebUI, Cherry Studio) drops the pin while filtering.
  // Highlighted labels are split across <mark> nodes, so single-text-node
  // queries miss them — match on the row span's composed textContent. Badge
  // chips (#51833) live in a wrapper span around the name, so require a leaf
  // span: the wrapper's composed textContent matches too.
  const rowWithText = (content: ReturnType<typeof renderPanel>['content'], pattern: RegExp) =>
    content.queryByText(
      (_, element) =>
        element?.tagName === 'SPAN' && !element.querySelector('span') && pattern.test(element.textContent ?? '')
    )

  it('hides the non-matching current model while a query is active', async () => {
    $currentProvider.set('deepseek')
    $currentModel.set('deepseek-v4-pro')
    const { content } = renderPanel()

    await content.findByText(/DeepSeek V4 Pro/i)

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(input, { target: { value: 'gemini' } })

    await vi.waitFor(() => {
      expect(rowWithText(content, /Gemini 3\.1 Pro/i)).not.toBeNull()
    })
    expect(rowWithText(content, /DeepSeek V4 Pro/i)).toBeNull()
  })

  it('Enter in the search field commits the first match', async () => {
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(input, { target: { value: 'gemini' } })

    await vi.waitFor(() => {
      expect(rowWithText(content, /Gemini 3\.1 Pro/i)).not.toBeNull()
    })

    fireEvent.keyDown(input, { key: 'Enter' })

    // First matching family of the first (alphabetical) matching provider.
    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({
        model: 'gemini-3.1-pro',
        provider: 'google',
        sessionId: 'runtime-1'
      })
    })
  })

  it('lists Nous Portal first, then the rest alphabetically, whatever provider is current', async () => {
    $currentProvider.set('google')
    $currentModel.set('gemini-3.1-pro')
    // The backend floats the current provider first; Nous is named to sort last alphabetically.
    getGlobalModelOptions.mockResolvedValue({
      providers: [GOOGLE_PROVIDER, DEEPSEEK_PROVIDER, { models: ['hermes-5'], name: 'Zz Nous Portal', slug: 'nous' }]
    })
    const { content } = renderPanel()

    await content.findByText('Zz Nous Portal')
    const text = content.baseElement.textContent ?? ''
    const order = ['Zz Nous Portal', 'DeepSeek', 'Google'].map(name => text.indexOf(name))

    expect(order.every(index => index >= 0)).toBe(true)
    expect([...order].sort((a, b) => a - b)).toEqual(order)
  })

  it('Enter on an id nothing lists selects it as a custom model', async () => {
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(input, { target: { value: 'zzz-no-such-model' } })

    // One row per configured provider (MoA excluded: a preset name is not a model id).
    await vi.waitFor(() => {
      expect(content.getAllByText(/^Use “zzz-no-such-model” as a custom model on /)).toHaveLength(2)
    })

    fireEvent.keyDown(input, { key: 'Enter' })

    // First configured provider, since no provider is current.
    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({
        model: 'zzz-no-such-model',
        provider: 'deepseek',
        sessionId: 'runtime-1'
      })
    })
  })

  it('arrows move the selection without leaving the input; Enter commits the stepped row', async () => {
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(input, { target: { value: 'gemini' } })

    await vi.waitFor(() => {
      expect(rowWithText(content, /Gemini 3\.1 Pro/i)).not.toBeNull()
    })

    // First match auto-selected; ↓ steps to the second match.
    fireEvent.keyDown(input, { key: 'ArrowDown' })
    fireEvent.keyDown(input, { key: 'Enter' })

    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({
        model: 'gemini-2.5-flash',
        provider: 'google',
        sessionId: 'runtime-1'
      })
    })
  })

  it('keeps model rows hit-testable before any pointer movement (#123040)', async () => {
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')

    const row = rowWithText(content, /Gemini 3\.1 Pro/i)!.closest('[role="menuitem"]')!

    // CSS hit-testing is the regression boundary: the previous catalog put a
    // pointer-events-none ancestor around every row until mousemove/wheel.
    expect(row.closest('.pointer-events-none')).toBeNull()

    fireEvent.click(row)

    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({
        model: 'gemini-3.1-pro',
        provider: 'google',
        sessionId: 'runtime-1'
      })
    })
  })

  it('hovering a model row leaves focus in the search field and arrows still drive the list (#53980)', async () => {
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    input.focus()
    fireEvent.change(input, { target: { value: 'gemini' } })

    await vi.waitFor(() => {
      expect(rowWithText(content, /Gemini 2\.5 Pro/i)).not.toBeNull()
    })

    // No wake event is needed: DropdownMenu's search-safe hover suppresses
    // Radix focus theft directly while leaving deliberate clicks enabled.
    fireEvent.pointerMove(rowWithText(content, /Gemini 2\.5 Pro/i)!, { pointerType: 'mouse' })

    expect(input.ownerDocument.activeElement).toBe(input)

    fireEvent.keyDown(input, { key: 'ArrowDown' })
    fireEvent.keyDown(input, { key: 'Enter' })

    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({
        model: 'gemini-2.5-flash',
        provider: 'google',
        sessionId: 'runtime-1'
      })
    })
  })

  it('with no query the selection sits on the current model, so Enter closes without switching', async () => {
    $currentProvider.set('google')
    $currentModel.set('gemini-3.1-pro')
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.keyDown(input, { key: 'Enter' })

    expect(onSelectModel).not.toHaveBeenCalled()
  })

  it('filters MoA presets by the query like any other provider rows', async () => {
    const { content, onSelectModel } = renderPanel()

    await content.findByText('Mixture of Agents')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.change(input, { target: { value: 'beast' } })

    await vi.waitFor(() => {
      expect(rowWithText(content, /^BeastMode$/)).not.toBeNull()
    })
    expect(rowWithText(content, /^Default$/i)).toBeNull()

    // The surviving preset IS the first row, so Enter commits it.
    fireEvent.keyDown(input, { key: 'Enter' })

    await vi.waitFor(() => {
      expect(onSelectModel).toHaveBeenCalledWith({ model: 'BeastMode', provider: 'moa', sessionId: 'runtime-1' })
    })
  })

})

describe('ModelMenuPanel provider collapse', () => {
  it('expands provider models when header is clicked again', async () => {
    const { content } = renderPanel()

    const header = await content.findByText('DeepSeek')
    // Collapse
    fireEvent.click(header)
    expect(content.queryByText('DeepSeek V4 Pro')).toBeNull()
    // Expand
    fireEvent.click(header)
    await vi.waitFor(() => {
      expect(content.queryByText('DeepSeek V4 Pro')).not.toBeNull()
    })
  })

  it('collapses the active provider too (no forced auto-expand)', async () => {
    $currentProvider.set('deepseek')
    $currentModel.set('deepseek-v4-pro')
    const { content } = renderPanel()

    const header = await content.findByText('DeepSeek')
    fireEvent.click(header)

    // The current provider is collapsible like any other — clicking its header
    // hides its models rather than forcing them to stay open.
    await vi.waitFor(() => {
      expect(content.queryByText('DeepSeek V4 Pro')).toBeNull()
    })
  })

  it('bypasses collapse when search is active', async () => {
    const { content } = renderPanel()

    const header = await content.findByText('DeepSeek')
    fireEvent.click(header)
    expect(content.queryByText('DeepSeek V4 Pro')).toBeNull()

    // Type in the search bar (auto-focused by DropdownMenuSearch)
    const input = screen.getByRole('textbox', { name: 'Search models' })
    expect(input).not.toBeNull()
    fireEvent.change(input, { target: { value: 'deepseek' } })

    // Should show models — search bypasses collapse. The matched letters render
    // inside a <mark>, splitting the label across nodes, so match on the row
    // span's composed textContent instead of a single text node. Badge chips
    // (#51833) add a wrapper span whose composed textContent matches too, so
    // require a leaf span.
    await vi.waitFor(() => {
      expect(
        content.queryByText(
          (_, element) =>
            element?.tagName === 'SPAN' &&
            !element.querySelector('span') &&
            (element.textContent ?? '').startsWith('DeepSeek V4 Pro')
        )
      ).not.toBeNull()
    })
  })

  it('toggles collapse via keyboard Enter on header', async () => {
    const { content } = renderPanel()

    const header = await content.findByText('DeepSeek')
    // Radix DropdownMenuItem fires onSelect on Enter from the onKeyDown handler
    fireEvent.keyDown(header.closest('[role="menuitem"]') ?? header, { key: 'Enter' })

    expect(content.queryByText('DeepSeek V4 Pro')).toBeNull()
  })

  // The collapsed-providers set is a global presentation preference
  // (`hermes.desktop.collapsed-providers`), but the catalog the picker renders
  // is profile-scoped (`getGlobalModelOptions` routes through
  // `profileScoped()`). Pruning the global set against only the active catalog
  // would silently delete a user's collapse preference on every profile switch
  // whose configured providers don't include the slug — the bug the maintainer
  // flagged. The set must survive catalog changes; if the same provider shows
  // up again later, the previous collapse is preserved.
  it('preserves the collapsed set across a profile switch whose catalog lacks the slug', async () => {
    toggleCollapsedProvider('deepseek')
    toggleCollapsedProvider('google')
    expect($collapsedProviders.get()).toEqual(['deepseek', 'google'])

    // Profile A: both providers present, render + unmount.
    getGlobalModelOptions.mockResolvedValueOnce({ providers: MOCK_PROVIDERS })
    const a = renderPanel()
    await a.content.findByText('DeepSeek')
    a.content.unmount()

    // Profile B: google is not in the catalog (simulates a profile whose
    // configured providers differ). The previously-collapsed 'google' slug
    // must survive — pruning it would lose state across a profile switch.
    getGlobalModelOptions.mockResolvedValueOnce({ providers: [DEEPSEEK_PROVIDER, MOA_PROVIDER] })
    const b = renderPanel()
    await b.content.findByText('DeepSeek')

    expect($collapsedProviders.get()).toEqual(['deepseek', 'google'])
  })

  it('keeps the current pick when Refresh Models no longer lists it', async () => {
    // Rows are hints (discovered / curated / capped); a custom slug the row
    // lacks is still what the user selected. Only the gateway may reject it.
    $currentProvider.set('zhipu')
    $currentModel.set('glm-4.5-air')
    getGlobalModelOptions
      .mockResolvedValueOnce({
        model: 'glm-4.5-air',
        provider: 'zhipu',
        providers: [{ models: ['glm-4.5-air', 'glm-5-turbo'], name: '智谱2', slug: 'zhipu' }, MOA_PROVIDER]
      })
      .mockResolvedValueOnce({
        model: 'glm-4.5-air',
        provider: 'zhipu',
        providers: [DEEPSEEK_PROVIDER, MOA_PROVIDER]
      })

    const { content, onSelectModel } = renderPanel()

    await content.findByText(/GLM 4.5 Air/i)

    fireEvent.click(await content.findByText('Refresh models'))

    await vi.waitFor(() => {
      expect(getGlobalModelOptions).toHaveBeenCalledTimes(2)
    })
    expect(onSelectModel).not.toHaveBeenCalled()
    expect($currentModel.get()).toBe('glm-4.5-air')
    expect($currentProvider.get()).toBe('zhipu')
  })

  it('does not rewrite the provider when Refresh Models lists the same model id elsewhere', async () => {
    $currentProvider.set('zhipu')
    $currentModel.set('glm-4.5-air')

    const catalog = {
      model: 'glm-4.5-air',
      provider: 'zhipu',
      providers: [
        { models: ['glm-4.5-air', 'gpt-5.5'], name: 'OpenRouter', slug: 'openrouter' },
        { models: ['glm-4.5-air', 'glm-5-turbo'], name: '智谱2', slug: 'zhipu' },
        MOA_PROVIDER
      ]
    }

    getGlobalModelOptions.mockResolvedValue(catalog)

    const { content, onSelectModel } = renderPanel()

    await content.findAllByText(/GLM 4.5 Air/i)
    fireEvent.click(await content.findByText('Refresh models'))

    await vi.waitFor(() => {
      expect(getGlobalModelOptions).toHaveBeenCalledTimes(2)
    })
    expect(onSelectModel).not.toHaveBeenCalled()
  })

  it('says whether a manual refresh changed the list, and keeps the pick', async () => {
    $currentProvider.set('deepseek')
    $currentModel.set('deepseek-chat')
    const { content, onSelectModel } = renderPanel()

    await content.findByText('DeepSeek')
    fireEvent.click(await content.findByText('Refresh models'))

    expect((await content.findByText('No changes to the model list.')).getAttribute('role')).toBe('status')
    expect(getGlobalModelOptions).toHaveBeenCalledWith(expect.objectContaining({ refresh: true }))

    getGlobalModelOptions.mockResolvedValue({
      providers: MOCK_PROVIDERS.map(row => (row.slug === 'deepseek' ? { ...row, models: [...row.models, 'deepseek-new'] } : row))
    })
    fireEvent.click(await content.findByText('Refresh models'))
    expect(await content.findByText('Model list updated.')).toBeTruthy()
    expect(content.queryByText('No changes to the model list.')).toBeNull()
    expect(onSelectModel).not.toHaveBeenCalled()
    expect($currentModel.get()).toBe('deepseek-chat')
    expect($currentProvider.get()).toBe('deepseek')
  })

  it('names only the servers that were off, next to what is true of the list (#169200)', async () => {
    const studio = { models: ['hermes-4-70b'], name: 'Studio server', slug: 'studio', unreachable: true }
    const saved = [...MOCK_PROVIDERS, { ...studio, unreachable: undefined }]
    let refreshed = [...MOCK_PROVIDERS, studio]
    getGlobalModelOptions.mockImplementation(async (params?: { refresh?: boolean }) => ({
      providers: params?.refresh ? refreshed : saved
    }))

    const { content } = renderPanel()
    await content.findByText('Studio server')
    fireEvent.click(await content.findByText('Refresh models'))
    expect(await content.findByText('Could not reach: Studio server')).toBeTruthy()
    expect(content.getByRole('status').textContent).toContain('No changes to the model list.')

    // Another provider's new model still counts while that server stays off.
    refreshed = [{ ...DEEPSEEK_PROVIDER, models: [...DEEPSEEK_PROVIDER.models, 'deepseek-new'] }, GOOGLE_PROVIDER, MOA_PROVIDER, studio]
    fireEvent.click(await content.findByText('Refresh models'))
    expect(await content.findByText('Could not reach: Studio server')).toBeTruthy()
    expect(content.getByRole('status').textContent).toContain('Model list updated.')
  })

  it('compares with the list at the click, not one an ordinary read stored meanwhile', async () => {
    const next = { providers: [{ ...DEEPSEEK_PROVIDER, models: ['deepseek-new'] }] }
    const manual = Promise.withResolvers<typeof next>()
    getGlobalModelOptions.mockImplementation((params?: { refresh?: boolean }) =>
      params?.refresh ? manual.promise : Promise.resolve({ providers: MOCK_PROVIDERS })
    )
    const { client, content } = renderPanel()
    await content.findByText('DeepSeek')
    fireEvent.click(await content.findByText('Refresh models'))
    act(() => void client.setQueriesData({ queryKey: ['model-options'] }, next))
    await act(async () => manual.resolve(next))
    expect(await content.findByText('Model list updated.')).toBeTruthy()
  })

  it('shows a rejected manual refresh even when the ordinary catalog reread succeeds', async () => {
    $currentProvider.set('deepseek')
    $currentModel.set('deepseek-chat')
    const requests: string[] = []

    getGlobalModelOptions.mockImplementation(async (params?: { refresh?: boolean }) => {
      requests.push(params?.refresh ? 'manual' : 'ordinary')

      if (params?.refresh) {
        throw new Error('owner unavailable')
      }

      return { providers: MOCK_PROVIDERS }
    })

    const { content, onSelectModel } = renderPanel()
    await content.findByText('DeepSeek')
    const refresh = await content.findByText('Refresh models')

    await act(async () => {
      fireEvent.click(refresh)
    })
    await vi.waitFor(() => expect(requests).toEqual(['ordinary', 'manual', 'ordinary']))
    expect((await content.findByText('Could not refresh models.')).getAttribute('role')).toBe('status')
    expect(content.getByText('DeepSeek')).toBeTruthy()
    expect(content.getByText('Refresh models').hasAttribute('data-disabled')).toBe(false)
    expect(onSelectModel).not.toHaveBeenCalled()
    expect($currentModel.get()).toBe('deepseek-chat')
    expect($currentProvider.get()).toBe('deepseek')
  })

  it('keeps late refresh feedback out of the next session’s menu', async () => {
    const oldCatalog = Promise.withResolvers<{ providers: typeof MOCK_PROVIDERS }>()
    getGlobalModelOptions.mockImplementation((params?: { refresh?: boolean }) =>
      params?.refresh ? oldCatalog.promise : Promise.resolve({ providers: MOCK_PROVIDERS })
    )
    const { content } = renderPanel()

    await content.findByText('DeepSeek')
    fireEvent.click(await content.findByText('Refresh models'))
    expect(getGlobalModelOptions).toHaveBeenCalledWith(
      expect.objectContaining({ refresh: true, session_id: 'runtime-1' })
    )
    act(() => $activeSessionId.set('runtime-2'))
    await vi.waitFor(() =>
      expect(getGlobalModelOptions).toHaveBeenCalledWith(expect.objectContaining({ session_id: 'runtime-2' }))
    )

    await act(async () => oldCatalog.resolve({ providers: MOCK_PROVIDERS }))
    expect(content.queryByRole('status')?.textContent ?? '').toBe('')
  })

  it('marks only the matching provider row current when two providers share a model id', async () => {
    $currentProvider.set('zhipu')
    $currentModel.set('glm-4.5-air')
    getGlobalModelOptions.mockResolvedValue({
      model: 'glm-4.5-air',
      provider: 'zhipu',
      providers: [
        { models: ['glm-4.5-air', 'gpt-5.5'], name: 'OpenRouter', slug: 'openrouter' },
        { models: ['glm-4.5-air', 'glm-5-turbo'], name: '智谱2', slug: 'zhipu' },
        MOA_PROVIDER
      ]
    })

    const { content, onSelectModel } = renderPanel()

    const rows = await content.findAllByText(/GLM 4.5 Air/i)
    const items = [...new Set(rows.map(row => row.closest('[role="menuitem"]')))]

    expect(items).toHaveLength(2)

    const checked = items.filter(item => item?.querySelector('.codicon-check'))
    expect(checked).toHaveLength(1)
    expect(checked[0]?.closest('[role="group"]')?.textContent).toContain('智谱2')
    expect(
      items.find(item => !item?.querySelector('.codicon-check'))?.closest('[role="group"]')?.textContent
    ).toContain('OpenRouter')

    const input = screen.getByRole('textbox', { name: 'Search models' })
    fireEvent.keyDown(input, { key: 'Enter' })
    expect(onSelectModel).not.toHaveBeenCalled()
  })
})

describe('ModelMenuPanel pinned draft', () => {
  afterEach(() => setCurrentModelSource(''))

  it('offers the way back to the Settings default only while a draft carries a manual pick (#107410)', async () => {
    $activeSessionId.set(null)
    setCurrentModelSource('manual')
    const onFollowDefaultModel = vi.fn()
    const { content } = renderPanel(vi.fn(), onFollowDefaultModel)

    fireEvent.click(await content.findByText('Use Settings default'))
    expect(onFollowDefaultModel).toHaveBeenCalledTimes(1)
    cleanup()

    setCurrentModelSource('default')
    const unpinned = renderPanel(vi.fn(), vi.fn())
    await unpinned.content.findByText('Refresh models')
    expect(unpinned.content.queryByText('Use Settings default')).toBeNull()
    cleanup()

    // A new main model in Settings unpins the model, not a picked speed: it still overrides Settings.
    composerSpeed.set('priority')
    const speedOnly = renderPanel(vi.fn(), vi.fn())
    expect(await speedOnly.content.findByText('Use Settings default')).not.toBeNull()
    composerSpeed.set('')
    cleanup()

    // A live session runs its own model; the pin only decides the NEXT new chat.
    $activeSessionId.set('runtime-1')
    setCurrentModelSource('manual')
    const live = renderPanel(vi.fn(), vi.fn())
    await live.content.findByText('Refresh models')
    expect(live.content.queryByText('Use Settings default')).toBeNull()
  })
})
