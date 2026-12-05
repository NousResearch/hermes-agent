import { QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeAll, beforeEach, expect, it, vi } from 'vitest'

import type * as Hermes from '@/hermes'
import { modelOptionsQueryKey } from '@/lib/model-options'
import { queryClient } from '@/lib/query-client'
import { $notifications, clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles, refreshProfiles } from '@/store/profile'
import { $activeSessionId, $connection, $currentModel, $currentProvider } from '@/store/session'
import type { ProfileInfo } from '@/types/hermes'

import { hermesConfigKey } from '../hooks/use-config-record'

import { AgentModelPill } from './agent-model-pill'

// Radix Select calls these when its list opens; jsdom doesn't implement them.
beforeAll(() => {
  Element.prototype.scrollIntoView = vi.fn()
  Element.prototype.hasPointerCapture = vi.fn(() => false)
  Element.prototype.releasePointerCapture = vi.fn()
})

const api = vi.hoisted(() => ({
  getAuxiliaryModels: vi.fn(),
  getGlobalModelInfo: vi.fn(),
  getGlobalModelOptions: vi.fn(),
  getHermesConfigRecord: vi.fn(),
  getMoaModels: vi.fn(),
  saveHermesConfig: vi.fn(),
  setEnvVar: vi.fn(),
  setModelAssignment: vi.fn()
}))

const onboarding = vi.hoisted(() => ({
  startManualLocalEndpoint: vi.fn(),
  startManualOnboarding: vi.fn(),
  startManualProviderOAuth: vi.fn()
}))

// Only the transport is faked: the picker pieces Settings → Model is built from, its apply helper
// (setMainModelAssignment, with the expensive-model confirmation) and the config cache run for real.
vi.mock('@/hermes', async importOriginal => ({ ...(await importOriginal<typeof Hermes>()), ...api }))
vi.mock('@/store/onboarding', () => onboarding)

const OWNER = { connectionId: 'local', profile: 'research' }
const PILL = "Gemini 3.1 Pro, Research's default model"

const GOOGLE = {
  authenticated: true,
  capabilities: { 'gemini-3.1-pro': { reasoning: true } },
  models: ['gemini-3.1-pro', 'gemini-2.5-flash'],
  name: 'Google',
  slug: 'google'
}

const LAB = {
  api_url: 'http://lab.local/v1',
  authenticated: true,
  is_user_defined: true,
  models: ['lab-large', 'gemini-3.1-pro'],
  name: 'Lab',
  slug: 'lab'
}

const row = (name: string, model: string, provider: string) => ({ model, name, provider }) as ProfileInfo

const researchRow = () => $profiles.get().find(item => item.name === 'research')

/** The backend's saved routes: Apply writes them, the profile list reads them. */
const disk = new Map<string, { model: string; provider: string }>()

const assigned = (body: { model: string; provider: string }, scope = OWNER) => {
  disk.set(scope.profile, { model: body.model, provider: body.provider })

  return { ok: true, model: body.model, provider: body.provider }
}

const transport = vi.fn()
const originalDesktop = window.hermesDesktop

const listed = () => ({ profiles: [...disk].map(([name, saved]) => row(name, saved.model, saved.provider)) })

beforeEach(() => {
  $activeGatewayProfile.set('default')
  $activeSessionId.set(null)
  $currentModel.set('composer-model')
  $currentProvider.set('composer-provider')
  // The list read goes through the real REST client and its GET coalescer, down to this transport.
  window.hermesDesktop = { api: transport } as unknown as typeof window.hermesDesktop
  transport.mockImplementation(async (request: { path: string }) =>
    request.path === '/api/profiles' ? listed() : Promise.reject(new Error(`unexpected ${request.path}`))
  )
  $connection.set({ mode: 'local' } as NonNullable<ReturnType<typeof $connection.get>>)
  disk.clear()
  disk.set('default', { model: 'composer-model', provider: 'composer-provider' })
  disk.set('research', { model: 'gemini-3.1-pro', provider: 'google' })
  $profiles.set(listed().profiles)
  api.getGlobalModelInfo.mockResolvedValue({ model: 'gemini-3.1-pro', provider: 'google' })
  api.getGlobalModelOptions.mockResolvedValue({ providers: [GOOGLE, LAB] })
  api.getHermesConfigRecord.mockResolvedValue({ agent: { reasoning_effort: 'medium' } })
  api.saveHermesConfig.mockResolvedValue({ ok: true })
  api.setModelAssignment.mockImplementation(async (body: { model: string; provider: string }, scope = OWNER) =>
    assigned(body, scope)
  )
})

afterEach(() => {
  cleanup()
  window.hermesDesktop = originalDesktop
  transport.mockReset()
  // A queued one-off reply must not leak into the next case.
  Object.values(api).forEach(fn => fn.mockReset())
  clearNotifications()
  queryClient.clear()
  vi.clearAllMocks()
})

function Route() {
  const { pathname, search } = useLocation()

  return <output aria-label="route">{pathname + search}</output>
}

function renderPill(model = 'gemini-3.1-pro') {
  render(
    <MemoryRouter>
      <QueryClientProvider client={queryClient}>
        <AgentModelPill
          connectionId="local"
          label="Research"
          profile="research"
          saved={{ model, provider: model ? 'google' : '' }}
        />
        <Route />
      </QueryClientProvider>
    </MemoryRouter>
  )
}

async function openPicker(name = PILL) {
  fireEvent.click(screen.getByRole('button', { name }))
  const dialog = await screen.findByRole('dialog', { name })
  await within(dialog).findByRole('combobox', { name: 'Provider' })

  return dialog
}

async function choose(dialog: HTMLElement, combobox: string, option: string) {
  fireEvent.click(await within(dialog).findByRole('combobox', { name: combobox }))
  fireEvent.click(await screen.findByRole('option', { name: option }))
}

function closePicker(dialog: HTMLElement) {
  fireEvent.keyDown(dialog, { key: 'Escape' })

  return waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
}

/** The pending expensive-model question the apply helper raised (a toast outside the popover). */
const confirmToast = () => $notifications.get().find(item => item.action && item.kind === 'warning')

it('shows the short model name, and Choose model when the agent has none', () => {
  renderPill()
  expect(screen.getByRole('button', { name: PILL }).textContent).toBe('Gemini 3.1 Pro')
  // Closed, the pill reads nothing: the picker loads when it opens.
  expect(api.getGlobalModelInfo).not.toHaveBeenCalled()
  cleanup()

  renderPill('')
  expect(screen.getByRole('button', { name: "Choose model, Research's default model" }).textContent).toBe(
    'Choose model'
  )
})

it("opens the agent's main-model picker, reading only what it shows, and Escape returns to the pill", async () => {
  renderPill()
  const pill = screen.getByRole('button', { name: PILL })
  const dialog = await openPicker()

  expect(within(dialog).getByRole('combobox', { name: 'Model' })).toBeTruthy()
  const apply = within(dialog).getByRole('button', { name: 'Apply' })
  const reasoning = await within(dialog).findByRole('combobox', { name: 'Reasoning' })
  expect(reasoning.compareDocumentPosition(apply) & Node.DOCUMENT_POSITION_FOLLOWING).toBeTruthy()
  // Every read names this agent, and reads the main picker's catalog the way Settings → Model does.
  expect(api.getGlobalModelInfo).toHaveBeenCalledWith(OWNER)
  expect(api.getGlobalModelOptions).toHaveBeenCalledWith(undefined, OWNER)
  expect(api.getHermesConfigRecord).toHaveBeenCalledWith(OWNER)
  // Not the rest of the Settings page: no auxiliary or MoA reads.
  expect(api.getAuxiliaryModels).not.toHaveBeenCalled()
  expect(api.getMoaModels).not.toHaveBeenCalled()

  await closePicker(dialog)
  expect(pill.ownerDocument.activeElement).toBe(pill)
  expect(screen.getByLabelText('route').textContent).toBe('/')
})

it('Apply saves provider and model (with the endpoint) to this agent only and relabels its card', async () => {
  renderPill()
  const dialog = await openPicker()

  await choose(dialog, 'Provider', 'Lab')
  await choose(dialog, 'Model', 'lab-large')
  // Nothing is saved until Apply, as in Settings.
  expect(api.setModelAssignment).not.toHaveBeenCalled()
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))

  await waitFor(() => expect(researchRow()).toMatchObject({ model: 'lab-large', provider: 'lab' }))
  expect(api.setModelAssignment).toHaveBeenCalledWith(
    { base_url: 'http://lab.local/v1', model: 'lab-large', provider: 'lab', scope: 'main' },
    OWNER
  )
  expect($profiles.get()[0]).toMatchObject({ model: 'composer-model', name: 'default' })
  expect($currentModel.get()).toBe('composer-model')
  expect(api.saveHermesConfig).not.toHaveBeenCalled()
})

it('a profile-list read that started before the write cannot paint the old route back on the card', async () => {
  const before = Promise.withResolvers<ReturnType<typeof listed>>()
  const stale = listed()
  transport.mockReturnValueOnce(before.promise)
  // A list read already in flight at the transport (the page's background sync), still to answer
  // with the pre-write route. The post-write re-read joins it: same request, same start.
  const earlier = refreshProfiles()
  renderPill()
  const dialog = await openPicker()

  await choose(dialog, 'Provider', 'Lab')
  await choose(dialog, 'Model', 'lab-large')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
  await waitFor(() => expect(researchRow()).toMatchObject({ model: 'lab-large', provider: 'lab' }))

  await act(async () => {
    before.resolve(stale)
    await earlier
  })

  expect(researchRow()).toMatchObject({ model: 'lab-large', provider: 'lab' })
  expect(transport.mock.calls.filter(([request]) => request.path === '/api/profiles')).toHaveLength(1)

  // A read begun after the write publishes as usual.
  await act(async () => {
    await refreshProfiles()
  })
  expect(researchRow()).toMatchObject({ model: 'lab-large', provider: 'lab' })
  expect(transport.mock.calls.filter(([request]) => request.path === '/api/profiles')).toHaveLength(2)
})

it('a provider change with the same model id reaches the card; only that agent’s default catalog is invalidated', async () => {
  const catalog = modelOptionsQueryKey('research', null, 'local')
  // Not another agent's, not a live session's, not an ownerless key.
  const untouched = [
    modelOptionsQueryKey('default', null, 'local'),
    modelOptionsQueryKey('research', 'live-1', 'local'),
    modelOptionsQueryKey('research'),
    modelOptionsQueryKey('research', null, 'remote')
  ]

  for (const key of [catalog, ...untouched]) {
    queryClient.setQueryData(key, { providers: [] })
  }

  renderPill()
  const dialog = await openPicker()

  await choose(dialog, 'Provider', 'Lab')
  await choose(dialog, 'Model', 'gemini-3.1-pro')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))

  await waitFor(() => expect(researchRow()).toMatchObject({ model: 'gemini-3.1-pro', provider: 'lab' }))
  expect(queryClient.getQueryState(catalog)?.isInvalidated).toBe(true)
  expect(untouched.map(key => queryClient.getQueryState(key)?.isInvalidated)).toEqual([false, false, false, false])
})

it("applied to the window's active agent, the composer keeps its model: the pill edits new chats' default", async () => {
  $activeGatewayProfile.set('research')
  $currentModel.set('gemini-3.1-pro')
  $currentProvider.set('google')
  renderPill()
  const dialog = await openPicker()

  await choose(dialog, 'Model', 'gemini-2.5-flash')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))

  await waitFor(() => expect(researchRow()?.model).toBe('gemini-2.5-flash'))
  expect($notifications.get().some(item => item.kind === 'success')).toBe(true)
  expect($currentModel.get()).toBe('gemini-3.1-pro')
  expect($currentProvider.get()).toBe('google')
})

it('closing the picker mid-Apply still finishes the save; reopened meanwhile, Apply waits', async () => {
  const reply = Promise.withResolvers<unknown>()
  api.setModelAssignment.mockReturnValueOnce(reply.promise)
  renderPill()
  let dialog = await openPicker()

  await choose(dialog, 'Model', 'gemini-2.5-flash')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
  await closePicker(dialog)

  dialog = await openPicker()
  expect(within(dialog).getByRole('button', { name: 'Applying...' }).hasAttribute('disabled')).toBe(true)
  await closePicker(dialog)

  await act(async () => reply.resolve(assigned({ model: 'gemini-2.5-flash', provider: 'google' })))

  await waitFor(() => expect(researchRow()).toMatchObject({ model: 'gemini-2.5-flash', provider: 'google' }))
  expect($notifications.get().some(item => item.kind === 'success')).toBe(true)
  expect(api.setModelAssignment).toHaveBeenCalledOnce()
})

it('an expensive-model question answered after the picker closed: yes saves it, no saves nothing', async () => {
  for (const accept of [true, false]) {
    api.setModelAssignment.mockResolvedValueOnce({ confirm_message: 'Pricey model', confirm_required: true, ok: false })
    renderPill()
    const dialog = await openPicker()

    await choose(dialog, 'Model', 'gemini-2.5-flash')
    fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
    await waitFor(() => expect(confirmToast()).toBeTruthy())
    await closePicker(dialog)

    await act(async () => (accept ? confirmToast()?.action?.onClick() : confirmToast()?.onDismiss?.()))

    if (accept) {
      await waitFor(() => expect(researchRow()?.model).toBe('gemini-2.5-flash'))
      expect(api.setModelAssignment).toHaveBeenLastCalledWith(
        expect.objectContaining({ confirm_expensive_model: true, model: 'gemini-2.5-flash' }),
        OWNER
      )
    } else {
      await waitFor(() => expect(screen.getByRole('button', { name: PILL })).toBeTruthy())
      expect(api.setModelAssignment).toHaveBeenCalledOnce()
      expect(researchRow()?.model).toBe('gemini-3.1-pro')
    }

    cleanup()
    clearNotifications()
    vi.clearAllMocks()
    disk.set('research', { model: 'gemini-3.1-pro', provider: 'google' })
    $profiles.set(listed().profiles)
  }
})

it("stages reasoning until Apply, then writes only the owning agent's reasoning default", async () => {
  renderPill()
  const dialog = await openPicker()
  await choose(dialog, 'Reasoning', 'High')
  expect(within(dialog).getByRole('combobox', { name: 'Reasoning' }).textContent).toBe('High')
  expect(api.saveHermesConfig).not.toHaveBeenCalled()

  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
  await waitFor(() => expect(api.saveHermesConfig).toHaveBeenCalledWith({ agent: { reasoning_effort: 'high' } }, OWNER))
  expect(api.saveHermesConfig).toHaveBeenCalledOnce()
  expect(api.setModelAssignment).not.toHaveBeenCalled()
})

it('assigns the picked model before it saves the staged reasoning, even if closed mid-Apply', async () => {
  const reply = Promise.withResolvers<unknown>()
  api.setModelAssignment.mockReturnValueOnce(reply.promise)
  renderPill()
  const dialog = await openPicker()
  await choose(dialog, 'Model', 'gemini-2.5-flash')
  await choose(dialog, 'Reasoning', 'High')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
  await waitFor(() => expect(api.setModelAssignment).toHaveBeenCalledOnce())
  const wroteBeforeAssignment = api.saveHermesConfig.mock.calls.length
  const reasoningWasLocked = within(dialog).getByRole('combobox', { name: 'Reasoning' }).matches(':disabled')
  await closePicker(dialog)
  await act(async () => reply.resolve(assigned({ model: 'gemini-2.5-flash', provider: 'google' })))
  await waitFor(() => expect(researchRow()?.model).toBe('gemini-2.5-flash'))
  expect(wroteBeforeAssignment).toBe(0)
  expect(reasoningWasLocked).toBe(true)
  expect(api.saveHermesConfig.mock.calls).toEqual([[{ agent: { reasoning_effort: 'high' } }, OWNER]])
})

it('a declined model confirmation writes no defaults and leaves the reasoning staged', async () => {
  api.setModelAssignment.mockResolvedValueOnce({ confirm_message: 'Pricey model', confirm_required: true, ok: false })
  renderPill()
  const dialog = await openPicker()
  await choose(dialog, 'Model', 'gemini-2.5-flash')
  await choose(dialog, 'Reasoning', 'High')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
  await waitFor(() => expect(confirmToast()).toBeTruthy())
  await act(async () => confirmToast()?.onDismiss?.())

  expect(api.saveHermesConfig).not.toHaveBeenCalled()
  expect(within(dialog).getByRole('combobox', { name: 'Reasoning' }).textContent).toBe('High')
  expect(within(dialog).getByRole('button', { name: 'Apply' }).matches(':disabled')).toBe(false)
})

it('locks the picker during a defaults-only write and rolls back the cache on failure, not the draft', async () => {
  const reply = Promise.withResolvers<unknown>()
  api.saveHermesConfig.mockReturnValueOnce(reply.promise)
  renderPill()
  const dialog = await openPicker()
  await choose(dialog, 'Reasoning', 'High')
  const reasoning = within(dialog).getByRole('combobox', { name: 'Reasoning' })
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))
  const cache = () => queryClient.getQueryData(hermesConfigKey(OWNER))
  const optimistic = cache()
  const locked = ['Provider', 'Model', 'Reasoning'].every(name =>
    within(dialog).getByRole('combobox', { name }).matches(':disabled')
  )
  await act(async () => reply.reject(new Error('Config write failed')))

  expect(optimistic).toMatchObject({ agent: { reasoning_effort: 'high' } })
  expect(locked).toBe(true)
  expect(cache()).toMatchObject({ agent: { reasoning_effort: 'medium' } })
  expect(reasoning.textContent).toBe('High')
  expect($notifications.get()).toContainEqual(expect.objectContaining({ kind: 'error' }))
  expect(api.setModelAssignment).not.toHaveBeenCalled()
})

it('discards staged reasoning when the picker closes without Apply', async () => {
  renderPill()
  let dialog = await openPicker()
  await choose(dialog, 'Reasoning', 'High')
  await closePicker(dialog)

  dialog = await openPicker()
  const reasoning = await within(dialog).findByRole('combobox', { name: 'Reasoning' })
  expect(reasoning.textContent).toBe('Medium')
  expect(api.saveHermesConfig).not.toHaveBeenCalled()
})

it('a switch that leaves auxiliary tasks on another provider warns, without a reset on the card', async () => {
  api.setModelAssignment.mockResolvedValueOnce({
    ...assigned({ model: 'lab-large', provider: 'lab' }),
    stale_aux: [{ model: 'x', provider: 'google', task: 'vision' }]
  })
  renderPill()
  const dialog = await openPicker()

  await choose(dialog, 'Provider', 'Lab')
  await choose(dialog, 'Model', 'lab-large')
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))

  await waitFor(() => expect($notifications.get().some(item => item.kind === 'warning')).toBe(true))
  expect(within(dialog).queryByRole('button', { name: /reset/i })).toBeNull()
  expect(api.setModelAssignment).toHaveBeenCalledOnce()
})

it("the saved provider lost its key: not signed in, no Apply, and the button opens the agent's Settings → Model", async () => {
  // The catalog's real shape for it: the configured-current row, unauthenticated, still listing the saved model.
  api.getGlobalModelOptions.mockResolvedValue({
    providers: [{ ...GOOGLE, authenticated: false, models: ['gemini-3.1-pro'], source: 'configured-current' }, LAB]
  })
  renderPill()
  const dialog = await openPicker()

  expect(
    await within(dialog).findByText("Google isn't signed in for this agent. Check it in the agent's settings.")
  ).toBeTruthy()
  expect(within(dialog).queryByRole('button', { name: 'Apply' })).toBeNull()
  expect(dialog.querySelector('input[type="password"]')).toBeNull()

  fireEvent.click(within(dialog).getByRole('button', { name: 'Open agent settings' }))

  await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
  const route = new URL(screen.getByLabelText('route').textContent ?? '', 'http://x')
  expect(route.pathname).toBe('/settings')
  expect(Object.fromEntries(route.searchParams)).toEqual({
    agentProfile: 'research',
    connection: 'local',
    panel: 'settings',
    tab: 'config:model'
  })
  expect(api.setEnvVar).not.toHaveBeenCalled()
  expect(onboarding.startManualProviderOAuth).not.toHaveBeenCalled()
  expect(onboarding.startManualOnboarding).not.toHaveBeenCalled()
})

it('the saved provider is missing from the catalog (excluded or unknown): not available, not a credential problem', async () => {
  api.getGlobalModelOptions.mockResolvedValue({ providers: [LAB] })
  renderPill()
  const dialog = await openPicker()

  expect(
    await within(dialog).findByText("google isn't available for this agent. Check it in the agent's settings.")
  ).toBeTruthy()
  expect(within(dialog).queryByText(/signed in/)).toBeNull()
  expect(within(dialog).queryByRole('button', { name: 'Apply' })).toBeNull()
})

it('while an Apply is in flight, Provider and Model are locked like Apply, until its re-read settles', async () => {
  const reply = Promise.withResolvers<unknown>()
  const reread = Promise.withResolvers<ReturnType<typeof listed>>()
  api.setModelAssignment.mockReturnValueOnce(reply.promise)
  // The post-save profile-list read, held at the transport.
  transport.mockReturnValueOnce(reread.promise)
  renderPill()
  const dialog = await openPicker()
  const locked = () =>
    ['Provider', 'Model'].map(name => within(dialog).getByRole('combobox', { name }).matches(':disabled'))

  await choose(dialog, 'Model', 'gemini-2.5-flash')
  expect(locked()).toEqual([false, false])
  fireEvent.click(within(dialog).getByRole('button', { name: 'Apply' }))

  await waitFor(() => expect(locked()).toEqual([true, true]))
  await act(async () => reply.resolve(assigned({ model: 'gemini-2.5-flash', provider: 'google' })))
  // Saved, and the card already shows the receipt, but the re-read has not answered: still locked.
  await waitFor(() => expect(researchRow()?.model).toBe('gemini-2.5-flash'))
  expect(locked()).toEqual([true, true])

  await act(async () => reread.resolve(listed()))
  await waitFor(() => expect(locked()).toEqual([false, false]))
})

it('with no provider set up at all, the picker still says why and hands off', async () => {
  api.getGlobalModelInfo.mockResolvedValue({ model: '', provider: '' })
  api.getGlobalModelOptions.mockResolvedValue({ providers: [] })
  renderPill('')
  const dialog = await openPicker("Choose model, Research's default model")

  expect(
    await within(dialog).findByText("No provider is signed in for this agent. Check the agent's settings.")
  ).toBeTruthy()
  expect(within(dialog).getByRole('button', { name: 'Open agent settings' })).toBeTruthy()
})

it('a catalog read that fails says the models could not load, not that a provider needs setup', async () => {
  api.getGlobalModelOptions.mockRejectedValue(new Error('503 Restart required'))
  renderPill()
  fireEvent.click(screen.getByRole('button', { name: PILL }))
  const dialog = await screen.findByRole('dialog', { name: PILL })

  expect(await within(dialog).findByRole('alert')).toHaveProperty('textContent', 'Could not load models')
  expect(within(dialog).queryByText(/signed in|available/)).toBeNull()
  expect(within(dialog).queryByRole('button', { name: 'Open agent settings' })).toBeNull()
  expect(within(dialog).queryByRole('button', { name: 'Apply' })).toBeNull()
})
