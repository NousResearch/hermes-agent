import { QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DelegationModelRoute } from '@/api/delegation'
import type { HermesApiRequest } from '@/global'
import type { ProfileScope } from '@/hermes'
import { queryClient } from '@/lib/query-client'
import { $shellChoice } from '@/store/shell-variant'
import { stubMenuDomApis, stubResizeObserver } from '@/test/jsdom'

import { type SettingsOwner, SettingsOwnerContext } from '../profile-scope'

import { ModelRouteDialog } from './model-route-dialog'
import { ModelRoutesEditor } from './model-routes'

const provider = (slug: string, name: string, models: string[]) => ({ slug, name, models })

const MAIN = [
  provider('openai-codex', 'OpenAI Codex', ['gpt-6.3-astra', 'gpt-6.2-sol']),
  provider('local', 'Local', ['qwen4-35b-a3b'])
]

const requests: HermesApiRequest[] = []

beforeEach(() => {
  stubMenuDomApis()
  stubResizeObserver()
  queryClient.clear()
  requests.length = 0
  window.hermesDesktop = {
    ...window.hermesDesktop,
    api: async (request: HermesApiRequest) => {
      requests.push(request)

      if (!request.path.startsWith('/api/model/options')) {
        throw new Error('404: Not Found')
      }

      // Each profile's catalog carries one provider named after it.
      const owner = `${request.connectionId ?? ''}/${request.profile ?? ''}`

      return { providers: [...structuredClone(MAIN), provider(`only-${owner}`, `Only ${owner}`, ['m'])] }
    }
  } as typeof window.hermesDesktop
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
})

const BASE: DelegationModelRoute = {
  name: 'deep',
  description: 'Hard work',
  provider: 'openai-codex',
  model: 'gpt-6.3-astra'
}
const SOL = { provider: 'openai-codex', model: 'gpt-6.2-sol' }
const QWEN = { provider: 'local', model: 'qwen4-35b-a3b', base_url: 'http://gw:8080/v1', api_key: '${GW_KEY}' }

interface MountOptions {
  scope?: ProfileScope
  owner?: SettingsOwner
}

function mount(route: DelegationModelRoute | null, { scope = 'work', owner }: MountOptions = {}) {
  const onSave = vi.fn(async (_route: DelegationModelRoute) => true)
  const onClose = vi.fn()

  const view = render(
    <QueryClientProvider client={queryClient}>
      <SettingsOwnerContext.Provider value={owner}>
        <ModelRouteDialog onClose={onClose} onSave={onSave} route={route} routeKeys={[]} scope={scope} taken={[]} />
      </SettingsOwnerContext.Provider>
    </QueryClientProvider>
  )

  return { onClose, onSave, view }
}

const section = () => within(globalThis.document.querySelector('[data-slot="route-fallbacks"]') as HTMLElement)
const removeButtons = () => screen.queryAllByRole('button', { name: 'Remove' })
const add = () => fireEvent.click(screen.getByRole('button', { name: 'Add fallback' }))

async function pick(label: string, option: string) {
  fireEvent.click(screen.getByRole('combobox', { name: label }))
  fireEvent.click(await screen.findByRole('option', { name: option }))
}

async function save(onSave: ReturnType<typeof mount>['onSave']) {
  fireEvent.click(screen.getByRole('button', { name: /Save route|Create route/ }))
  await waitFor(() => expect(onSave).toHaveBeenCalled())

  return onSave.mock.calls.at(-1)![0]
}

describe('model route dialog: Fallback models', () => {
  it.each([
    ['redesign', true],
    ['classic', false]
  ])('renders standard bordered form controls with no nested page card in the %s shell', (_shell, redesign) => {
    $shellChoice.set(redesign)
    mount({ ...BASE, fallback_providers: [SOL, QWEN] })

    const root = globalThis.document.querySelector('[data-slot="route-fallbacks"]')
    expect(root).not.toBeNull()
    expect(root?.querySelector('[data-slot="portal-section"]')).toBeNull()
    expect(root?.querySelector('[data-slot="portal-card"]')).toBeNull()
    expect(root?.querySelector('.fallback-models-card')).toBeNull()

    const primaryProvider = globalThis.document.getElementById('delegation-route-provider')
    const fallbackProvider = screen.getByRole('combobox', { name: 'Fallback 1 Provider' })
    const fallbackModel = screen.getByRole('combobox', { name: 'Fallback 1 Model' })

    expect(primaryProvider?.classList.contains('desktop-input-chrome')).toBe(true)
    expect(fallbackProvider.classList.contains('desktop-input-chrome')).toBe(true)
    expect(fallbackModel.classList.contains('desktop-input-chrome')).toBe(true)
    expect(fallbackProvider.classList.contains('fallback-models-select')).toBe(false)
    expect(fallbackModel.classList.contains('fallback-models-select')).toBe(false)
    expect(fallbackProvider.getAttribute('data-field-size')).toBe(primaryProvider?.getAttribute('data-field-size'))
    expect(fallbackModel.getAttribute('data-field-size')).toBe(primaryProvider?.getAttribute('data-field-size'))

    expect(section().getAllByRole('heading', { name: 'Fallback models' })).toHaveLength(1)
    expect(section().getByText('2 configured')).toBeTruthy()
    expect(section().getByText(/Backup provider and model pairs/)).toBeTruthy()
    // The Settings › Models anchor stays unique on the page behind the dialog.
    expect(globalThis.document.getElementById('setting-field-fallback_providers')).toBeNull()
  })

  it('shows a stored chain', async () => {
    mount({ ...BASE, fallback_providers: [SOL, QWEN] })

    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toContain('OpenAI Codex')
    )
    expect(screen.getByRole('combobox', { name: 'Fallback 1 Model' }).textContent).toContain('gpt-6.2-sol')
    expect(screen.getByRole('combobox', { name: 'Fallback 2 Provider' }).textContent).toContain('Local')
    expect(screen.getByRole('combobox', { name: 'Fallback 2 Model' }).textContent).toContain('qwen4-35b-a3b')
  })

  it('saves added, reordered and removed rows with their extra keys', async () => {
    const { onSave } = mount({ ...BASE, fallback_providers: [SOL, QWEN] })

    add()
    await pick('Fallback 3 Provider', 'OpenAI Codex')
    await pick('Fallback 3 Model', 'gpt-6.3-astra')
    fireEvent.click(screen.getByRole('button', { name: 'Move fallback 2 up' }))
    fireEvent.click(removeButtons()[1])

    expect((await save(onSave)).fallback_providers).toEqual([
      QWEN,
      { provider: 'openai-codex', model: 'gpt-6.3-astra' }
    ])
  })

  it('keeps the surviving fallback identity when its model changes to the deleted model', async () => {
    const first = { ...SOL, api_key: '***', _fallback_key_id: 'first' }
    const second = { ...first, model: 'gpt-6.3-astra', _fallback_key_id: 'second' }
    const { onSave } = mount({ ...BASE, fallback_providers: [first, second] })

    await waitFor(() => expect(screen.getByLabelText('Fallback 1 Provider').textContent).toContain('OpenAI Codex'))
    fireEvent.click(removeButtons()[1])
    await pick('Fallback 1 Model', second.model)

    expect((await save(onSave)).fallback_providers).toEqual([{ ...first, model: second.model }])
  })

  it('sends an unedited chain back exactly as stored', async () => {
    const stored = [QWEN, 'openai-codex/gpt-6.2-sol', { model: 'half', base_url: 'http://x' }]
    const { onSave } = mount({ ...BASE, fallback_providers: stored })

    await screen.findByText('Local')

    expect((await save(onSave)).fallback_providers).toBe(stored)
  })

  it.each([
    ['absent', undefined],
    ['empty', []]
  ])('leaves an %s chain as it was after a row is added and removed', async (_label, stored) => {
    const { onSave } = mount(stored ? { ...BASE, fallback_providers: stored } : BASE)

    add()
    fireEvent.click(removeButtons()[0])
    const saved = await save(onSave)

    expect('fallback_providers' in saved).toBe(stored !== undefined)
    expect(saved.fallback_providers).toEqual(stored)
  })

  it('sends [] once the last stored row is removed', async () => {
    const { onSave } = mount({ ...BASE, fallback_providers: [SOL] })

    fireEvent.click(removeButtons()[0])

    expect((await save(onSave)).fallback_providers).toEqual([])
  })

  it('shows a legacy single-mapping fallback, preserves it untouched, edits it with extra keys, and clears to []', async () => {
    const mapping = { ...QWEN, _fallback_key_id: 'single-key', transport: 'responses' }
    const { onSave, view } = mount({ ...BASE, fallback_providers: mapping })

    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toContain('Local')
    )
    expect(screen.getByRole('combobox', { name: 'Fallback 1 Model' }).textContent).toContain('qwen4-35b-a3b')
    expect(section().getByText('1 configured')).toBeTruthy()
    expect((await save(onSave)).fallback_providers).toBe(mapping)
    view.unmount()

    const edited = mount({ ...BASE, fallback_providers: mapping })
    await waitFor(() =>
      expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toContain('Local')
    )
    await pick('Fallback 1 Model', 'Custom model…')
    fireEvent.change(screen.getByRole('textbox', { name: 'Fallback 1 Model' }), { target: { value: 'qwen4-next' } })
    expect((await save(edited.onSave)).fallback_providers).toEqual([{ ...mapping, model: 'qwen4-next' }])
    edited.view.unmount()

    const cleared = mount({ ...BASE, fallback_providers: mapping })
    fireEvent.click(removeButtons()[0])
    expect((await save(cleared.onSave)).fallback_providers).toEqual([])
    cleared.view.unmount()

    const blank = mount({ ...BASE, fallback_providers: {} })
    expect(section().getByText('None')).toBeTruthy()
    expect(removeButtons()).toHaveLength(0)
    add()
    fireEvent.click(removeButtons()[0])
    expect((await save(blank.onSave)).fallback_providers).toEqual({})
  })

  it('blocks the save on a half-filled row until it is completed, and ignores a blank one', async () => {
    const { onSave } = mount(BASE)

    add()
    add()
    await pick('Fallback 1 Provider', 'OpenAI Codex')
    fireEvent.click(screen.getByRole('button', { name: 'Save route' }))

    expect(section().getByText('Required')).toBeTruthy()
    expect(onSave).not.toHaveBeenCalled()

    await pick('Fallback 1 Model', 'gpt-6.2-sol')
    expect(section().queryByText('Required')).toBeNull()
    expect((await save(onSave)).fallback_providers).toEqual([SOL])
  })

  it('adds and removes a row without submitting the form', async () => {
    const { onSave } = mount({ ...BASE, fallback_providers: [SOL, QWEN] })
    const submit = vi.fn()
    globalThis.document.querySelector('[data-slot="delegation-route-dialog"] form')!.addEventListener('submit', submit)

    add()
    expect(removeButtons()).toHaveLength(3)
    fireEvent.click(removeButtons()[0])

    expect(removeButtons()).toHaveLength(2)
    expect(submit).not.toHaveBeenCalled()
    expect(onSave).not.toHaveBeenCalled()
  })

  it('keeps every row when Enter is pressed in the Name field', async () => {
    const { onSave } = mount({ ...BASE, fallback_providers: [SOL, QWEN] })
    const name = globalThis.document.getElementById('delegation-route-name') as HTMLInputElement

    // jsdom has no implicit submission: Enter clicks the form's first submit button, as browsers do.
    const submitter = name.form!.querySelector<HTMLButtonElement>('button:not([type="button"])')!
    fireEvent.click(submitter)

    expect(removeButtons()).toHaveLength(2)
    await waitFor(() => expect(onSave).toHaveBeenCalledTimes(1))
    expect(onSave.mock.calls[0][0].fallback_providers).toEqual([SOL, QWEN])
  })

  it('does not submit when Enter chooses "Custom model…" in a row', async () => {
    mount({ ...BASE, fallback_providers: [SOL] })
    await pick('Fallback 1 Model', 'Custom model…')

    // The keypress of the Enter that chose the item lands in the input it opened; uncancelled, it submits the form.
    const input = screen.getByRole('textbox', { name: 'Fallback 1 Model' })
    expect(fireEvent.keyPress(input, { key: 'Enter', charCode: 13 })).toBe(false)
  })

  it('leaves only the custom model input on the first Escape, and keeps the draft', async () => {
    const { onClose } = mount({ ...BASE, fallback_providers: [SOL] })
    const description = globalThis.document.getElementById('delegation-route-description') as HTMLTextAreaElement
    fireEvent.change(description, { target: { value: 'Edited' } })
    await pick('Fallback 1 Model', 'Custom model…')

    fireEvent.keyDown(screen.getByRole('textbox', { name: 'Fallback 1 Model' }), { key: 'Escape', code: 'Escape' })

    expect(onClose).not.toHaveBeenCalled()
    expect(screen.queryByRole('textbox', { name: 'Fallback 1 Model' })).toBeNull()
    expect(description.value).toBe('Edited')

    fireEvent.keyDown(description, { key: 'Escape', code: 'Escape' })
    expect(onClose).toHaveBeenCalledTimes(1)
  })

  it('names a stored provider the catalog lacks, and keeps it on an unedited save', async () => {
    const office = { provider: 'custom:office', model: 'office-1', base_url: 'http://office:8080/v1' }
    const { onSave } = mount({ ...BASE, fallback_providers: [office] })
    await screen.findAllByText('OpenAI Codex')

    expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toContain('custom:office')
    expect((await save(onSave)).fallback_providers).toEqual([office])
  })

  it('loads the provider list of the profile the dialog edits', async () => {
    const options = () => screen.queryAllByRole('option').map(option => option.textContent)

    async function offered(mountOptions: MountOptions) {
      const { view } = mount({ ...BASE, fallback_providers: [SOL] }, mountOptions)

      await waitFor(() =>
        expect(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }).textContent).toContain('OpenAI Codex')
      )
      fireEvent.click(screen.getByRole('combobox', { name: 'Fallback 1 Provider' }))
      await screen.findAllByRole('option')
      const names = options()
      view.unmount()

      return names.filter(name => name?.startsWith('Only '))
    }

    expect(await offered({ scope: 'alpha' })).toEqual(['Only /alpha'])
    expect(await offered({ scope: 'beta' })).toEqual(['Only /beta'])
    expect(await offered({ scope: 'alpha', owner: { connectionId: 'homelab', profile: 'ops' } })).toEqual([
      'Only homelab/ops'
    ])
  })
})

describe('model routes list: fallback chain', () => {
  it('reads model → fallbacks on the facts line, and only the model without a list', () => {
    render(
      <ModelRoutesEditor
        providerNames={new Map([['openai-codex', 'OpenAI Codex']])}
        routeKeys={[]}
        routes={{
          options: [
            { ...BASE, fallback_providers: [SOL, QWEN] },
            { ...BASE, name: 'single', fallback_providers: [SOL] },
            { ...BASE, name: 'plain' },
            { ...BASE, name: 'none', fallback_providers: [] }
          ],
          default: 'deep'
        }}
        scope="work"
      />
    )

    expect(screen.getByText('OpenAI Codex · gpt-6.3-astra → gpt-6.2-sol → qwen4-35b-a3b')).toBeTruthy()
    expect(screen.getByText('OpenAI Codex · gpt-6.3-astra → gpt-6.2-sol')).toBeTruthy()
    expect(screen.getAllByText('OpenAI Codex · gpt-6.3-astra')).toHaveLength(2)
  })
})
