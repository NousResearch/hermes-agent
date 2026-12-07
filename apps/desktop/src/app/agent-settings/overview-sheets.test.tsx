import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { ChoiceSheet, ModelSheet, NameColorSheet, RoutinesSheet } from './overview-sheets'

const persistAppearance = vi.hoisted(() => vi.fn())
const modelOptions = vi.hoisted(() => ({ current: { providers: [] as { models?: string[]; name: string; slug: string }[] } }))

vi.mock('@/hermes', async importOriginal => ({
  ...(await importOriginal<object>()),
  getGlobalModelOptions: vi.fn(async () => modelOptions.current)
}))

vi.mock('@/store/portal-agent-avatar-sync', () => ({
  persistPortalAgentAppearance: persistAppearance,
  syncProfileAvatarFromGateway: vi.fn(async () => {})
}))

vi.mock('./use-config-field-save', () => ({
  useConfigFieldSave: () => ({
    config: { data: {}, refetch: vi.fn() },
    get: () => undefined,
    saveFields: vi.fn()
  })
}))

const routineQuery = {
  data: [] as unknown[],
  isError: false,
  isPending: false,
  refetch: vi.fn()
}

vi.mock('../routines/agent-routines', () => ({
  useAgentRoutineList: () => routineQuery,
  useRoutinesPageLinks: () => ({ create: vi.fn(), open: vi.fn() }),
  useScheduleWords: () => () => 'Every day at 8:00 AM'
}))

afterEach(() => {
  cleanup()
  persistAppearance.mockReset()
})

beforeEach(() => {
  routineQuery.data = []
  routineQuery.isError = false
  routineQuery.isPending = false
  routineQuery.refetch.mockReset()
})

describe('choice sheet', () => {
  it('retries the empty Default value after a failed save', async () => {
    const onSelect = vi.fn().mockRejectedValueOnce(new Error('nope')).mockResolvedValueOnce(undefined)

    render(
      <ChoiceSheet
        description="Style"
        onClose={() => {}}
        onSelect={onSelect}
        options={[
          { label: 'Default', value: '' },
          { label: 'Concise', value: 'concise' }
        ]}
        title="Conversation style"
        value="concise"
      />
    )

    fireEvent.click(screen.getByRole('radio', { name: 'Default' }))
    expect(await screen.findByText('Couldn’t save. Your change was reverted.')).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))

    expect(onSelect).toHaveBeenNthCalledWith(1, '')
    expect(onSelect).toHaveBeenNthCalledWith(2, '')
  })

  it('offers More settings as the one-click way to the full editor', () => {
    function Probe() {
      return <span data-testid="location">{`${useLocation().pathname}${useLocation().search}`}</span>
    }

    render(
      <MemoryRouter initialEntries={['/settings?tab=config:voice']}>
        <ChoiceSheet
          description="Voice"
          moreHref="/settings?tab=config:voice&full=1&agentProfile=default"
          onClose={() => {}}
          onSelect={async () => {}}
          options={[{ label: 'OpenAI', value: 'openai' }]}
          title="Voice"
          value="openai"
        />
        <Probe />
      </MemoryRouter>
    )

    fireEvent.click(screen.getByRole('button', { name: 'More settings' }))
    expect(screen.getByTestId('location').textContent).toBe(
      '/settings?tab=config:voice&full=1&agentProfile=default'
    )
  })
})

describe('model sheet', () => {
  function mount() {
    const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

    return render(
      <QueryClientProvider client={client}>
        <MemoryRouter initialEntries={['/settings?tab=config:model']}>
          <ModelSheet onClose={() => {}} owner={{ connectionId: 'local', profile: 'default' }} />
        </MemoryRouter>
      </QueryClientProvider>
    )
  }

  afterEach(() => {
    modelOptions.current = { providers: [] }
  })

  it('says there are no models instead of showing an endless skeleton', async () => {
    modelOptions.current = { providers: [] }
    mount()

    expect(await screen.findByText('No models are available yet.')).toBeTruthy()
    expect(screen.getByRole('button', { name: 'AI providers & keys' })).toBeTruthy()
    expect(window.document.querySelector('[aria-busy="true"]')).toBeNull()
  })

  it('links to the full model editor when models exist', async () => {
    modelOptions.current = { providers: [{ models: ['gpt-5'], name: 'OpenAI', slug: 'openai' }] }
    mount()

    expect(await screen.findByRole('button', { name: 'More settings' })).toBeTruthy()
  })
})

describe('routines sheet', () => {
  function Probe() {
    return <span data-testid="location">{useLocation().pathname}</span>
  }

  const mount = () =>
    render(
      <MemoryRouter initialEntries={['/settings?agentProfile=default']}>
        <RoutinesSheet onClose={() => {}} owner={{ connectionId: 'local', profile: 'default' }} />
        <Probe />
      </MemoryRouter>
    )

  it('goes to the Routines page, not the create dialog', () => {
    mount()
    fireEvent.click(screen.getByRole('button', { name: 'Go to Routines' }))
    expect(screen.getByTestId('location').textContent).toBe('/cron')
  })

  it('shows loading and error states separately from the empty state', () => {
    routineQuery.isPending = true
    const view = mount()
    expect(screen.queryByText('No routines yet.')).toBeNull()
    view.unmount()

    routineQuery.isPending = false
    routineQuery.isError = true
    mount()
    expect(screen.getByRole('alert').textContent).toContain('Couldn’t load this list.')
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(routineQuery.refetch).toHaveBeenCalledOnce()
  })
})

describe('name and color sheet', () => {
  it('puts the swatch back and retries the failed appearance write', async () => {
    persistAppearance.mockRejectedValueOnce(new Error('gateway down')).mockResolvedValueOnce(undefined)

    render(
      <NameColorSheet
        onClose={() => {}}
        owner={{ connectionId: 'local', profile: 'default' }}
        profile={{
          has_env: false,
          is_default: true,
          model: null,
          name: 'default',
          path: '/t/default',
          provider: null,
          skill_count: 0
        }}
      />
    )

    const swatches = [...window.document.querySelectorAll<HTMLButtonElement>('.agent-sheet-swatch')]
    const before = swatches.find(button => button.getAttribute('aria-pressed') === 'true')!
    const next = swatches.find(button => button.getAttribute('aria-pressed') !== 'true')!
    fireEvent.click(next)

    expect(await screen.findByText('Couldn’t save. Your change was reverted.')).toBeTruthy()
    expect(before.getAttribute('aria-pressed')).toBe('true')
    fireEvent.click(screen.getByRole('button', { name: 'Try again' }))
    expect(persistAppearance).toHaveBeenCalledTimes(2)
  })

  it('keeps the 256-artwork avatar picker beside the name and colour', () => {
    render(
      <NameColorSheet
        onClose={() => {}}
        owner={{ connectionId: 'local', profile: 'default' }}
        profile={{
          has_env: false,
          is_default: true,
          model: null,
          name: 'default',
          path: '/t/default',
          provider: null,
          skill_count: 0
        }}
      />
    )

    expect(screen.getByRole('button', { name: 'Choose artwork' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Upload photo' })).toBeTruthy()
    expect(window.document.querySelectorAll('.agent-sheet-swatch')).toHaveLength(8)
  })
})
