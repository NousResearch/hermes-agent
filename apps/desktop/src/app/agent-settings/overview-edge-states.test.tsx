import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import type { DesktopAgentRoster } from '@/global'
import { $fleetRoster, refreshFleetRoster } from '@/store/fleet-roster'
import type * as FleetRoster from '@/store/fleet-roster'
import { reconnectSecondaryGateways } from '@/store/gateway'
import type * as Gateway from '@/store/gateway'
import { registerGatewayReconnect } from '@/store/gateway-reconnect'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $gatewayState } from '@/store/session'
import type { SkillInfo, ToolsetInfo } from '@/types/hermes'

import type * as ToolsetsData from '../capabilities/toolsets/toolsets-data'

import { AgentOverview } from './overview'

interface QueryState<T> {
  data?: T
  isError: boolean
  isPending: boolean
  refetch: ReturnType<typeof vi.fn>
}

const state = vi.hoisted(() => ({
  config: {} as { data?: Record<string, unknown>; isError: boolean; refetch: ReturnType<typeof vi.fn> },
  connectors: {} as { failed: boolean; retry: ReturnType<typeof vi.fn>; value?: number },
  plugins: {} as { failed: boolean; retry: ReturnType<typeof vi.fn>; value?: number },
  skills: {} as QueryState<SkillInfo[]>,
  tools: {} as QueryState<ToolsetInfo[]>
}))

vi.mock('@/app/chat/sidebar/portal/portal-agent-screen', () => ({
  AgentScreenThumbnail: () => null,
  useAgentScreen: () => ({ bot: {}, open: vi.fn(), says: undefined, tone: 'unsupported' }),
  useStartScreen: () => ({ start: vi.fn(), starting: false })
}))
vi.mock('@/app/chat/sidebar/simplified-bot-chat-row', () => ({ useBotModeLoaded: () => false }))
vi.mock('../chat/sidebar/use-simplified-agents', () => ({ useSimplifiedAgents: () => ({ agents: [] }) }))
vi.mock('../capabilities/capability-counts', () => ({
  useConnectorsCount: () => state.connectors,
  usePluginsCount: () => state.plugins
}))
vi.mock('../capabilities/skills/skills-data', () => ({ useSkillsQuery: () => state.skills }))
vi.mock('../capabilities/toolsets/toolsets-data', async importOriginal => ({
  ...(await importOriginal<typeof ToolsetsData>()),
  useToolsetsQuery: () => state.tools
}))
vi.mock('../hooks/use-config-record', () => ({ useHermesConfigRecord: () => state.config }))
vi.mock('./overview-actions', () => ({ AgentOverviewActions: () => null }))
vi.mock('./default-agent', () => ({ useIsDefaultAgent: () => false }))
vi.mock('./data', async importOriginal => ({
  ...(await importOriginal<Record<string, unknown>>()),
  getAgentMessaging: vi.fn(async () => ({ platforms: [] })),
  getAgentRoutines: vi.fn(async () => [])
}))
vi.mock('@/store/fleet-roster', async importOriginal => ({
  ...(await importOriginal<typeof FleetRoster>()),
  refreshFleetRoster: vi.fn(async () => undefined)
}))
vi.mock('@/store/gateway', async importOriginal => ({
  ...(await importOriginal<typeof Gateway>()),
  reconnectSecondaryGateways: vi.fn()
}))

const owner = { connectionId: 'homelab', profile: 'research' }

const roster = (reachable: boolean): DesktopAgentRoster => ({
  agents: [],
  sources: [{ connectionId: 'homelab', kind: 'remote' as never, label: 'Homelab', reachable }]
})

const query = <T,>(data?: T, isError = false): QueryState<T> => ({
  data,
  isError,
  isPending: data === undefined && !isError,
  refetch: vi.fn(async () => undefined)
})

const toolset = (name: string, enabled: boolean, configured: boolean): ToolsetInfo => ({
  configured,
  description: '',
  enabled,
  label: name,
  name,
  tools: [`${name}_tool`]
})

function mount(onOpenChat = vi.fn(), target: { connectionId: string; profile: string } = owner) {
  const client = new QueryClient({ defaultOptions: { queries: { retry: false } } })

  const wrapper = ({ children }: { children: ReactNode }) => (
    <QueryClientProvider client={client}>
      <MemoryRouter>{children}</MemoryRouter>
    </QueryClientProvider>
  )

  return render(<AgentOverview onClose={vi.fn()} onOpenChat={onOpenChat} owner={target} />, { wrapper })
}

/** The Overview row whose title is `title`, wherever it sits. */
const rowOf = (title: string) =>
  screen.getByText(title, { selector: '.agent-overview-row-title' }).closest('.agent-overview-row') as HTMLElement

beforeEach(() => {
  $gatewayState.set('open')
  $fleetRoster.set(roster(true))
  state.config = { data: { model: 'gpt-x' }, isError: false, refetch: vi.fn(async () => undefined) }
  state.connectors = { failed: false, retry: vi.fn(), value: 2 }
  state.plugins = { failed: false, retry: vi.fn(), value: 1 }
  state.skills = query<SkillInfo[]>([{ category: 'x', description: '', enabled: true, name: 'notes' }])
  state.tools = query<ToolsetInfo[]>([toolset('web', true, true)])
})

afterEach(() => {
  cleanup()
  vi.clearAllMocks()
  $fleetRoster.set(null)
})

describe('agent Overview · machine offline', () => {
  it('shows one assertive notice with Retry, hides New chat, and leaves rows as labels that do not open', () => {
    $fleetRoster.set(roster(false))
    mount()

    const notice = screen.getByRole('alert')

    expect(notice.textContent).toContain('Homelab is offline')
    expect(screen.queryByRole('button', { name: 'Chat with agent' })).toBeNull()

    // Labels stay; nothing opens and no stale value shows.
    const skills = rowOf('Skills')

    expect(skills.tagName).not.toBe('BUTTON')
    expect(skills.querySelector('.agent-overview-row-value')).toBeNull()
    expect(screen.queryByRole('button', { name: /Skills/ })).toBeNull()
    expect(screen.queryByRole('button', { name: /AI model/ })).toBeNull()

    fireEvent.click(within(notice).getByRole('button', { name: 'Retry' }))
    expect(refreshFleetRoster).toHaveBeenCalledWith({ force: true })
    expect(state.skills.refetch).toHaveBeenCalled()
    expect(state.config.refetch).toHaveBeenCalled()
  })

  it('Retry on another machine re-arms its parked kept connection', () => {
    $fleetRoster.set(roster(false))
    mount()

    fireEvent.click(within(screen.getByRole('alert')).getByRole('button', { name: 'Retry' }))
    expect(reconnectSecondaryGateways).toHaveBeenCalledTimes(1)
  })

  it('shows no offline notice and keeps New chat while the machine is reachable', () => {
    mount()

    expect(screen.queryByText(/is offline/)).toBeNull()
    expect(screen.getByRole('button', { name: 'Chat with agent' })).toBeTruthy()
    expect(rowOf('Skills').tagName).toBe('BUTTON')
  })
})

describe('agent Overview · title', () => {
  it('offers the agent switcher only when there is another agent to switch to (#167930)', () => {
    const agent = (profile: string) => ({ connectionId: 'homelab', profile }) as DesktopAgentRoster['agents'][number]
    const title = () => screen.getByRole('heading', { level: 1 })

    $fleetRoster.set({ ...roster(true), agents: [agent('research')] })
    mount()
    expect(title().textContent).toBe('research')
    expect(within(title()).queryByRole('button')).toBeNull()

    act(() => $fleetRoster.set({ ...roster(true), agents: [agent('research'), agent('writer')] }))
    expect(within(title()).getByRole('button', { name: 'research' })).toBeTruthy()
  })
})

describe('agent Overview · machine comes back online', () => {
  // This window's own machine: with no active connection set, the local machine is the selected one.
  const local = { connectionId: 'local', profile: 'research' }

  const rowReads = () => [
    state.config.refetch,
    state.skills.refetch,
    state.tools.refetch,
    state.connectors.retry,
    state.plugins.retry
  ]

  let offReconnect: (() => void) | null = null

  afterEach(() => {
    offReconnect?.()
    offReconnect = null
  })

  it('waits for Retry to open the socket, then re-reads every row once, Plugins included', async () => {
    $gatewayState.set('closed')

    let finishReconnect = () => {}

    offReconnect = registerGatewayReconnect(
      () =>
        new Promise<void>(resolve => {
          finishReconnect = () => {
            $gatewayState.set('open')
            resolve()
          }
        })
    )

    mount(vi.fn(), local)
    fireEvent.click(within(screen.getByRole('alert')).getByRole('button', { name: 'Retry' }))

    // Nothing is asked of the closed socket while the reconnect is still dialing.
    await waitFor(() => expect(refreshFleetRoster).toHaveBeenCalledWith({ force: true }))

    for (const read of rowReads()) {
      expect(read).not.toHaveBeenCalled()
    }

    await act(async () => finishReconnect())
    await waitFor(() => expect(screen.queryByRole('alert')).toBeNull())

    for (const read of rowReads()) {
      expect(read).toHaveBeenCalledTimes(1)
    }
  })

  it('re-reads failed rows when the machine reconnects by itself, but not while still connecting', async () => {
    $gatewayState.set('closed')
    state.config = { isError: true, refetch: vi.fn(async () => undefined) }
    state.plugins = { failed: true, retry: vi.fn() }
    mount(vi.fn(), local)

    expect(screen.getByRole('alert')).toBeTruthy()

    act(() => $gatewayState.set('connecting'))

    for (const read of rowReads()) {
      expect(read).not.toHaveBeenCalled()
    }

    act(() => $gatewayState.set('open'))

    for (const read of rowReads()) {
      expect(read).toHaveBeenCalledTimes(1)
    }
  })

  it('keeps the offline notice steady while a reconnect dials and fails, then reloads once it opens', () => {
    $gatewayState.set('closed')
    state.config = { isError: true, refetch: vi.fn(async () => undefined) }
    mount(vi.fn(), local)

    const notice = screen.getByRole('alert')

    // A dial that fails: closed -> connecting -> closed, twice over.
    for (const dial of ['connecting', 'closed', 'connecting', 'closed'] as const) {
      act(() => $gatewayState.set(dial))

      expect(screen.getByRole('alert')).toBe(notice)
      expect(screen.queryByRole('button', { name: 'Chat with agent' })).toBeNull()
      expect(screen.queryByText('Couldn’t load')).toBeNull()
    }

    for (const read of rowReads()) {
      expect(read).not.toHaveBeenCalled()
    }

    act(() => $gatewayState.set('open'))

    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByRole('button', { name: 'Chat with agent' })).toBeTruthy()

    for (const read of rowReads()) {
      expect(read).toHaveBeenCalledTimes(1)
    }
  })

  it('keeps the offline notice steady while a Retry dials and fails', async () => {
    $gatewayState.set('closed')
    state.config = { isError: true, refetch: vi.fn(async () => undefined) }

    let failReconnect = () => {}

    offReconnect = registerGatewayReconnect(() => {
      $gatewayState.set('connecting')

      return new Promise<void>(resolve => {
        failReconnect = () => {
          $gatewayState.set('closed')
          resolve()
        }
      })
    })

    mount(vi.fn(), local)

    const notice = screen.getByRole('alert')

    fireEvent.click(within(notice).getByRole('button', { name: 'Retry' }))
    await waitFor(() => expect(refreshFleetRoster).toHaveBeenCalledWith({ force: true }))

    expect(screen.getByRole('alert')).toBe(notice)
    expect(screen.queryByRole('button', { name: 'Chat with agent' })).toBeNull()
    expect(screen.queryByText('Couldn’t load')).toBeNull()

    await act(async () => failReconnect())

    expect(screen.getByRole('alert')).toBe(notice)
    expect(screen.queryByText('Couldn’t load')).toBeNull()

    for (const read of rowReads()) {
      expect(read).not.toHaveBeenCalled()
    }
  })

  it('shows no offline notice while this window’s machine first connects', () => {
    $gatewayState.set('connecting')
    mount(vi.fn(), local)

    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByRole('button', { name: 'Chat with agent' })).toBeTruthy()
  })

  it('does not carry a reconnecting machine’s offline notice to an agent on another machine', () => {
    $gatewayState.set('closed')
    const view = mount(vi.fn(), local)

    act(() => $gatewayState.set('connecting'))
    expect(screen.getByRole('alert')).toBeTruthy()

    view.rerender(<AgentOverview onClose={vi.fn()} onOpenChat={vi.fn()} owner={owner} />)

    expect(screen.queryByRole('alert')).toBeNull()
    expect(screen.getByRole('button', { name: 'Chat with agent' })).toBeTruthy()
  })

  it('re-reads rows when another machine turns reachable again', () => {
    $fleetRoster.set(roster(false))
    mount()

    act(() => $fleetRoster.set(roster(true)))

    for (const read of rowReads()) {
      expect(read).toHaveBeenCalledTimes(1)
    }
  })

  it('does not re-read rows on mount for a machine that was never offline', () => {
    mount()

    for (const read of rowReads()) {
      expect(read).not.toHaveBeenCalled()
    }
  })
})

describe('agent Overview · a row that could not load', () => {
  it('reads Couldn’t load with its own Retry while the rest of the page still opens', () => {
    state.skills = query<SkillInfo[]>(undefined, true)
    mount()

    const skills = rowOf('Skills')

    expect(skills.tagName).not.toBe('BUTTON')
    expect(within(skills).getByText('Couldn’t load')).toBeTruthy()
    fireEvent.click(within(skills).getByRole('button', { name: 'Retry' }))
    expect(state.skills.refetch).toHaveBeenCalledOnce()

    // Its neighbours still open.
    expect(rowOf('Actions').tagName).toBe('BUTTON')
    expect(rowOf('AI model').tagName).toBe('BUTTON')
  })

  it('gives each config-backed row Couldn’t load and Retry instead of a bare Unavailable', () => {
    state.config = { data: undefined, isError: true, refetch: vi.fn(async () => undefined) }
    mount()

    const model = rowOf('AI model')

    expect(within(model).getByText('Couldn’t load')).toBeTruthy()
    expect(screen.queryByText('Unavailable')).toBeNull()
    fireEvent.click(within(model).getByRole('button', { name: 'Retry' }))
    expect(state.config.refetch).toHaveBeenCalledOnce()
  })

  it('does not call a chat-apps list that failed to load Not set up', async () => {
    const data = await import('./data')
    vi.mocked(data.getAgentMessaging).mockRejectedValueOnce(new Error('gateway down'))
    mount()

    // The row swaps from a button to a plain row once the read fails, so look it up again.
    await waitFor(() => expect(within(rowOf('Chat apps')).getByText('Couldn’t load')).toBeTruthy())
    const chatApps = rowOf('Chat apps')

    expect(within(chatApps).queryByText('Not set up')).toBeNull()
  })
})

describe('agent Overview · actions that need setup', () => {
  it('names the action that needs setup as a reason line on the Actions row, never a badge', () => {
    state.tools = query<ToolsetInfo[]>([
      toolset('web', true, true),
      toolset('google-workspace', true, false),
      toolset('image', false, false)
    ])
    mount()

    const actions = rowOf('Actions')

    expect(actions.querySelector('.agent-overview-row-reason')?.textContent).toBe('google-workspace needs setup')
    expect(actions.querySelector('.status-label')).toBeNull()
  })

  it('counts the rest when several actions need setup', () => {
    state.tools = query<ToolsetInfo[]>([toolset('google-workspace', true, false), toolset('github', true, false)])
    mount()

    expect(rowOf('Actions').querySelector('.agent-overview-row-reason')?.textContent).toBe(
      'google-workspace and 1 more need setup'
    )
  })
})

describe('agent Overview · Actions count', () => {
  // The row opens the Actions page, which lists one row per toolset ("Search 5 actions"), so the row
  // counts that page's On rows, not the individual tools inside them.
  it('counts the actions the Actions page lists, not the tools inside them', () => {
    state.tools = query<ToolsetInfo[]>([
      { ...toolset('web', true, true), tools: ['web_search', 'web_extract'] },
      { ...toolset('file', true, true), tools: ['read_file', 'write_file', 'patch', 'search_files'] },
      toolset('tts', false, true),
      toolset('discord', false, true),
      // Enabled but missing its key: the page lists it under Off with Set up.
      toolset('google-workspace', true, false)
    ])
    mount()

    expect(rowOf('Actions').querySelector('.agent-overview-row-value')?.textContent).toBe('2 of 5 on')
  })
})

describe('agent Overview · Advanced Workspace row', () => {
  afterEach(() => previewInterfaceMode(null))

  const mountWithCwd = (terminal: Record<string, unknown>) => {
    previewInterfaceMode('advanced')
    state.config = {
      data: { model: 'gpt-x', terminal },
      isError: false,
      refetch: vi.fn(async () => undefined)
    }
    render(
      <QueryClientProvider client={new QueryClient()}>
        <MemoryRouter>
          <AgentOverview
            onClose={vi.fn()}
            onOpenChat={vi.fn()}
            owner={owner}
            profile={{ name: 'research', path: '/home/u/.hermes/profiles/research' } as never}
          />
        </MemoryRouter>
      </QueryClientProvider>
    )

    return rowOf('Workspace').querySelector('.agent-overview-row-value')?.textContent
  }

  // The row opens the Workspace page, whose Working directory field edits terminal.cwd: the row
  // shows that folder, never the profile's own home (which the user cannot change there).
  it('shows the configured working directory, not the profile home', () => {
    expect(mountWithCwd({ cwd: '/work/research-repo' })).toBe('/work/research-repo')
  })

  // The config read includes defaults: an agent that never chose a folder reads terminal.cwd "."
  // (or nothing), and the row says so the way the Working directory field does.
  it.each([['.'], ['']])('reads "Not set" for an agent that never set a working directory (cwd %j)', cwd => {
    expect(mountWithCwd({ cwd })).toBe('Not set')
  })
})

describe('agent Overview · header agent switcher', () => {
  it('lists agents from the viewed remote machine roster with their bot titles instead of local profiles', async () => {
    $fleetRoster.set({
      agents: [
        {
          connectionId: 'homelab',
          connectionKind: 'remote' as never,
          connectionLabel: 'Homelab',
          handle: '@research-homelab',
          profile: 'research',
          profileMetadata: { title: 'Research Lead' }
        },
        {
          connectionId: 'homelab',
          connectionKind: 'remote' as never,
          connectionLabel: 'Homelab',
          handle: '@ops-homelab',
          profile: 'ops',
          profileMetadata: { display_name: 'Ops Bot' }
        }
      ],
      sources: [{ connectionId: 'homelab', kind: 'remote' as never, label: 'Homelab', reachable: true }]
    })
    mount()

    const trigger = screen.getByRole('button', { name: 'research' })
    fireEvent.pointerDown(trigger)
    fireEvent.click(trigger)

    expect(await screen.findByRole('menuitem', { name: 'Research Lead' })).toBeTruthy()
    expect(screen.getByRole('menuitem', { name: 'Ops Bot' })).toBeTruthy()
  })
})
