import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { type ComponentProps, useContext } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import type { AgentSettingsOwner } from '@/app/agent-settings/data'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { en } from '@/i18n/en'
import { $hiddenSidebarAgents, $sidebarAgentScroll, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import { $fleetRoster } from '@/store/fleet-roster'
import { $connection, $gatewayState } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

import { SimplifiedAgentList } from './simplified-agent-list'
import type { SimplifiedAgent } from './use-simplified-agents'
import { RevealRowContext } from './windowed-rows'

const dialog = vi.hoisted(() => ({ owner: null as AgentSettingsOwner | null }))

vi.mock('@/app/agent-settings/new-agent-dialog', () => ({
  default: ({ owner }: { owner: AgentSettingsOwner }) => {
    dialog.owner = owner

    return <div role="dialog" />
  }
}))

const agent = (connectionId: string, profile: string, gateway: string): SimplifiedAgent => ({
  connectionId,
  gateway,
  id: JSON.stringify([connectionId, profile]),
  label: profile,
  profile
})

const STUDIO = agent('studio', 'default', 'Studio')
const LAB = agent('lab', 'ops', 'Lab box')

const list = (
  agents: SimplifiedAgent[],
  query = '',
  extra: Partial<ComponentProps<typeof SimplifiedAgentList>> = {}
) => (
  <MemoryRouter>
    <StableNavigateProvider>
      <RootTooltipProvider>
        <SimplifiedAgentList
          agents={{ agents, owner: 'studio', sessionsByAgent: new Map() }}
          allSessions={[]}
          expanded={{}}
          onResumeSession={() => {}}
          onToggle={() => {}}
          query={query}
          renderSessions={() => null}
          {...extra}
        />
      </RootTooltipProvider>
    </StableNavigateProvider>
  </MemoryRouter>
)

const mount = (...args: Parameters<typeof list>) => render(list(...args))

/** The section header's own "+", as distinct from a machine row's ("New agent: <machine>"). */
/** A search no agent matches: no machine row is drawn, so the header offers New agent. */
const MISS = 'no agent is called this'
const fallback = () => screen.queryByRole('button', { name: en.profiles.newProfile })

beforeEach(() => {
  stubMenuDomApis()
  dialog.owner = null
  $gatewayState.set('open')
  $connection.set({ connectionId: 'studio' } as never)
  $fleetRoster.set({
    agents: [
      { connectionId: 'studio', profile: 'default' },
      { connectionId: 'lab', profile: 'ops' }
    ],
    sources: [
      { connectionId: 'studio', label: 'Studio', reachable: true },
      { connectionId: 'lab', label: 'Lab box', reachable: true }
    ]
  } as never)
})

afterEach(() => {
  cleanup()
  $hiddenSidebarAgents.set([])
  $sidebarAgentScroll.set(0)
  $fleetRoster.set(null)
  $connection.set(null)
  $gatewayState.set('idle')
})

it('offers New agent in the Agents header only while no machine row is there to offer it', () => {
  mount([STUDIO])
  expect(fallback()).toBeNull()

  cleanup()
  mount([STUDIO], MISS)
  expect(fallback()).not.toBeNull()

  cleanup()
  mount([STUDIO], 'defa')
  expect(fallback()).toBeNull()
})

it('keeps New agent in the Agents header when every agent is hidden', () => {
  act(() =>
    $hiddenSidebarAgents.set([
      agentSidebarKey({ connectionId: 'studio', profile: 'default' }),
      agentSidebarKey({ connectionId: 'lab', profile: 'ops' })
    ])
  )
  mount([STUDIO, LAB])

  expect(screen.queryByRole('group', { name: 'Studio' })).toBeNull()
  expect(screen.queryByRole('group', { name: 'Lab box' })).toBeNull()
  expect(fallback()).not.toBeNull()
})

it('with one machine that cannot take an agent, waits in place and says why', async () => {
  $fleetRoster.set({
    agents: [{ connectionId: 'studio', profile: 'default' }],
    sources: [{ connectionId: 'studio', label: 'Studio', reachable: true }]
  } as never)
  $gatewayState.set('closed')
  mount([STUDIO], MISS)

  const button = screen.getByRole('button', { name: `${en.profiles.newProfile} · ${en.shell.gatewayMenu.offline}` })
  fireEvent.click(button)
  // The dialog loads lazily: give an opened one the time the others need to appear.
  await act(() => new Promise(resolve => setTimeout(resolve, 50)))

  expect(button.getAttribute('aria-disabled')).toBe('true')
  expect(dialog.owner).toBeNull()
  expect(screen.queryByRole('dialog')).toBeNull()
})

it('with one machine, starts the agent on it directly', async () => {
  $fleetRoster.set({
    agents: [{ connectionId: 'studio', profile: 'default' }],
    sources: [{ connectionId: 'studio', label: 'Studio', reachable: true }]
  } as never)
  mount([STUDIO], MISS)

  fireEvent.click(fallback()!)

  await screen.findByRole('dialog')
  expect(dialog.owner).toEqual({ connectionId: 'studio', profile: 'default' })
})

it('with several machines, asks which, and starts the agent on the one picked', async () => {
  mount([STUDIO, LAB], MISS)

  fireEvent.pointerDown(fallback()!, { button: 0, ctrlKey: false })
  fireEvent.click(await screen.findByRole('menuitem', { name: 'Lab box' }))

  await screen.findByRole('dialog')
  expect(dialog.owner).toEqual({ connectionId: 'lab', profile: 'ops' })
})

it('lists a machine that cannot take an agent, disabled, with the reason its row gives', async () => {
  $fleetRoster.set({
    agents: [
      { connectionId: 'studio', profile: 'default' },
      { connectionId: 'lab', profile: 'ops' }
    ],
    sources: [
      { connectionId: 'studio', label: 'Studio', reachable: true },
      { connectionId: 'lab', label: 'Lab box', reachable: false }
    ]
  } as never)
  mount([STUDIO, LAB], MISS)

  fireEvent.pointerDown(fallback()!, { button: 0, ctrlKey: false })
  const item = await screen.findByRole('menuitem', { name: /Lab box/ })

  expect(item.getAttribute('aria-disabled')).toBe('true')
  expect(item.textContent).toBe(`Lab box${en.shell.gatewayMenu.offline}`)
})

it('leaves the scroll position to a key pressed in the list, also one a shortcut stops', () => {
  $sidebarAgentScroll.set(400)
  const view = mount([STUDIO])
  const scroller = view.container.querySelector<HTMLElement>('.scroll-fade-y')!
  const stop = (event: Event) => event.stopPropagation()

  // Agents are still loading: the list is too short for the saved position.
  scroller.scrollTop = 60
  view.rerender(list([STUDIO, LAB]))
  expect(scroller.scrollTop).toBe(400)

  scroller.scrollTop = 60
  window.addEventListener('keydown', stop, true)
  fireEvent.keyDown(scroller.querySelector('button')!, { key: 'j' })
  window.removeEventListener('keydown', stop, true)
  view.rerender(list([STUDIO, LAB, agent('lab', 'research', 'Lab box')]))
  expect(scroller.scrollTop).toBe(60)
})

it('hands the sidebar its reveal request object, so a repeat of the same chat is a new request', () => {
  const seen: unknown[] = []

  function Probe() {
    seen.push(useContext(RevealRowContext))

    return null
  }

  const request = { key: 'chat-1' }
  mount([STUDIO], '', { renderSessions: () => <Probe />, revealSession: request })

  expect(seen.length).toBeGreaterThan(0)
  expect(seen.at(-1)).toBe(request)
})
