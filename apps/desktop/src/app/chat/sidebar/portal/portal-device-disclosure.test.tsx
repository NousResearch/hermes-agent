// @vitest-environment jsdom
import type * as PluginSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { useState } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { $fleetRoster } from '@/store/fleet-roster'
import { previewInterfaceMode } from '@/store/interface-mode'
import { $activeSessionId, $connection, $gatewayState, $selectedStoredSessionId } from '@/store/session'
import { stubMenuDomApis } from '@/test/jsdom'

import type * as BotChatRow from '../simplified-bot-chat-row'
import { agentKey, type SimplifiedAgent } from '../use-simplified-agents'

import { useNewAgentOffers } from './new-agent-offers'
import { PortalAgentGroups } from './portal-agent-groups'
import { PORTAL_DISCLOSURE_MOTION } from './portal-sidebar-motion'
import { FakeAnimations } from './test-fake-animations'

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof PluginSdk>()

  return { ...sdk, host: { ...sdk.host, requestProfile: async () => ({ profiles: [] }) } }
})
vi.mock('../simplified-bot-chat-row', async original => ({
  ...(await original<typeof BotChatRow>()),
  useBotModeLoaded: () => false
}))
vi.mock('@/app/shell/hooks/use-status-snapshot', () => ({
  useStatusSnapshot: () => ({
    inferenceStatus: { ready: true, source: 'probe' },
    statusSnapshot: null
  })
}))

const fake = new FakeAnimations()
const originalAnimate = Object.getOwnPropertyDescriptor(Element.prototype, 'animate')

function StatefulGroups({ many }: { many: SimplifiedAgent[] }) {
  const [expanded, setExpanded] = useState<Record<string, boolean>>({})
  const sessions = new Map(many.map(one => [agentKey(one), [{} as SessionInfo]]))
  const agents = { agents: many, owner: 'studio', sessionsByAgent: sessions }
  const newAgent = useNewAgentOffers(agents)

  return (
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <PortalAgentGroups
            agents={agents}
            allSessions={[]}
            expanded={expanded}
            newAgent={newAgent}
            onNewAgent={vi.fn()}
            onNewSessionSplit={vi.fn()}
            onOpenAgent={() => {}}
            onResumeSession={() => {}}
            onToggle={(id, open) => setExpanded(current => ({ ...current, [id]: !open }))}
            pending={null}
            query=""
            renderSessions={(_sessions, one) => (
              <button
                aria-current={one.profile === 'default' ? 'page' : undefined}
                className="portal-session-row"
                type="button"
              >
                {one.profile} chat
              </button>
            )}
            scrollRef={{ current: null }}
          />
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

beforeEach(() => {
  stubMenuDomApis()
  previewInterfaceMode('advanced')
  $activeSessionId.set(null)
  $selectedStoredSessionId.set(null)
  $gatewayState.set('open')
  $connection.set({ connectionId: 'studio' } as never)
  $fleetRoster.set({
    agents: [],
    fetchedAt: Date.now(),
    sources: [{ connectionId: 'studio', reachable: true }, { connectionId: 'lab', reachable: true }]
  } as never)
  fake.calls.length = 0
  fake.install()
})

afterEach(() => {
  cleanup()

  if (originalAnimate) {
    Object.defineProperty(Element.prototype, 'animate', originalAnimate)
  } else {
    Reflect.deleteProperty(Element.prototype, 'animate')
  }
})

it('HADESK-591: a caret toggle and a quick open-close-open keep the disclosure motion, the heading and the final state', async () => {
  const studioAgent: SimplifiedAgent = {
    connectionId: 'studio',
    gateway: 'Studio',
    id: JSON.stringify(['studio', 'default']),
    label: 'default',
    profile: 'default'
  }
  const labAgent: SimplifiedAgent = {
    connectionId: 'lab',
    gateway: 'Lab box',
    id: JSON.stringify(['lab', 'ops']),
    label: 'ops',
    profile: 'ops'
  }
  const view = render(<StatefulGroups many={[studioAgent, labAgent]} />)
  const group = screen
    .getByRole('group', { name: 'Studio' })
    .closest<HTMLElement>('[data-slot="gateway-group"]')!
  const heading = group.querySelector<HTMLElement>('[data-slot="gateway-heading"]')!
  const caret = () => group.querySelector<HTMLButtonElement>('.portal-device-caret')!
  const clip = () => group.querySelector<HTMLElement>('.portal-machine-agents-clip')
  const heightRuns = () => fake.calls.filter(run => run.element === clip() && 'height' in (run.keyframes[0] ?? {}))

  expect(group.getAttribute('data-open')).toBe('true')

  // Single toggle: the device folds with its own 190ms height hold-and-retract; the body stays mounted
  // (inert) while it folds and the heading is the same node, so nothing repaints it from scratch.
  fireEvent.click(caret())
  expect(group.getAttribute('data-open')).toBe('false')
  expect(caret().getAttribute('aria-expanded')).toBe('false')
  expect(clip()?.hasAttribute('inert')).toBe(true)
  expect(heightRuns().at(-1)?.options.duration).toBe(PORTAL_DISCLOSURE_MOTION.collapseHeightMs)

  // Quick open-close-open before anything settles: each reversal starts its own height run and the
  // heading never loses its node or picks up an inline paint.
  fireEvent.click(caret())
  expect(group.getAttribute('data-open')).toBe('true')
  expect(heightRuns().at(-1)?.options.duration).toBe(PORTAL_DISCLOSURE_MOTION.expandHeightMs)
  fireEvent.click(caret())
  expect(group.getAttribute('data-open')).toBe('false')
  fireEvent.click(caret())
  expect(group.getAttribute('data-open')).toBe('true')
  expect(heightRuns().map(run => run.options.duration)).toEqual([
    PORTAL_DISCLOSURE_MOTION.collapseHeightMs,
    PORTAL_DISCLOSURE_MOTION.expandHeightMs,
    PORTAL_DISCLOSURE_MOTION.collapseHeightMs,
    PORTAL_DISCLOSURE_MOTION.expandHeightMs
  ])
  expect(group.querySelector('[data-slot="gateway-heading"]')).toBe(heading)
  expect(heading.getAttribute('style')).toBeNull()

  // The last run finishes: the device rests open, un-inert, at its natural height, agent visible.
  await act(async () => {
    fake.finishAll()
    await Promise.resolve()
  })
  expect(clip()?.hasAttribute('inert')).toBe(false)
  expect(clip()?.style.height).toBe('auto')
  expect(caret().getAttribute('aria-expanded')).toBe('true')
  expect(group.querySelector('[data-slot="agent-group"]')).not.toBeNull()
})
