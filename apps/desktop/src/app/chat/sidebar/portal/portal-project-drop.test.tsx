// @vitest-environment jsdom
import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { MemoryRouter } from 'react-router'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { $apiRequestScope } from '@/api/client'
import type * as SessionsApi from '@/api/sessions'
import { StableNavigateProvider } from '@/app/stable-navigate'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import type { SessionInfo } from '@/hermes'
import { $portalPinnedSectionOpen, agentSidebarKey } from '@/store/agent-sidebar-preferences'
import {
  $portalAgentProjects,
  $portalOptimisticSessionProject,
  $portalProjectBackendSupport,
  $portalProjectExpanded,
  mergeBackendPortalProjects,
  recordPortalBackendProjectSupport
} from '@/store/portal-projects'
import { $activeGatewayProfile } from '@/store/profile'
import { $selectedStoredSessionId, $sessions } from '@/store/session'
import { $shellChoice } from '@/store/shell-variant'
import { makeSessionInfo } from '@/test/session-info'

import { startSessionDrag } from '../../session-drag'
import { SimplifiedPinnedSessions } from '../simplified-pinned-sessions'
import { sessionRowKey } from '../simplified-session-identity'
import { SimplifiedSessionList } from '../simplified-session-list'

import { portalProjectDropProps } from './portal-project-drop'

// Both drags a row's press starts are real here (the shared session drag and the list's dnd-kit one):
// what matters is that ONE release does one thing. Only the write to the backend is stubbed.
const writeMembership = vi.hoisted(() => vi.fn())

vi.mock('@/api/sessions', async importOriginal => ({
  ...(await importOriginal<typeof SessionsApi>()),
  setSessionProjectMembershipRemote: writeMembership
}))

const doc = window.document
const LOCAL = { connectionId: 'local', profile: 'default' }
const OTHER = { connectionId: 'remote-b', profile: 'research' }

const chat = (index: number, extra: Partial<SessionInfo> = {}) =>
  makeSessionInfo({
    connection_id: 'local',
    id: `chat-${index}`,
    profile: 'default',
    project_id: null,
    title: `Chat ${index}`,
    ...extra
  })

type Box = Record<'bottom' | 'left' | 'right' | 'top', number>

const band = (top: number, bottom: number): Box => ({ bottom, left: 0, right: 300, top })
const rectOf = (box: Box) =>
  ({ ...box, height: box.bottom - box.top, width: box.right - box.left, x: box.left, y: box.top }) as DOMRect

// jsdom lays nothing out. Projects sit directly above the agent's loose chats, as in the sidebar:
// close enough that the list's own drag still reaches them (its 16px overshoot).
const ALPHA = band(140, 169)
const BETA = band(170, 199)
const CHATS_TOP = 200
let boxes: Map<string, Box>
let covered = false

const over = { alpha: 155, beta: 190 }

function layOut() {
  boxes = new Map([
    ['pinned', band(0, 100)],
    ['agents', band(120, 400)],
    ['alpha', ALPHA],
    ['beta', BETA]
  ])

  const boxFor = (el: Element): Box | undefined => {
    const name = el.getAttribute('data-test-box') ?? (el.matches('[data-slot="pinned-section"]') ? 'pinned' : null)

    if (name) {
      return boxes.get(name)
    }

    const match = /chat-(\d)/.exec(el.getAttribute('data-session-key') ?? '')

    if (!match) {
      return undefined
    }

    const inPinned = Boolean(el.closest('[data-slot="pinned-section"]'))
    const top = (inPinned ? 40 : CHATS_TOP) + Number(match[1]) * 30

    return band(top, top + 29)
  }

  vi.spyOn(Element.prototype, 'getBoundingClientRect').mockImplementation(function (this: Element) {
    return rectOf(boxFor(this) ?? { bottom: 0, left: 0, right: 0, top: 0 })
  })
  doc.elementsFromPoint = (x, y) => {
    const hit = [...doc.querySelectorAll('[data-test-box], [data-slot="pinned-section"]')].filter(el => {
      const box = boxFor(el)

      return box && x >= box.left && x <= box.right && y >= box.top && y <= box.bottom
    })
    const cover = covered ? [doc.querySelector('[data-slot="pinned-section"]')!] : []

    // Topmost first: the row being carried, then what it is held over, innermost first.
    return [...doc.querySelectorAll('[data-dragging]'), ...cover, ...hit.reverse()]
  }
}

const onReorder = vi.fn()
const onUpdate = vi.fn()
const noop = () => {}

function mount({
  chats = [chat(0), chat(1), chat(2)],
  owner = LOCAL,
  pinned = []
}: { chats?: SessionInfo[]; owner?: typeof LOCAL; pinned?: SessionInfo[] } = {}) {
  $sessions.set([...pinned, ...chats])

  const shared = {
    activeSessionId: null,
    ambiguousIds: new Set<string>(),
    onArchiveSession: noop,
    onBranchSession: noop,
    onDeleteSession: noop,
    onResumeSession: noop,
    onUpdate,
    pinnedIds: new Set(pinned.map(row => sessionRowKey(row)))
  }

  render(
    <MemoryRouter>
      <StableNavigateProvider>
        <RootTooltipProvider>
          <SimplifiedPinnedSessions {...shared} onReorder={noop} sessions={pinned} />
          <section data-session-unpin-drop="" data-test-box="agents">
            <div data-test-box="alpha" {...portalProjectDropProps(agentSidebarKey(owner), 'p_alpha')} />
            <div data-test-box="beta" {...portalProjectDropProps(agentSidebarKey(owner), 'p_beta')} />
            <SimplifiedSessionList {...shared} onReorder={onReorder} sessions={chats} />
          </section>
        </RootTooltipProvider>
      </StableNavigateProvider>
    </MemoryRouter>
  )
}

const box = (name: string) => doc.querySelector<HTMLElement>(`[data-test-box="${name}"]`)!
const isMarked = (name: string) => box(name).hasAttribute('data-session-drop-hover')
const rowOf = (title: string) =>
  screen.getByRole('button', { name: title }).closest<HTMLElement>('.portal-session-row')!
const at = (clientY: number) => ({ clientX: 150, clientY, isPrimary: true, pointerId: 1 })
const frame = () => new Promise<void>(resolve => requestAnimationFrame(() => resolve()))

const step = (run: () => void) =>
  act(async () => {
    run()
    await frame()
  })

async function carry(title: string, y: number) {
  const row = rowOf(title)
  const start = row.closest('[data-session-key]')!.getBoundingClientRect().top + 10

  await step(() => {
    fireEvent.pointerDown(row, { ...at(start), button: 0, pointerType: 'mouse' })
    fireEvent.pointerMove(doc, at(start + 12))
  })
  await step(() => fireEvent.pointerMove(doc, at(y)))
}

const letGo = (y: number) => step(() => fireEvent.pointerUp(doc, at(y)))

async function drag(title: string, y: number) {
  await carry(title, y)
  await letGo(y)
}

beforeEach(() => {
  window.localStorage.clear()
  vi.clearAllMocks()
  covered = false
  // Never answers: everything a drop shows, it shows without the server.
  writeMembership.mockReturnValue(new Promise(() => {}))
  $shellChoice.set(true)
  $apiRequestScope.set(LOCAL)
  $activeGatewayProfile.set('default')
  $selectedStoredSessionId.set(null)
  $portalPinnedSectionOpen.set(true)
  $portalAgentProjects.set({})
  $portalOptimisticSessionProject.set({})
  $portalProjectBackendSupport.set({})
  $portalProjectExpanded.set({})

  for (const owner of [LOCAL, OTHER]) {
    recordPortalBackendProjectSupport(owner, true)
    mergeBackendPortalProjects(owner, [
      { id: 'p_alpha', name: 'Alpha' },
      { id: 'p_beta', name: 'Beta' }
    ])
  }

  layOut()
})

afterEach(() => {
  cleanup()
  vi.restoreAllMocks()
  $shellChoice.set(null)
  $sessions.set([])
})

// Beta is within the list's own reach, and the whole section is a pinned chat's unpin target.
it.each([
  ['a loose chat', 'Chat 1', {}],
  ['a pinned chat', 'Chat 0', { chats: [chat(1), chat(2)], pinned: [chat(0)] }]
])('files %s in the project it is dropped on, and does nothing else', async (_, title, setup) => {
  mount(setup)
  await drag(title, over.beta)

  expect(writeMembership).toHaveBeenCalledTimes(1)
  expect(writeMembership.mock.calls[0].slice(0, 2)).toEqual([
    title === 'Chat 1' ? 'chat-1' : 'chat-0',
    { project_id: 'p_beta', state: 'assigned' }
  ])
  expect(onReorder).not.toHaveBeenCalled()
  expect(onUpdate).not.toHaveBeenCalled()

  // The drop claimed that release alone: the list still reorders on the next one.
  await drag('Chat 2', CHATS_TOP + (title === 'Chat 1' ? 5 : 35))
  expect(onReorder).toHaveBeenCalledTimes(1)
})

// The chat on screen would have no row in a closed project.
it.each([
  ['leaves a closed project closed', null, undefined],
  ['opens it for the chat on screen', 'chat-1', true]
])('shows the chat in its project before the server answers, and %s', async (_, onScreen, open) => {
  $selectedStoredSessionId.set(onScreen)
  mount()
  await drag('Chat 1', over.alpha)

  expect(Object.values($portalOptimisticSessionProject.get())).toEqual(['p_alpha'])
  expect($portalProjectExpanded.get().p_alpha).toBe(open)
})

it.each([
  ['its own project', () => mount({ chats: [chat(0), chat(1, { project_id: 'p_alpha' }), chat(2)] })],
  ['another agent’s project', () => mount({ owner: OTHER })],
  [
    'a project covered by the Pinned shelf',
    () => {
      mount()
      covered = true
    }
  ]
])('neither marks nor files a chat held over %s', async (_, setup) => {
  setup()
  await carry('Chat 1', over.alpha)
  expect(isMarked('alpha')).toBe(false)
  await letGo(over.alpha)

  expect(writeMembership).not.toHaveBeenCalled()
})

it('follows the list as it scrolls under a pointer held still', async () => {
  mount()
  await carry('Chat 1', over.alpha)

  boxes.set('alpha', band(110, 139)).set('beta', ALPHA)
  await step(() => fireEvent.scroll(box('agents')))
  expect([isMarked('alpha'), isMarked('beta')]).toEqual([false, true])

  await letGo(over.alpha)
  expect(writeMembership.mock.calls.map(call => call[1].project_id)).toEqual(['p_beta'])
})

it('keeps the cursor true to the marked project as the list scrolls it under a still pointer and away', async () => {
  mount()
  const emptySpace = 130
  const seen = () => [isMarked('alpha'), doc.body.style.cursor]
  const scrollAlphaTo = (area: Box) => {
    boxes.set('alpha', area)

    return step(() => fireEvent.scroll(box('agents')))
  }

  await carry('Chat 1', emptySpace)
  expect(seen()).toEqual([false, 'no-drop'])

  await scrollAlphaTo(band(120, 149))
  expect(seen()).toEqual([true, 'grabbing'])

  await scrollAlphaTo(ALPHA)
  expect(seen()).toEqual([false, 'no-drop'])

  await letGo(emptySpace)
  expect(writeMembership).not.toHaveBeenCalled()
})

// A pinned chat, because the list's own drag would otherwise read the refused drop as an unpin.
it.each([
  [
    'the list reflowed another project under the pointer',
    () => boxes.set('alpha', band(110, 139)).set('beta', ALPHA)
  ],
  ['another device filed the chat there', () => $sessions.set([chat(0, { project_id: 'p_alpha' }), chat(1)])]
])('neither files nor unpins a chat let go after %s', async (_, meanwhile) => {
  mount({ chats: [chat(1)], pinned: [chat(0)] })
  await carry('Chat 0', over.alpha)
  await act(async () => void meanwhile())
  // A release with no move of its own: nothing re-marked the target since.
  await step(() => fireEvent(doc, new MouseEvent('pointerup', { bubbles: true, clientX: 150, clientY: over.alpha })))

  expect(writeMembership).not.toHaveBeenCalled()
  expect(onUpdate).not.toHaveBeenCalled()
})

// A tab does not always know the machine that owns its chat, and a guess would write to the wrong one.
it('takes no drop from a chat dragged by its tab', async () => {
  mount()
  const tab = doc.body.appendChild(doc.createElement('div'))
  tab.addEventListener('pointerdown', event =>
    startSessionDrag({ id: 'chat-1', profile: 'default', title: 'Chat 1' }, {
      button: 0,
      clientX: event.clientX,
      clientY: event.clientY,
      currentTarget: tab,
      pointerId: 1
    } as never)
  )
  await step(() => {
    fireEvent.pointerDown(tab, { ...at(600), button: 0 })
    fireEvent.pointerMove(doc, at(over.alpha))
  })
  expect(isMarked('alpha')).toBe(false)
  await letGo(over.alpha)
  tab.remove()

  expect(writeMembership).not.toHaveBeenCalled()
})

// The unpin target is the whole section, and projects sit inside it.
it.each([
  ['its own project', { chats: [chat(1)], pinned: [chat(0, { project_id: 'p_alpha' })] }],
  ['another agent’s project', { chats: [chat(1)], owner: OTHER, pinned: [chat(0)] }]
])('leaves a pinned chat let go on %s as it was', async (_, setup) => {
  mount(setup)
  await carry('Chat 0', over.alpha)
  expect([isMarked('alpha'), isMarked('agents')]).toEqual([false, false])
  await letGo(over.alpha)

  expect(writeMembership).not.toHaveBeenCalled()
  expect(onUpdate).not.toHaveBeenCalled()
})
