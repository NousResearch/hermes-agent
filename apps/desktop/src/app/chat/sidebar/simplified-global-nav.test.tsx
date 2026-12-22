import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter, useNavigate } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { connectionsCopy } from '@/app/capabilities/connectors/redesign/connections-copy'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider, Tip } from '@/components/ui/tooltip'
import type { CronJob } from '@/hermes'
import { en } from '@/i18n/en'
import { $cronJobs } from '@/store/cron'
import {
  $globalNavCollapsed,
  $globalNavDragWidth,
  $globalNavWidth,
  clampGlobalNavWidth,
  GLOBAL_NAV_DEFAULT_WIDTH,
  GLOBAL_NAV_MAX_WIDTH,
  globalNavRubberWidth,
  setGlobalNavWidth
} from '@/store/global-nav'
import { $inboxAvailable, $inboxUnreadCount } from '@/store/inbox'
import { $sidebarOpen, setSidebarOpen } from '@/store/layout'
import { $selectedStoredSessionId } from '@/store/session'
import {
  $updateApply,
  $updateOverlayOpen,
  $updateOverlayTarget,
  $updateStatus,
  resetUpdateApplyState
} from '@/store/updates'

import { usePageSidebarOpen } from '../../overlays/page-sidebar'
import { $widthClass } from '../../redesign/breakpoints'
import { sessionRoute } from '../../routes'
import { $routineSelection, selectRoutine } from '../../routines/routines-store'

import { SimplifiedGlobalNav } from './simplified-global-nav'
const CONNECTIONS = connectionsCopy('en').page.title

afterEach(() => {
  cleanup()
  document.documentElement.removeAttribute('data-renderer-animations-paused')
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  $selectedStoredSessionId.set(null)
  $globalNavDragWidth.set(null)
  $globalNavCollapsed.set(false)
  $globalNavWidth.set(GLOBAL_NAV_DEFAULT_WIDTH)
  $cronJobs.set([])
  $inboxAvailable.set(false)
  $inboxUnreadCount.set(0)
  selectRoutine(null)
  $updateStatus.set(null)
  resetUpdateApplyState()
  $updateOverlayOpen.set(false)
})

/** A page that owns a sidebar panel (Agents, Schedules, Settings) is on screen. */
function PanelPage() {
  usePageSidebarOpen()

  return null
}

function mount(route = '/', page?: ReactNode) {
  const navigate = vi.fn()
  render(
    <MemoryRouter initialEntries={[route]}>
      <RootTooltipProvider>
        <SimplifiedGlobalNav onNavigate={navigate} />
        {page}
      </RootTooltipProvider>
    </MemoryRouter>
  )

  return navigate
}

it.each([
  [en.profiles.title, '/profiles'],
  [CONNECTIONS, '/connections'],
  ['Hermes Market', '/capabilities'],
  [en.simplifiedAgents.library, '/artifacts'],
  [en.cron.title, '/cron']
])('opens %s using its existing destination', (label, route) => {
  const navigate = mount()
  fireEvent.click(screen.getByRole('button', { name: label }))
  expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route }))
})

it('lands Routines on its list, even when a routine is open on Routines already', () => {
  selectRoutine({ id: 'job-brief', profile: 'default' })
  const navigate = mount('/cron')

  fireEvent.click(screen.getByRole('button', { name: en.cron.title }))

  expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/cron' }))
  expect($routineSelection.get()).toBeNull()
})

it('opens the available Inbox and reflects its unread count', () => {
  const navigate = mount('/inbox')
  const inbox = { name: en.sidebar.nav.inbox }
  expect(screen.queryByRole('button', inbox)).toBeNull()

  act(() => {
    $inboxAvailable.set(true)
    $inboxUnreadCount.set(3)
  })
  const row = screen.getByRole('button', { ...inbox, current: 'page' })
  expect(within(row).getByText('3')).toBeTruthy()
  expect(row.getAttribute('aria-description')).toBe(en.inbox.unreadCount(3))
  fireEvent.click(row)
  expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/inbox' }))

  act(() => $inboxUnreadCount.set(0))
  expect(within(row).queryByText('3')).toBeNull()
  expect(row.hasAttribute('aria-description')).toBe(false)
  act(() => $inboxAvailable.set(false))
  expect(screen.queryByRole('button', inbox)).toBeNull()
})

it('keeps the default destinations in order when Inbox is unavailable', () => {
  mount('/')

  const core = screen.getByRole('navigation').querySelector('[data-slot="rail-core"]') as HTMLElement
  const buttons = within(core).getAllByRole('button')
  expect(buttons.map(button => button.getAttribute('aria-label'))).toEqual([
    en.simplifiedAgents.chats,
    en.profiles.title,
    CONNECTIONS,
    'Hermes Market',
    en.simplifiedAgents.library,
    en.cron.title
  ])
  expect(screen.getByRole('button', { name: CONNECTIONS }).querySelector('.codicon-symbol-misc')).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Hermes Market' }).querySelector('.codicon-plug')).toBeTruthy()
})

it.each(['skills', 'plugins'])(
  'keeps Hermes Market active for its %s tab without a dropdown',
  tab => {
    const navigate = mount(`/capabilities?tab=${tab}`)
    const button = screen.getByRole('button', { name: 'Hermes Market' })
    expect(button.getAttribute('aria-current')).toBe('page')
    expect(screen.queryByRole('button', { name: 'Skills' })).toBeNull()
    fireEvent.click(button)
    expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/capabilities' }))
    expect(screen.queryByRole('menu')).toBeNull()
  }
)

it.each(['connectors', 'messaging'])('keeps Connections active for its %s tab', tab => {
  const navigate = mount(`/connections?tab=${tab}`)
  const button = screen.getByRole('button', { name: CONNECTIONS })
  expect(button.getAttribute('aria-current')).toBe('page')
  expect(screen.getByRole('button', { name: 'Hermes Market' }).hasAttribute('aria-current')).toBe(false)
  fireEvent.click(button)
  expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/connections' }))
})

it.each([
  ['/settings?agentProfile=research&panel=settings&tab=config:model', en.profiles.title],
  ['/settings?tab=config:appearance', 'Settings']
])('marks the owning rail destination on %s', (route, label) => {
  mount(route)
  expect(screen.getByRole('button', { current: 'page' }).getAttribute('aria-label')).toBe(label)
})

it('keeps the Settings rail row a plain navigation control, never a popover (HADESK-440)', () => {
  mount('/')

  const settings = screen.getByRole('button', { name: 'Settings' })

  expect(settings.getAttribute('aria-haspopup')).toBeNull()
  fireEvent.click(settings)
  expect(screen.queryByRole('menu')).toBeNull()
})

it('collapses to 80px and expands back to remembered width via `[` shortcut (HADESK-265)', () => {
  document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
  mount('/')
  const nav = screen.getByRole('navigation')
  expect(nav.getAttribute('data-collapsed')).toBe('false')
  expect(nav.style.width).toBe('200px')

  fireEvent.keyDown(window, { key: '[' })
  expect(nav.getAttribute('data-collapsed')).toBe('true')
  expect(nav.style.width).toBe('80px')

  fireEvent.keyDown(window, { key: '[' })
  expect(nav.getAttribute('data-collapsed')).toBe('false')
  expect(nav.style.width).toBe('200px')
})

it('toggles the rail from the wing badge, which names and announces its state', () => {
  globalThis.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
  mount('/')
  const nav = screen.getByRole('navigation')
  const badge = screen.getByRole('button', { name: 'Collapse sidebar' })

  expect(badge.getAttribute('aria-expanded')).toBe('true')
  expect(badge.getAttribute('aria-controls')).toBe(nav.id)

  fireEvent.click(badge)
  expect(nav.getAttribute('data-collapsed')).toBe('true')
  expect(nav.style.width).toBe('80px')
  expect(screen.getByRole('button', { name: 'Expand sidebar' }).getAttribute('aria-expanded')).toBe('false')

  fireEvent.click(screen.getByRole('button', { name: 'Expand sidebar' }))
  expect(nav.getAttribute('data-collapsed')).toBe('false')
  expect(nav.style.width).toBe('200px')
  expect(screen.getByRole('button', { name: 'Collapse sidebar' }).getAttribute('aria-expanded')).toBe('true')
})

it('collapses and expands in one layout pass instead of animating the painted width', () => {
  mount('/')
  const nav = screen.getByRole('navigation')

  fireEvent.click(screen.getByRole('button', { name: 'Collapse sidebar' }))
  expect(nav.style.width).toBe('80px')
  expect($globalNavDragWidth.get()).toBeNull()

  fireEvent.click(screen.getByRole('button', { name: 'Expand sidebar' }))
  expect(nav.style.width).toBe('200px')
  expect($globalNavDragWidth.get()).toBeNull()
})

it('settles a released drag on its target width in the same frame', () => {
  mount('/')
  const nav = screen.getByRole('navigation')

  startDrag(200)
  moveTo(280)
  expect(Number.parseFloat(nav.style.width)).toBe(250)
  fireEvent.pointerUp(window)

  expect(nav.style.width).toBe('240px')
  expect($globalNavDragWidth.get()).toBeNull()
})

it('leaves the wing badge decorative in compact, where there is no remembered width to open', () => {
  $widthClass.set('compact')
  globalThis.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')

  try {
    mount('/')
    const nav = screen.getByRole('navigation')
    const badge = nav.querySelector<HTMLElement>('[data-slot="global-nav-badge"]')!

    expect(nav.getAttribute('data-collapsed')).toBe('true')
    expect(badge.tagName).toBe('SPAN')
    expect(badge.getAttribute('aria-hidden')).toBe('true')
    expect(screen.queryByRole('button', { name: 'Collapse sidebar' })).toBeNull()

    fireEvent.click(badge)
    fireEvent.keyDown(window, { key: '[' })
    expect($globalNavCollapsed.get()).toBe(false)
    expect(screen.queryByText('Sidebar expanded')).toBeNull()
  } finally {
    $widthClass.set('wide')
  }
})

it('follows the focused chat tile instead of the workspace page underneath it', () => {
  $layoutTree.set(
    split('row', [
      group(['workspace'], { id: 'workspace-group' }),
      group(['session-tile:chat-one'], { id: 'chat-group' })
    ])
  )
  noteActiveTreeGroup('workspace-group')
  mount('/capabilities?tab=skills')
  const capabilities = screen.getByRole('button', { name: 'Hermes Market' })
  const chats = screen.getByRole('button', { name: 'Chats' })
  expect(capabilities.getAttribute('aria-current')).toBe('page')
  act(() => noteActiveTreeGroup('chat-group'))
  expect(chats.getAttribute('aria-current')).toBe('page')
  expect(capabilities.hasAttribute('aria-current')).toBe(false)
  act(() => noteActiveTreeGroup('workspace-group'))
  expect(capabilities.getAttribute('aria-current')).toBe('page')
  expect(chats.hasAttribute('aria-current')).toBe(false)
})

it('leaves an overlay for the chat from Chats while a chat tile has focus', () => {
  $selectedStoredSessionId.set('main-chat')
  $layoutTree.set(
    split('row', [
      group(['workspace'], { id: 'workspace-group' }),
      group(['session-tile:chat-one'], { id: 'chat-group' })
    ])
  )
  noteActiveTreeGroup('chat-group')
  const navigate = mount('/settings?tab=config:appearance')
  const chats = screen.getByRole('button', { name: 'Chats' })

  expect(screen.getByRole('button', { current: 'page' }).getAttribute('aria-label')).toBe('Settings')
  fireEvent.click(chats)
  // Back to the layout under Settings: the main chat's route, with the tile still beside it.
  expect(navigate).toHaveBeenCalledExactlyOnceWith(expect.objectContaining({ route: sessionRoute('main-chat') }))
})

describe('the open destination folds its own panel (Figma 1054:20985 / 1054:21668)', () => {
  afterEach(() => {
    act(() => setSidebarOpen(true))
    $widthClass.set('wide')
  })

  async function tooltipOf(button: HTMLElement) {
    fireEvent.pointerMove(button, { pointerType: 'mouse' })

    return (await screen.findByRole('tooltip')).textContent
  }

  it('hides and shows the chat sidebar from the open Chats button, which stays the open destination', async () => {
    $widthClass.set('wide')
    $globalNavCollapsed.set(true)
    const navigate = mount('/')
    const chats = screen.getByRole('button', { name: 'Chats' })

    expect(chats.getAttribute('aria-expanded')).toBe('true')
    expect(await tooltipOf(chats)).toContain(en.simplifiedAgents.hideChats)

    fireEvent.click(chats)
    expect($sidebarOpen.get()).toBe(false)
    expect(chats.getAttribute('aria-expanded')).toBe('false')
    expect(chats.getAttribute('aria-current')).toBe('page')
    expect(navigate).not.toHaveBeenCalled()

    fireEvent.click(chats)
    expect($sidebarOpen.get()).toBe(true)
    expect(navigate).not.toHaveBeenCalled()
  })

  it('names the hidden sidebar "Show chats" in collapsed icon mode', async () => {
    $widthClass.set('wide')
    $globalNavCollapsed.set(true)
    act(() => setSidebarOpen(false))
    mount('/')

    expect(await tooltipOf(screen.getByRole('button', { name: 'Chats' }))).toContain(en.simplifiedAgents.showChats)
  })

  /** The rail with real routing: a pick lands on its route, as in the app. */
  function mountRouted(route = '/') {
    function Routed() {
      const go = useNavigate()

      return <SimplifiedGlobalNav onNavigate={item => item.route && go(item.route)} />
    }

    render(
      <MemoryRouter initialEntries={[route]}>
        <RootTooltipProvider>
          <Routed />
        </RootTooltipProvider>
      </MemoryRouter>
    )
  }

  it.each([
    en.simplifiedAgents.library,
    en.profiles.title,
    CONNECTIONS,
    'Hermes Market',
    en.cron.title
  ])('keeps a hidden chat list hidden after a trip to %s and back', label => {
    $widthClass.set('wide')
    mountRouted('/')
    const chats = screen.getByRole('button', { name: 'Chats' })

    fireEvent.click(chats)
    expect($sidebarOpen.get()).toBe(false)

    fireEvent.click(screen.getByRole('button', { name: label }))
    expect(screen.getByRole('button', { name: label }).getAttribute('aria-current')).toBe('page')
    fireEvent.click(chats)

    expect(chats.getAttribute('aria-current')).toBe('page')
    expect($sidebarOpen.get()).toBe(false)
    expect(chats.getAttribute('aria-expanded')).toBe('false')
  })

  it.each([
    ['hidden', false],
    ['shown', true]
  ])('returns from Settings to the chats with the list still %s', (_state, open) => {
    $widthClass.set('wide')
    act(() => setSidebarOpen(open))
    mountRouted('/settings?tab=config:appearance')
    const chats = screen.getByRole('button', { name: 'Chats' })

    fireEvent.click(chats)

    expect(chats.getAttribute('aria-current')).toBe('page')
    expect($sidebarOpen.get()).toBe(open)
    expect(chats.getAttribute('aria-expanded')).toBe(String(open))
  })

  it('keeps a shown chat list shown after a trip to Library and back', () => {
    $widthClass.set('wide')
    mountRouted('/')
    const chats = screen.getByRole('button', { name: 'Chats' })

    fireEvent.click(screen.getByRole('button', { name: en.simplifiedAgents.library }))
    fireEvent.click(chats)

    expect($sidebarOpen.get()).toBe(true)
    expect(chats.getAttribute('aria-expanded')).toBe('true')
  })

  it('leaves a folded sidebar alone when the pick has no panel', () => {
    $widthClass.set('wide')
    act(() => setSidebarOpen(false))
    const navigate = mount('/')

    fireEvent.click(screen.getByRole('button', { name: 'Library' }))
    expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/artifacts' }))
    expect($sidebarOpen.get()).toBe(false)
  })

  it('re-picks non-chat destinations directly without a page panel (HADESK-265)', () => {
    $widthClass.set('wide')
    const navigate = mount('/capabilities', <PanelPage />)
    const capabilities = screen.getByRole('button', { name: 'Hermes Market' })

    expect(capabilities.hasAttribute('aria-expanded')).toBe(false)
    fireEvent.click(capabilities)
    expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/capabilities' }))
  })
})

/** The pointer handlers live on the handle, but releases are observed on the window. */
function resizeHandle(): HTMLElement {
  return screen.getByRole('separator', { name: /sidebar/ })
}

function startDrag(clientX = 200) {
  const handle = resizeHandle()
  fireEvent.pointerDown(handle, { button: 0, clientX, pointerId: 1 })
  return handle
}

function moveTo(clientX: number, buttons = 1) {
  fireEvent.pointerMove(window, { buttons, clientX })
}

const failingRoutine = {
  deliver: 'local',
  enabled: true,
  failure_streak: 1,
  id: 'job-flights',
  last_error: 'RuntimeError: The request timed out. Retry later.',
  latest_execution: { id: 'e1', status: 'failed' },
  name: 'Flight price monitor',
  next_run_at: '2099-01-01T07:00:00Z',
  profile: 'ops',
  prompt: 'Brief me',
  schedule: { expr: '0 7 * * *', kind: 'cron' },
  state: 'scheduled'
} as CronJob

describe('the resize splitter and its one render tree (HADESK-326)', () => {
  it('keeps one row tree and one progress value at 80, 120, 160, 200, and 240px', () => {
    mount('/')
    const nav = screen.getByRole('navigation')
    const chats = screen.getByRole('button', { name: en.simplifiedAgents.chats })

    for (const width of [80, 120, 160, 200, 240]) {
      act(() => $globalNavDragWidth.set(width))
      expect(nav.style.width).toBe(`${width}px`)
      expect(nav.style.getPropertyValue('--nav-p')).not.toBe('')
      // The same button node survives every width: no collapsed/expanded swap at a threshold.
      expect(screen.getByRole('button', { name: en.simplifiedAgents.chats })).toBe(chats)
      expect(chats.classList.contains('portal-nav-row')).toBe(true)
      expect(chats.querySelector('.portal-nav-row-label')?.textContent).toBe(en.simplifiedAgents.chats)
      expect(screen.getByRole('navigation').querySelector('.portal-chrome-button')).toBeNull()
    }

    expect(Number(nav.style.getPropertyValue('--nav-p'))).toBe(1)
    expect(nav.getAttribute('data-expanded')).toBe('true')

    act(() => $globalNavDragWidth.set(120))
    expect(nav.hasAttribute('data-expanded')).toBe(false)
    expect(nav.getAttribute('data-collapsed')).toBe('false')
  })

  it('fades labels out earlier while collapsing than it fades them in while expanding', () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')

    startDrag(200)
    moveTo(160)
    const collapsing = Number(nav.style.getPropertyValue('--nav-label-opacity'))
    fireEvent.pointerUp(window)

    act(() => $globalNavCollapsed.set(true))
    startDrag(0)
    moveTo(80)
    const expanding = Number(nav.style.getPropertyValue('--nav-label-opacity'))
    fireEvent.pointerUp(window)

    expect(collapsing).toBeGreaterThan(0)
    expect(expanding).toBeGreaterThan(collapsing)
  })

  it('anchors the Routines alert dot to the icon box at every width', () => {
    $cronJobs.set([failingRoutine])
    mount('/')
    const icon = screen.getByRole('button', { name: en.cron.title }).querySelector('.portal-nav-row-icon') as HTMLElement
    const dot = icon.querySelector('[data-slot="rail-alert"]') as HTMLElement

    expect(dot).toBeTruthy()
    expect(screen.getByRole('button', { name: en.cron.title }).getAttribute('aria-description')).toContain('routine')

    act(() => $globalNavDragWidth.set(160))
    expect(icon.querySelector('[data-slot="rail-alert"]')).toBe(dot)
    act(() => $globalNavDragWidth.set(240))
    expect(icon.querySelector('[data-slot="rail-alert"]')).toBe(dot)
  })

  it('caps the expanded width at 240px and rubber-bands over-drag to at most 16px', () => {
    expect(GLOBAL_NAV_MAX_WIDTH).toBe(240)
    expect(globalNavRubberWidth(280)).toBeGreaterThan(240)
    expect(globalNavRubberWidth(280)).toBeLessThan(240 + 16)
    expect(globalNavRubberWidth(10_000)).toBeLessThanOrEqual(256)

    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    startDrag()
    moveTo(1200)
    const nav = screen.getByRole('navigation')
    const dragged = Number.parseFloat(nav.style.width)
    expect(dragged).toBeGreaterThan(240)
    expect(dragged).toBeLessThanOrEqual(256)
    fireEvent.pointerUp(window)
    expect(nav.style.width).toBe('240px')
  })

  it('applies the rubber band once: 280px paints 250px and an endless over-drag asymptotes at 256px', () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')

    startDrag(200)
    moveTo(280)
    expect(Number.parseFloat(nav.style.width)).toBe(250)
    expect($globalNavDragWidth.get()).toBeGreaterThan(240)
    expect($globalNavDragWidth.get()).toBeLessThan(256)
    // Release hands the already rubber-banded width to the snap: no second fold on the way out.
    fireEvent.pointerUp(window)
    expect(nav.style.width).toBe('240px')

    startDrag(200)
    moveTo(10_000)
    expect(Number.parseFloat(nav.style.width)).toBe(256)
    fireEvent.pointerUp(window)
  })

  it('opens the resize hint on hover and drops it the instant the pointer leaves the strip', async () => {
    mount('/')
    const handle = resizeHandle()

    fireEvent.pointerEnter(handle)
    expect((await screen.findByRole('tooltip')).textContent).toContain('Drag to resize · click to collapse')

    fireEvent.pointerLeave(handle)
    await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
  })

  it('does not flash the hint when the cursor crosses the strip just after another tip closed', async () => {
    mount(
      '/',
      <Tip label="Neighbour">
        <button type="button">Neighbour</button>
      </Tip>
    )
    const neighbour = screen.getByRole('button', { name: 'Neighbour' })

    fireEvent.pointerMove(neighbour, { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toContain('Neighbour')
    fireEvent.pointerLeave(neighbour)
    await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())

    // The page is warm now, so Radix would open any trigger it sees with no delay. A cursor
    // crossing the strip on its way into the sidebar must never show the hint.
    const handle = resizeHandle()
    fireEvent.pointerEnter(handle)
    fireEvent.pointerMove(handle, { pointerType: 'mouse' })
    expect(screen.queryByRole('tooltip')).toBeNull()

    fireEvent.pointerLeave(handle)
    await new Promise(resolve => setTimeout(resolve, 400))
    expect(screen.queryByRole('tooltip')).toBeNull()

    // ...nor leave the page warm: past the cooldown, the neighbour waits its delay again.
    fireEvent.pointerMove(neighbour, { pointerType: 'mouse' })
    expect(screen.queryByRole('tooltip')).toBeNull()
    expect((await screen.findByRole('tooltip')).textContent).toContain('Neighbour')
  })

  it('warms the page once the hint really opened, and lets it cool after the pointer leaves', async () => {
    const wait = (ms: number) => act(() => new Promise<void>(resolve => setTimeout(resolve, ms)))

    mount(
      '/',
      <Tip label="Neighbour">
        <button type="button">Neighbour</button>
      </Tip>
    )
    const neighbour = screen.getByRole('button', { name: 'Neighbour' })
    const handle = resizeHandle()

    const showThenLeave = async () => {
      fireEvent.pointerEnter(handle)
      fireEvent.pointerMove(handle, { pointerType: 'mouse' })
      expect((await screen.findByRole('tooltip')).textContent).toContain('Drag to resize')
      fireEvent.pointerLeave(handle)
      await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
    }

    await showThenLeave()
    await wait(100)
    fireEvent.pointerMove(neighbour, { pointerType: 'mouse' })
    expect(neighbour.dataset.state).toBe('instant-open')
    fireEvent.pointerLeave(neighbour)
    await wait(400)

    await showThenLeave()
    await wait(400)
    fireEvent.pointerMove(neighbour, { pointerType: 'mouse' })
    expect(neighbour.dataset.state).toBe('closed')
  })

  it('stays cold when a press lands just as the hint is about to open', () => {
    vi.useFakeTimers()

    try {
      mount(
        '/',
        <Tip label="Neighbour">
          <button type="button">Neighbour</button>
        </Tip>
      )
      const handle = resizeHandle()

      fireEvent.pointerEnter(handle)
      fireEvent.pointerMove(handle, { pointerType: 'mouse' })
      // Stop between our delay firing and Radix acting on it, and press there.
      act(() => void vi.advanceTimersToNextTimer())
      fireEvent.pointerDown(handle, { button: 0, clientX: 200, pointerId: 1 })
      act(() => void vi.advanceTimersByTime(50))
      expect(screen.queryByRole('tooltip')).toBeNull()
      act(() => void window.dispatchEvent(new Event('pointerup')))
      fireEvent.pointerLeave(handle)
      act(() => void vi.advanceTimersByTime(400))

      const neighbour = screen.getByRole('button', { name: 'Neighbour' })
      fireEvent.pointerMove(neighbour, { pointerType: 'mouse' })
      expect(neighbour.dataset.state).toBe('closed')
    } finally {
      vi.useRealTimers()
    }
  })

  it('does not latch the hint (or focus) to the handle when a drag ends and the pointer leaves', async () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const handle = resizeHandle()

    // The reported jank: press inside the hover-open delay so that open fires while the drag owns
    // the pointer, then release with the cursor off the strip.
    fireEvent.pointerDown(document.body) // pointer modality, as a real click reports
    fireEvent.pointerEnter(handle)
    fireEvent.pointerMove(handle, { pointerType: 'mouse', clientX: 200 })

    // A click can leave DOM focus on the tabbable separator; Radix opens a tip on ANY trigger
    // focus, so that focus must not survive the pointer leaving the drag region.
    act(() => handle.focus())
    fireEvent.pointerDown(handle, { button: 0, clientX: 200, pointerId: 1 })
    moveTo(140)

    // The delayed hover open resolves mid-drag and must stay unseen.
    await new Promise(resolve => setTimeout(resolve, 240))
    expect(screen.queryByRole('tooltip')).toBeNull()

    fireEvent.pointerUp(window)
    fireEvent.pointerLeave(handle)
    await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
    expect(document.activeElement).not.toBe(handle)

    // A stray move inside the strip must not resurrect it: only a fresh enter may.
    fireEvent.pointerMove(handle, { pointerType: 'mouse' })
    await new Promise(resolve => setTimeout(resolve, 260))
    expect(screen.queryByRole('tooltip')).toBeNull()

    fireEvent.pointerEnter(handle)
    expect(await screen.findByRole('tooltip')).toBeTruthy()
    fireEvent.pointerLeave(handle)
    await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())
  })

  it('keeps the hint on keyboard focus, resizes from the keys, and dismisses it on Escape or blur', async () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')
    const handle = resizeHandle()

    fireEvent.keyDown(document, { key: 'Tab' })
    act(() => handle.focus())
    expect((await screen.findByRole('tooltip')).textContent).toContain('Drag to resize · click to collapse')

    fireEvent.keyDown(handle, { key: 'ArrowRight' })
    expect(nav.style.width).toBe('208px')

    fireEvent.keyDown(handle, { key: 'Escape' })
    await waitFor(() => expect(screen.queryByRole('tooltip')).toBeNull())

    // Dismissing the hint leaves the separator focused, so the keyboard contract still works.
    fireEvent.keyDown(handle, { key: 'ArrowLeft' })
    expect(nav.style.width).toBe('200px')

    act(() => handle.blur())
    expect(document.activeElement).not.toBe(handle)
  })

  it('never raises the resize hint while a drag is in progress', async () => {
    mount('/')
    startDrag()
    moveTo(180)
    expect(screen.getByRole('navigation').getAttribute('data-dragging')).toBe('true')

    fireEvent.pointerMove(resizeHandle(), { pointerType: 'mouse' })
    const { promise, resolve } = Promise.withResolvers<void>()
    setTimeout(resolve, 120)
    await promise
    expect(screen.queryByRole('tooltip')).toBeNull()

    fireEvent.pointerUp(window)
  })

  it('offers the Settings tooltip when compact collapses the rail', async () => {
    $widthClass.set('compact')
    mount('/')
    const settings = screen.getByRole('button', { name: en.commandCenter.settings })

    fireEvent.pointerMove(settings, { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toContain(en.commandCenter.settings)

    act(() => $widthClass.set('wide'))
  })

  it.each([
    ['pointerup', () => fireEvent.pointerUp(window)],
    ['pointercancel', () => fireEvent.pointerCancel(window)],
    ['blur', () => fireEvent.blur(window)],
    ['lostpointercapture', () => fireEvent(resizeHandle(), new Event('lostpointercapture'))]
  ])('ends the drag on %s', (_label, release) => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    startDrag()
    moveTo(260)
    expect(screen.getByRole('navigation').getAttribute('data-dragging')).toBe('true')
    release()
    expect(screen.getByRole('navigation').hasAttribute('data-dragging')).toBe(false)
  })

  it('ends a drag when a pointermove arrives with no buttons held', () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    startDrag()
    moveTo(260)
    moveTo(280, 0)
    expect(screen.getByRole('navigation').hasAttribute('data-dragging')).toBe(false)
  })

  it('shows only "Release to collapse" below 160px, never a pixel counter', () => {
    mount('/')
    startDrag()
    moveTo(140)

    expect(screen.getAllByText('Release to collapse').length).toBeGreaterThan(0)
    expect(screen.queryByText('140px')).toBeNull()
    expect(
      screen.getByRole('navigation').querySelector('[data-slot="global-nav-drag-pill"]')?.textContent
    ).toBe('Release to collapse')
    expect(screen.getByRole('navigation').querySelector('[data-slot="global-nav-collapse-outline"]')).toBeTruthy()
  })

  it('runs the splitter from the keyboard and describes the width on focus and keypress', () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')
    const handle = resizeHandle()

    fireEvent.focus(handle)
    expect(handle.getAttribute('aria-valuetext')).toBe('Expanded, 200 pixels wide')
    expect(handle.getAttribute('aria-valuemin')).toBe('80')
    expect(handle.getAttribute('aria-valuemax')).toBe('240')
    expect(handle.getAttribute('aria-controls')).toBe(nav.id)
    expect(handle.getAttribute('aria-orientation')).toBe('vertical')

    fireEvent.keyDown(handle, { key: 'ArrowRight' })
    expect(nav.style.width).toBe('208px')
    expect(handle.getAttribute('aria-valuetext')).toBe('Expanded, 208 pixels wide')

    fireEvent.keyDown(handle, { key: 'ArrowLeft' })
    expect(nav.style.width).toBe('200px')

    fireEvent.keyDown(handle, { key: 'ArrowLeft' })
    expect(nav.style.width).toBe('80px')
    expect(handle.getAttribute('aria-label')).toBe('Expand sidebar')
    expect(handle.getAttribute('aria-valuetext')).toBe('Collapsed')

    fireEvent.keyDown(handle, { name: 'Enter', key: 'Enter' })
    expect(nav.style.width).toBe('200px')

    fireEvent.keyDown(handle, { key: ' ' })
    expect(nav.style.width).toBe('80px')

    fireEvent.keyDown(handle, { key: 'ArrowRight' })
    expect(nav.style.width).toBe('200px')
  })

  it('snaps instantly under reduced motion', () => {
    document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')
    const handle = startDrag()
    fireEvent.pointerUp(handle)
    expect(nav.style.width).toBe('80px')
    expect(nav.getAttribute('data-collapsed')).toBe('true')
    expect(screen.getByText('Sidebar collapsed')).toBeTruthy()
  })

  it('suppresses the collapsed tooltip as soon as the row stops being icon-only', async () => {
    $globalNavCollapsed.set(true)
    mount('/')
    const chats = screen.getByRole('button', { name: en.simplifiedAgents.chats })
    fireEvent.pointerMove(chats, { pointerType: 'mouse' })
    expect((await screen.findByRole('tooltip')).textContent).toBeTruthy()

    act(() => $globalNavDragWidth.set(120))
    fireEvent.pointerMove(screen.getByRole('button', { name: en.simplifiedAgents.chats }), { pointerType: 'mouse' })
    await new Promise(resolve => setTimeout(resolve, 120))
    expect(screen.queryByRole('tooltip')).toBeNull()
  })

  it('clamps any persisted wider width to the 240px maximum', () => {
    setGlobalNavWidth(GLOBAL_NAV_MAX_WIDTH + 80)
    expect($globalNavWidth.get()).toBe(GLOBAL_NAV_MAX_WIDTH)
    expect(clampGlobalNavWidth(GLOBAL_NAV_MAX_WIDTH + 80)).toBe(GLOBAL_NAV_MAX_WIDTH)
  })

  it('tracks and clamps the drag pill Y along the rail without reading layout on pointermove', () => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')
    const handle = resizeHandle()
    const rectSpy = vi.spyOn(nav, 'getBoundingClientRect').mockReturnValue({
      bottom: 640,
      height: 600,
      left: 0,
      right: 200,
      toJSON: () => ({}),
      top: 40,
      width: 200,
      x: 0,
      y: 40
    } as DOMRect)

    fireEvent.pointerDown(handle, { button: 0, clientX: 200, clientY: 160, pointerId: 1 })
    expect(rectSpy).toHaveBeenCalledTimes(1)
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('120px')

    // Drag past collapse threshold at upper Y, then track vertically without changing X.
    fireEvent.pointerMove(window, { buttons: 1, clientX: 130, clientY: 180 })
    expect(nav.querySelector('[data-slot="global-nav-drag-pill"]')?.textContent).toBe('Release to collapse')
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('140px')

    fireEvent.pointerMove(window, { buttons: 1, clientX: 130, clientY: 420 })
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('380px')

    // Horizontal width change (re-rendering <nav style={...}>) must preserve the tracked Y.
    fireEvent.pointerMove(window, { buttons: 1, clientX: 110, clientY: 420 })
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('380px')

    // Clamp cleanly inside top and bottom rail edges.
    fireEvent.pointerMove(window, { buttons: 1, clientX: 110, clientY: -40 })
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('24px')

    fireEvent.pointerMove(window, { buttons: 1, clientX: 110, clientY: 900 })
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('576px')

    // Zero per-frame layout reads during pointermove.
    expect(rectSpy).toHaveBeenCalledTimes(1)

    fireEvent.pointerUp(window)
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('')
    rectSpy.mockRestore()
  })

  it('scales the tracked drag pill Y by the browser UI zoom factor', () => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    window.document.documentElement.style.setProperty('--browser-ui-scale', '1.25')
    try {
      mount('/')
      const nav = screen.getByRole('navigation')
      const handle = resizeHandle()
      const rectSpy = vi.spyOn(nav, 'getBoundingClientRect').mockReturnValue({
        bottom: 800,
        height: 750,
        left: 0,
        right: 250,
        toJSON: () => ({}),
        top: 50,
        width: 250,
        x: 0,
        y: 50
      } as DOMRect)

      // Rail height in local CSS px is 750 / 1.25 = 600; clientY 350 -> (350 - 50) / 1.25 = 240px.
      fireEvent.pointerDown(handle, { button: 0, clientX: 250, clientY: 350, pointerId: 1 })
      fireEvent.pointerMove(window, { buttons: 1, clientX: 140, clientY: 350 })
      expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('240px')

      // Bottom clamp is 600 - 24 = 576px in local CSS px.
      fireEvent.pointerMove(window, { buttons: 1, clientX: 140, clientY: 950 })
      expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('576px')

      fireEvent.pointerUp(window)
      rectSpy.mockRestore()
    } finally {
      window.document.documentElement.style.removeProperty('--browser-ui-scale')
    }
  })

  it.each([
    ['pointercancel', () => fireEvent.pointerCancel(window)],
    ['blur', () => fireEvent.blur(window)],
    ['lostpointercapture', () => fireEvent(resizeHandle(), new Event('lostpointercapture'))],
    ['buttons === 0', () => fireEvent.pointerMove(window, { buttons: 0, clientX: 120, clientY: 220 })]
  ])('clears the tracked drag pill Y when the drag ends via %s', (_label, release) => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    mount('/')
    const nav = screen.getByRole('navigation')
    const handle = resizeHandle()
    fireEvent.pointerDown(handle, { button: 0, clientX: 200, clientY: 220, pointerId: 1 })
    fireEvent.pointerMove(window, { buttons: 1, clientX: 120, clientY: 220 })
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('220px')

    release()
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('')
  })

  it('does not publish a drag pill Y when expanding from collapsed', () => {
    window.document.documentElement.setAttribute('data-renderer-animations-paused', 'true')
    $globalNavCollapsed.set(true)
    mount('/')
    const nav = screen.getByRole('navigation')
    const handle = resizeHandle()
    fireEvent.pointerDown(handle, { button: 0, clientX: 80, clientY: 240, pointerId: 1 })
    fireEvent.pointerMove(window, { buttons: 1, clientX: 140, clientY: 320 })
    expect(nav.querySelector('[data-slot="global-nav-drag-pill"]')).toBeNull()
    expect(nav.style.getPropertyValue('--nav-drag-pill-y')).toBe('')
    fireEvent.pointerUp(window)
  })
})

describe('the rail signals a waiting update (HADESK-329)', () => {
  const updateRow = () => screen.getByRole('navigation').querySelector('[data-slot="global-nav-update"]')

  it('adds no update row while the install is current', () => {
    $updateStatus.set({ behind: 0, supported: true, updateAvailable: false })
    mount('/')

    expect(updateRow()).toBeNull()
  })

  it('shows "Update available" in the rail foot and opens the Updates window from it', () => {
    $updateStatus.set({ behind: 3, supported: true, targetSha: 'abc123' })
    mount('/')

    const foot = screen.getByRole('navigation').querySelector('.portal-rail-foot') as HTMLElement
    const row = within(foot).getByRole('button', { name: 'Update available' })
    expect(row.querySelector('[data-slot="rail-alert"]')).toBeTruthy()

    fireEvent.click(row)

    expect($updateOverlayOpen.get()).toBe(true)
    expect($updateOverlayTarget.get()).toBe('client')
  })

  it('names a staged update "Restart to update" and an install in progress by its stage', () => {
    $updateStatus.set({ behind: 1, prestageStatus: 'ready', supported: true })
    mount('/')
    expect(screen.getByRole('button', { name: en.updates.restartToUpdate })).toBeTruthy()

    act(() => $updateApply.set({ ...$updateApply.get(), applying: true, stage: 'fetch' }))
    expect(screen.getByRole('button', { name: en.updates.stages.fetch })).toBeTruthy()
    expect(updateRow()?.getAttribute('data-phase')).toBe('installing')
  })
})

describe('the global-nav header participates in window drag without blocking its buttons', () => {
  it('marks the header as a drag container while keeping the wing toggle and search button interactive', () => {
    mount('/')
    const header = screen.getByRole('navigation').querySelector<HTMLElement>('[data-slot="global-nav-header"]')!
    expect(header.getAttribute('data-window-drag')).toBe('')
    expect(header.querySelector<HTMLButtonElement>('[data-slot="global-nav-badge"]')?.type).toBe('button')
    expect(header.querySelector<HTMLButtonElement>('.portal-nav-search-btn')?.type).toBe('button')
  })
})
