import { QueryClient, QueryClientProvider } from '@tanstack/react-query'
import { act, cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import type { ReactNode } from 'react'
import { MemoryRouter } from 'react-router'
import { afterEach, describe, expect, it, vi } from 'vitest'

// import { connectionsCopy } from '@/app/capabilities/connectors/redesign/connections-copy'
import { group, split } from '@/components/pane-shell/tree/model'
import { $layoutTree, noteActiveTreeGroup } from '@/components/pane-shell/tree/store'
import { RootTooltipProvider } from '@/components/ui/tooltip'
import { registry } from '@/contrib/registry'
import { en } from '@/i18n/en'
import { GLOBAL_NAV_BRAND_AREA } from '@/sdk/areas'
import { $clerkSession, DISABLED_CLERK_SNAPSHOT } from '@/store/clerk-session'
import { $freeTierStatus } from '@/store/free-tier'
import { $globalNavCollapsed, $globalNavWidth, GLOBAL_NAV_DEFAULT_WIDTH } from '@/store/global-nav'
import { $sidebarOpen, setSidebarOpen } from '@/store/layout'
import type { FreeTierStatus } from '@/types/hermes'

import { usePageSidebarOpen } from '../../overlays/page-sidebar'
import { $widthClass } from '../../redesign/breakpoints'

import { SimplifiedGlobalNav } from './simplified-global-nav'
// Hidden for now: the left-rail "Connections" row is commented out in SimplifiedGlobalNav.
// const CONNECTIONS = connectionsCopy('en').page.title

afterEach(() => {
  cleanup()
  $layoutTree.set(null)
  noteActiveTreeGroup(null)
  $globalNavCollapsed.set(false)
  $globalNavWidth.set(GLOBAL_NAV_DEFAULT_WIDTH)
  $freeTierStatus.set(null)
  $clerkSession.set({ ...DISABLED_CLERK_SNAPSHOT })
})

/** A page that owns a sidebar panel (Agents, Schedules, Settings) is on screen. */
function PanelPage() {
  usePageSidebarOpen()

  return null
}

function mount(route = '/', page?: ReactNode) {
  const navigate = vi.fn()
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={[route]}>
        <RootTooltipProvider>
          <SimplifiedGlobalNav onNavigate={navigate} />
          {page}
        </RootTooltipProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )

  return navigate
}

it.each([
  [en.profiles.title, '/profiles'],
  // [CONNECTIONS, '/connections'],
  ['Capabilities', '/capabilities'],
  [en.simplifiedAgents.library, '/artifacts'],
  [en.cron.title, '/cron']
])('opens %s using its existing destination', (label, route) => {
  const navigate = mount()
  fireEvent.click(screen.getByRole('button', { name: label }))
  expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route }))
})

it('keeps the five redesign destinations in order, each with its own glyph', () => {
  mount('/')

  const core = screen.getByRole('navigation').querySelector('[data-slot="rail-core"]') as HTMLElement
  const buttons = within(core).getAllByRole('button')
  expect(buttons.map(button => button.getAttribute('aria-label'))).toEqual([
    en.simplifiedAgents.chats,
    en.profiles.title,
    // CONNECTIONS,
    'Capabilities',
    en.simplifiedAgents.library,
    en.cron.title
  ])
  // expect(screen.getByRole('button', { name: CONNECTIONS }).querySelector('.codicon-symbol-misc')).toBeTruthy()
  expect(screen.getByRole('button', { name: 'Capabilities' }).querySelector('.codicon-plug')).toBeTruthy()
})

it('mounts a globalNav.brand contribution in the header and falls back to the mark', () => {
  mount('/')
  const header = screen.getByRole('navigation').querySelector('[data-slot="global-nav-header"]') as HTMLElement
  expect(header.querySelector('[data-slot="global-nav-badge"]')).toBeTruthy()

  let dispose = () => {}
  act(() => {
    dispose = registry.register({
      area: GLOBAL_NAV_BRAND_AREA,
      id: 'test-brand',
      render: () => <span data-testid="brand-contribution">account</span>
    })
  })

  try {
    expect(within(header).getByTestId('brand-contribution')).toBeTruthy()
    expect(header.querySelector('[data-slot="global-nav-badge"]')).toBeNull()
  } finally {
    act(() => dispose())
  }

  expect(header.querySelector('[data-slot="global-nav-badge"]')).toBeTruthy()
})

it('shows the active Clerk organization name and logo in the brand, falling back to Unitalk', () => {
  mount('/')

  const brand = () => screen.getByRole('navigation').querySelector('.portal-nav-brand')
  expect(brand()?.textContent).toBe(en.updates.appName)

  act(() =>
    $clerkSession.set({
      ...DISABLED_CLERK_SNAPSHOT,
      activeOrganization: {
        id: 'org_1',
        imageUrl: 'https://example.test/acme.png',
        membersCount: 1,
        name: 'Acme',
        role: 'org:admin',
        slug: 'acme'
      }
    })
  )
  expect(brand()?.textContent).toBe('Acme')
  expect(
    screen.getByRole('navigation').querySelector('[data-slot="global-nav-badge"] img')?.getAttribute('src')
  ).toBe('https://example.test/acme.png')
})

it('shows organization initials when the active organization has no logo', () => {
  act(() =>
    $clerkSession.set({
      ...DISABLED_CLERK_SNAPSHOT,
      activeOrganization: {
        id: 'org_1',
        imageUrl: null,
        membersCount: 1,
        name: 'Acme Cloud',
        role: 'org:admin',
        slug: 'acme'
      }
    })
  )
  mount('/')

  expect(screen.getByRole('navigation').querySelector('[data-slot="global-nav-badge"] span')?.textContent).toBe('AC')
})

it('does not add the fork-hidden Nous sign-in chip for a free-tier guest', () => {
  $freeTierStatus.set({ available: true, has_guest: true } as FreeTierStatus)
  mount('/')
  expect(screen.queryByRole('button', { name: en.freeTier.signIn })).toBeNull()
})

it.each(['skills', 'plugins'])('keeps Capabilities active for its %s tab without a dropdown', tab => {
  const navigate = mount(`/capabilities?tab=${tab}`)
  const button = screen.getByRole('button', { name: 'Capabilities' })
  expect(button.getAttribute('aria-current')).toBe('page')
  expect(screen.queryByRole('button', { name: 'Skills' })).toBeNull()
  fireEvent.click(button)
  expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/capabilities' }))
  expect(screen.queryByRole('menu')).toBeNull()
})

// Hidden for now: the left-rail "Connections" row is commented out in SimplifiedGlobalNav.
// it.each(['connectors', 'messaging'])('keeps Connections active for its %s tab', tab => {
//   const navigate = mount(`/connections?tab=${tab}`)
//   const button = screen.getByRole('button', { name: CONNECTIONS })
//   expect(button.getAttribute('aria-current')).toBe('page')
//   expect(screen.getByRole('button', { name: 'Capabilities' }).hasAttribute('aria-current')).toBe(false)
//   fireEvent.click(button)
//   expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/connections' }))
// })

it.each([
  ['/settings?agentProfile=research&panel=settings&tab=config:model', en.profiles.title],
  ['/settings?tab=config:appearance', 'Settings']
])('marks the owning rail destination on %s', (route, label) => {
  mount(route)
  expect(screen.getByRole('button', { current: 'page' }).getAttribute('aria-label')).toBe(label)
})

it('opens the 240px Settings popover menu with sections, AI Collaborator settings, System status, and Documentation (HADESK-265)', () => {
  render(
    <QueryClientProvider client={new QueryClient()}>
      <MemoryRouter initialEntries={['/']}>
        <RootTooltipProvider>
          <SimplifiedGlobalNav onNavigate={vi.fn()} renderStatus={() => <div>System status body</div>} />
        </RootTooltipProvider>
      </MemoryRouter>
    </QueryClientProvider>
  )
  fireEvent.click(screen.getByRole('button', { name: 'Settings' }))
  const menu = screen.getByRole('menu', { name: 'Settings' })
  // Account & Plan menu entry hidden for now
  // expect(within(menu).getByRole('menuitem', { name: /Account & Plan/i })).toBeTruthy()
  expect(within(menu).getByRole('menuitem', { name: /AI Collaborator settings/i })).toBeTruthy()
  expect(within(menu).getByRole('menuitem', { name: /System/i })).toBeTruthy()
  expect(within(menu).getByRole('menuitem', { name: /Documentation/i })).toBeTruthy()

  fireEvent.click(within(menu).getByRole('menuitem', { name: /System/i }))
  expect(screen.getByText('System status body')).toBeTruthy()
})

it('collapses to 80px and expands back to remembered width via `[` shortcut (HADESK-265)', () => {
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

it('follows the focused chat tile instead of the workspace page underneath it', () => {
  $layoutTree.set(
    split('row', [
      group(['workspace'], { id: 'workspace-group' }),
      group(['session-tile:chat-one'], { id: 'chat-group' })
    ])
  )
  noteActiveTreeGroup('workspace-group')
  mount('/capabilities?tab=skills')
  const capabilities = screen.getByRole('button', { name: 'Capabilities' })
  const chats = screen.getByRole('button', { name: 'Chats' })
  expect(capabilities.getAttribute('aria-current')).toBe('page')
  act(() => noteActiveTreeGroup('chat-group'))
  expect(chats.getAttribute('aria-current')).toBe('page')
  expect(capabilities.hasAttribute('aria-current')).toBe(false)
  act(() => noteActiveTreeGroup('workspace-group'))
  expect(capabilities.getAttribute('aria-current')).toBe('page')
  expect(chats.hasAttribute('aria-current')).toBe(false)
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

  it('navigates to the chats from another destination and brings a folded sidebar back with them', () => {
    $widthClass.set('wide')
    act(() => setSidebarOpen(false))
    const navigate = mount('/artifacts')
    const chats = screen.getByRole('button', { name: 'Chats' })

    expect(chats.hasAttribute('aria-expanded')).toBe(false)
    fireEvent.click(chats)
    expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/' }))
    expect($sidebarOpen.get()).toBe(true)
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
    const capabilities = screen.getByRole('button', { name: 'Capabilities' })

    expect(capabilities.hasAttribute('aria-expanded')).toBe(false)
    fireEvent.click(capabilities)
    expect(navigate).toHaveBeenCalledWith(expect.objectContaining({ route: '/capabilities' }))
  })
})
