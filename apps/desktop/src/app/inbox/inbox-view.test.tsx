import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { atom } from 'nanostores'
import { MemoryRouter, useLocation } from 'react-router'
import { afterEach, expect, it, vi } from 'vitest'

import type { DesktopConnectionsRegistry, HermesConnection } from '@/global'
import { I18nProvider } from '@/i18n'
import { $connectionsRegistry } from '@/store/connection-registry-state'
import { beginCronJobsRequest, commitCronJobsRequest, setCronJobs } from '@/store/cron'
import * as Gateway from '@/store/gateway'
import { $inboxItems, _resetInboxForTests, markInboxItemRead, refreshInbox } from '@/store/inbox'
import { clearNotifications } from '@/store/notifications'
import { $activeGatewayProfile, $profiles, $showAllProfiles } from '@/store/profile'
import {
  $connection,
  $sessionResumeRequest,
  forgetSessionOwnerHintsForSession,
  getSessionOwnerHint,
  setCronSessions
} from '@/store/session'
import { requestForSessionProfile } from '@/store/session-request-router'
import { $sessionTiles, setSessionTileDelegate } from '@/store/session-states'
import { providePortalPresentation } from '@/store/shell-presentation'
import { $shellChoice } from '@/store/shell-variant'
import type { CronJob } from '@/types/cron'
import type { ProfileInfo, SessionInfo } from '@/types/hermes'

import { InboxNavBadge } from '../chat/sidebar/inbox-nav-badge'
import { ErrorToasts } from '../contrib/error-toasts'
import { RouteTileContext } from '../overlays/overlay-view'
import { CRON_ROUTE } from '../routes'
import { $routineSelection } from '../routines/routines-store'

import { $inboxUnreadOnly } from './use-inbox-filter'

import { InboxView } from './index'

// The gateway answers `inbox.list` with nothing filed by default; individual tests may override.
vi.mock('@/store/gateway', async importActual => ({
  ...(await importActual<typeof Gateway>()),
  requestGatewayForAgent: vi.fn(async () => ({ items: [], unread_count: 0 })),
  retainGatewayForSessionTurn: vi.fn(async () => () => {})
}))

afterEach(() => {
  cleanup()
  providePortalPresentation(atom(false))
  $shellChoice.set(null)
  $inboxUnreadOnly.set(false)
  _resetInboxForTests()
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({ items: [], unread_count: 0 })
})

function Where() {
  const { pathname, search } = useLocation()
  return <output aria-label="path">{pathname + search}</output>
}

async function renderInbox(redesign: boolean, inSplit = false) {
  // The shell leaf drives wording; $shellChoice drives which page (and DOM) the component renders.
  providePortalPresentation(atom(redesign))
  $shellChoice.set(redesign)
  render(
    <MemoryRouter initialEntries={['/inbox']}>
      <I18nProvider configClient={null} initialLocale="en">
        <InboxNavBadge />
        <RouteTileContext.Provider value={inSplit}>
          <InboxView />
        </RouteTileContext.Provider>
        <Where />
      </I18nProvider>
    </MemoryRouter>
  )
  await act(async () => {})
}

it('says which routine results land here and where to check the rest', async () => {
  await renderInbox(true)

  expect(screen.getByRole('heading', { level: 1, name: 'Inbox' })).toBeTruthy()
  expect(screen.getByText('No results yet')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Routines' }))
  expect(screen.getByLabelText('path').textContent).toBe(CRON_ROUTE)
})

it('gives the classic shell the same correction in its own words', async () => {
  await renderInbox(false)

  expect(screen.queryByRole('heading', { level: 1 })).toBeNull()
  expect(screen.getByRole('button', { name: 'Scheduled jobs' })).toBeTruthy()
})

it('renders each inbox item on the shared card surface with unread status and preview', async () => {
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValueOnce({
    items: [
      {
        delivered_at: 1_800_000_000,
        job_id: 'job-1',
        job_name: 'Morning Release Watch',
        preview: 'Checked release assets and open PRs.',
        running: false,
        session_id: 'run-1',
        unread: true
      },
      {
        delivered_at: 1_799_990_000,
        job_id: 'job-2',
        job_name: 'Nightly CI Digest',
        preview: 'Desktop and gateway suites passed.',
        running: true,
        session_id: 'run-2',
        unread: false
      }
    ],
    unread_count: 1
  })

  await renderInbox(true)

  const rows = screen.getAllByRole('button').filter(el => el.getAttribute('data-slot') === 'row-button')
  expect(rows).toHaveLength(2)

  expect(screen.getByRole('status', { name: 'Unread' })).toBeTruthy()
  expect(screen.getByText('Morning Release Watch')).toBeTruthy()
  expect(screen.getByText('Checked release assets and open PRs.')).toBeTruthy()
  expect(screen.getByText('Running')).toBeTruthy()
})

it('marks only a result the gateway reports as failed', async () => {
  const row = { delivered_at: 10, job_id: 'job', preview: 'Text', running: false, unread: false }
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValueOnce({
    items: [
      { ...row, failed: true, job_name: 'Price watch', session_id: 'run-1' },
      // What an older gateway sends for any run: no field.
      { ...row, job_name: 'Digest', session_id: 'run-2' }
    ],
    unread_count: 0
  })

  await renderInbox(true)

  expect(screen.getAllByText('Failed')).toHaveLength(1)
  expect(screen.getByRole('button', { name: /Price watch.*Failed/ })).toBeTruthy()
})

it.each([
  ['redesign', true],
  ['classic', false]
])('offers Retry, not "No results yet", when one agent fails and the rest are empty (%s)', async (_, redesign) => {
  $connection.set({ connectionId: 'lab', mode: 'remote' } as HermesConnection)
  $profiles.set([{ name: 'default' }, { name: 'work' }] as ProfileInfo[])
  $showAllProfiles.set(true)
  let down = true
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_connection, profile) => {
    if (profile === 'work' && down) {
      throw new Error('socket hang up')
    }

    return { items: [], unread_count: 0 }
  })
  try {
    await renderInbox(redesign)
    expect(screen.queryByText('No results yet')).toBeNull()
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await act(async () => {})
    expect(screen.getByRole<HTMLButtonElement>('button', { name: 'Retry' }).disabled).toBe(false)

    down = false
    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    expect(await screen.findByText('No results yet')).toBeTruthy()
    expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  } finally {
    $showAllProfiles.set(false)
    $profiles.set([])
    $connection.set(null)
  }
})

it('opens a result on its own agent and pins that route for resume and replies', async () => {
  const owner = { connectionId: 'lab', profile: 'work' }
  const id = 'work-run'
  $connection.set({ connectionId: 'lab', mode: 'remote' } as HermesConnection)
  $profiles.set([{ name: 'default' }, { name: 'work', display_name: 'Research' }] as ProfileInfo[])
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({
    items: [
      {
        delivered_at: 10,
        job_id: 'job',
        job_name: 'Digest',
        session_id: id,
        unread: true,
        running: false,
        preview: 'Done'
      }
    ],
    unread_count: 1
  })
  try {
    await renderInbox(true)
    expect(screen.getByRole('status', { name: '2 unread' }).textContent).toBe('2')
    fireEvent.click(screen.getByRole('button', { name: /Research/ }))
    expect(screen.getByRole('status', { name: '1 unread' }).textContent).toBe('1')
    expect($sessionResumeRequest.get()).toMatchObject({ ownerRoute: owner, sessionId: id })
    expect(getSessionOwnerHint(id)).toEqual(owner)
    expect(screen.getByLabelText('path').textContent).toBe('/work-run?connection=lab&profile=work')
    expect(Gateway.requestGatewayForAgent).toHaveBeenCalledWith('lab', 'work', 'inbox.read', {
      read: true,
      session_id: id
    })
    const reply = { session_id: 'runtime', text: 'Continue' }
    await requestForSessionProfile(getSessionOwnerHint(id), vi.fn(), 'prompt.submit', reply)
    expect(Gateway.requestGatewayForAgent).toHaveBeenLastCalledWith('lab', 'work', 'prompt.submit', reply)
  } finally {
    forgetSessionOwnerHintsForSession(id)
    $sessionResumeRequest.set(null)
    $profiles.set([])
    $connection.set(null)
  }
})

it("classic All Profiles leaves another agent's open tab alone when its same-id result is clicked", async () => {
  const id = 'twin-run'
  const ownerRoute = { connectionId: 'local', profile: 'alpha' }
  $connection.set({ connectionId: 'local', mode: 'local' } as HermesConnection)
  $profiles.set([{ name: 'alpha' }, { name: 'work', display_name: 'Research' }] as ProfileInfo[])
  $showAllProfiles.set(true)
  vi.mocked(Gateway.requestGatewayForAgent).mockClear()
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, profile) => ({
    items:
      profile === 'work'
        ? [{ delivered_at: 10, job_id: 'job', job_name: 'Digest', preview: '', running: false, session_id: id, unread: true }]
        : [],
    unread_count: profile === 'work' ? 1 : 0
  }))
  try {
    await renderInbox(false)
    // Switching to classic first returns each tab to its own agent.
    $sessionTiles.set([{ ownerRoute, runtimeId: 'alpha-runtime', storedSessionId: id, workspaceMode: 'sessions' }])
    fireEvent.click(screen.getByRole('button', { name: /Research/ }))

    expect($sessionTiles.get()).toMatchObject([{ ownerRoute, runtimeId: 'alpha-runtime' }])
    expect(vi.mocked(Gateway.requestGatewayForAgent).mock.calls.map(call => call[2])).not.toContain('inbox.read')
    expect($sessionResumeRequest.get()).toBeNull()
    expect(screen.getByLabelText('path').textContent).toBe('/inbox')
  } finally {
    $sessionTiles.set([])
    $showAllProfiles.set(false)
    $profiles.set([])
    $connection.set(null)
  }
})

it.each([false, true])(
  'shows a load failure when the backend lacks inbox.list (previously loaded: %s)',
  async loaded => {
    const missingMethod = Object.assign(new Error('unknown method'), { code: -32601 })

    if (loaded) {
      await renderInbox(true)
      expect(screen.getByText('No results yet')).toBeTruthy()
      vi.mocked(Gateway.requestGatewayForAgent).mockRejectedValueOnce(missingMethod)
      await act(async () => {
        fireEvent.click(screen.getByRole('button', { name: 'Refresh' }))
      })
    } else {
      vi.mocked(Gateway.requestGatewayForAgent).mockRejectedValueOnce(missingMethod)
      await renderInbox(true)
    }

    expect(screen.getByText("Couldn't load the inbox")).toBeTruthy()
    expect(screen.getByText(/does not offer the Inbox. If it is an older version, update it/)).toBeTruthy()
    expect(screen.queryByText('No results yet')).toBeNull()

    await act(async () => {
      fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    })
    expect(screen.getByText('No results yet')).toBeTruthy()
  }
)

/** jsdom has no layout: stack the rows 100px apart in a 300px box whose top edge is y=0, and follow its scroll.
 *  The list reads its layout while it mounts, so the fakes sit on the prototype. Returns the undo, which puts
 *  back the exact descriptors: every file in this project shares one environment. */
function layOutRows() {
  const proto = HTMLElement.prototype
  const offsets = new WeakMap<Element, number>()

  const top = (element: Element) => {
    const row = element.matches('[data-inbox-key]') ? element.closest('li') : null
    const list = row?.parentElement

    return row && list ? [...list.children].indexOf(row) * 100 - (offsets.get(list.parentElement!) ?? 0) : 0
  }

  const fakes: PropertyDescriptorMap = {
    clientHeight: { get: () => 300 },
    getBoundingClientRect: {
      value(this: HTMLElement) {
        return new DOMRect(0, top(this), 0, this.matches('[data-inbox-key]') ? 100 : 300)
      }
    },
    scrollIntoView: {
      value(this: HTMLElement) {
        const box = this.closest('ul')!.parentElement!
        box.scrollTop += Math.min(top(this), 0) + Math.max(top(this) - 200, 0)
      }
    },
    scrollHeight: { get: () => 10_000 },
    scrollTop: {
      get(this: HTMLElement) {
        return offsets.get(this) ?? 0
      },
      set(this: HTMLElement, value: number) {
        offsets.set(this, value)
      }
    }
  }

  const before = Object.keys(fakes).map(key => [key, Object.getOwnPropertyDescriptor(proto, key)] as const)

  for (const [key, fake] of Object.entries(fakes)) {
    Object.defineProperty(proto, key, { ...fake, configurable: true })
  }

  return () => {
    for (const [key, original] of before) {
      Reflect.deleteProperty(proto, key)

      if (original) {
        Object.defineProperty(proto, key, original)
      }
    }
  }
}

const results = (...ids: string[]) => ({
  items: ids.map((id, index) => ({
    delivered_at: 1_000 - index,
    job_id: id,
    job_name: id,
    preview: 'Done',
    running: false,
    session_id: id,
    unread: false
  })),
  unread_count: 0
})

const scroller = () => screen.getAllByRole('listitem')[0].parentElement!.parentElement!

/** Open a result with the keyboard: the focus is on its row when Enter lands. */
function openByKeyboard(name: RegExp) {
  const row = screen.getByRole('button', { name })
  row.focus()
  fireEvent.keyDown(row, { key: 'Enter' })
  fireEvent.click(row)
}

it('comes back to the row you were reading, with keyboard focus on the result you opened', async () => {
  const undoLayout = layOutRows()

  try {
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue(results('a', 'b', 'c', 'd', 'e'))
    await renderInbox(true)
    scroller().scrollTop = 230
    openByKeyboard(/^d/)
    cleanup()

    // One arrived above while the list was away; the store hears of it before the page is back.
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue(results('new', 'a', 'b', 'c', 'd', 'e'))
    await act(() => refreshInbox())
    await renderInbox(true)

    expect(scroller().scrollTop).toBe(330)
    expect(screen.getByRole('button', { name: /^d/ }).matches(':focus')).toBe(true)
    cleanup()

    // Another agent's results share no row with the ones left behind.
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue(results('v', 'w', 'x', 'y', 'z'))
    await act(() => refreshInbox())
    await renderInbox(true)
    expect(scroller().scrollTop).toBe(0)
  } finally {
    undoLayout()
  }
})

it('leaves the place of the page alone when an Inbox in a split opens and closes', async () => {
  const undoLayout = layOutRows()

  try {
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue(results('a', 'b', 'c', 'd', 'e'))
    await renderInbox(true)
    scroller().scrollTop = 230
    openByKeyboard(/^d/)
    cleanup()

    await renderInbox(true, true)
    expect(scroller().scrollTop).toBe(0)
    expect(scroller().matches(':focus-within')).toBe(false)
    cleanup()

    await renderInbox(true)
    expect(scroller().scrollTop).toBe(230)
    expect(screen.getByRole('button', { name: /^d/ }).matches(':focus')).toBe(true)
  } finally {
    undoLayout()
  }
})

it('forgets the opened result once you scroll past it in an Inbox that stayed open', async () => {
  const undoLayout = layOutRows()

  try {
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue(results('a', 'b', 'c', 'd', 'e', 'f', 'g', 'h'))
    await renderInbox(true)
    // The chat was already open elsewhere, so the list is still here.
    openByKeyboard(/^b/)
    scroller().scrollTop = 430
    cleanup()

    await renderInbox(true)
    expect(scroller().scrollTop).toBe(430)
    expect(scroller().matches(':focus-within')).toBe(false)
  } finally {
    undoLayout()
  }
})

it('holds the place when the page gets its full width right after it is back', async () => {
  const undoLayout = layOutRows()
  let widened = () => {}
  vi.stubGlobal(
    'ResizeObserver',
    class {
      constructor(private callback: () => void) {}
      disconnect() {}
      observe(element: Element) {
        if (element === scroller()) {
          widened = this.callback
        }
      }
    }
  )

  try {
    vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue(results('a', 'b', 'c', 'd', 'e'))
    await renderInbox(true)
    scroller().scrollTop = 230
    cleanup()
    await renderInbox(true)
    // Previews above the place wrapped at the first width, and do not any more.
    scroller().scrollTop = 250
    Object.defineProperty(scroller(), 'clientWidth', { value: 1200 })
    widened()

    expect(scroller().scrollTop).toBe(230)
  } finally {
    vi.unstubAllGlobals()
    undoLayout()
  }
})

it.each<[string, boolean, null | string[], string[], boolean]>([
  ['the only agent', true, ['local'], ['default'], false],
  ['two agents here', true, ['local'], ['default', 'work'], true],
  ['one agent here, a second machine saved', true, ['local', 'lab'], ['default'], true],
  ['machines still loading', true, null, ['default'], true],
  ['agents still loading', true, ['local'], [], true],
  ['the only agent, classic', false, ['local'], ['default'], true]
])("leaves out the row's agent only when it is known to be the only one (%s)", async (...row) => {
  const [, redesign, machines, agents, named] = row
  $connection.set({ connectionId: 'local', mode: 'local' } as HermesConnection)
  $connectionsRegistry.set(machines && ({ connections: machines.map(id => ({ id })) } as DesktopConnectionsRegistry))
  $profiles.set(agents.map(name => ({ display_name: name === 'default' ? 'Atlas' : name, name })) as ProfileInfo[])
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({
    items: [
      { delivered_at: 10, job_id: 'job', job_name: 'Digest', preview: 'Done', running: false, session_id: 'run', unread: false }
    ],
    unread_count: 0
  })

  try {
    // Works out the only agent from the lists above, as in the app.
    render(<ErrorToasts />, { wrapper: MemoryRouter })
    await renderInbox(redesign)
    const name = agents.length ? 'Atlas' : 'Hermes'
    expect(screen.getAllByRole('button', { name: /^Digest/ })[0].textContent?.includes(name)).toBe(named)
  } finally {
    $profiles.set([])
    $connectionsRegistry.set(null)
    $connection.set(null)
  }
})

it('marks every unread result read from the redesign header, and offers it only while something is unread', async () => {
  const items = ['run-1', 'run-2', 'run-3'].map((id, index) => ({
    delivered_at: 1_800_000_000,
    job_id: id,
    job_name: id,
    preview: '',
    running: false,
    session_id: id,
    unread: index !== 1
  }))

  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValueOnce({ items, unread_count: 2 })
  await renderInbox(true)
  const saved: Array<() => void> = []
  vi.mocked(Gateway.requestGatewayForAgent).mockClear()
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(() => new Promise(resolve => saved.push(() => resolve({}))))

  const button = () => screen.queryByRole<HTMLButtonElement>('button', { name: 'Mark all as read' })
  fireEvent.click(button()!)
  expect(button()!.disabled).toBe(true)
  expect(screen.queryByRole('status', { name: 'Unread' })).toBeNull()
  expect(screen.queryByRole('status', { name: '2 unread' })).toBeNull()

  await act(async () => saved.forEach(save => save()))
  const reads = vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'inbox.read')
  expect(reads.map(call => call[3])).toEqual([
    { read: true, session_id: 'run-1' },
    { read: true, session_id: 'run-3' }
  ])
  expect(button()).toBeNull()
})

const result = (id: string, unread: boolean) => ({
  delivered_at: 1_800_000_000,
  job_id: id,
  job_name: id,
  preview: '',
  running: false,
  session_id: id,
  unread
})

const listed = () => {
  const names = $inboxItems.get().map(row => row.job_name)

  return screen
    .queryAllByRole('button')
    .filter(el => el.dataset.slot === 'row-button')
    .map(el => names.find(name => el.textContent?.includes(name)))
}

it('lists only unread results under Unread, keeps one that is read until the page is left, and remembers the choice', async () => {
  // PageTabs scrolls the pressed tab into view; jsdom has no layout.
  Element.prototype.scrollIntoView ??= () => {}
  let items = [result('first', true), result('second', false), result('third', true)]
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, __, method) =>
    method === 'inbox.list' ? { items, unread_count: items.filter(row => row.unread).length } : {}
  )
  await renderInbox(true)
  expect(listed()).toEqual(['first', 'second', 'third'])
  fireEvent.click(screen.getByRole('tab', { name: 'Unread, 2' }))
  expect(listed()).toEqual(['first', 'third'])

  await act(async () => markInboxItemRead($inboxItems.get()[0]))
  expect(screen.getByRole('tab', { name: 'Unread, 1' })).toBeTruthy()
  expect(listed()).toEqual(['first', 'third'])

  items = items.map(row => ({ ...row, unread: row.job_name === 'third' }))
  cleanup()
  await renderInbox(true)
  expect(listed()).toEqual(['third'])

  // Classic has no switch, so it never hides anything.
  cleanup()
  await renderInbox(false)
  expect(listed()).toEqual(['first', 'second', 'third'])
})

it('drops kept rows on another agent, and leads back to All when nothing is unread', async () => {
  let seen = false
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, profile, method) =>
    method === 'inbox.list' && profile !== 'empty'
      ? { items: [result('only', !seen)], unread_count: seen ? 0 : 1 }
      : { items: [], unread_count: 0 }
  )
  const show = async (profile: string) => {
    await act(async () => $activeGatewayProfile.set(profile))
    await act(async () => refreshInbox())
  }
  $inboxUnreadOnly.set(true)
  try {
    await renderInbox(true)
    await act(async () => markInboxItemRead($inboxItems.get()[0]))
    seen = true
    expect(listed()).toEqual(['only'])

    // An agent with no results has nothing to switch between; back on the first, the read row is gone.
    await show('empty')
    expect(screen.queryByRole('tab')).toBeNull()
    await show('default')
    expect(listed()).toEqual([])
    expect(screen.getByText("You're all caught up")).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Show all results' }))
    expect(listed()).toEqual(['only'])
    expect($inboxUnreadOnly.get()).toBe(false)
  } finally {
    $activeGatewayProfile.set('default')
  }
})

it('says caught up, or 0 unread, only once every agent that offers the Inbox has answered', async () => {
  $connection.set({ connectionId: 'lab', mode: 'remote' } as HermesConnection)
  $profiles.set([{ name: 'default' }, { name: 'old' }, { name: 'work' }] as ProfileInfo[])
  $showAllProfiles.set(true)
  $inboxUnreadOnly.set(true)
  let answer: { reject: (error: Error) => void; resolve: (list: unknown) => void } | undefined
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, profile) => {
    if (profile === 'old') {
      throw new Error('unknown method: inbox.list')
    }

    return profile === 'work'
      ? new Promise((resolve, reject) => (answer = { reject, resolve }))
      : { items: [result('seen', false)], unread_count: 0 }
  })
  try {
    await renderInbox(true)
    expect(screen.queryByText("You're all caught up")).toBeNull()
    expect(screen.getByRole('status', { name: 'Loading inbox…' })).toBeTruthy()
    expect(screen.getByRole('tab', { name: 'Unread' })).toBeTruthy()

    await act(async () => answer!.reject(new Error('socket hang up')))
    expect(screen.getByText("Couldn't load the inbox")).toBeTruthy()
    expect(screen.getByRole('tab', { name: 'Unread' })).toBeTruthy()

    fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
    await act(async () => answer!.resolve({ items: [result('done', false)], unread_count: 0 }))
    expect(screen.getByText("You're all caught up")).toBeTruthy()
    expect(screen.getByRole('tab', { name: 'Unread, 0' })).toBeTruthy()
  } finally {
    $showAllProfiles.set(false)
    $profiles.set([])
    $connection.set(null)
  }
})

it('drops a result read elsewhere before the visit once its agent answers', async () => {
  let items = [result('elsewhere', true), result('here', true)]
  let hold: Promise<void> | undefined
  let release = () => {}
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, __, method) => {
    await hold

    return method === 'inbox.list' ? { items, unread_count: items.filter(row => row.unread).length } : {}
  })
  await refreshInbox()
  $inboxUnreadOnly.set(true)
  items = [result('elsewhere', false), result('here', true)]
  hold = new Promise(resolve => (release = resolve))
  await renderInbox(true)
  // The list from before the visit shows at once.
  expect(listed()).toEqual(['elsewhere', 'here'])

  await act(async () => release())
  expect(listed()).toEqual(['here'])
  await act(async () => markInboxItemRead($inboxItems.get().find(row => row.job_name === 'here')!))
  expect(listed()).toEqual(['here'])
})

it('empties Unread when everything is marked read at once', async () => {
  let items = [result('one', true), result('two', true)]
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, __, method) =>
    method === 'inbox.list' ? { items, unread_count: items.filter(row => row.unread).length } : {}
  )
  $inboxUnreadOnly.set(true)
  await renderInbox(true)
  expect(listed()).toEqual(['one', 'two'])

  items = [result('one', false), result('two', false)]
  await act(async () => void fireEvent.click(screen.getByRole('button', { name: 'Mark all as read' })))
  expect(listed()).toEqual([])
  expect(screen.getByText("You're all caught up")).toBeTruthy()
})

it('keeps the keyboard in the list when the result it opened has left Unread', async () => {
  const undoLayout = layOutRows()

  try {
    let items = [result('one', true), result('two', true), result('three', true)]
    vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, __, method) =>
      method === 'inbox.list' ? { items, unread_count: items.filter(row => row.unread).length } : {}
    )
    $inboxUnreadOnly.set(true)
    await renderInbox(true)

    for (const [opened, next] of [
      ['two', 'three'],
      ['three', 'one']
    ]) {
      openByKeyboard(new RegExp(`^(?!Actions).*${opened}`))
      items = items.map(row => (row.job_name === opened ? { ...row, unread: false } : row))
      cleanup()
      await renderInbox(true)
      expect(listed()).not.toContain(opened)
      expect(screen.getByRole('button', { name: new RegExp(`^(?!Actions).*${next}`) }).matches(':focus')).toBe(true)
    }
  } finally {
    undoLayout()
  }
})

const digest = { delivered_at: 10, job_id: 'job', job_name: 'Digest', preview: 'Done', running: false, session_id: 'run' }

/** One result of agent `work` on machine `lab`, in the redesign. */
async function renderDigest(unread: boolean, reply: object = {}, run: object = {}) {
  $connection.set({ connectionId: 'lab', mode: 'remote' } as HermesConnection)
  $profiles.set([{ name: 'default' }, { name: 'work' }] as ProfileInfo[])
  $showAllProfiles.set(true)
  vi.mocked(Gateway.requestGatewayForAgent).mockClear()
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_, profile) =>
    profile === 'work'
      ? { ...reply, items: [{ ...digest, unread, ...run }], unread_count: Number(unread) }
      : { items: [], unread_count: 0 }
  )
  await renderInbox(true)

  return screen.getByRole('button', { name: /Done/ })
}

function forgetDigest() {
  forgetSessionOwnerHintsForSession('run')
  $sessionResumeRequest.set(null)
  $routineSelection.set(null)
  $sessionTiles.set([])
  setCronJobs([])
  $showAllProfiles.set(false)
  $profiles.set([])
  $connection.set(null)
}

const menu = () => screen.getAllByRole('menuitem').map(item => item.textContent)

function openRowMenu() {
  fireEvent.pointerDown(screen.getByRole('button', { name: 'Actions for Digest' }), { button: 0, pointerType: 'mouse' })
}

it.each([
  ['unread', true, 'Mark as read'],
  ['read', false, 'Mark as unread']
])('offers one menu on right-click and on the ellipsis button (%s)', async (_, unread, mark) => {
  try {
    const row = await renderDigest(unread)
    const button = screen.getByRole('button', { name: 'Actions for Digest' })
    expect(row.contains(button)).toBe(false)

    fireEvent.contextMenu(row)
    const rightClick = menu()
    expect(rightClick).toEqual([mark, 'Open in new tab', 'Open routine'])
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    openRowMenu()
    expect(menu()).toEqual(rightClick)
    fireEvent.click(screen.getByRole('menuitem', { name: mark }))
    expect(Gateway.requestGatewayForAgent).toHaveBeenCalledWith('lab', 'work', 'inbox.read', {
      read: unread,
      session_id: 'run'
    })
    expect(Boolean(screen.queryByRole('status', { name: 'Unread' }))).toBe(!unread)
    expect(screen.getByLabelText('path').textContent).toBe('/inbox')
  } finally {
    forgetDigest()
  }
})

it.each([
  ['Ctrl-click', (row: HTMLElement) => fireEvent.click(row, { ctrlKey: true })],
  [
    'middle-click',
    (row: HTMLElement) => {
      fireEvent.pointerDown(row, { button: 1 })
      fireEvent.pointerUp(row, { button: 1 })
    }
  ]
])('%s opens the result in its own tab, on its own agent, and marks it read', async (_, press) => {
  try {
    press(await renderDigest(true))
    expect($sessionTiles.get()).toMatchObject([
      { ownerRoute: { connectionId: 'lab', profile: 'work' }, storedSessionId: 'run' }
    ])
    expect(screen.queryByRole('status', { name: 'Unread' })).toBeNull()
    // Left pending, it would load this agent's chat when Back returns to another agent's chat with the same id.
    expect($sessionResumeRequest.get()).toBeNull()
  } finally {
    forgetDigest()
  }
})

it('opens the routine that sent a result, and stops offering one that is gone', async () => {
  const routines = (...jobs: Partial<CronJob>[]) =>
    act(() => void commitCronJobsRequest(beginCronJobsRequest('lab\u0000all'), jobs as CronJob[]))

  try {
    await renderDigest(true)
    // The same id on another agent is another routine.
    routines({ id: 'job', profile: 'default' })
    openRowMenu()
    expect(menu()).not.toContain('Open routine')
    fireEvent.keyDown(screen.getByRole('menu'), { key: 'Escape' })

    routines({ id: 'job', profile: 'work' })
    openRowMenu()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Open routine' }))
    expect($routineSelection.get()).toEqual({ connectionId: 'lab', id: 'job', profile: 'work' })
    expect(screen.getByLabelText('path').textContent).toBe(CRON_ROUTE)
  } finally {
    forgetDigest()
  }
})

it.each([
  ['the gateway takes archived runs out of the Inbox', { archive: true }, {}, true],
  ['an older gateway would keep listing it', {}, {}, false],
  ['the run is still going', { archive: true }, { running: true }, false]
])('offers Archive only where it works: %s', async (_, reply, run, offered) => {
  try {
    await renderDigest(false, reply, run)
    openRowMenu()
    expect(menu().includes('Archive')).toBe(offered)
  } finally {
    forgetDigest()
  }
})

it('archives a result as the sidebar does, on its own agent, even one the idle sweep had hidden', async () => {
  const archiveSession = vi.fn(async () => {})
  const stored = { archived: true, connection_id: 'lab', id: 'run', profile: 'work', source: 'cron', title: 'Digest' }
  setSessionTileDelegate({ archiveSession } as never)
  setCronSessions([stored as SessionInfo])
  try {
    await renderDigest(false, { archive: true })
    openRowMenu()
    fireEvent.click(screen.getByRole('menuitem', { name: 'Archive' }))
    await act(async () => {})
    expect(archiveSession).toHaveBeenCalledWith('run', { ...stored, archived: false })
  } finally {
    setCronSessions([])
    setSessionTileDelegate(null as never)
    forgetDigest()
  }
})

const WAITING = {
  asker: 'Deploy chat',
  blocks: 'chat',
  choices: ['Staging', 'Production'],
  detail: '',
  held: 0,
  id: 'q1',
  kind: 'question',
  multi_select: false,
  session_id: 'chat-1',
  since: 1_800_000_000,
  text: 'Deploy where?'
}

it('lists what waits for an answer, sends the pick to its gateway and shows the answer that stands', async () => {
  let waiting = [WAITING]
  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_connection, _profile, method) => {
    if (method === 'inbox.answer') {
      waiting = []

      return { answer: 'Staging', status: 'already_answered' }
    }

    return { items: [], unread_count: 0, waiting }
  })
  clearNotifications()
  await renderInbox(true)
  render(<ErrorToasts />, { wrapper: MemoryRouter })

  const list = screen.getByRole('region', { name: 'Waiting for you' })
  expect(list.textContent).toContain('Deploy where?')
  expect(list.textContent).toContain('This chat waits for your answer')
  expect(screen.getByLabelText('1 waiting for you')).toBeTruthy()

  fireEvent.click(screen.getByRole('button', { name: 'Production' }))
  await act(async () => {})

  expect(Gateway.requestGatewayForAgent).toHaveBeenCalledWith(null, expect.any(String), 'inbox.answer', {
    id: 'q1',
    picks: ['Production']
  })
  expect(screen.queryByRole('region', { name: 'Waiting for you' })).toBeNull()
  expect(await screen.findByText('Already answered: Staging')).toBeTruthy()
})

it('offers an approval only its own choices', async () => {
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({
    items: [],
    unread_count: 0,
    waiting: [{ ...WAITING, blocks: 'turn', choices: ['once', 'deny'], kind: 'approval', text: 'rm -rf build' }]
  })
  await renderInbox(true)

  const list = screen.getByRole('region', { name: 'Waiting for you' })
  const buttons = [...list.querySelectorAll('button')].map(button => button.textContent)
  expect(buttons).toEqual(['Allow once', 'Deny', 'Open chat'])
  expect(list.querySelector('input')).toBeNull()
})

it('sends picks as picks and typed words as words', async () => {
  const sent: unknown[] = []
  const days = { ...WAITING, choices: ['7', '30'], id: 'days', text: 'How many days?' }
  const cities = { ...WAITING, choices: ['New York, NY', 'Rome', 'Boston, MA'], id: 'cities', multi_select: true }

  vi.mocked(Gateway.requestGatewayForAgent).mockImplementation(async (_connection, _profile, method, params) => {
    if (method === 'inbox.answer') {
      sent.push(params)

      return { status: 'in_chat' }
    }

    return { items: [], unread_count: 0, waiting: [days, cities] }
  })
  clearNotifications()
  await renderInbox(true)
  render(<ErrorToasts />, { wrapper: MemoryRouter })

  const [words] = screen.getAllByLabelText('Your answer')
  fireEvent.change(words, { target: { value: '1' } })
  fireEvent.submit(words)
  await act(async () => {})
  fireEvent.click(screen.getByRole('button', { name: 'Boston, MA' }))
  fireEvent.click(screen.getByRole('button', { name: 'New York, NY' }))
  fireEvent.submit(screen.getAllByLabelText('Your answer')[1])
  await act(async () => {})

  expect(sent).toEqual([
    { id: 'days', text: '1' },
    { id: 'cities', picks: ['New York, NY', 'Boston, MA'] }
  ])
  expect((await screen.findAllByText(/You have written in this chat since/)).length).toBeGreaterThan(0)
})

it('tells the gateway while a live question is being answered, now and then, and not for a kept one', async () => {
  vi.mocked(Gateway.requestGatewayForAgent).mockClear()
  const live = { ...WAITING, blocks: 'turn', id: 'live', request_id: 'srq-1' }
  const kept = { ...WAITING, id: 'kept', request_id: null, text: 'Tell whom?' }
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({ items: [], unread_count: 0, waiting: [live, kept] })
  await renderInbox(true)
  const [first, second] = screen.getAllByLabelText('Your answer')
  fireEvent.change(second, { target: { value: 'Ann' } })
  fireEvent.change(first, { target: { value: 'the' } })
  fireEvent.change(first, { target: { value: 'the third' } })

  const reports = vi.mocked(Gateway.requestGatewayForAgent).mock.calls.filter(call => call[2] === 'clarify.activity')
  expect(reports.map(call => call[3])).toEqual([{ request_id: 'srq-1', session_id: 'chat-1' }])
})

it('sends an approval whose details it cannot show to its chat', async () => {
  const edit = { ...WAITING, blocks: 'turn', choices: ['deny'], kind: 'approval', see_chat: true, text: 'Edit AGENTS.md' }
  vi.mocked(Gateway.requestGatewayForAgent).mockResolvedValue({ items: [], unread_count: 0, waiting: [edit] })
  await renderInbox(true)
  const list = screen.getByRole('region', { name: 'Waiting for you' })
  expect([...list.querySelectorAll('button')].map(button => button.textContent)).toEqual(['Deny', 'Open chat'])
  expect(list.textContent).toContain('Open the chat to allow it')
})
