import { act, cleanup, fireEvent, render, screen } from '@testing-library/react'
import { afterEach, describe, expect, it, vi } from 'vitest'

import { RootTooltipProvider } from '@/components/ui/tooltip'
import { MessageSquarePlus, MoreHorizontal, Plus } from '@/lib/icons'
import type * as GroupRegistry from '@/plugins/hermes-bots/canonical-group-registry'
import { useGatewayGroupRooms } from '@/plugins/hermes-bots/canonical-group-registry'
import { $botMeta, $lastRoster } from '@/plugins/hermes-bots/data'
import { $groupChats } from '@/plugins/hermes-bots/group-chat'
import { openGroupChat } from '@/plugins/hermes-bots/group-chat-view'
import * as BotsI18n from '@/plugins/hermes-bots/i18n'
import { wipeSessionListsForGatewaySwitch } from '@/store/gateway-switch'
import { $activeGatewayProfile } from '@/store/profile'
import { $seenGroupRooms } from '@/store/seen-group-rooms'
import { $connection } from '@/store/session'

import { PortalGroupChats, PortalNewGroupChatAction, useGroupChatMatches } from './portal-group-chats'

function GroupChats() {
  return <PortalGroupChats matches={useGroupChatMatches('')} />
}

// What the room read could not reach: null for a one-profile read, else the unread profiles.
const coverage = vi.hoisted(() => ({ unread: null as null | string[] }))

vi.mock('@/plugins/hermes-bots/canonical-group-registry', async original => {
  const rooms = vi.fn((): GroupRegistry.GatewayGroupRoom[] => [])

  return {
    ...(await original<typeof GroupRegistry>()),
    useGatewayGroupRoomRead: () => ({ rooms: rooms(), unreadProfiles: coverage.unread }),
    useGatewayGroupRooms: rooms
  }
})
vi.mock('@/plugins/hermes-bots/group-chat-view', () => ({ openGroupChat: vi.fn() }))

const dialog = vi.hoisted(() => ({
  props: null as null | { onClose: () => void; onCreated: (key: string, origin: 'key') => void }
}))

vi.mock('@/plugins/hermes-bots/create-dialog', () => ({
  CreateGroupChatDialog: (props: NonNullable<typeof dialog.props>) => {
    dialog.props = props

    return <div role="dialog" />
  }
}))
vi.mock('@/plugins/hermes-bots/i18n', async original => {
  const module = await original<typeof BotsI18n>()

  return { ...module, useBots: () => module.BOTS_LOCALES.en }
})

afterEach(() => {
  cleanup()
  $botMeta.set({})
  $lastRoster.set([])
  $groupChats.set({})
  $seenGroupRooms.set([])
  vi.clearAllMocks()
})

it('opens same-named rooms using their exact gateway authority and retains desktop rooms', () => {
  const rooms = ['alpha', 'beta'].map(connectionId => ({
    binding: { connectionId, profile: 'default', roomId: 'room', roomName: 'Team' },
    key: `canonical:${connectionId}:default:room`,
    name: 'Team',
    members: [],
    updatedAt: 0,
    room: { room_id: 'room', name: 'Team', members: [] }
  }))

  vi.mocked(useGatewayGroupRooms).mockReturnValue(rooms)
  $groupChats.set({
    'Across gateways': {
      log: [],
      watermarks: {},
      roomId: 'desktop-room',
      engine: 'desktop',
      members: [
        { name: 'one', connectionId: 'alpha', sourceScoped: true },
        { name: 'two', connectionId: 'beta', sourceScoped: true }
      ]
    }
  })
  render(
    <RootTooltipProvider>
      <GroupChats />
    </RootTooltipProvider>
  )
  const groups = screen.getAllByRole('button', { name: 'Team' })
  fireEvent.click(groups[1])
  expect(openGroupChat).toHaveBeenLastCalledWith('canonical:beta:default:room', 'key')
  fireEvent.click(groups[0])
  expect(openGroupChat).toHaveBeenLastCalledWith('canonical:alpha:default:room', 'key')
  fireEvent.click(screen.getByRole('button', { name: /Across gateways/ }))
  expect(openGroupChat).toHaveBeenLastCalledWith('Across gateways', 'name')
  expect(screen.getByRole('button', { name: 'New group chat' })).toBeTruthy()
})

it('counts members from the published roster', () => {
  $lastRoster.set(['one', 'two'].map(name => ({ name, connectionId: 'local' })))
  $groupChats.set({
    Pair: {
      log: [],
      watermarks: {},
      roomId: 'pair',
      engine: 'desktop',
      members: [
        { name: 'one', connectionId: 'local', sourceScoped: true },
        { name: 'two', connectionId: 'local', sourceScoped: true }
      ]
    }
  })
  render(
    <RootTooltipProvider>
      <GroupChats />
    </RootTooltipProvider>
  )
  expect(screen.getByRole('button', { name: /Pair/ }).textContent).toContain('2')
})

it('leaves no section behind while there is nothing to list (HADESK-132)', () => {
  vi.mocked(useGatewayGroupRooms).mockReturnValue([])
  render(
    <RootTooltipProvider>
      <GroupChats />
    </RootTooltipProvider>
  )
  expect(screen.queryByText('Group chats')).toBeNull()
  expect(screen.queryByRole('button', { name: 'New group chat' })).toBeNull()
})

const nextFrame = () => act(() => new Promise<void>(resolve => requestAnimationFrame(() => resolve())))

it('gives the Group chats section its own plain "+" (HADESK-277)', () => {
  render(
    <RootTooltipProvider>
      <PortalNewGroupChatAction />
    </RootTooltipProvider>
  )
  const chatIcon = screen.getByRole('button', { name: 'New group chat' }).querySelector('svg')
  const expected = render(<Plus aria-hidden />).container.querySelector('svg')

  expect(chatIcon).not.toBeNull()
  expect(chatIcon!.outerHTML).toBe(expected!.outerHTML)
})

it('keeps the Agents header stand-in chat-plus distinct from the New agent "+" (HADESK-277)', () => {
  // Both actions as the Agents header lays them out while an empty Group chats stands down.
  render(
    <RootTooltipProvider>
      <div data-slot="sidebar-section-label">
        <button aria-label="New agent" type="button">
          <Plus aria-hidden />
        </button>
        <PortalNewGroupChatAction variant="chat-plus" />
      </div>
    </RootTooltipProvider>
  )
  const chatIcon = screen.getByRole('button', { name: 'New group chat' }).querySelector('svg')
  const agentIcon = screen.getByRole('button', { name: 'New agent' }).querySelector('svg')
  const expected = render(<MessageSquarePlus aria-hidden />).container.querySelector('svg')
  const plusExpected = render(<Plus aria-hidden />).container.querySelector('svg')

  expect(chatIcon).not.toBeNull()
  expect(chatIcon!.outerHTML).toBe(expected!.outerHTML)
  expect(agentIcon!.outerHTML).toBe(plusExpected!.outerHTML)
  expect(chatIcon!.outerHTML).not.toBe(agentIcon!.outerHTML)
})

it('a dismissed group dialog hands focus back to its "+"; a created group chat keeps it', async () => {
  render(
    <RootTooltipProvider>
      <PortalNewGroupChatAction />
    </RootTooltipProvider>
  )
  const plus = screen.getByRole('button', { name: 'New group chat' })

  fireEvent.click(plus)
  ;(window.document.activeElement as HTMLElement | null)?.blur()
  act(() => dialog.props?.onClose())
  await nextFrame()
  expect(screen.queryByRole('dialog')).toBeNull()
  expect(window.document.activeElement).toBe(plus)

  fireEvent.click(plus)
  plus.blur()
  act(() => {
    dialog.props?.onClose()
    dialog.props?.onCreated('canonical:local:default:room', 'key')
  })
  await nextFrame()
  expect(openGroupChat).toHaveBeenLastCalledWith('canonical:local:default:room', 'key')
  expect(window.document.activeElement).not.toBe(plus)
})

// The hook lists the active agent's rooms only (a room lives in the store of the agent that made it);
// the section is not one agent's, so it keeps the rooms it has seen on this machine.
describe('rooms seen under an agent that was active earlier', () => {
  const roomOf = (profile: string, roomId: string, name: string) => ({
    binding: { connectionId: 'local', profile, roomId, roomName: name },
    key: `canonical:local:${profile}:${roomId}`,
    name,
    members: [],
    updatedAt: 0,
    room: { room_id: roomId, name, members: [] }
  })

  function Names() {
    return (
      <p>
        {useGroupChatMatches('')
          .rooms.map(room => `${room.name}@${room.binding.profile}`)
          .join(', ') || 'none'}
      </p>
    )
  }

  const listed = () => screen.getByRole('paragraph').textContent

  function show(profile: string, rooms: ReturnType<typeof roomOf>[], view?: ReturnType<typeof render>) {
    vi.mocked(useGatewayGroupRooms).mockReturnValue(rooms)
    act(() => $activeGatewayProfile.set(profile))

    return view ? (view.rerender(<Names />), view) : render(<Names />)
  }

  afterEach(() => {
    $activeGatewayProfile.set('default')
    $connection.set(null)
    coverage.unread = null
  })

  it("drop another agent's room once a host-wide read stops listing it (HADESK-777)", () => {
    $connection.set({ connectionId: 'local' } as never)
    coverage.unread = []
    const view = show('default', [roomOf('writer', 'r9', 'Desk notes'), roomOf('default', 'r1', 'Launch crew')])
    expect(listed()).toBe('Launch crew@default, Desk notes@writer')

    // Disbanded from another window: the next host-wide read leaves it out.
    show('default', [roomOf('default', 'r1', 'Launch crew')], view)
    expect(listed()).toBe('Launch crew@default')
  })

  it("keep another agent's room while a host-wide read could not reach that agent", () => {
    $connection.set({ connectionId: 'local' } as never)
    coverage.unread = []
    const view = show('default', [roomOf('writer', 'r9', 'Desk notes'), roomOf('default', 'r1', 'Launch crew')])

    // writer's store failed this time: its rooms are unread, not gone.
    coverage.unread = ['writer']
    show('default', [roomOf('default', 'r1', 'Launch crew')], view)
    expect(listed()).toBe('Launch crew@default, Desk notes@writer')
  })

  it("keep the active agent's rooms while a host-wide read could not reach that agent", () => {
    $connection.set({ connectionId: 'local' } as never)
    coverage.unread = []
    const view = show('default', [roomOf('writer', 'r9', 'Desk notes'), roomOf('default', 'r1', 'Launch crew')])

    // The active agent's store failed this time: its rooms are unread, not gone.
    coverage.unread = ['default']
    show('default', [roomOf('writer', 'r9', 'Desk notes')], view)
    expect(listed()).toBe('Launch crew@default, Desk notes@writer')
  })

  it('stay listed when another agent becomes the active one', () => {
    $connection.set({ connectionId: 'local' } as never)
    const view = show('default', [roomOf('default', 'r1', 'Launch crew')])
    expect(listed()).toBe('Launch crew@default')

    show('ops', [], view)
    expect(listed()).toBe('Launch crew@default')

    show('ops', [roomOf('ops', 'r2', 'Field notes')], view)
    expect(listed()).toBe('Launch crew@default, Field notes@ops')
  })

  it('are still listed when the sidebar is closed and opened again under another agent', () => {
    $connection.set({ connectionId: 'local' } as never)
    show('default', [roomOf('default', 'r1', 'Launch crew')]).unmount()

    show('ops', [])
    expect(listed()).toBe('Launch crew@default')
  })

  it('are dropped when the window is re-homed to another backend', () => {
    $connection.set({ connectionId: 'local' } as never)
    const view = show('default', [roomOf('default', 'r1', 'Launch crew')])

    act(() => wipeSessionListsForGatewaySwitch())
    show('ops', [], view)
    expect(listed()).toBe('none')
  })

  it('leave when their own agent no longer lists them', () => {
    $connection.set({ connectionId: 'local' } as never)
    const view = show('default', [roomOf('default', 'r1', 'Launch crew')])
    show('ops', [], view)

    show('default', [], view)
    expect(listed()).toBe('none')
  })

  it('are one row each on a backend whose agents all list the same rooms', () => {
    $connection.set({ connectionId: 'local' } as never)
    const view = show('default', [roomOf('default', 'r1', 'Launch crew')])

    show('ops', [roomOf('ops', 'r1', 'Launch crew')], view)
    expect(listed()).toBe('Launch crew@ops')
  })

  it('leave with an agent that is no longer in the roster', () => {
    $connection.set({ connectionId: 'local' } as never)
    $lastRoster.set([
      { connectionId: 'local', name: 'default' },
      { connectionId: 'local', name: 'ops' }
    ] as never)
    const view = show('default', [roomOf('default', 'r1', 'Launch crew')])
    show('ops', [], view)
    expect(listed()).toBe('Launch crew@default')

    // An agent of the same name on another machine is not this room's agent.
    act(() =>
      $lastRoster.set([
        { connectionId: 'local', name: 'ops' },
        { connectionId: 'elsewhere', name: 'default' }
      ] as never)
    )
    expect(listed()).toBe('none')
  })

  it('keep their place when the active agent changes', () => {
    $connection.set({ connectionId: 'local' } as never)
    const crew = roomOf('default', 'r1', 'Launch crew')
    const notes = { ...roomOf('ops', 'r2', 'Field notes'), updatedAt: 5 }
    const view = show('default', [crew])
    show('ops', [notes], view)
    const order = listed()

    show('default', [crew], view)
    expect(listed()).toBe(order)
    expect(order).toBe('Field notes@ops, Launch crew@default')
  })

  it('are forgotten on another machine', () => {
    $connection.set({ connectionId: 'local' } as never)
    const view = show('default', [roomOf('default', 'r1', 'Launch crew')])

    // The other machine's own list arrives with the switch; nothing of this one's rides along.
    vi.mocked(useGatewayGroupRooms).mockReturnValue([])
    act(() => $connection.set({ connectionId: 'elsewhere' } as never))
    show('ops', [], view)
    expect(listed()).toBe('none')
  })
})

it('marks canonical group timestamps in the hover-swapped meta slot beside the action button', () => {
  const updatedAt = Date.now() - 29 * 86400 * 1000
  vi.mocked(useGatewayGroupRooms).mockReturnValue([
    {
      binding: { connectionId: 'local', profile: 'default', roomId: 'r-age', roomName: 'Hermes, developer' },
      key: 'canonical:local:default:r-age',
      members: [],
      name: 'Hermes, developer',
      room: { room_id: 'r-age', name: 'Hermes, developer', members: [] },
      updatedAt
    }
  ])

  const { container } = render(
    <RootTooltipProvider>
      <GroupChats />
    </RootTooltipProvider>
  )
  const item = container.querySelector<HTMLElement>('.portal-session-item[data-actions]')
  const row = item?.querySelector<HTMLElement>("[data-slot='canonical-group-row']")
  const meta = item?.querySelector<HTMLElement>("[data-slot='canonical-group-meta']")
  const action = item?.querySelector<HTMLElement>('.portal-row-action')

  expect(row).toBeTruthy()
  expect(meta?.textContent).toContain('29d')
  expect(action).toBeTruthy()
})

it('swaps a Desktop group chat’s member count for the row ellipsis in the same slot', () => {
  vi.mocked(useGatewayGroupRooms).mockReturnValue([])
  $lastRoster.set(['one', 'two'].map(name => ({ connectionId: 'local', name })))
  $groupChats.set({
    'Hermes, Testing': {
      engine: 'desktop',
      log: [],
      members: [
        { connectionId: 'local', name: 'one', sourceScoped: true },
        { connectionId: 'local', name: 'two', sourceScoped: true }
      ],
      roomId: 'pair',
      watermarks: {}
    }
  })

  const { container } = render(
    <RootTooltipProvider>
      <GroupChats />
    </RootTooltipProvider>
  )
  const item = container.querySelector<HTMLElement>('.portal-session-item[data-actions]')
  const meta = item?.querySelector<HTMLElement>("[data-slot='group-chat-meta']")
  const action = item?.querySelector<HTMLElement>('.portal-row-action')

  // The count rides the slot the sidebar fades out on hover, keyboard focus or an open menu; its hook,
  // not a bare text node, is what the swap rule can reach (portal-sidebar.css).
  expect(meta?.textContent?.trim()).toBe(BotsI18n.botsText().group.memberCount(2))
  expect(action).toBeTruthy()
  // Same glyph as every other chat row's action, so the swap never reads as a different control.
  expect(action?.querySelector('svg')?.outerHTML).toBe(
    render(<MoreHorizontal aria-hidden />).container.querySelector('svg')?.outerHTML
  )
})
