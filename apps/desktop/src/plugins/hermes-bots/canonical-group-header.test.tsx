// @vitest-environment jsdom
import type * as HermesSdk from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, within } from '@testing-library/react'
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { $shellChoice } from '@/store/shell-variant'

import { CanonicalGroupHeader, groupHeaderStatusSummary } from './canonical-group-header'
import { CANONICAL_GROUP_LOCALES } from './canonical-group-locales'
import { $canonicalGroupBindings, registerCanonicalGroup } from './canonical-group-registry'
import type { CanonicalRoom, CanonicalRoomMember } from './canonical-groups'
import { $groupChats } from './group-chat'
import { GroupChatWorkspace } from './group-chat-view'
import type { MemberStatus } from './group-room-status'
import { translateBotsIn } from './i18n-test-helper'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()
  const { en } = await import('@/i18n/en')

  return {
    ...sdk,
    host: {
      ...sdk.host,
      requestProfile: request,
      state: {
        ...sdk.host.state,
        connectionId: sdk.atom<string | null>('local'),
        gateway: sdk.atom('open'),
        profile: sdk.atom('default')
      }
    },
    useI18n: () => ({ locale: 'en', t: en }),
    usePluginI18n: () => translateBotsIn('en')
  }
})

const binding = { connectionId: 'local', profile: 'default', roomId: 'room-header' }
const methods = new Set([
  'groups.rename',
  'groups.disband',
  'groups.stop',
  'groups.members.update',
  'groups.peer.register'
])

const member = (id: string, displayName: string): CanonicalRoomMember => ({
  display_name: displayName,
  handle: id,
  member_id: id,
  profile: id
})

const fiveMembers: CanonicalRoomMember[] = [
  member('ma', 'MA'),
  member('ada', 'Ada'),
  member('linus', 'Linus'),
  member('grace', 'Grace'),
  member('alan', 'Alan')
]

const baseRoom = (members: CanonicalRoomMember[] = fiveMembers.slice(0, 3)): CanonicalRoom => ({
  members,
  name: 'Design team',
  revision: 1,
  room_id: 'room-header'
})

beforeEach(() => {
  $shellChoice.set(true)
  $canonicalGroupBindings.set({})
  $groupChats.set({})
  request
    .mockReset()
    .mockImplementation(async (_route, method) =>
      method === 'groups.state'
        ? { driver_status: {}, room: baseRoom() }
        : method === 'groups.log'
          ? { events: [] }
          : { driver: true, methods: [...methods] }
    )
})

afterEach(() => {
  cleanup()
  $shellChoice.set(null)
  $canonicalGroupBindings.set({})
  $groupChats.set({})
})

function renderHeader(overrides: Partial<Parameters<typeof CanonicalGroupHeader>[0]> = {}) {
  const props: Parameters<typeof CanonicalGroupHeader>[0] = {
    binding,
    busy: false,
    canDisband: true,
    canRename: true,
    canStop: true,
    detailsOpen: false,
    methods,
    onChanged: vi.fn(),
    onDetails: vi.fn(),
    onDisband: vi.fn(async () => undefined),
    onManageMembers: vi.fn(),
    onRename: vi.fn(),
    onStop: vi.fn(),
    room: baseRoom(),
    statuses: new Map<string, MemberStatus>(),
    stopping: false,
    working: false,
    ...overrides
  }

  return { props, ...render(<CanonicalGroupHeader {...props} />) }
}

describe('CanonicalGroupHeader (Portal Figma 3170:10891)', () => {
  it('renders a one-row header with up to 4 overlapping avatars (first orb on top via row-reverse), title, and closed chevron', () => {
    const { container, props } = renderHeader({ room: baseRoom(fiveMembers) })

    const header = container.querySelector('[data-portal-group-header]')
    expect(header).not.toBeNull()
    expect(container.querySelector('[data-group-header-back]')).toBeNull()

    const titleBtn = container.querySelector<HTMLButtonElement>('[data-group-header-title]')!
    expect(titleBtn.getAttribute('aria-expanded')).toBe('false')
    expect(titleBtn.getAttribute('data-active')).toBeNull()
    expect(titleBtn.querySelector('.portal-group-header-name')?.textContent).toBe('Design team')
    expect(titleBtn.querySelector('[data-pixel-icon="chevron-down"]')).not.toBeNull()

    // Up to 4 orbs, reversed in DOM so the first orb ('ma') renders leftmost and paints highest.
    const orbs = [...titleBtn.querySelectorAll('.portal-group-header-orb [data-bot-face]')]
    expect(orbs).toHaveLength(4)
    expect(orbs.map(orb => orb.getAttribute('data-bot-face'))).toEqual(['grace', 'linus', 'ada', 'ma'])

    // Everyone idle -> status pill and Stop button are completely omitted.
    expect(container.querySelector('[data-group-header-status]')).toBeNull()
    expect(container.querySelector('[data-group-header-stop]')).toBeNull()

    fireEvent.click(titleBtn)
    expect(props.onDetails).toHaveBeenCalledOnce()
  })

  it('flips chevron to ChevronUp and applies active state when Overview is open', () => {
    const { container } = renderHeader({ detailsOpen: true })
    const titleBtn = container.querySelector<HTMLButtonElement>('[data-group-header-title]')!

    expect(titleBtn.getAttribute('aria-expanded')).toBe('true')
    expect(titleBtn.getAttribute('data-active')).toBe('true')
    expect(titleBtn.querySelector('[data-pixel-icon="chevron-up"]')).not.toBeNull()
  })

  it('shows conditional non-idle status pill and Stop button while working, and hides both when idle', () => {
    const statuses = new Map<string, MemberStatus>([['ma', { kind: 'working', startedAt: 100 }]])
    const { container, props } = renderHeader({ statuses, working: true })

    const pill = container.querySelector('[data-group-header-status]')
    expect(pill?.getAttribute('data-group-header-status')).toBe('working')
    expect(pill?.textContent).toBe('MA working')

    const stopBtn = container.querySelector<HTMLButtonElement>('[data-group-header-stop]')!
    expect(stopBtn).not.toBeNull()
    fireEvent.click(stopBtn)
    expect(props.onStop).toHaveBeenCalledOnce()
  })

  it('labels the running room’s Stop with visible text, not only an icon (#166715)', () => {
    const statuses = new Map<string, MemberStatus>([['ma', { kind: 'working', startedAt: 100 }]])
    const { container } = renderHeader({ statuses, working: true })

    const stopBtn = container.querySelector<HTMLButtonElement>('[data-group-header-stop]')!
    expect(stopBtn.textContent?.trim()).toBe('Stop')
    expect(stopBtn.getAttribute('aria-label')).toBe('Stop the group')
  })

  it('reports queued, offline, and needs re-join statuses and omits the pill when everyone is idle', () => {
    const members = fiveMembers.slice(0, 2)
    const labels = CANONICAL_GROUP_LOCALES.en

    expect(groupHeaderStatusSummary(members, new Map(), [], false, labels)).toBeNull()
    expect(groupHeaderStatusSummary(members, new Map([['ma', { kind: 'queued' }]]), [], false, labels)).toEqual({
      text: 'MA queued',
      tone: 'queued'
    })
    expect(
      groupHeaderStatusSummary(
        members,
        new Map(),
        [{ member: members[1], status: 'needs_reauthorization' }],
        false,
        labels
      )
    ).toEqual({ text: `Ada ${labels.peerRejoinBadge}`, tone: 'attention' })
    expect(
      groupHeaderStatusSummary(members, new Map(), [{ member: members[1], status: 'unavailable' }], false, labels)
    ).toEqual({ text: `Ada ${labels.peerOfflineBadge}`, tone: 'offline' })
  })

  it('opens Manage members from the people count button and opens Manage members / Rename / Delete group chat… from the More menu', async () => {
    const { container, props } = renderHeader()

    const peopleBtn = container.querySelector<HTMLButtonElement>('[data-group-header-people]')!
    expect(peopleBtn.textContent).toContain('3')
    fireEvent.click(peopleBtn)
    expect(props.onManageMembers).toHaveBeenCalledOnce()

    const moreBtn = container.querySelector<HTMLButtonElement>('[data-group-header-more]')!
    fireEvent.keyDown(moreBtn, { key: 'Enter' })

    const manageItem = await screen.findByRole('menuitem', { name: 'Manage members' })
    const renameItem = screen.getByRole('menuitem', { name: 'Rename' })
    const deleteItem = screen.getByRole('menuitem', { name: 'Delete group chat…' })

    expect(manageItem).toBeTruthy()
    expect(renameItem).toBeTruthy()
    expect(deleteItem.getAttribute('data-variant')).toBe('destructive')

    // Rename opens inline form and submits trimmed name.
    fireEvent.click(renameItem)
    const input = screen.getByRole('textbox', { name: 'New name' })
    fireEvent.change(input, { target: { value: '  Platform team  ' } })
    expect(
      screen
        .getByRole('button', { name: 'Cancel' })
        .compareDocumentPosition(screen.getByRole('button', { name: 'Save' })) & Node.DOCUMENT_POSITION_FOLLOWING
    ).toBeTruthy()
    fireEvent.click(screen.getByRole('button', { name: 'Save' }))
    expect(props.onRename).toHaveBeenCalledWith('Platform team')

    // Delete group chat… opens confirm dialog.
    fireEvent.keyDown(moreBtn, { key: 'Enter' })
    fireEvent.click(await screen.findByRole('menuitem', { name: 'Delete group chat…' }))
    const dialog = within(await screen.findByRole('dialog'))
    fireEvent.click(dialog.getByRole('button', { name: 'Disband' }))
    expect(props.onDisband).toHaveBeenCalledOnce()
  })

  it('maintains keyboard focus order across header controls and preserves Back only when onBack is supplied', () => {
    const onBack = vi.fn()
    const statuses = new Map<string, MemberStatus>([['ma', { kind: 'working', startedAt: 100 }]])
    const { container } = renderHeader({ onBack, statuses, working: true })

    const buttons = [...container.querySelectorAll<HTMLButtonElement>('[data-group-header-row] button')]
    expect(
      buttons.map(btn =>
        btn.getAttribute('data-group-header-back') !== null
          ? 'back'
          : btn.hasAttribute('data-group-header-title')
            ? 'title'
            : btn.hasAttribute('data-group-header-stop')
              ? 'stop'
              : btn.hasAttribute('data-group-header-people')
                ? 'people'
                : 'more'
      )
    ).toEqual(['back', 'title', 'stop', 'people', 'more'])

    fireEvent.click(buttons[0])
    expect(onBack).toHaveBeenCalledOnce()
  })

  it('removes Back inside a main tab and preserves Back in the in-panel fallback', async () => {
    const key = registerCanonicalGroup({ connectionId: 'local', profile: 'default' }, baseRoom())

    const mainTab = render(<GroupChatWorkspace group={key} inMainTab members={[]} onBack={vi.fn()} origin="key" />)
    expect(await screen.findByText('Design team')).toBeTruthy()
    expect(mainTab.container.querySelector('[data-group-header-back]')).toBeNull()
    mainTab.unmount()

    const fallback = render(<GroupChatWorkspace group={key} members={[]} origin="key" />)
    expect(await screen.findByText('Design team')).toBeTruthy()
    expect(fallback.container.querySelector('[data-group-header-back]')).not.toBeNull()
  })

  it('keeps Approval and Join lines beneath the header row when present', () => {
    const { container } = renderHeader({
      driver: {
        peer_routes: [{ member_id: 'ada', status: 'missing' }],
        pending_actions: [{ kind: 'approval' }]
      },
      room: {
        ...baseRoom([
          member('ma', 'MA'),
          { ...member('ada', 'Ada'), target: { installation_id: 'install:peer', kind: 'peer', profile: 'ada' } }
        ])
      }
    })

    expect(container.querySelector('.portal-group-header-subrow')?.textContent).toContain('1 waiting for approval')
    expect(container.querySelector('[data-peer-join]')?.textContent).toContain('Ada')
  })

  it('keeps Classic (!portal) header completely untouched', () => {
    $shellChoice.set(false)
    const { container } = renderHeader()

    expect(container.querySelector('[data-portal-group-header]')).toBeNull()
    expect(container.querySelector('[data-room-header]')).not.toBeNull()
    expect(screen.getByRole('button', { name: 'Rename' })).toBeTruthy()
    expect(screen.getByRole('button', { name: 'Disband' })).toBeTruthy()
  })
})
