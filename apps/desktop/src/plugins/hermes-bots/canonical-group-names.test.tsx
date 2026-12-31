import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, renderHook, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { CANONICAL_GROUP_CAPABILITIES, localGatewaySdkMock } from './canonical-group-contract-test-utils'
import { CanonicalGroupLeadSetting } from './canonical-group-lead'
import { CANONICAL_GROUP_LOCALES } from './canonical-group-locales'
import { useShownMembers } from './canonical-group-names'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'
import type { CanonicalRoomMember } from './canonical-groups'
import { $botMeta, $lastRoster } from './data'

const request = vi.hoisted(() => vi.fn())
vi.mock('@hermes/plugin-sdk', async importOriginal =>
  localGatewaySdkMock(
    await importOriginal<typeof HermesSdk>(),
    request,
    () => (key: string) =>
      CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key
  )
)

const local = (profile: string): CanonicalRoomMember => ({
  member_id: profile,
  profile,
  handle: profile,
  target: { kind: 'local', profile }
})

const peer = (id: string, install: string, label?: string): CanonicalRoomMember => ({
  member_id: id,
  profile: 'default',
  handle: id,
  target: { kind: 'peer', installation_id: `install:${install}`, profile: 'default' },
  ...(label && { display_name: label })
})

// A group made before its agents had names: no seat stores one but the peer's, now out of date.
const members = [
  local('wren'),
  local('scout'),
  peer('atlas', 'studio', 'Atlas · Studio'),
  peer('visitor', 'someone-else')
]

const titled = (name: string, title: string) => ({ name, ui_meta: { 'hermes-bots': { title } } })

const roster = [
  titled('wren', 'Maya Lind'),
  titled('scout', 'Oliver'),
  {
    ...titled('default', 'Priya'),
    installId: 'studio',
    sourceScoped: true,
    remoteSource: true,
    connectionId: 'studio',
    connectionLabel: 'Studio'
  },
  // Another machine's agent under the same profile name.
  {
    ...titled('scout', 'Impostor'),
    installId: 'other',
    sourceScoped: true,
    remoteSource: true,
    connectionId: 'other',
    connectionLabel: 'Other'
  }
]

const said = (seq: number, id: string, text: string) => ({
  seq,
  event_id: `e${seq}`,
  kind: 'message.member',
  actor: { kind: 'member', id },
  payload: { text }
})

let pending_actions: object[] = []

beforeEach(() => {
  pending_actions = []
  localStorage.clear()
  $botMeta.set({})
  $lastRoster.set(roster)
  const room = { room_id: 'names', name: 'Garden', revision: 1, authority_epoch: 1, latest_seq: 4, members }
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.capabilities') {
      return CANONICAL_GROUP_CAPABILITIES
    }

    if (method === 'groups.state') {
      return {
        room,
        driver_status: { working: true, member_activity: [{ member_id: 'scout', status: 'running' }], pending_actions }
      }
    }

    if (method === 'groups.log') {
      return {
        events: [
          said(1, 'wren', 'Ask @scout.'),
          said(2, 'scout', 'On it'),
          said(3, 'atlas', 'Here too'),
          said(4, 'visitor', 'Hello')
        ]
      }
    }

    throw new Error(`Unexpected request ${method}`)
  })
})

afterEach(() => {
  cleanup()
  $botMeta.set({})
  $lastRoster.set([])
  request.mockReset()
  localStorage.clear()
})

const speakers = (container: HTMLElement) =>
  [...container.querySelectorAll('[data-room-speaker-name]')].map(node => node.textContent)

it("shows an existing group's members by their agents' current names, and follows a rename", async () => {
  const { container } = render(
    <CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'default', roomId: 'names' }} visible />
  )
  await waitFor(() => expect(speakers(container)).toEqual(['Maya Lind', 'Oliver', 'Priya · Studio', 'visitor']))
  // The status line of the member at work, and the mention inside another member's message.
  expect(container.querySelector('[data-room-typing]')?.textContent).toContain('Oliver')
  const mention = container.querySelector('[data-room-transcript] [data-ref="agent"]')
  expect(mention?.textContent).toBe('@Oliver.')
  expect(mention?.getAttribute('title')).toContain('@scout')

  act(() => {
    $lastRoster.set([roster[0], titled('scout', 'Olivia'), ...roster.slice(2)])
  })
  expect(speakers(container)).toEqual(['Maya Lind', 'Olivia', 'Priya · Studio', 'visitor'])
})

it('offers a member by name in the mention list and still inserts its handle', async () => {
  const { container } = render(
    <CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'default', roomId: 'names' }} visible />
  )
  await waitFor(() => expect(speakers(container)).toHaveLength(4))
  const input = screen.getByRole<HTMLTextAreaElement>('textbox')
  await waitFor(() => expect(input.disabled).toBe(false))
  fireEvent.change(input, { target: { value: '@may', selectionStart: 4 } })
  const option = container.querySelector('[data-room-mention-popover] button')!
  expect(option.textContent).toBe('@wrenMaya Lind')
  fireEvent.mouseDown(option)
  expect(input.value).toBe('@wren ')
})

it('shows the handle beside a name two members share, wherever one of them is chosen or approved', async () => {
  pending_actions = [
    {
      kind: 'approval',
      task_id: 't1',
      execution_generation: 1,
      member_id: 'scout',
      approval: { request_id: 'r1', command: 'make deploy' }
    }
  ]
  $lastRoster.set([titled('wren', 'Alex'), titled('scout', 'alex'), { ...roster[2], ...titled('default', 'Alex') }])
  const { container } = render(
    <CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'default', roomId: 'names' }} visible />
  )
  await waitFor(() => expect(speakers(container)).toHaveLength(4))
  expect(container.querySelector('[data-pending-action="approval"]')?.textContent).toContain('alex (@scout)')
  expect(container.querySelector('[data-room-transcript] [data-ref="agent"]')?.textContent).toBe('@scout.')
  // The agent on another machine is told apart by that machine already.
  expect(speakers(container)).toEqual(['Alex (@wren)', 'alex (@scout)', 'Alex · Studio', 'visitor'])
})

it('names the lead choices so that two members never read alike', () => {
  $lastRoster.set([titled('wren', 'Alex'), titled('scout', 'Alex')])
  const onChange = vi.fn()

  const Choices = () => (
    <CanonicalGroupLeadSetting
      draft={{ routing: 'everyone' } as never}
      members={useShownMembers('local', members)}
      onChange={onChange}
    />
  )
  render(<Choices />)
  fireEvent.keyDown(screen.getByRole('combobox'), { key: 'ArrowDown' })
  const options = screen.getAllByRole('option').map(option => option.textContent)
  expect(options).toHaveLength(5)
  expect(options[1]).toContain('Alex (@wren)')
  expect(options[2]).toContain('Alex (@scout)')
  fireEvent.keyDown(screen.getAllByRole('option')[2], { key: 'Enter' })
  expect(onChange).toHaveBeenCalledWith(expect.objectContaining({ lead_member_id: 'scout' }))
})

it("keeps the address in a message when the name is another member's handle", async () => {
  $lastRoster.set([titled('wren', 'Oliver'), titled('scout', 'Wren')])
  const { container } = render(
    <CanonicalGroupWorkspace binding={{ connectionId: 'local', profile: 'default', roomId: 'names' }} visible />
  )
  await waitFor(() => expect(speakers(container)).toHaveLength(4))
  // `@Wren` would read as the address of the other agent.
  expect(container.querySelector('[data-room-transcript] [data-ref="agent"]')?.textContent).toBe('@scout.')
  expect(speakers(container).slice(0, 2)).toEqual(['Oliver', 'Wren (@scout)'])
})

it('puts the handle before the machine of an agent elsewhere', () => {
  const twins = [peer('atlas', 'studio', 'Atlas · Studio'), peer('visitor', 'someone-else', 'priya · Studio')]
  const { result } = renderHook(() => useShownMembers('local', twins))
  expect(result.current.map(member => member.display_name)).toEqual([
    'Priya (@atlas) · Studio',
    'priya (@visitor) · Studio'
  ])
})

it('keeps the saved label of an unnamed agent whose computer was renamed', () => {
  const seat = [peer('atlas', 'studio', 'Hermes · Studio')]
  const { result } = renderHook(() => useShownMembers('local', seat))
  expect(result.current[0].display_name).toBe('Priya · Studio')
  // Without a title of its own the agent list shows it by its computer, now called Attic.
  act(() => {
    $lastRoster.set([{ ...roster[2], ...titled('default', ''), connectionLabel: 'Attic' }])
  })
  expect(result.current[0].display_name).toBe('Hermes · Studio')
})
