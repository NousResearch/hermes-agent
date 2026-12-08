// @vitest-environment jsdom
import { useStore } from '@nanostores/react'
import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { atom } from 'nanostores'
import type { ComponentProps, ReactNode } from 'react'
import { afterEach, describe, expect, it, vi } from 'vitest'

const { request, foreground } = vi.hoisted(() => ({ request: vi.fn(), foreground: { connectionId: 'local' } }))
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const gateway = createGroupGateway()
  const { en } = await import('@/i18n/en')
  const { CANONICAL_GROUP_LOCALES } = await import('./canonical-group-locales')
  const { ConfirmDialog } = await import('@/components/ui/confirm-dialog')
  const { captureGroupRequests } = await import('./canonical-group-contract-test-utils')

  return {
    ...(await pluginSdkMock(gateway.host)),
    atom,
    useValue: useStore,
    ConfirmDialog,
    // The shell's message renderer, reduced to the transcript decorator it applies to text nodes.
    MessageTextContent: ({ decorateText, text }: { decorateText?: (children: ReactNode) => ReactNode; text: string }) =>
      <p data-testid="message-text">{decorateText ? decorateText(text) : text}</p>,
    useQuery: (await import('@tanstack/react-query')).useQuery,
    useI18n: () => ({ t: en }),
    usePluginI18n: () => (key: string) =>
      CANONICAL_GROUP_LOCALES.en[key.replace('canonical.', '') as keyof typeof CANONICAL_GROUP_LOCALES.en] ?? key,
    Button: (p: ComponentProps<'button'>) => <button {...p} />,
    Input: (p: ComponentProps<'input'>) => <input {...p} />,
    RowButton: (p: ComponentProps<'button'>) => <button type="button" {...p} />,
    Textarea: (p: ComponentProps<'textarea'>) => <textarea {...p} />,
    host: {
      ...gateway.host,
      state: {
        connectionId: { get: () => foreground.connectionId, listen: () => () => undefined },
        gateway: { get: () => 'open', listen: () => () => undefined },
        profile: { get: () => 'default', listen: () => () => undefined }
      },
      requestProfile: captureGroupRequests(request).request
    }
  }
})

import { CANONICAL_GROUP_CAPABILITIES } from './canonical-group-contract-test-utils'
import type { CanonicalGroupEvent } from './canonical-group-history'
import { CanonicalGroupHistory } from './canonical-group-history'
import { agentMemberName } from './canonical-group-names'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'
import type { CanonicalRoomMember } from './canonical-groups'
import { $lastRoster } from './data'
import { roomHandoffs, type RoomLogEvent } from './group-room-status'

const PEER = { kind: 'peer', peer_id: 'gw-remote', installation_id: 'gw-remote', profile: 'coder', capability_digest: 'a'.repeat(64) }

const coder = (displayName: string): CanonicalRoomMember =>
  ({ member_id: 'coder', profile: 'coder', handle: 'coder', display_name: displayName, target: { kind: 'local', profile: 'coder' } })

const remote: CanonicalRoomMember = { member_id: 'remote-coder', profile: 'coder', handle: 'coder-mini', display_name: 'Remote Coder · Mini', target: PEER }

/** The gateway keeps returning the stored roster even when Desktop learns a new title. */
function serveRoom(roomId: string, members: CanonicalRoomMember[], events: CanonicalGroupEvent[] = []) {
  request.mockImplementation(async (_route, method) => {
    if (method === 'groups.capabilities') {return CANONICAL_GROUP_CAPABILITIES}

    if (method === 'groups.state') {return { room: { room_id: roomId, name: 'Team', members, latest_seq: events.at(-1)?.seq ?? 0 }, driver_status: {} }}

    if (method === 'groups.log') {return { events, has_more: false }}

    return {}
  })
}

async function openRoom(roomId: string, connectionId = 'local') {
  foreground.connectionId = connectionId
  render(<CanonicalGroupWorkspace binding={{ connectionId, profile: 'default', roomId }} />)
  const input = (await screen.findByRole('textbox')) as HTMLTextAreaElement
  await waitFor(() => expect(input.disabled).toBe(false))

  return input
}

function typeAtEnd(input: HTMLTextAreaElement, value: string) {
  fireEvent.change(input, { target: { value } })
  input.setSelectionRange(value.length, value.length)
  fireEvent.click(input)
}

const stateReads = () => request.mock.calls.filter(([, method]) => method === 'groups.state').length

afterEach(() => {
  cleanup()
  request.mockReset()
  localStorage.clear()
  $lastRoster.set([])
  foreground.connectionId = 'local'
})

describe('canonical group: a Bot renamed after the room was created', () => {
  it.each(['local', 'mini'])('updates an open room on %s from its own roster without reading groups.state again', async connectionId => {
    const owner = { name: 'coder', connectionId, remoteSource: connectionId !== 'local' }
    const other = { name: 'coder', connectionId: connectionId === 'local' ? 'mini' : 'local', title: 'Wrong Source' }
    const stored = [coder('Stored Coder'), remote]
    const reply = { seq: 1, kind: 'message.member', actor: { kind: 'member', id: 'coder', display_name: 'Old Log Label' },
      payload: { text: 'A reply from the local Bot' } }
    serveRoom('r1', stored, [reply])
    $lastRoster.set([other, { ...owner, title: 'Old Bot' }])
    const input = await openRoom('r1', connectionId)
    await screen.findByText('A reply from the local Bot')
    const before = stateReads()
    const members = within(screen.getByRole('list', { name: 'Members' }))
    expect(members.getByText('Old Bot')).toBeTruthy()

    act(() => $lastRoster.set([other, { ...owner, title: 'Research Buddy' }]))
    expect(members.queryByText('Old Bot')).toBeNull()
    expect(members.getByText('Research Buddy')).toBeTruthy()
    expect(members.getByText('Remote Coder · Mini')).toBeTruthy()
    expect(members.queryByText('Wrong Source')).toBeNull()
    expect(screen.queryByText('Old Log Label')).toBeNull()
    expect(reply.actor.display_name).toBe('Old Log Label')
    expect(stateReads()).toBe(before)
    expect(stored[0].display_name).toBe('Stored Coder')

    typeAtEnd(input, '@research-b')
    expect(screen.queryByText('@coder-mini')).toBeNull()
    fireEvent.mouseDown(screen.getByRole('option', { name: /^@coder\s*Research Buddy$/ }))
    expect(input.value).toBe('@coder ')
    typeAtEnd(input, '@every')
    fireEvent.mouseDown(screen.getByRole('option', { name: /^@everyone/ }))
    expect(input.value).toBe('@everyone ')
  })
})

describe('canonical transcript shows what the room gateway routed', () => {
  const message = (seq: number, text: string, extra: Record<string, unknown> = {}) =>
    ({ seq, kind: 'message.user', actor: { kind: 'user', id: 'desktop' }, created_at: 1700000000, payload: { text, ...extra } }) as CanonicalGroupEvent

  const styled = (events: CanonicalGroupEvent[], members: CanonicalRoomMember[]) => {
    const { container, unmount } = render(<CanonicalGroupHistory binding={{ connectionId: 'local', profile: 'default', roomId: 'r7' }}
      events={events} members={members} />)
    const refs = [...container.querySelectorAll('[data-ref]')].map(node => node.textContent)
    unmount()

    return refs
  }

  it('styles a title alias only where the gateway recorded it, before and after a rename', () => {
    const events = [
      message(1, '@builder 확인, @coder가 고쳐줘, ops@coder.dev 제외',
        { mentioned_member_ids: ['coder'], mention_spans: [[0, 8, 'coder']] }),
      message(2, '@builder written before title mentions')
    ]

    expect(styled(events, [coder('Builder'), remote])).toEqual(['@builder', '@coder'])
    expect(styled(events, [coder('Maker'), remote])).toEqual(['@builder', '@coder'])
  })

  it('keeps recorded cron result mentions highlighted while leaving the same words in a failure notice plain', () => {
    const result = { ...message(1, '@builder check',
      { mentioned_member_ids: ['coder'], mention_spans: [[0, 8, 'coder']] }),
    actor: { kind: 'user', id: 'cron:report' } }
    const notice = { ...message(2, '@builder check'), actor: { kind: 'user', id: 'cron-notice:report' } }

    expect(styled([result, notice], [coder('Maker'), remote])).toEqual(['@builder'])
    expect(styled([notice], [coder('Maker'), remote])).toEqual([])
  })

  it('shows a handoff to the member a reply addressed by title', () => {
    const turn = (seq: number, member: string) =>
      ({ seq, kind: 'turn.settled', actor: { kind: 'gateway', id: 'gw' }, payload: { member_id: member, discussion_event_id: 'd1' } }) as RoomLogEvent
    const reply = (extra: Record<string, unknown>) => ({ seq: 2, kind: 'message.member', actor: { kind: 'member', id: 'remote-coder' },
      payload: { member_id: 'remote-coder', discussion_event_id: 'd1', text: '@builder 이어서 부탁해', ...extra } }) as RoomLogEvent
    const room = [coder('Maker'), remote]

    expect(roomHandoffs([turn(1, 'remote-coder'), reply({ mentioned_member_ids: ['coder'] }), turn(3, 'coder')], room))
      .toEqual([{ afterSeq: 2, from: 'remote-coder', to: 'coder' }])
    expect(roomHandoffs([turn(1, 'remote-coder'), reply({}), turn(3, 'coder')], room)).toEqual([])
  })

  it('ignores machine-synthesized default display names when overriding stored room labels', () => {
    const stored: CanonicalRoomMember[] = [
      { member_id: 'default', profile: 'default', handle: 'hermes', display_name: 'Hermes', target: { kind: 'local', profile: 'default' } }
    ]
    const name = agentMemberName('local', stored[0], {}, [
      { name: 'default', connectionId: 'local', display_name: 'Spark', display_name_from_machine: true }
    ])

    expect(name || stored[0].display_name).toBe('Hermes')
  })
})
