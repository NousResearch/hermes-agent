import { act, renderHook, waitFor } from '@testing-library/react'
import { expect, it, vi } from 'vitest'

const read = vi.hoisted(() => vi.fn())
vi.mock('@hermes/plugin-sdk', async () => {
  const { pluginSdkMock, createGroupGateway } = await import('./group-test-utils')
  const base = await pluginSdkMock(createGroupGateway().host)
  return { ...base, host: { ...base.host, listReviewSummaries: read } }
})

import { $groupChats } from './group-chat'
import { groupReceiptOwners, useGroupReviewReceipts } from './group-review-receipts'
import type { GroupChat, GroupMember } from './types'

const local: GroupMember = { name: 'localbot' }
const remote: GroupMember = { name: 'worker', sourceScoped: true, connectionId: 'remote', connectionLabel: 'Remote',
  route: { mode: 'remote', connectionId: 'remote', profile: 'worker', targetProfile: 'worker' } }
const room = (): GroupChat => ({ log: [], watermarks: {}, engine: 'desktop',
  sessions: { localbot: 'sid', 'remote::worker': 'sid', 'thread:not-shown::localbot': 'hidden' },
  sessionOwners: { 'remote::worker': remote } })
const receipt = { role: 'system', display_kind: 'review_summary', display_metadata: { review_id: 'r' },
  content: 'Skill updated', timestamp: 3 }

it('uses only established local or qualified remote owners and visible threads', () => {
  const owners = groupReceiptOwners(room(), [local, remote])
  expect(owners.map(owner => [owner.stored, owner.route.connectionId, owner.route.targetProfile])).toEqual([
    ['sid', 'local', 'localbot'], ['sid', 'remote', 'worker']
  ])
  expect(groupReceiptOwners({ ...room(), sessionOwners: {} }, [local, remote])).toHaveLength(1)
  expect(groupReceiptOwners({ ...room(), engine: { kind: 'gateway', connectionId: 'remote', profile: 'worker', roomId: 'id' } as never }, [local])).toEqual([])
})

it('keeps same-id receipts separate by exact source and does not add them to room prompts', async () => {
  read.mockResolvedValue({ session_id: 'sid', messages: [receipt, { ...receipt, role: 'assistant' }] })
  $groupChats.set({ Room: room() })
  const { result, unmount } = renderHook(() => useGroupReviewReceipts('Room', [local, remote], true))
  await waitFor(() => expect(result.current).toHaveLength(2))
  expect(new Set(result.current.map(row => row.id)).size).toBe(2)
  expect($groupChats.get().Room.log).toEqual([])
  expect(read.mock.calls.map(args => args[0].connectionId)).toEqual(['local','remote'])
  unmount()
})

it('discards a delayed receipt after its room session is replaced', async () => {
  let release: (value: unknown) => void = () => {}
  read.mockReturnValueOnce(new Promise(resolve => { release = resolve })).mockResolvedValue({ session_id: 'next', messages: [] })
  $groupChats.set({ Room: { ...room(), sessions: { localbot: 'sid' } } })
  const { result, rerender, unmount } = renderHook(() => useGroupReviewReceipts('Room', [local], true))
  await waitFor(() => expect(read).toHaveBeenCalled())
  act(() => {
    $groupChats.set({ Room: { ...room(), sessions: { localbot: 'next' } } })
    rerender()
    release({ session_id: 'sid', messages: [receipt] })
  })
  await waitFor(() => expect(result.current).toEqual([]))
  unmount()
})
