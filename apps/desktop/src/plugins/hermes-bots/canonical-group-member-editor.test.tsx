/** Manage members offers Bots that load after the dialog opens, not only the roster it opened with. */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { CanonicalGroupMemberEditor } from './canonical-group-member-editor'
import type { CanonicalRoom } from './canonical-groups'
import { $lastRoster } from './data'
import { translateBots } from './i18n-test-helper'

const { request } = vi.hoisted(() => ({ request: vi.fn() }))

vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()
  const { en } = await import('@/i18n/en')

  return {
    ...sdk,
    host: { ...sdk.host, requestProfile: request },
    useI18n: () => ({ locale: 'en', t: en }),
    usePluginI18n: () => translateBots
  }
})

const binding = { connectionId: 'local', profile: 'default', roomId: 'team' }

const room = {
  room_id: 'team', name: 'Team', revision: 1, latest_seq: 0,
  members: [
    { member_id: 'default', profile: 'default', handle: 'hermes', target: { kind: 'local', profile: 'default' } },
    { member_id: 'alpha', profile: 'alpha', handle: 'alpha', target: { kind: 'local', profile: 'alpha' } }
  ]
} as unknown as CanonicalRoom

beforeEach(() => {
  request.mockReset().mockImplementation(async (_route, method) => {
    if (method === 'groups.capabilities') {return { seatable_profiles: ['default', 'alpha', 'beta'] }}
    throw new Error(`Unexpected RPC: ${method}`)
  })
})
afterEach(() => {
  cleanup()
  $lastRoster.set([])
})

it('offers a Bot that joins the roster after the dialog opened', async () => {
  $lastRoster.set([])
  render(<CanonicalGroupMemberEditor binding={binding} onClose={vi.fn()} onSaved={async () => undefined} room={room} />)
  await waitFor(() => expect(request.mock.calls.map(call => call[1])).toContain('groups.capabilities'))
  await act(async () => {})
  expect(screen.queryByRole('checkbox', { name: /@beta/ })).toBeNull()

  act(() => $lastRoster.set([{ name: 'default', connectionId: 'local' }, { name: 'alpha', connectionId: 'local' }, { name: 'beta', connectionId: 'local' }]))

  expect(await screen.findByRole('checkbox', { name: /@beta/ })).toBeTruthy()
  // The saved seats keep their checked state while the roster catches up.
  expect(screen.getByRole('checkbox', { name: /@alpha/ }).getAttribute('aria-checked')).toBe('true')
})

it('keeps a picked Bot that drops out of the roster and blocks Save until it returns or is unchecked', async () => {
  const trio = { ...room, members: [...room.members, { member_id: 'gamma', profile: 'gamma', handle: 'gamma', target: { kind: 'local', profile: 'gamma' } }] } as unknown as CanonicalRoom
  const everyone = ['default', 'alpha', 'gamma', 'beta'].map(name => ({ name, connectionId: 'local' }))
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.capabilities') {return { seatable_profiles: ['default', 'alpha', 'gamma', 'beta'] }}
    if (method === 'groups.members.update') {return { ok: true, params }}
    throw new Error(`Unexpected RPC: ${method}`)
  })
  $lastRoster.set(everyone)
  render(<CanonicalGroupMemberEditor binding={binding} onClose={vi.fn()} onSaved={async () => undefined} room={trio} />)
  fireEvent.click(await screen.findByRole('checkbox', { name: /@beta/ }))
  fireEvent.click(screen.getByRole('checkbox', { name: /@gamma/ }))
  const save = () => screen.getByRole('button', { name: 'Save members' })
  expect(save().hasAttribute('disabled')).toBe(false)

  act(() => $lastRoster.set(everyone.filter(bot => bot.name !== 'beta')))

  // The pick stays visible and checked; Save says why it is blocked instead of saving without it.
  expect(screen.getByRole('checkbox', { name: /@beta/ }).getAttribute('aria-checked')).toBe('true')
  expect(screen.getAllByText(/no longer available/i).length).toBeGreaterThan(0)
  expect(save().hasAttribute('disabled')).toBe(true)

  act(() => $lastRoster.set(everyone))
  expect(save().hasAttribute('disabled')).toBe(false)
  await act(async () => { fireEvent.click(save()) })
  const update = request.mock.calls.find(call => call[1] === 'groups.members.update')
  expect(update?.[2].members.map((member: { member_id: string }) => member.member_id)).toEqual(['default', 'alpha', 'beta'])
})

it('retries the same saved-seat descriptors after the Bot title changes', async () => {
  const savedRoom = { ...room, members: room.members.map(member =>
    member.profile === 'alpha' ? { ...member, display_name: 'Stored Alpha' } : member) }
  const onClose = vi.fn()
  const update = vi.fn().mockRejectedValueOnce(new Error('Connection lost')).mockResolvedValue({})
  request.mockImplementation(async (_route, method, params) => {
    if (method === 'groups.capabilities') {return { seatable_profiles: ['default', 'alpha', 'beta'] }}
    if (method === 'groups.members.update') {return update(params)}
    throw new Error(`Unexpected RPC: ${method}`)
  })
  const roster = ['default', 'alpha', 'beta'].map(name => ({ name, connectionId: 'local' }))
  $lastRoster.set(roster)
  render(<CanonicalGroupMemberEditor binding={binding} onClose={onClose} onSaved={async () => undefined} room={savedRoom} />)
  fireEvent.click(await screen.findByRole('checkbox', { name: /@beta/ }))
  const save = screen.getByRole('button', { name: 'Save members' })
  act(() => $lastRoster.set(roster.map(bot => bot.name === 'alpha' ? { ...bot, title: 'New Alpha' } : bot)))
  expect(screen.getByRole('checkbox', { name: /New Alpha/ })).toBeTruthy()

  await act(async () => { fireEvent.click(save) })
  expect(update.mock.calls[0][0].members.slice(0, 2)).toEqual(savedRoom.members)
  act(() => $lastRoster.set(roster.map(bot => bot.name === 'alpha' ? { ...bot, title: 'Newest Alpha' } : bot)))
  await act(async () => { fireEvent.click(save) })
  expect(update.mock.calls).toHaveLength(2)
  expect(update.mock.calls[1][0]).toEqual(update.mock.calls[0][0])
  expect(onClose).toHaveBeenCalledOnce()
})
