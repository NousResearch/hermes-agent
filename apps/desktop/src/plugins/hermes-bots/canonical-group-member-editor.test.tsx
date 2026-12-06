/** Manage members offers Bots that load after the dialog opens, not only the roster it opened with. */

import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, cleanup, render, screen, waitFor } from '@testing-library/react'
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
