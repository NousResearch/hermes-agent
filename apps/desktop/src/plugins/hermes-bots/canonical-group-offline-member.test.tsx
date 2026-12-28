import type * as HermesSdk from '@hermes/plugin-sdk'
import { cleanup, render, screen, waitFor, within } from '@testing-library/react'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import {
  answerGroupRequests,
  localGatewaySdkMock,
  PEER_HOME,
  peerRosterRow
} from './canonical-group-contract-test-utils'
import { CANONICAL_GROUP_LOCALES } from './canonical-group-locales'
import { $peerJoinErrors, peerJoinText, renewPeers } from './canonical-group-peers'
import { $canonicalGroupBindings } from './canonical-group-registry'
import { CanonicalGroupWorkspace } from './canonical-group-workspace'
import type { CanonicalRoom } from './canonical-groups'
import type * as DataModule from './data'
import { $groupChats } from './group-chat'
import { translateBotsIn } from './i18n-test-helper'

const { request, union } = vi.hoisted(() => ({ request: vi.fn(), union: { profiles: [] as unknown[] } }))
vi.mock('@hermes/plugin-sdk', async importOriginal =>
  localGatewaySdkMock(await importOriginal<typeof HermesSdk>(), request, () => translateBotsIn('en'))
)
vi.mock('./data', async importOriginal => ({
  ...(await importOriginal<typeof DataModule>()),
  cachedUnionRoster: () => union
}))

const labels = CANONICAL_GROUP_LOCALES.en
const binding = { connectionId: 'local', profile: 'default', roomId: 'crew' }
const mini = 'install:3f2a0000000000000000000000000000'
const room = {
  room_id: 'crew',
  name: 'Crew',
  authority_gateway_id: 'install:home',
  authority_epoch: 1,
  members: [
    { member_id: 'default', profile: 'default', handle: 'hermes', target: { kind: 'local', profile: 'default' } },
    {
      member_id: 'scout',
      profile: 'default',
      handle: 'scout',
      display_name: 'Scout · Mac Mini',
      target: {
        kind: 'peer',
        peer_id: mini,
        installation_id: mini,
        profile: 'default',
        capability_digest: 'c'.repeat(64)
      }
    },
    { member_id: 'third', profile: 'third', handle: 'third', target: { kind: 'local', profile: 'third' } }
  ]
} as CanonicalRoom

beforeEach(() => {
  $canonicalGroupBindings.set({})
  $groupChats.set({})
  $peerJoinErrors.set({})
  union.profiles = [peerRosterRow('mini', 'Mac Mini')]
})
afterEach(() => {
  cleanup()
  request.mockReset()
  localStorage.clear()
})

function open(route: Record<string, unknown>, queued = 2) {
  const activity = Array.from({ length: queued }, () => ({ member_id: 'scout', status: 'queued' }))
  answerGroupRequests(request, {
    local: method =>
      (
        {
          'groups.capabilities': PEER_HOME,
          'groups.log': { events: [] },
          'groups.state': {
            room,
            driver_status: {
              running: true,
              working: queued > 0,
              blocked: false,
              counts: { queued },
              pending_actions: [],
              member_activity: activity,
              peer_routes: [{ room_id: 'crew', member_id: 'scout', ...route }]
            }
          }
        } as Record<string, unknown>
      )[method]
  })

  return render(<CanonicalGroupWorkspace binding={binding} />)
}

const found = (container: HTMLElement, selector: string) =>
  waitFor(() => {
    const node = container.querySelector<HTMLElement>(selector)
    expect(node).not.toBeNull()

    return node!
  })

it('says once that a member is offline, on which machine, and how many messages wait', async () => {
  const { container } = open({ status: 'offline', connection_id: 'mini' })
  const line = await found(container, '[data-peer-state="offline"]')

  expect(line.textContent).toContain(
    'Scout on Mac Mini is offline. It will answer when Mac Mini is back. Messages waiting: 2.'
  )
  expect(container.textContent?.match(/offline/g)).toHaveLength(1)
  // Waiting is not work in progress, and there is nothing for a person to press.
  expect(container.textContent).not.toContain(labels.groupWorking)
  expect(screen.queryByRole('button', { name: 'Retry' })).toBeNull()
  expect(screen.queryByRole('button', { name: /without/ })).toBeNull()
})

it('keeps Retry and Start without for a member that needs a person, in words', async () => {
  const { container } = open(
    { status: 'needs_attention', reason: 'saved_machine_sign_in_expired', connection_id: 'mini' },
    0
  )
  const row = await found(container, '[data-peer-join] [data-member-id="scout"]')

  expect(row.textContent).toContain(labels.peerAttention.replace('{name}', 'Scout · Mac Mini'))
  expect(container.textContent).not.toContain('saved_machine_sign_in_expired')
  expect(within(row).getByRole('button', { name: 'Retry' })).toBeTruthy()
  expect(
    within(row).getByRole('button', { name: labels.peerStartWithout.replace('{name}', 'Scout · Mac Mini') })
  ).toBeTruthy()
})

it('leaves access over a saved machine to the gateway that runs the group chat', async () => {
  answerGroupRequests(request, { local: () => ({ room }), mini: () => ({}) })
  const roster = [peerRosterRow('mini', 'Mac Mini')]
  renewPeers(binding, room, [{ member_id: 'scout', status: 'ready', connection_id: 'mini' }], roster)
  expect(request).not.toHaveBeenCalled()

  // One that joined by its address still depends on this Desktop.
  renewPeers(binding, room, [{ member_id: 'scout', status: 'ready' }], roster)
  await waitFor(() => expect(request).toHaveBeenCalled())
})

it('never shows a refusal code it does not know', () => {
  const refused = Object.assign(new Error('some_future_reason'), { code: 4001, data: { reason: 'some_future_reason' } })
  expect(peerJoinText(refused, 'Scout', labels)).toBe(labels.peerAttention.replace('{name}', 'Scout'))
})
