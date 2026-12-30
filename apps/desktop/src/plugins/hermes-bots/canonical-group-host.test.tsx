/**
 * New group chat picks the machine that runs it: the first whose gateway reaches every other picked
 * bot's machine by itself. The dialog says which one it is, and nothing is set up by hand.
 *
 * Real dialog and stores; only the gateway transport is mocked.
 */
import { host } from '@hermes/plugin-sdk'
import type * as HermesSdk from '@hermes/plugin-sdk'
import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import type { WritableAtom } from 'nanostores'
import { afterEach, beforeEach, expect, it, vi } from 'vitest'

import { PEER_HOME, peerRosterRow } from './canonical-group-contract-test-utils'
import { rejoinPeer } from './canonical-group-peers'
import { $canonicalGroupBindings } from './canonical-group-registry'
import { CreateGroupChatDialog } from './create-dialog'
import { CROSS_GATEWAY_GROUP_LOCALES } from './cross-gateway-locales'
import { $botMeta } from './data'
import { $groupChats } from './group-chat'
import type * as GroupChatParts from './group-chat-parts'
import { translateBots } from './i18n-test-helper'
import type { RosterRow } from './types'

const { request, notify } = vi.hoisted(() => ({ request: vi.fn(), notify: vi.fn() }))
vi.mock('@hermes/plugin-sdk', async importOriginal => {
  const sdk = await importOriginal<typeof HermesSdk>()
  const { en } = await import('@/i18n/en')

  return {
    ...sdk,
    gatewayActivationEpoch: () => 1,
    useGatewayActivationEpoch: () => 1,
    host: {
      ...sdk.host,
      notify,
      requestProfile: request,
      connections: vi.fn(async () => []),
      profileRoutes: vi.fn(async () => []),
      state: {
        ...sdk.host.state,
        connectionId: sdk.atom<string | null>('local'),
        profile: sdk.atom('default'),
        gateway: sdk.atom('open')
      }
    },
    useI18n: () => ({ locale: 'en', t: en }),
    usePluginI18n: () => translateBots
  }
})
vi.mock('./group-chat-parts', async importOriginal => ({
  ...(await importOriginal<typeof GroupChatParts>()),
  GroupImageControls: () => null
}))

const words = CROSS_GATEWAY_GROUP_LOCALES.en
const connectionId = host.state.connectionId as WritableAtom<string | null>

const laptop: RosterRow = {
  name: 'default',
  connectionId: 'local',
  connectionLabel: 'This device',
  installId: 'aaaa',
  sourceScoped: true,
  route: { connectionId: 'local', mode: 'local', profile: 'default', targetProfile: 'default' }
}
const studio: RosterRow = { ...peerRosterRow('studio', 'Studio PC'), installId: 'bbbb' }
const coder: RosterRow = { ...peerRosterRow('studio', 'Studio PC', 'coder'), installId: 'bbbb' }

const catalog = (digest: string) => ({ catalog_digest: digest.repeat(64), link_modes: ['relay'] })
const ready = (install: string) => ({
  ready: true,
  installation_id: `install:${install}`,
  catalogs: { default: catalog('d'), coder: catalog('e') }
})
/** A current Hermes: it joins over a saved machine, and has no address of its own. */
const CURRENT = {
  ...PEER_HOME,
  features: [...PEER_HOME.features, 'saved_machine_link'],
  methods: [...PEER_HOME.methods, 'groups.peer.seat', 'groups.peer.reachable'],
  room_link: {
    enabled: true,
    profile: 'default',
    endpoint: { available: false, reason: 'not_configured' },
    catalog: {
      ...PEER_HOME.room_link.catalog,
      link_modes: ['relay'],
      endpoint: { available: false, reason: 'not_configured' }
    }
  }
}

/** What each machine's own gateway says it reaches; a machine missing here does not answer at all. */
let reaches: Record<string, Record<string, unknown>>

beforeEach(() => {
  connectionId.set('local')
  $canonicalGroupBindings.set({})
  $groupChats.set({})
  $botMeta.set({})
  reaches = { local: { studio: ready('bbbb') }, studio: {} }
  notify.mockReset()
  request.mockReset().mockImplementation(async (route, method, params) => {
    const at = route.connectionId

    if (!reaches[at]) {
      throw new Error('not connected')
    }

    if (method === 'groups.capabilities') {
      return { ...CURRENT, authority_gateway_id: `install:${at}` }
    }

    // As hosted_room_saved_routes.reachable: an empty list is refused, and only the asked ids are answered.
    if (method === 'groups.peer.reachable') {
      if (!params.connection_ids.length) {
        throw Object.assign(new Error('invalid_params'), { code: 4001 })
      }

      return Object.fromEntries(
        params.connection_ids.map((id: string) => [id, reaches[at][id] ?? { ready: false, reason: 'machine_removed' }])
      )
    }

    if (method === 'groups.create') {
      return {
        room: {
          room_id: params.room_id,
          name: params.name,
          members: params.members,
          authority_gateway_id: `install:${at}`,
          authority_epoch: 1
        }
      }
    }

    if (method === 'groups.peer.seat') {
      return { registered: true }
    }

    throw new Error(`Unexpected RPC: ${at} ${method}`)
  })
  Element.prototype.scrollIntoView = vi.fn()
})
afterEach(() => {
  cleanup()
  localStorage.clear()
})

const made = (method: string) =>
  request.mock.calls.filter(call => call[1] === method).map(call => [call[0].connectionId, call[2]])

async function pickAll(roster: RosterRow[]) {
  const onCreated = vi.fn()
  const { baseElement } = render(<CreateGroupChatDialog onClose={vi.fn()} onCreated={onCreated} open roster={roster} />)
  await waitFor(() => expect(baseElement.querySelectorAll('label [role="checkbox"]')).toHaveLength(roster.length))
  await act(async () => {})
  baseElement.querySelectorAll('label [role="checkbox"]').forEach(box => fireEvent.click(box))
  await waitFor(() =>
    expect(baseElement.querySelector('[data-group-engine]')?.getAttribute('data-group-engine')).not.toBe('checking')
  )

  return { onCreated, note: screen.getByRole('note').textContent }
}

const create = () =>
  act(async () => {
    fireEvent.click(screen.getByRole('button', { name: 'Create group (2)' }))
  })

it('creates on This device over the saved machine, with no setup, and says when it answers', async () => {
  const { note, onCreated } = await pickAll([laptop, studio])
  expect(note).toBe(`${words.runsOn('This device', true)} ${words.textOnlyPeers}`)
  await create()

  await waitFor(() => expect(onCreated).toHaveBeenCalledOnce())
  const [[at, room]] = made('groups.create')
  expect(at).toBe('local')
  expect(room.members[1].target).toMatchObject({
    kind: 'peer',
    installation_id: 'install:bbbb',
    capability_digest: 'd'.repeat(64)
  })
  // The home does the joining: Desktop asks once and never touches a grant.
  expect(made('groups.peer.seat')).toEqual([
    [
      'local',
      { profile: 'default', room_id: room.room_id, member_id: room.members[1].member_id, connection_id: 'studio' }
    ]
  ])
  expect(made('groups.peer.invite')).toEqual([])
  expect(notify).not.toHaveBeenCalled()
})

const nas: RosterRow = { ...peerRosterRow('nas', 'NAS'), installId: 'eeee' }

it('keeps the window’s own machine as the host when it reaches everyone', async () => {
  connectionId.set('studio')
  reaches.studio = { nas: ready('eeee') }
  const { note, onCreated } = await pickAll([studio, nas])
  expect(note).toContain('Runs on Studio PC, including when this window is closed.')
  await create()

  await waitFor(() => expect(onCreated).toHaveBeenCalledOnce())
  expect(made('groups.create')[0][0]).toBe('studio')
  expect(made('groups.peer.seat').map(([at, params]) => [at, params.connection_id])).toEqual([['studio', 'nas']])
})

it('never seats a different computer that another machine happens to call by the same id', async () => {
  connectionId.set('studio')
  // What Studio calls `nas` is another computer; This device has the right one.
  reaches = { local: { nas: ready('eeee'), studio: ready('bbbb') }, studio: { nas: ready('cccc') } }
  const { note } = await pickAll([studio, nas])
  expect(note).toContain(words.runsOn('This device', true))
})

it('moves to This device when the window’s machine has no way to the laptop', async () => {
  connectionId.set('studio')
  const { note } = await pickAll([laptop, studio])
  expect(note).toContain(words.runsOn('This device', true))
})

it('runs bots that all live on one other machine there', async () => {
  const { note, onCreated } = await pickAll([studio, coder])
  expect(note).toBe(words.runsOn('Studio PC'))
  await create()

  await waitFor(() => expect(onCreated).toHaveBeenCalledOnce())
  expect(made('groups.create').map(([at]) => at)).toEqual(['studio'])
  expect(made('groups.peer.seat')).toEqual([])
})

it('names the computer nobody can reach and offers Retry', async () => {
  reaches = { local: { studio: { ready: false, reason: 'unreachable' } } }
  const { note } = await pickAll([laptop, studio])
  expect(note).toBe(words.peerCheckFailed('Studio PC'))
  expect((screen.getByRole('button', { name: 'Create group (2)' }) as HTMLButtonElement).disabled).toBe(true)

  reaches = { local: { studio: ready('bbbb') }, studio: {} }
  fireEvent.click(screen.getByRole('button', { name: 'Retry' }))
  await waitFor(() => expect(screen.getByRole('note').textContent).toContain(words.runsOn('This device', true)))
})

it('Retry goes by the room’s own name for the machine, from a Desktop that does not have it', async () => {
  const member = {
    member_id: 'rev',
    profile: 'default',
    handle: 'rev',
    target: { kind: 'peer', installation_id: 'install:bbbb', capability_digest: 'd'.repeat(64), profile: 'default' }
  }
  const room = { room_id: 'r', authority_gateway_id: 'install:local', authority_epoch: 1, members: [member] }
  const answer = request.getMockImplementation()!
  request.mockImplementation(async (route, method, params) =>
    method === 'groups.state' ? { room } : answer(route, method, params)
  )

  await rejoinPeer(
    { connectionId: 'local', profile: 'default', roomId: 'r' },
    room as never,
    member as never,
    [],
    undefined,
    [{ member_id: 'rev', status: 'needs_attention', reason: 'access_lapsed', connection_id: 'studio-as-saved-there' }]
  )
  expect(made('groups.peer.seat').map(([, params]) => params.connection_id)).toEqual(['studio-as-saved-there'])
  // A sleeping Cloud machine has to start first: longer than an ordinary request may take.
  expect(request.mock.calls.find(call => call[1] === 'groups.peer.seat')?.[3]).toBeGreaterThan(90_000)
})
