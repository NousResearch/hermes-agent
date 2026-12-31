/** From the message box of a Desktop-run group chat to what each machine gets: a turn, and a stored copy. */
import { useValue } from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { translateBots } from './i18n-test-helper'
import type { BotMeta, GroupChat, GroupMember, RosterRow } from './types'

interface Machine { installId?: string; meta: Record<string, unknown>; revision: number }

const { host, machines, turns } = vi.hoisted(() => ({ host: {} as Record<string, unknown>, machines: new Map<string, Machine>(), turns: [] as string[] }))

vi.mock('@hermes/plugin-sdk', async importOriginal => ({
  ...await importOriginal<object>(),
  host: new Proxy(host, { get: (target, prop) => target[prop as string] }),
  usePluginI18n: () => translateBots
}))

// Every agent passes, so a run ends at once.
vi.mock('./group-turns', async importOriginal => ({
  ...await importOriginal<object>(),
  runGroupChatMemberTurn: async (_group: string, member: GroupMember) => {
    turns.push(`${member.connectionId}/${member.targetProfile || member.name}`)

    return '(pass)'
  }
}))

const { $botMeta, $lastRoster } = await import('./data')
const { currentGroupActivity } = await import('./group-activity')
const { $groupChats, pullGroupChatServerState, scheduleGroupChatServerSync } = await import('./group-chat')
const { groupDrivenByDesktop } = await import('./canonical-group-capabilities')
const { GroupChatWorkspace } = await import('./group-chat-view')
const { groupChatMemberBots } = await import('./group-membership')

const row = (name: string, connectionId: string, installId?: string, extra: Partial<RosterRow> = {}): RosterRow => {
  const targetProfile = extra.targetProfile || name

  return { connectionId, connectionLabel: connectionId, handle: name, installId, name, remoteSource: true, sourceReachable: true, sourceScoped: true,
    route: { connectionId, mode: 'remote', profile: name, targetProfile }, targetProfile, ...extra }
}

const HOME = row('finance', 'home', 'i-home')
const MINE = row('support', 'work', 'i-mine')
const THEIRS = row('support', 'work', 'i-theirs')
const OFFICE = row('support', 'office', 'i-office', { handle: 'support-office' })
const noId = (bot: RosterRow): RosterRow => ({ ...bot, installId: undefined })

/** The gateways that `roster` was read from, and the group chat as this Desktop has it. */
function setUp(members: RosterRow[] | undefined, roster: RosterRow[], room: Partial<GroupChat> = {}, meta: Record<string, BotMeta> = {}) {
  machines.clear()
  roster.forEach(bot => machines.set(bot.connectionId!, { installId: bot.installId, meta: {}, revision: 0 }))
  $botMeta.set(meta)
  $lastRoster.set(roster)
  $groupChats.set(members ? { Budget: {
    engine: 'desktop', log: [{ at: 1, from: { kind: 'user', name: 'You' }, id: 'm0', text: 'old numbers', thread: 't0' }],
    members: structuredClone(members), roomId: 'r1', sessions: {}, watermarks: { 't0::home::finance': 1 }, ...room } } : {})
}

function Room() {
  return <GroupChatWorkspace group="Budget" members={groupChatMemberBots('Budget', useValue($lastRoster), useValue($botMeta), useValue($groupChats))} />
}

async function send(text: string) {
  if (!screen.queryByRole('textbox', { name: /Budget/ })) {render(<Room />)}
  const box = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: /Budget/ })
  fireEvent.change(box, { target: { value: text } })
  fireEvent.submit(box.closest('form')!)

  return box
}

const question = () => screen.findByRole('dialog', { name: /Which machine/ })
const press = async (name: RegExp | string) => fireEvent.click(await screen.findByRole('button', { name }))
const sent = () => $groupChats.get().Budget.log.map(entry => entry.text)
const got = () => [...new Set(turns)].sort()
const seats = () => $groupChats.get().Budget.members!.map(member => `${member.name}@${member.connectionId} ${member.installId}`)
const settle = () => new Promise(resolve => setTimeout(resolve, 600))
const copyOn = (connectionId: string) => JSON.stringify(machines.get(connectionId)?.meta ?? {})
const holders = () => [...machines.keys()].filter(id => /numbers/.test(copyOn(id)))

beforeEach(() => {
  cleanup()
  turns.length = 0
  Element.prototype.scrollIntoView = vi.fn()
  const state = (value: unknown) => ({ get: () => value, listen: () => () => undefined, subscribe: (fn: (v: unknown) => void) => { fn(value); return () => undefined } })

  const requestProfile = async (route: { connectionId: string }, method: string, params: { ui_meta?: Record<string, unknown> } = {}) => {
    const machine = machines.get(route.connectionId)!

    if (method === 'profiles.configure') {
      machine.meta = { ...machine.meta, ...params.ui_meta }
      machine.revision += 1

      return { applied: { ui_meta: true, ui_meta_revisions: { 'hermes-bots-groups': machine.revision } } }
    }

    // Everybody has an agent called support: a name proves nothing.
    return method === 'profiles.list' ? { install_id: machine.installId, profiles: [
      { name: 'default', ui_meta: machine.meta, ui_meta_revisions: { 'hermes-bots-groups': machine.revision } }, { name: 'finance' }, { name: 'support' }] } : {}
  }

  Object.assign(host, { notify: vi.fn(), profileRoutes: async () => [...machines.keys()].map(connectionId => ({ connectionId, targetProfile: 'default' })),
    request: async (method: string, params: object) => requestProfile({ connectionId: 'home' }, method, params), requestProfile,
    state: { connectionId: state('home'), gateway: state('open'), gatewayProfile: state('default'), profile: state('default') } })
})

describe('a member whose machine is not certain', () => {
  it('holds the message: nothing is sent or stored, closing sends nothing, and the others get it without that agent', async () => {
    setUp([HOME, MINE], [HOME, THEIRS, OFFICE])
    const box = await send('private numbers')
    expect((await question()).textContent).toContain('Support was on. Connected now: work, office.')
    expect([sent(), got(), box.value]).toEqual([['old numbers'], [], 'private numbers'])

    await press('Cancel')
    await waitFor(() => expect([sent(), got(), box.value, screen.queryByRole('dialog')]).toEqual([['old numbers'], [], 'private numbers', null]))
    await send('private numbers')
    await press('Send without Support')
    await settle()
    expect([sent(), got(), holders(), seats()]).toEqual([['old numbers', 'private numbers'], ['home/finance'], ['home'], ['finance@home i-home', 'support@work i-mine']])
  })

  it.each([
    ['the row shown', 'work', 'support@work i-theirs', 'work/support', [HOME, MINE], [HOME, THEIRS, OFFICE]],
    ['another machine', 'office', 'support@office i-office', 'office/support', [HOME, MINE], [HOME, THEIRS, OFFICE]],
    ['a machine in an older group chat where none reports an id', 'work', 'support@work undefined', 'work/support', [HOME, MINE].map(noId), [HOME, MINE, OFFICE].map(noId)]
  ])('is certain once the person ticks %s in Manage members', async (_case, connection, seat, turn, members, roster) => {
    setUp(members, roster)
    const box = await send('private numbers')
    await press('Choose machine')
    const editor = await screen.findByTestId('group-member-picker')
    expect(within(editor).getAllByRole('checkbox').map(item => item.getAttribute('aria-checked'))).toEqual(['true', 'false', 'false'])
    fireEvent.click(within(editor).getByRole('checkbox', { name: new RegExp(connection) }))
    await press('Save members')
    await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
    expect([sent(), box.value, seats()[1]]).toEqual([['old numbers'], 'private numbers', seat])

    for (const text of ['private numbers', 'more numbers']) {
      await send(text)
      await settle()
    }

    expect([sent().length, got(), holders(), screen.queryByRole('dialog')]).toEqual([3, ['home/finance', turn], ['home', connection], null])
  })

  const reply = (gateway: string) => ({ log: [{ at: 2, from: { gateway, kind: 'member' as const, name: 'support', source: 'work' }, text: 'ok', thread: 't0' }] })
  const talked = { watermarks: { 't0::home::finance': 1, 't0::work::support': 1 } }

  it.each<[string, boolean, RosterRow, RosterRow, Partial<GroupChat>?]>([
    ['its saved machine is connected', false, MINE, MINE],
    ['its machine does not report its id just now', false, MINE, noId(MINE)],
    ['its machine is off', false, noId(MINE), { ...MINE, sourceReachable: false }],
    ['no id was saved and this Desktop already talked to it there', false, noId(MINE), MINE, talked],
    ['no id was saved and its last reply came from there', false, noId(MINE), MINE, reply('i-mine')],
    ['no id was saved and its last reply came from another machine', true, noId(MINE), THEIRS, { ...talked, ...reply('i-mine') }],
    ['nothing says where it is', true, noId(MINE), MINE]
  ])('when %s: asked %s', async (_case, asked, member, live, room) => {
    setUp([HOME, member], [HOME, live, OFFICE], room)
    await send('private numbers')
    await waitFor(() => expect(sent().includes('private numbers') || Boolean(screen.queryByRole('dialog'))).toBe(true))
    expect(Boolean(screen.queryByRole('dialog', { name: /Which machine/ }))).toBe(asked)
  })

  it('is named in the Activity list when it is left out because its machine is off', async () => {
    setUp([HOME, noId(MINE)], [HOME, { ...MINE, sourceReachable: false }])
    await send('private numbers')
    await settle()
    expect([got(), holders()]).toEqual([['home/finance'], ['home']])
    expect(currentGroupActivity('Budget')).toContainEqual(expect.objectContaining({ kind: 'failed', member: 'work::support', reason: 'member_unavailable' }))
  })

  it('gets no copy at start, on reconnect or after an import, where nobody sent anything', async () => {
    setUp([HOME, noId(MINE)], [HOME, THEIRS])
    scheduleGroupChatServerSync()
    await settle()
    expect(holders()).toEqual(['home'])

    // Imported from the home machine: ids are missing, and the name exists on both.
    const mirror = machines.get('home')!.meta
    setUp(undefined, [HOME, THEIRS])
    machines.get('home')!.meta = JSON.parse(JSON.stringify(mirror).replaceAll('"installId":"i-home",', ''))
    await pullGroupChatServerState('home')
    expect(sent()).toEqual(['old numbers'])
    scheduleGroupChatServerSync()
    await settle()
    expect([holders(), JSON.stringify(machines.get('home')!.meta).includes('old numbers')]).toEqual([['home'], true])
  })
})

it('leaves the copy a machine already has alone when a group chat withheld from it is renamed', async () => {
  setUp([HOME, noId(MINE)], [HOME, THEIRS])
  const copy = { 'id:r1': { log: [{ at: 1, from: { kind: 'user', name: 'You' }, id: 'm0', text: 'old numbers' }], members: [{ name: 'support' }], name: 'Budget', revision: 3, roomId: 'r1' } }
  machines.get('work')!.meta = { 'hermes-bots-groups': { rooms: copy, version: 3 } }
  $groupChats.set({ Plan: $groupChats.get().Budget })
  scheduleGroupChatServerSync($groupChats.get(), { changedRooms: ['Plan'], deletedRooms: ['Budget'] })
  await settle()
  const mirror = machines.get('work')!.meta['hermes-bots-groups'] as { deleted?: object; rooms: typeof copy }
  expect([mirror.rooms['id:r1'].name, mirror.rooms['id:r1'].members[0].name, mirror.deleted ?? {}, 'Plan' in $groupChats.get() || 'Budget' in $groupChats.get()])
    .toEqual(['Budget', 'support', { 'name:Budget': expect.any(Number) }, true])
})

describe('the review cases', () => {
  it('does not seat the agent a member was replaced from because its metadata still names the group chat', async () => {
    setUp([HOME, OFFICE], [HOME, THEIRS, OFFICE], {}, { 'work::support': { groups: ['Budget'] } })
    await send('private numbers')
    await settle()
    expect([got(), holders()]).toEqual([['home/finance', 'office/support'], ['home', 'office']])
  })

  it.each([['private numbers', ['home/finance']], ['@support-work private numbers', []]])(
    'stores nothing where the person sent without, and keeps the mention: %s', async (text, expected) => {
      setUp([HOME, noId(MINE)], [HOME, { ...THEIRS, handle: 'support-work' }, OFFICE])
      const box = await send(text)
      await question()
      expect(box.value).toBe(text)
      await press('Send without Support')
      await settle()
      expect([sent().at(-1), got(), holders()]).toEqual([text, expected, ['home']])
    })

  it('does not take another agent of the same machine for the member', async () => {
    const pinned = (targetProfile: string, connectionId: string) => row('default', connectionId, 'i-host', { connectionKind: 'ssh', targetProfile })
    setUp([HOME, pinned('budget', 'ssh')], [HOME, pinned('sales', 'ssh'), pinned('sales', 'ssh-sales')])
    await send('private numbers')
    await question()
    await press(/^Send without/)
    await settle()
    expect([got(), holders()]).toEqual([['home/finance'], ['home']])
  })

  it('stays run by this Desktop when the last agent of another machine moves here', async () => {
    const here = row('support', 'home', 'i-home')
    setUp([HOME, MINE], [HOME, here, THEIRS], { engine: undefined })
    await send('private numbers')
    await press('Choose machine')
    fireEvent.click(within(await screen.findByTestId('group-member-picker')).getByRole('checkbox', { name: /support.*home/i }))
    await press('Save members')
    await waitFor(() => expect(seats()).toEqual(['finance@home i-home', 'support@home i-home']))
    expect(groupDrivenByDesktop($groupChats.get().Budget, groupChatMemberBots('Budget', $lastRoster.get(), {}), 'home')).toBe(true)
  })
})
