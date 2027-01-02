/** From the message box of a Desktop-run group chat to what each machine gets: a turn, and a stored copy. */
import { useValue } from '@hermes/plugin-sdk'
import { cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { beforeEach, describe, expect, it, vi } from 'vitest'

import { translateBots } from './i18n-test-helper'
import type { BotMeta, GroupChat, GroupMember, RosterRow } from './types'

interface Machine {
  agents?: Record<string, object>
  broken?: number
  installId?: string
  meta: Record<string, unknown>
  revision: number
  writes?: number
}

const { host, machines, onTurn, prompts, turns } = vi.hoisted(() => ({
  prompts: new Map<string, string>(),
  host: {} as Record<string, unknown>,
  machines: new Map<string, Machine>(),
  onTurn: { current: undefined as (() => void) | undefined },
  turns: [] as string[]
}))

vi.mock('@hermes/plugin-sdk', async importOriginal => ({
  ...(await importOriginal<object>()),
  host: new Proxy(host, { get: (target, prop) => target[prop as string] }),
  usePluginI18n: () => translateBots
}))

// Every agent passes, so a run ends at once.
vi.mock('./group-turns', async importOriginal => ({
  ...(await importOriginal<object>()),
  runGroupChatMemberTurn: async (_group: string, member: GroupMember, prompt: string) => {
    prompts.set(member.connectionId!, prompt)
    turns.push(`${member.connectionId}/${member.targetProfile || member.name}`)
    onTurn.current?.()

    return '(pass)'
  }
}))

const { $botMeta, $lastRoster } = await import('./data')
const { currentGroupActivity } = await import('./group-activity')
const {
  $groupChats,
  pullGroupChatServerState,
  scheduleGroupChatServerSync,
  setGroupChatHoldDetection,
  setGroupChatImage,
  updateGroupChat
} = await import('./group-chat')
const { groupDrivenByDesktop } = await import('./canonical-group-capabilities')
const { disbandGroupChat, GroupChatWorkspace, renameGroupChat } = await import('./group-chat-view')
const { groupChatMemberBots } = await import('./group-membership')
const { setGroupChatMembers, setGroupMembership } = await import('./group-chat-view-members')
const { memberProvenAt, ownProof } = await import('./group-chat-scope')

const row = (name: string, connectionId: string, installId?: string, extra: Partial<RosterRow> = {}): RosterRow => {
  const targetProfile = extra.targetProfile || name

  return {
    connectionId,
    connectionLabel: connectionId,
    handle: name,
    installId,
    name,
    remoteSource: true,
    sourceReachable: true,
    sourceScoped: true,
    route: { connectionId, mode: 'remote', profile: name, targetProfile },
    targetProfile,
    ...extra
  }
}

const HOME = row('finance', 'home', 'i-home')
const MINE = row('support', 'work', 'i-mine')
const THEIRS = row('support', 'work', 'i-theirs')
const OFFICE = row('support', 'office', 'i-office', { handle: 'support-office' })
const noId = (bot: RosterRow): RosterRow => ({ ...bot, installId: undefined })

/** The gateways that `roster` was read from, and the group chat as this Desktop has it. */
function setUp(
  members: RosterRow[] | undefined,
  roster: RosterRow[],
  room: Partial<GroupChat> = {},
  meta: Record<string, BotMeta> = {}
) {
  machines.clear()
  roster.forEach(bot => machines.set(bot.connectionId!, { installId: bot.installId, meta: {}, revision: 0 }))
  $botMeta.set(meta)
  $lastRoster.set(roster)
  $groupChats.set(
    members
      ? {
          Budget: {
            engine: 'desktop',
            log: [{ at: 1, from: { kind: 'user', name: 'You' }, id: 'm0', text: 'old numbers', thread: 't0' }],
            members: structuredClone(members),
            roomId: 'r1',
            sessions: {},
            watermarks: { 't0::home::finance': 1 },
            ...room
          }
        }
      : {}
  )
}

function Room() {
  return (
    <GroupChatWorkspace
      group="Budget"
      members={groupChatMemberBots('Budget', useValue($lastRoster), useValue($botMeta), useValue($groupChats))}
    />
  )
}

async function send(text: string) {
  if (!screen.queryByRole('textbox', { name: /Budget/ })) {
    render(<Room />)
  }
  const box = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: /Budget/ })
  fireEvent.change(box, { target: { value: text } })
  fireEvent.submit(box.closest('form')!)

  return box
}

const question = () => screen.findByRole('dialog', { name: /Which machine/ })
const press = async (name: RegExp | string) => fireEvent.click(await screen.findByRole('button', { name }))
const sent = () => $groupChats.get().Budget.log.map(entry => entry.text)
const got = () => [...new Set(turns)].sort()
const seats = () =>
  $groupChats.get().Budget.members!.map(member => `${member.name}@${member.connectionId} ${member.installId}`)
const settle = () => new Promise(resolve => setTimeout(resolve, 600))
const copyOn = (connectionId: string) => JSON.stringify(machines.get(connectionId)?.meta ?? {})
const holders = () => [...machines.keys()].filter(id => /numbers/.test(copyOn(id)))

beforeEach(() => {
  cleanup()
  turns.length = 0
  onTurn.current = undefined
  prompts.clear()
  Element.prototype.scrollIntoView = vi.fn()
  const state = (value: unknown) => ({
    get: () => value,
    listen: () => () => undefined,
    subscribe: (fn: (v: unknown) => void) => {
      fn(value)
      return () => undefined
    }
  })

  const requestProfile = async (
    route: { connectionId: string },
    method: string,
    params: { name?: string; ui_meta?: Record<string, unknown> } = {}
  ) => {
    const machine = machines.get(route.connectionId)!

    if (method === 'profiles.configure') {
      // Down from the second write on: an edit reaches it, its undo does not.
      if (machine.broken !== undefined && machine.broken-- < 1) {
        throw new Error('connection refused')
      }

      if (params.ui_meta?.['hermes-bots']) {
        machine.agents = { ...machine.agents, [params.name!]: params.ui_meta }
        machine.writes = (machine.writes ?? 0) + 1

        return { applied: { ui_meta: true } }
      }

      machine.meta = { ...machine.meta, ...params.ui_meta }
      machine.revision += 1

      return { applied: { ui_meta: true, ui_meta_revisions: { 'hermes-bots-groups': machine.revision } } }
    }

    // Everybody has an agent called support: a name proves nothing.
    return method === 'profiles.list'
      ? {
          install_id: machine.installId,
          profiles: [
            { name: 'default', ui_meta: machine.meta, ui_meta_revisions: { 'hermes-bots-groups': machine.revision } },
            ...['finance', 'support', 'legal', 'audit', 'tax'].map(name => ({
              name,
              ui_meta: machine.agents?.[name] ?? {}
            }))
          ]
        }
      : {}
  }

  Object.assign(host, {
    notify: vi.fn(),
    profileRoutes: async () => [...machines.keys()].map(connectionId => ({ connectionId, targetProfile: 'default' })),
    request: async (method: string, params: object) => requestProfile({ connectionId: 'home' }, method, params),
    requestProfile,
    state: {
      connectionId: state('home'),
      gateway: state('open'),
      gatewayProfile: state('default'),
      profile: state('default')
    }
  })
})

describe('a member whose machine is not certain', () => {
  it('holds the message: nothing is sent or stored, closing sends nothing, and the others get it without that agent', async () => {
    setUp([HOME, MINE], [HOME, THEIRS, OFFICE])
    const box = await send('private numbers')
    expect((await question()).textContent).toContain('Support was on. Connected now: work, office.')
    expect([sent(), got(), box.value]).toEqual([['old numbers'], [], 'private numbers'])

    await press('Cancel')
    await waitFor(() =>
      expect([sent(), got(), box.value, screen.queryByRole('dialog')]).toEqual([
        ['old numbers'],
        [],
        'private numbers',
        null
      ])
    )
    await send('private numbers')
    await press('Send without Support')
    await settle()
    expect([sent(), got(), holders(), seats()]).toEqual([
      ['old numbers', 'private numbers'],
      ['home/finance'],
      ['home'],
      ['finance@home i-home', 'support@work i-mine']
    ])
  })

  it.each([
    ['the row shown', 'work', 'support@work i-theirs', 'work/support', [HOME, MINE], [HOME, THEIRS, OFFICE]],
    ['another machine', 'office', 'support@office i-office', 'office/support', [HOME, MINE], [HOME, THEIRS, OFFICE]],
    [
      'a machine in an older group chat where none reports an id',
      'work',
      'support@work undefined',
      'work/support',
      [HOME, MINE].map(noId),
      [HOME, MINE, OFFICE].map(noId)
    ]
  ])(
    'is certain once the person ticks %s in Manage members',
    async (_case, connection, seat, turn, members, roster) => {
      setUp(members, roster)
      const box = await send('private numbers')
      await press('Choose machine')
      const editor = await screen.findByTestId('group-member-picker')
      expect(
        within(editor)
          .getAllByRole('checkbox')
          .map(item => item.getAttribute('aria-checked'))
      ).toEqual(['true', 'mixed', 'false'])
      fireEvent.click(within(editor).getByRole('checkbox', { name: new RegExp(connection) }))
      await press('Save members')
      await waitFor(() => expect(screen.queryByRole('dialog')).toBeNull())
      expect([sent(), box.value, seats()[1]]).toEqual([['old numbers'], 'private numbers', seat])

      for (const text of ['private numbers', 'more numbers']) {
        await send(text)
        await settle()
      }

      expect([sent().length, got(), holders(), screen.queryByRole('dialog')]).toEqual([
        3,
        ['home/finance', turn],
        ['home', connection],
        null
      ])
    }
  )

  const reply = (gateway: string) => ({
    log: [
      { at: 2, from: { gateway, kind: 'member' as const, name: 'support', source: 'work' }, text: 'ok', thread: 't0' }
    ]
  })
  const talked = { watermarks: { 't0::home::finance': 1, 't0::work::support': 1 } }

  it.each<[string, boolean, RosterRow, RosterRow, Partial<GroupChat>?]>([
    ['its saved machine is connected', false, MINE, MINE],
    ['its machine does not report its id just now', false, MINE, noId(MINE)],
    ['its machine is off', false, noId(MINE), { ...MINE, sourceReachable: false }],
    ['no id was saved and this Desktop already talked to it there', false, noId(MINE), MINE, talked],
    ['no id was saved and its last reply came from there', false, noId(MINE), MINE, reply('i-mine')],
    [
      'no id was saved and its last reply came from another machine',
      true,
      noId(MINE),
      THEIRS,
      { ...talked, ...reply('i-mine') }
    ],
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
    expect(currentGroupActivity('Budget')).toContainEqual(
      expect.objectContaining({ kind: 'failed', member: 'work::support', reason: 'member_unavailable' })
    )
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
  const copy = {
    'id:r1': {
      log: [{ at: 1, from: { kind: 'user', name: 'You' }, id: 'm0', text: 'old numbers' }],
      members: [{ name: 'support' }],
      name: 'Budget',
      revision: 3,
      roomId: 'r1'
    }
  }
  machines.get('work')!.meta = { 'hermes-bots-groups': { rooms: copy, version: 3 } }
  await pullGroupChatServerState('work')
  await renameGroupChat('Budget', 'Plan', groupChatMemberBots('Budget', $lastRoster.get(), {}))
  await settle()
  const mirror = machines.get('work')!.meta['hermes-bots-groups'] as { deleted?: object; rooms: typeof copy }
  expect([
    mirror.rooms['id:r1'].name,
    mirror.rooms['id:r1'].members[0].name,
    mirror.deleted ?? {},
    Object.keys($groupChats.get())
  ]).toEqual(['Budget', 'support', {}, ['Plan']])
  expect(machines.get('work')!.writes ?? 0).toBe(0)
})

describe('another group chat of the same name on a machine that is not certain', () => {
  const said = (id: string, text: string) => ({
    at: 2,
    from: { kind: 'user' as const, name: 'You' },
    id,
    text,
    thread: 't0'
  })
  const other = () => ({
    'hermes-bots-groups': {
      rooms: {
        'id:r2': {
          log: [said('t1', 'their plan')],
          members: [{ connectionId: 'work', name: 'support' }],
          name: 'Budget',
          revision: 30,
          roomId: 'r2'
        }
      },
      version: 3
    }
  })
  const texts = () =>
    Object.fromEntries(
      Object.entries($groupChats.get()).map(([name, room]) => [name, room.log.map(entry => entry.text)])
    )
  const seatsOf = (name: string) =>
    $groupChats.get()[name].members!.map(member => `${member.name}@${member.connectionId}`)
  const rows = (name: string) => groupChatMemberBots(name, $lastRoster.get(), $botMeta.get())
  const onWork = () => machines.get('work')!.meta['hermes-bots-groups'] as { deleted?: object; rooms: object }
  const untouched = () =>
    expect([
      Object.keys(onWork().rooms),
      onWork().deleted ?? {},
      copyOn('work').includes('numbers'),
      machines.get('work')!.writes ?? 0
    ]).toEqual([['id:r2'], {}, false, 0])

  const sync = async () => {
    scheduleGroupChatServerSync($groupChats.get(), { changedRooms: Object.keys($groupChats.get()) })
    await settle()
  }

  it.each([
    ['with an id', 'r1'],
    ['without one', undefined]
  ])('stays another one, complete, next to a withheld one %s', async (_case, roomId) => {
    setUp([HOME, noId(MINE)], [HOME, THEIRS], { roomId, syncRevision: 5 })
    Object.assign(machines.get('work')!, { meta: other(), revision: 40 })
    await pullGroupChatServerState('work')
    await sync()
    expect(texts()).toEqual({ Budget: ['old numbers'], 'Budget 2': ['their plan'] })
    expect([seatsOf('Budget'), seatsOf('Budget 2')]).toEqual([['finance@home', 'support@work'], ['support@work']])
    untouched()
  })

  it('stays another one when ours is renamed to its name and then deleted', async () => {
    setUp(
      [HOME, noId(MINE)],
      [HOME, THEIRS],
      { roomId: 'r7', syncRevision: 5 },
      { 'home::finance': { groups: ['Plan'] } }
    )
    Object.assign(machines.get('work')!, { meta: other(), revision: 40 })
    $groupChats.set({ Plan: $groupChats.get().Budget })
    expect(await renameGroupChat('Plan', 'Budget', rows('Plan'))).toBe('Budget')
    await settle()
    expect(texts()).toEqual({ Budget: ['old numbers'], 'Budget 2': ['their plan'] })
    untouched()

    $botMeta.set({ ...$botMeta.get(), 'work::support': named })
    expect(await renameGroupChat('Budget', 'Budget 2', rows('Budget'))).toBeNull()
    await disbandGroupChat('Budget', rows('Budget'))
    await settle()
    expect(texts()).toEqual({ 'Budget 2': ['their plan'] })
    expect([Object.keys(onWork().rooms), $botMeta.get()['work::support'].groups]).toEqual([['id:r2'], ['Budget']])
  })

  it('keeps its place when a certain machine renames ours to its name', async () => {
    setUp([HOME, noId(MINE)], [HOME, THEIRS], { syncRevision: 5 })
    const { Budget } = $groupChats.get()
    $groupChats.set({
      Budget: { ...Budget, log: [said('t1', 'their plan')], roomId: 'r2', syncRevision: 60 },
      Plan: { ...Budget, members: [HOME] }
    })
    const from = (key: string, name: string) => ({
      'hermes-bots-groups': {
        rooms: {
          [`id:${key}`]: {
            log: [],
            members: [{ connectionId: 'home', name: 'finance' }],
            name,
            revision: 60,
            roomId: key
          }
        },
        version: 3
      }
    })
    Object.assign(machines.get('home')!, { meta: from('r1', 'Budget'), revision: 70 })
    Object.assign(machines.get('work')!, { meta: from('r2', 'Old name'), revision: 70 })
    await pullGroupChatServerState('work')
    await pullGroupChatServerState('home')
    expect(
      Object.fromEntries(
        Object.entries($groupChats.get()).map(([name, room]) => [name, [room.roomId, room.sharedName]])
      )
    ).toEqual({ Budget: ['r2', undefined], 'Budget 2': ['r1', 'Budget'] })
    expect(seatsOf('Budget')).toEqual(['finance@home', 'support@work'])
  })

  it.each<[string, Partial<GroupChat>, string]>([
    [
      'is only shown here follows a rename and its members',
      { log: [said('t1', 'their plan')], members: [{ ...noId(MINE), mirrored: true } as GroupMember], roomId: 'r2' },
      'Old name'
    ],
    ['fills an empty place in the list, with its members', { log: [], members: [], roomId: undefined }, 'Budget']
  ])('%s', async (_case, room, before) => {
    setUp([], [HOME, THEIRS])
    $groupChats.set({ [before]: { ...$groupChats.get().Budget, ...room, syncRevision: 5, watermarks: {} } })
    Object.assign(machines.get('work')!, { meta: other(), revision: 40 })
    await pullGroupChatServerState('work')
    expect([texts(), seatsOf('Budget')]).toEqual([{ Budget: ['their plan'] }, ['support@work']])
  })

  it('does not double a member that is known here by another connection, and a failed edit leaves the list as it was', async () => {
    const elsewhere = { ...OFFICE, connectionId: 'old-office' }
    setUp([HOME, elsewhere, MINE], [HOME, OFFICE, THEIRS, LEGAL, row('audit', 'lab', 'i-lab')])
    $groupChats.set({
      ...$groupChats.get(),
      'Budget 2': { ...$groupChats.get().Budget, members: [THEIRS], roomId: 'r2', sharedName: 'Budget' }
    })
    const stored = JSON.stringify($groupChats.get().Budget.members)
    machines.get('office')!.broken = 1
    machines.get('lab')!.broken = 0
    await expect(setGroupChatMembers('Budget', [...rows('Budget'), LEGAL, $lastRoster.get().at(-1)!])).rejects.toThrow()
    expect(JSON.stringify($groupChats.get().Budget.members)).toBe(stored)

    machines.get('office')!.broken = undefined
    await setGroupChatMembers('Budget', [...rows('Budget'), LEGAL])
    expect(seatsOf('Budget')).toEqual(['finance@home', 'support@old-office', 'support@work', 'legal@office'])
    expect(JSON.stringify($groupChats.get().Budget.members!.slice(0, 3))).toBe(stored)
    expect(machines.get('work')!.writes ?? 0).toBe(0)
  })
})

describe('a copy that is withheld from a machine that is not certain', () => {
  const LEGAL_SEAT = row('legal', 'home', 'i-home')
  const user = (id: string, text: string, at: number) => ({
    at,
    from: { kind: 'user' as const, name: 'You' },
    id,
    text,
    thread: 't0'
  })

  /** The older copy on that machine, with a higher revision and a message that exists only there. */
  const older = () => ({
    'hermes-bots-groups': {
      rooms: {
        'id:r1': {
          holdDetection: true,
          image: 'data:image/png;base64,AA',
          log: [user('m0', 'old numbers', 1), user('m9', 'only there', 2)],
          members: [{ connectionId: 'work', name: 'support' }],
          name: 'Budget',
          revision: 30,
          roomId: 'r1'
        }
      },
      version: 3
    }
  })

  const readBack: [string, (name: string) => Promise<unknown>][] = [
    ['at start', () => pullGroupChatServerState('work')],
    [
      'on reconnect',
      async () => {
        scheduleGroupChatServerSync()
        await settle()
      }
    ],
    [
      'after a flush',
      async name => {
        scheduleGroupChatServerSync($groupChats.get(), { changedRooms: [name] })
        await settle()
      }
    ]
  ]

  const edits: [string, string, () => unknown][] = [
    ['a rename', 'Plan', () => renameGroupChat('Budget', 'Plan', groupChatMemberBots('Budget', $lastRoster.get(), {}))],
    [
      'a member change',
      'Budget',
      () => setGroupChatMembers('Budget', [...groupChatMemberBots('Budget', $lastRoster.get(), {}), LEGAL_SEAT])
    ],
    ['a picture', 'Budget', () => setGroupChatImage('Budget', 'data:image/png;base64,BB')],
    ['a setting', 'Budget', () => setGroupChatHoldDetection('Budget', false)],
    [
      'a message',
      'Budget',
      () => updateGroupChat('Budget', room => ({ ...room, log: [...room.log, user('m1', 'new here', 3)] }))
    ]
  ]

  it.each(edits.flatMap(([edit, ...rest]) => readBack.map(([when, read]) => [edit, when, read, ...rest] as const)))(
    'does not undo %s when it is read back %s',
    async (_edit, _when, read, name, change) => {
      setUp([HOME, noId(MINE)], [HOME, THEIRS, LEGAL_SEAT], { syncRevision: 5 })
      const copy = older()
      copy['hermes-bots-groups'].rooms['id:r1'].members = [HOME, noId(MINE)] as never
      Object.assign(machines.get('work')!, { meta: copy, revision: 40 })
      await pullGroupChatServerState('work')
      await change()
      const local = $groupChats.get()[name]
      await read(name)
      const all = $groupChats.get()
      const picture = (room: GroupChat) => [
        room.members!.map(member => `${member.name}@${member.connectionId}`),
        room.holdDetection,
        room.image
      ]
      expect(Object.keys(all)).toEqual([name])
      expect(picture(all[name])).toEqual(picture(local))
      expect(all[name].log.map(entry => entry.text)).toEqual(local.log.map(entry => entry.text))
      expect(local.log.map(entry => entry.text)).toContain('only there')
      // And that machine still gets nothing of it.
      expect([copyOn('work').includes('new here'), copyOn('work').includes('Plan')]).toEqual([false, false])
    }
  )

  it('does not delete the group chat when it is renamed and gets its old name back', async () => {
    setUp([HOME, noId(MINE)], [HOME, THEIRS], { syncRevision: 5 })
    Object.assign(machines.get('work')!, { meta: older(), revision: 40 })
    await pullGroupChatServerState('work')

    for (const [from, to] of [
      ['Budget', 'Plan'],
      ['Plan', 'Budget']
    ]) {
      await renameGroupChat(from, to, groupChatMemberBots(from, $lastRoster.get(), {}))
      await settle()
      expect(Object.keys($groupChats.get())).toEqual([to])
    }

    await pullGroupChatServerState('work')
    expect(sent()).toContain('old numbers')
  })

  it.each([
    ['id:r1', 'r1'],
    ['name:Budget', undefined]
  ])('is still deleted when another Desktop deleted it: %s', async (key, roomId) => {
    setUp([HOME, noId(MINE)], [HOME, THEIRS], { roomId, syncRevision: 5 })
    machines.get('work')!.meta = { 'hermes-bots-groups': { deleted: { [key]: 30 }, rooms: {}, version: 3 } }
    await pullGroupChatServerState('work')
    expect($groupChats.get()).toEqual({})
  })

  it('follows the normal rule again once the member is certain', async () => {
    setUp([HOME, MINE], [HOME, MINE], { syncRevision: 5 })
    machines.get('work')!.meta = older()
    await pullGroupChatServerState('work')
    expect($groupChats.get().Budget.members!.map(member => member.name)).toEqual(['support'])
  })
})

/** What the group chat keeps for one member, and how often an edit wrote to its machine. */
const stateFor = (connectionId: string, name: string) => {
  const room = $groupChats.get().Budget
  const mine = (map: object | undefined) =>
    Object.entries(map ?? {}).filter(([key]) => key.endsWith(`${connectionId}::${name}`))

  return JSON.stringify([
    room.members!.find(member => member.connectionId === connectionId && member.name === name),
    ...[room.sessions, room.sessionOwners, room.holds, room.heldMessages, room.watermarks].map(mine),
    machines.get(connectionId)?.writes ?? 0
  ])
}

const LEGAL = row('legal', 'office', 'i-office')
const named = { groups: ['Budget'] }
const uncertain = () =>
  groupChatMemberBots('Budget', $lastRoster.get(), $botMeta.get())
    .filter(bot => bot.unproven)
    .map(bot => bot.name)

describe('a member the person did not touch', () => {
  const kept = {
    holds: { 'work::support': { at: 1 } },
    sessions: { 'thread:t0::work::support': 'sid' },
    watermarks: { 't0::home::finance': 1, 't0::work::support': 1 }
  }

  it('stays as it was when Manage members adds an unrelated agent, and leaves when it is unticked', async () => {
    setUp([HOME, MINE], [HOME, THEIRS, LEGAL], kept)
    const before = stateFor('work', 'support')
    await send('private numbers')
    await press('Choose machine')
    const box = (name: RegExp) => within(screen.getByTestId('group-member-picker')).getByRole('checkbox', { name })
    fireEvent.click(box(/legal/i))
    expect(box(/support/i).getAttribute('aria-checked')).toBe('mixed')
    await press('Save members')
    await waitFor(() =>
      expect(seats()).toEqual(['finance@home i-home', 'support@work i-mine', 'legal@office i-office'])
    )
    expect([stateFor('work', 'support'), uncertain()]).toEqual([before, ['support']])

    fireEvent.click(screen.getByRole('button', { name: 'Manage members' }))
    await screen.findByTestId('group-member-picker')
    fireEvent.click(box(/support/i))
    fireEvent.click(box(/support/i))
    await press('Save members')
    await waitFor(() => expect(seats()).toEqual(['finance@home i-home', 'legal@office i-office']))
    expect($groupChats.get().Budget.sessions).toEqual({})
  })

  it.each<[string, () => Promise<unknown>]>([
    ['Manage groups adds another agent', () => setGroupMembership(LEGAL, 'Budget', true)],
    [
      'the others are sent a message',
      async () => {
        await send('private numbers')
        await press('Send without Support')
        await settle()
      }
    ],
    [
      'a failed edit is repaired',
      async () => {
        $lastRoster.set([...$lastRoster.get(), row('audit', 'lab', 'i-lab')])
        machines.get('office')!.broken = 1
        machines.set('lab', { broken: 0, installId: 'i-lab', meta: {}, revision: 0 })
        const members = groupChatMemberBots('Budget', $lastRoster.get(), $botMeta.get())
        await expect(setGroupChatMembers('Budget', [...members, LEGAL, $lastRoster.get().at(-1)!])).rejects.toThrow()
        expect(seats()).toContain('legal@office i-office')
      }
    ]
  ])('stays a member that is not certain, known only from its agent, when %s', async (_case, edit) => {
    setUp([], [HOME, THEIRS, LEGAL], {}, { 'home::finance': named, 'work::support': named })
    expect(uncertain()).toEqual(['support'])
    await edit()
    expect([uncertain(), machines.get('work')!.writes ?? 0, got().includes('work/support')]).toEqual([
      ['support'],
      0,
      false
    ])
  })

  it("does not write to an agent of somebody else's group chat of that name", async () => {
    setUp([HOME, OFFICE], [HOME, THEIRS, OFFICE, LEGAL], {}, { 'work::support': named })
    await setGroupChatMembers('Budget', [HOME, OFFICE, LEGAL])
    expect([seats().length, machines.get('work')!.writes ?? 0]).toEqual([3, 0])
  })

  it('stays when an agent of another name, or one of two of its name, is added, and moves when it is the only one', async () => {
    const lab = row('support', 'lab', 'i-lab')
    const spare = row('support', 'spare', 'i-spare')

    for (const [others, expected] of [
      [[{ ...lab, installId: 'i-other' }], ['mixed', 'mixed']],
      [[], ['false']]
    ] as const) {
      cleanup()
      setUp([HOME, MINE, ...(others.length ? [lab] : [])], [HOME, THEIRS, ...others, spare])
      await send('private numbers')
      await press('Choose machine')
      const boxes = () => within(screen.getByTestId('group-member-picker'))
      fireEvent.click(boxes().getByRole('checkbox', { name: /spare/ }))
      expect(
        boxes()
          .getAllByRole('checkbox', { name: /work|lab/ })
          .map(item => item.getAttribute('aria-checked'))
      ).toEqual(expected)
    }
  })

  it('is byte-identical after any edit of the others', async () => {
    const all: [RosterRow, RosterRow][] = [
      [HOME, HOME],
      [row('support', 'home', 'i-home'), row('support', 'home', 'i-home')],
      [MINE, THEIRS],
      [noId(row('audit', 'work')), row('audit', 'work', 'i-theirs')],
      [
        { ...row('tax', 'lab', 'i-lab'), mirrored: true } as RosterRow,
        row('tax', 'lab', 'i-lab', { sourceReachable: false })
      ]
    ]

    const id = (bot: RosterRow) => `${bot.connectionId}::${bot.name}`
    const each = (value: (bot: RosterRow) => unknown, prefix = '') =>
      Object.fromEntries(all.filter(([bot]) => bot.name !== 'audit').map(([bot]) => [prefix + id(bot), value(bot)]))
    const picks = all.map((_, at) => at)
    let edits = 0

    for (const door of ['members', 'groups']) {
      for (const add of [false, true]) {
        for (const at of [-1, ...picks]) {
          for (const kind of ['remove', 'confirm']) {
            const bot = all[at]?.[1]
            const offline = bot?.sourceReachable === false

            if ((!add && at < 0) || offline || (door === 'groups' && add && at >= 0)) {
              continue
            }
            setUp(
              all.map(([seat]) => seat),
              [...all.map(([, live]) => live), LEGAL],
              {
                heldMessages: each(() => ['m0']) as GroupChat['heldMessages'],
                holds: each(() => ({ at: 1 })) as GroupChat['holds'],
                sessions: each(() => 'sid', 'thread:t0::') as GroupChat['sessions'],
                sessionOwners: each(
                  seat => ({ connectionId: seat.connectionId, name: seat.name }),
                  'thread:t0::'
                ) as GroupChat['sessionOwners'],
                watermarks: each(() => 1, 't0::') as GroupChat['watermarks']
              },
              Object.fromEntries(all.map(([seat]) => [id(seat), named]))
            )
            const states = () =>
              all
                .filter((_, other) => other !== at)
                .map(([seat]) => stateFor(seat.connectionId!, seat.name).replace(/\d+\]$/, ''))
            const before = states()
            const members = groupChatMemberBots('Budget', $lastRoster.get(), $botMeta.get())
            const rest = members.flatMap(member =>
              !bot || id(member) !== id(bot) ? [member] : kind === 'confirm' ? [bot] : []
            )

            if (door === 'members') {
              await setGroupChatMembers('Budget', [...rest, ...(add ? [LEGAL] : [])])
            } else {
              await setGroupMembership(add ? LEGAL : bot, 'Budget', add || kind === 'confirm')
            }

            const touched = new Set([bot?.connectionId, add ? 'office' : undefined])
            expect(states(), `${door} ${add} ${at} ${kind}`).toEqual(before)
            expect(
              [...machines].filter(([connection, machine]) => machine.writes && !touched.has(connection)),
              `${door} ${add} ${at} ${kind}`
            ).toEqual([])
            edits += 1
          }
        }
      }
    }

    expect(edits).toBe(28)
  })
})

describe('a machine that was removed and added again, so its connection has a new id', () => {
  const OLD = row('support', 'old', 'i-mine')
  const AGAIN = row('support', 'again', 'i-mine')
  const asks = () => Boolean(screen.queryByRole('dialog', { name: /Which machine/ }))
  const spoken = { watermarks: { 't0::home::finance': 1, 't0::old::support': 1 } }

  it.each<[string, RosterRow[], RosterRow[], [boolean, string[]]]>([
    [
      'the member has a machine id: found there, no question',
      [HOME, OLD],
      [HOME, AGAIN],
      [false, ['again/support', 'home/finance']]
    ],
    ['the member has no machine id: asked', [HOME, noId(OLD)], [HOME, AGAIN], [true, []]],
    [
      'another Desktop added the member, its connection is unknown here: asked',
      [HOME, { ...noId(OLD), connectionId: 'their-name', mirrored: true } as RosterRow],
      [HOME, AGAIN],
      [true, []]
    ],
    ['the agent names the group chat but is no stored member: asked', [HOME, LEGAL], [HOME, LEGAL, AGAIN], [true, []]],
    [
      'the machine is gone and nobody else names the group chat: not asked',
      [HOME, noId(OLD)],
      [HOME],
      [false, ['home/finance', 'old/support']]
    ],
    [
      'another agent of that machine is there instead: not taken for it',
      [HOME, row('default', 'old', 'i-mine', { targetProfile: 'budget' })],
      [HOME, row('default', 'again', 'i-mine', { targetProfile: 'sales' })],
      [true, []]
    ]
  ])('%s', async (_case, members, roster, expected) => {
    const away = roster.find(bot => bot.connectionId === 'again')
    setUp(members, roster, spoken, { 'home::finance': named, ...(away ? { [`again::${away.name}`]: named } : {}) })
    await send('private numbers')
    await settle()
    expect([asks(), got()]).toEqual(expected)
    expect(copyOn('again').includes('private')).toBe(expected[1].includes('again/support'))
  })

  it.each([
    ['no machine id', [HOME, noId(OLD)], 2],
    ['no stored member', [HOME, LEGAL], 3]
  ] as const)('one tick in Manage members repairs it: %s', async (_case, members, count) => {
    setUp([...members], [HOME, LEGAL, AGAIN], spoken, { 'again::support': named })
    await send('private numbers')
    await press('Choose machine')
    const box = within(screen.getByTestId('group-member-picker')).getByRole('checkbox', { name: /support/i })
    expect(box.getAttribute('aria-checked')).toBe('mixed')
    fireEvent.click(box)
    await press('Save members')
    await waitFor(() => expect(seats()).toContain('support@again i-mine'))
    expect([seats().length, got()]).toEqual([count, []])
    await send('private numbers')
    await settle()
    expect([asks(), got()]).toEqual([
      false,
      ['again/support', 'home/finance', ...(count === 3 ? ['office/legal'] : [])]
    ])
  })

  it('leaves the stored member as it is while it is not confirmed', async () => {
    setUp([HOME, noId(OLD)], [HOME, AGAIN, LEGAL], spoken, { 'again::support': named })
    const before = stateFor('old', 'support')
    await setGroupChatMembers('Budget', [...groupChatMemberBots('Budget', $lastRoster.get(), $botMeta.get()), LEGAL])
    expect([stateFor('old', 'support'), seats().length, uncertain()]).toEqual([before, 3, ['support']])
  })
})

describe('a member removed while its machine is not certain', () => {
  const HERE = row('support', 'local', 'i-new')
  const list = () => groupChatMemberBots('Budget', $lastRoster.get(), $botMeta.get())

  it('stays removed although its agent still names the group chat, until it is added again', async () => {
    setUp([HOME, OFFICE, { ...HERE, installId: 'i-before' }], [HOME, OFFICE, HERE], {}, { 'local::support': named })
    expect(uncertain()).toEqual(['support'])
    await setGroupChatMembers('Budget', [HOME, OFFICE])
    expect([list().map(bot => bot.connectionId), machines.get('local')!.writes ?? 0]).toEqual([['home', 'office'], 0])

    await setGroupChatMembers('Budget', [HOME, OFFICE, HERE])
    expect([
      list()
        .map(bot => bot.connectionId)
        .sort(),
      uncertain()
    ]).toEqual([['home', 'local', 'office'], []])
  })
})

describe('two saves in a row', () => {
  const members = () => groupChatMemberBots('Budget', $lastRoster.get(), $botMeta.get())
  const save = (rows: RosterRow[]) => setGroupChatMembers('Budget', rows)

  it.each<[string, RosterRow, string[]]>([
    ['certain', MINE, []],
    ['not certain and left alone the second time', THEIRS, ['support']]
  ])('end with the later choice for a member that is %s', async (_case, live, unsure) => {
    setUp(
      [HOME, MINE, LEGAL],
      [HOME, live, LEGAL],
      {},
      Object.fromEntries(['home::finance', 'work::support', 'office::legal'].map(key => [key, named]))
    )
    const all = members()
    await Promise.all([save(all.filter(bot => bot.name !== 'support')), save(all)])
    expect([seats().sort(), uncertain()]).toEqual([
      ['finance@home i-home', 'legal@office i-office', 'support@work i-mine'],
      unsure
    ])
    await Promise.all([save(all), save(all.filter(bot => bot.name !== 'support'))])
    expect(seats().sort()).toEqual(['finance@home i-home', 'legal@office i-office'])
  })

  it('do not confirm a machine that took the place of the one shown', async () => {
    setUp([HOME, MINE], [HOME, MINE, LEGAL], { sessions: { 'thread:t0::work::support': 'sid' } })
    const all = members()
    const before = stateFor('work', 'support')
    const saves = [save([...all, LEGAL]), save(all)]
    $lastRoster.set([HOME, THEIRS, LEGAL])
    await Promise.all(saves)
    expect([stateFor('work', 'support'), uncertain()]).toEqual([before, ['support']])
  })
})

describe('proof belongs to this very agent', () => {
  const billing = { connectionId: 'work', connectionLabel: 'Work', name: 'billing' } as GroupMember
  const support = { ...billing, name: 'support' }
  const machine = { connectionId: 'work', installId: 'i-work' }

  it('never to another agent there, in turns, sessions or replies', () => {
    const talked = {
      members: [support, billing],
      sessions: { 'thread:t0::work::support': 'sid' },
      watermarks: { 't0::work::support': 1 }
    }
    expect([support, billing].map(member => memberProvenAt(member, machine, talked))).toEqual([true, false])

    const reply = {
      at: 1,
      from: { gateway: 'i-work', kind: 'member' as const, name: 'support', source: 'Work' },
      text: 'ok'
    }
    const twin = { ...support, connectionId: 'work-2' }
    expect(memberProvenAt(support, machine, { log: [reply], members: [support] })).toBe(true)
    expect(
      memberProvenAt(support, machine, {
        log: [reply],
        members: [support, twin],
        watermarks: { 't0::work-2::support': 1 }
      })
    ).toBe(false)
  })

  it('is not handed to another agent that a newer copy puts in its place', () => {
    const own = { ...billing, installId: 'i-work', name: 'default', placed: true, targetProfile: 'budget' }
    expect(ownProof(own, { connectionId: 'work', name: 'default' })).toEqual({
      installId: 'i-work',
      placed: true,
      targetProfile: 'budget'
    })
    expect(ownProof(own, { connectionId: 'work', name: 'default', targetProfile: 'sales' })).toEqual({})
  })

  it('is not given to the others by an edit in Manage groups', async () => {
    setUp([HOME, { ...OFFICE, mirrored: true } as RosterRow], [HOME, OFFICE, LEGAL])
    await setGroupMembership(LEGAL, 'Budget', true)
    expect($groupChats.get().Budget.members!.map(member => Boolean(member.placed))).toEqual([false, false, true])
  })
})

describe('a reply in a thread', () => {
  const asked = (name: string) => ({
    log: [
      {
        at: 1,
        from: { kind: 'member' as const, name: 'finance', source: 'home' },
        id: 'm1',
        text: `Please check, @${name}`,
        thread: 't0'
      }
    ]
  })

  const replyInThread = async (text: string) => {
    render(<Room />)
    // The reply box stays open between visits.
    await waitFor(() =>
      expect(
        screen.queryAllByLabelText('Reply in thread').length + screen.queryAllByText('Reply in thread').length
      ).toBeGreaterThan(0)
    )
    screen.queryAllByText('Reply in thread').forEach(link => fireEvent.click(link))
    const box = await screen.findByRole<HTMLTextAreaElement>('textbox', { name: 'Reply in thread' })
    fireEvent.change(box, { target: { value: text } })
    fireEvent.submit(box.closest('form')!)
    await settle()

    return Boolean(screen.queryByRole('dialog', { name: /Which machine/ }))
  }

  it('asks when an agent that is not certain was asked there and comes next; without it the others get the reply', async () => {
    setUp([HOME, MINE], [HOME, THEIRS], asked('support'))
    expect([await replyInThread('@finance more'), sent().length, got()]).toEqual([true, 1, []])
    await press('Send without Support')
    await settle()
    expect([sent().length, got()]).toEqual([2, ['home/finance']])
  })

  const PINNED = row('default', 'work', 'i-mine', { targetProfile: 'budget' })
  const answered = {
    log: [
      {
        at: 2,
        from: { gateway: 'i-mine', kind: 'member' as const, name: 'support', source: 'work' },
        id: 'm1',
        text: 'ok',
        thread: 't0'
      }
    ]
  }

  it.each<[string, RosterRow, RosterRow, boolean, Partial<GroupChat>?]>([
    ['another machine starts clean', MINE, THEIRS, true],
    [
      'another agent of the same machine starts clean',
      PINNED,
      row('default', 'work', 'i-mine', { targetProfile: 'sales' }),
      true
    ],
    ['another machine than the last reply came from starts clean', noId(MINE), THEIRS, true, answered],
    ['the same machine goes on', MINE, MINE, false],
    ['the same machine that does not give its id goes on', MINE, noId(MINE), false],
    ['a machine without a saved id, with a session there, goes on', noId(MINE), MINE, false]
  ])('after it was ticked in Manage members, %s', async (_case, member, live, clean, room) => {
    const key = `work::${member.name}`
    setUp([HOME, member], [HOME, live], {
      holds: { [key]: { at: 1 } },
      log: [
        { at: 1, from: { kind: 'user', name: 'You' }, id: 'm0', text: 'old numbers', thread: 't0' },
        ...(room?.log ?? [])
      ],
      sessionOwners: {},
      sessions: { [`thread:t0::${key}`]: 'sid' },
      watermarks: { 't0::home::finance': 1, [`t0::${key}`]: 1 }
    })
    await setGroupChatMembers('Budget', [HOME, live])
    const { holds, sessions, watermarks } = $groupChats.get().Budget
    expect([holds, sessions, watermarks]).toEqual(
      clean
        ? [{}, {}, { 't0::home::finance': 1 }]
        : [{ [key]: { at: 1 } }, { [`thread:t0::${key}`]: 'sid' }, { 't0::home::finance': 1, [`t0::${key}`]: 1 }]
    )

    // What the agent there is told: a new one gets the thread from its start.
    updateGroupChat('Budget', now => ({ ...now, holds: {} }))
    machines.get('work')!.installId = live.installId ?? member.installId
    await replyInThread('more')
    expect([/old numbers/.test(prompts.get('work') ?? ''), /more/.test(prompts.get('work') ?? '')]).toEqual([
      clean,
      true
    ])
  })

  it.each([
    ['nobody was asked there', asked('nobody'), THEIRS],
    ['that agent was told to stop', { ...asked('support'), holds: { 'work::support': { at: 1 } } }, THEIRS],
    ['that agent is certain', asked('support'), MINE]
  ])('does not ask when %s', async (_case, room, live) => {
    setUp([HOME, MINE], [HOME, live], room as Partial<GroupChat>)
    expect([await replyInThread('@finance more'), sent().length]).toEqual([false, 2])
  })
})

describe('a message sent without a member', () => {
  it('never reaches it, also when it becomes certain while the others answer', async () => {
    setUp([HOME, noId(MINE)], [HOME, MINE])
    onTurn.current = () =>
      updateGroupChat('Budget', room => ({
        ...room,
        sessions: { ...room.sessions, 'thread:t0::work::support': 'sid' }
      }))
    await send('private numbers')
    await press('Send without Support')
    await settle()
    expect([got(), uncertain()]).toEqual([['home/finance'], []])
  })
})

it.each([
  ['refuses to answer', true],
  ['answers without its id', false]
])('gives no turn and no copy to a machine that %s, and says so in Activity', async (_case, refuses) => {
  setUp([HOME, MINE], [HOME, noId(MINE)])
  const work = machines.get('work')!

  if (refuses) {
    Object.defineProperty(work, 'installId', {
      get() {
        throw new Error('refused')
      }
    })
  }
  await send('private numbers')
  await settle()
  expect([got(), holders()]).toEqual([['home/finance'], ['home']])
  expect(currentGroupActivity('Budget')).toContainEqual(
    expect.objectContaining({ kind: 'failed', member: 'work::support', reason: 'member_unavailable' })
  )
})

describe('the review cases', () => {
  it('does not seat the agent a member was replaced from because its metadata still names the group chat', async () => {
    setUp([HOME, MINE], [HOME, THEIRS, OFFICE], {}, { 'work::support': { groups: ['Budget'] } })
    await setGroupChatMembers('Budget', [HOME, OFFICE])
    await send('private numbers')
    await settle()
    expect([got(), holders()]).toEqual([
      ['home/finance', 'office/support'],
      ['home', 'office']
    ])
  })

  it.each([
    ['private numbers', ['home/finance']],
    ['@support-work private numbers', []]
  ])('stores nothing where the person sent without, and keeps the mention: %s', async (text, expected) => {
    setUp([HOME, noId(MINE)], [HOME, { ...THEIRS, handle: 'support-work' }, OFFICE])
    const box = await send(text)
    await question()
    expect(box.value).toBe(text)
    await press('Send without Support')
    await settle()
    expect([sent().at(-1), got(), holders()]).toEqual([text, expected, ['home']])
  })

  it('does not take another agent of the same machine for the member', async () => {
    const pinned = (targetProfile: string, connectionId: string) =>
      row('default', connectionId, 'i-host', { connectionKind: 'ssh', targetProfile })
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
    fireEvent.click(
      within(await screen.findByTestId('group-member-picker')).getByRole('checkbox', { name: /support.*home/i })
    )
    await press('Save members')
    await waitFor(() => expect(seats()).toEqual(['finance@home i-home', 'support@home i-home']))
    expect(
      groupDrivenByDesktop($groupChats.get().Budget, groupChatMemberBots('Budget', $lastRoster.get(), {}), 'home')
    ).toBe(true)
  })
})
