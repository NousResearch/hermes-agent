import { beforeEach, describe, expect, it, vi } from 'vitest'

import { createGroupGateway, drain, scriptedStorage } from './group-test-utils'
import type { BotMeta, GroupChat, RosterRow } from './types'

const { host } = vi.hoisted(() => ({ host: {} as Record<string, unknown> }))

vi.mock('@hermes/plugin-sdk', async () => (await import('./group-test-utils')).pluginSdkMock(host))

const line = (text: string, at: number) => ({ at, from: { kind: 'user', name: 'You' }, id: text, text, thread: 't' })
const mine = {
  roomId: 'x',
  members: [{ name: 'finance', connectionId: 'mine' }],
  log: [line('private', 1)],
  sessions: { 'mine::finance': 's' },
  syncRevision: 1,
  watermarks: { 't::mine::finance': 1 }
}
const theirs = {
  name: 'Budget',
  roomId: 'y',
  revision: 8,
  members: [{ name: 'support', connectionId: 'team' }],
  log: [line('theirs', 2)]
}

/** This Desktop drives its own `Budget` (id x, agent on `mine`); the shared machine `team` holds `meta`. */
async function load(
  meta: object = { version: 3, rooms: { 'id:y': theirs } },
  rooms: Record<string, object> = { Budget: mine }
) {
  const gateway = createGroupGateway({})
  Object.assign(host, gateway.host)
  const machines: Record<string, any> = {
    mine: { agent: 'finance', meta: {}, revision: 0 },
    team: { agent: 'support', meta, revision: 9 }
  }
  host.state = { ...(host.state as object), connectionId: { get: () => 'mine', listen: () => () => undefined } }
  host.profileRoutes = async () => Object.keys(machines).map(connectionId => ({ connectionId, profile: 'default' }))
  host.requestProfile = async ({ connectionId }: { connectionId: string }, method: string, params: any) => {
    const machine = machines[connectionId]
    const key = 'hermes-bots-groups'

    if (method === 'profiles.configure' && params.ui_meta?.[key]) {
      Object.assign(machine, { meta: structuredClone(params.ui_meta[key]), revision: machine.revision + 1 })
    }

    return method === 'profiles.configure'
      ? { applied: { ui_meta: true, ui_meta_revisions: { [key]: machine.revision } } }
      : {
          profiles: [
            { name: 'default', ui_meta: { [key]: machine.meta }, ui_meta_revisions: { [key]: machine.revision } },
            { name: machine.agent }
          ]
        }
  }
  vi.stubGlobal('setTimeout', (callback: () => void) => {
    setImmediate(callback)

    return 1
  })
  const [chat, view, membership, shared, data] = await Promise.all([
    import('./group-chat'),
    import('./group-chat-view'),
    import('./group-membership'),
    import('./shared'),
    import('./data')
  ])
  shared.setPluginCtx(scriptedStorage(gateway.storage))
  chat.$groupChats.set(rooms as unknown as Record<string, GroupChat>)

  const sync = async () => {
    for (let i = 0; i < 3; i++) {
      chat.scheduleGroupChatServerSync(chat.$groupChats.get(), { allowEmpty: true })
      await drain(() => true, 40)
    }
  }

  const texts = (all: Record<string, any>) =>
    Object.fromEntries(
      Object.entries(all).map(([name, room]) => [name, room.log.map((entry: { text: string }) => entry.text)])
    )

  return {
    chat,
    data,
    membership,
    sync,
    view,
    here: () => texts(chat.durableGroupChatRooms()),
    on: (machine: string) => machines[machine].meta,
    there: (machine: string) => texts(machines[machine].meta.rooms)
  }
}

beforeEach(() => {
  vi.resetModules()
  vi.unstubAllGlobals()
})

describe('two group chats of one name with different ids', () => {
  it('stay two, here and on every machine, and keep their own name there', async () => {
    const room = await load()
    await room.sync()
    room.chat.updateGroupChat('Budget', current => ({ ...current, log: [...current.log, line('more', 5)] as never }))
    await room.sync()

    expect(room.here()).toEqual({ Budget: ['private', 'more'], 'Budget 2': ['theirs'] })
    expect(room.chat.$groupChats.get().Budget.members?.map(member => member.name)).toEqual(['finance'])
    expect(room.there('team')).toEqual({ 'id:y': ['theirs'] })
    expect(room.there('mine')).toEqual({ 'id:x': ['private', 'more'] })

    room.chat.updateGroupChat('Budget 2', current => ({
      ...current,
      log: [...current.log, line('answer', 6)] as never,
      watermarks: { 't::team::support': 2 }
    }))
    await room.sync()
    expect(room.there('team')).toEqual({ 'id:y': ['theirs', 'answer'] })
    expect(room.on('team').rooms['id:y'].name).toBe('Budget')
  })

  it('are deleted and renamed one at a time', async () => {
    const room = await load()
    await room.sync()
    await room.view.renameGroupChat('Budget', 'Plans', [])
    await room.sync()
    expect(room.here()).toEqual({ Plans: ['private'], 'Budget 2': ['theirs'] })
    expect(room.there('team')).toEqual({ 'id:y': ['theirs'] })

    await room.view.disbandGroupChat('Plans', [])
    await room.sync()
    expect(room.here()).toEqual({ 'Budget 2': ['theirs'] })
    expect(room.there('mine')).toEqual({})
    expect(room.on('team').deleted?.['name:Budget']).toBeUndefined()

    await room.view.disbandGroupChat('Budget 2', [])
    await room.sync()
    expect(room.here()).toEqual({})
    expect(room.there('team')).toEqual({})
  })

  it('stay two when one is renamed elsewhere to the name of the other, or the name was deleted there', async () => {
    const room = await load(
      { version: 3, rooms: { 'id:y': theirs }, deleted: { 'name:Budget': 5 } },
      {
        Budget: mine,
        Other: { ...theirs, members: [{ name: 'support', connectionId: 'team', mirrored: true }], syncRevision: 1 }
      }
    )
    await room.sync()
    expect(room.here()).toEqual({ Budget: ['private'], 'Budget 2': ['theirs'] })
  })

  it('do not seat each other’s bots by the name in groups[]', async () => {
    const room = await load()
    await room.sync()
    const bot = (name: string, connectionId: string) =>
      ({ name, connectionId, installId: `i-${connectionId}` }) as RosterRow
    const roster = [bot('finance', 'mine'), bot('support', 'team')]
    const meta = Object.fromEntries(
      roster.map(row => [`${row.connectionId}::${row.name}`, { groups: ['Budget'] }])
    ) as Record<string, BotMeta>
    room.data.$botMeta.set(meta)
    const seats = (name: string) => room.membership.groupChatMemberBots(name, roster, meta).map(row => row.name)

    expect(seats('Budget')).toEqual(['finance'])
    expect(seats('Budget 2')).toContain('support')
    expect(seats('Budget 2')).not.toContain('finance')
    expect(room.membership.groupChatNames(meta, room.chat.$groupChats.get()).sort()).toEqual(['Budget', 'Budget 2'])

    const plan = room.membership.groupDisbandMetadataPlan(
      'Budget',
      [roster[0]],
      room.chat.$groupChats.get().Budget,
      roster,
      meta
    )
    expect([...plan.owners.values()].map(owner => owner.name)).not.toContain('support')
    expect(
      roster.map(row => room.membership.groupMembershipPatch({ groups: ['Budget'] }, 'Budget', false, row).groups)
    ).toEqual([[], ['Budget']])
  })
})

it('one group chat on two Desktops stays one through a rename', async () => {
  const room = await load(
    { version: 3, rooms: { 'id:y': { ...theirs, name: 'Plans' } } },
    { Budget: { ...theirs, members: [{ name: 'support', connectionId: 'team', mirrored: true }], syncRevision: 1 } }
  )
  await room.sync()
  expect(room.here()).toEqual({ Plans: ['theirs'] })
})

describe('a group chat without an id', () => {
  const noId = { ...mine, roomId: undefined }

  it.each([
    ['here', { Budget: noId }, { 'id:y': theirs }],
    ['on the machine', { Budget: mine }, { 'name:Budget': { ...theirs, roomId: undefined } }]
  ])(
    'stays apart from one with an id of the same name, also when that one is deleted (%s)',
    async (_, rooms, there) => {
      const room = await load({ version: 3, rooms: there }, rooms)
      await room.sync()
      expect(room.here()).toEqual({ Budget: ['private'], 'Budget 2': ['theirs'] })
      expect(room.there('team')).toEqual({ [Object.keys(there)[0]]: ['theirs'] })

      const [withId, without] = room.chat.$groupChats.get().Budget.roomId
        ? ['Budget', 'Budget 2']
        : ['Budget 2', 'Budget']
      const kept = room.here()[without]
      await room.view.disbandGroupChat(withId, [])
      await room.sync()
      expect(room.here()).toEqual({ [without]: kept })
      expect([room.there('mine'), room.there('team')]).toContainEqual({ 'name:Budget': kept })
    }
  )

  it('is the one with an id when they share a message', async () => {
    const room = await load(
      { version: 3, rooms: { 'id:y': { ...theirs, log: [line('private', 1), line('theirs', 2)] } } },
      { Budget: noId }
    )
    await room.sync()
    expect(room.here()).toEqual({ Budget: ['private', 'theirs'] })
  })
})

describe('who is seated by the name in groups[]', () => {
  const row = (name: string, connectionId: string, installId?: string) =>
    ({
      name,
      connectionId,
      sourceScoped: true,
      remoteSource: connectionId !== 'mine',
      ...(installId ? { installId } : {})
    }) as RosterRow

  const elsewhere = (name: string, more = {}) => ({
    name,
    connectionId: 'mine',
    remoteSource: true,
    mirrored: true,
    ...more
  })

  async function seats(rooms: Record<string, object>, roster: RosterRow[]) {
    const room = await load(undefined, rooms)
    const { resolveBotConnectionRoute } = await import('./routing')
    const meta = Object.fromEntries(roster.map(bot => [room.data.botMetaKey(bot), { groups: ['Budget'] }])) as Record<
      string,
      BotMeta
    >

    // Where a message to the room would go; a seat without a route is listed as `name@`.
    room.data.$botMeta.set(meta)
    const rows = (group: string) => room.membership.groupChatMemberBots(group, roster, meta)

    return Object.assign(
      (group: string) =>
        rows(group).map(bot => `${bot.name}@${resolveBotConnectionRoute(bot).route?.connectionId || ''}`),
      {
        asked: (group: string) =>
          rows(group)
            .filter(bot => bot.unproven)
            .map(bot => bot.name)
            .sort()
      }
    )
  }

  const team = [row('default', 'team'), row('helper', 'team')]
  const other = { ...mine, roomId: 'y', sharedName: 'Budget' }

  it.each([
    [
      'another Desktop seated without an install id',
      [elsewhere('default', { connectionId: 'srv' }), elsewhere('helper', { connectionId: 'srv' })]
    ],
    [
      'whose machine was removed and added again',
      [
        { name: 'default', connectionId: 'old' },
        { name: 'helper', connectionId: 'old' }
      ]
    ],
    ['missing from the stored list', [{ name: 'helper', connectionId: 'team' }]]
  ])('without a namesake every named bot is, also one %s', async (_, members) => {
    const at = await seats({ Budget: { ...mine, members }, Plans: { ...other, sharedName: undefined } }, team)
    expect(at('Budget')).toEqual(expect.arrayContaining(['default@team', 'helper@team']))
    // No machine id and no talk with them yet: their names are no proof, so a message asks about them first.
    expect(at.asked('Budget')).toEqual(['default', 'helper'])
  })

  it('with a namesake the stored list decides, and a stored bot is found as without one', async () => {
    const at = await seats(
      {
        Budget: { ...mine, members: [{ name: 'helper', connectionId: 'team' }] },
        'Budget 2': { ...other, members: [elsewhere('default', { connectionId: 'team' })] }
      },
      team
    )
    expect(at('Budget')).toEqual(['helper@team'])
    expect(at('Budget 2')).toEqual(['default@team'])
  })

  it.each([
    ['removed', { ...mine, members: [] }],
    ['never stored, and nothing was written', { ...mine, members: [], log: [], sessions: {}, watermarks: {} }]
  ])('a room whose last bot was %s does not seat its namesake’s', async (_, room) => {
    const at = await seats(
      { Budget: room, 'Budget 2': { ...other, members: [{ name: 'support', connectionId: 'team' }] } },
      [row('support', 'team')]
    )
    expect(at('Budget')).toEqual([])
    expect(at('Budget 2')).toEqual(['support@team'])
  })

  it('with a namesake a bot another Desktop knows by another connection name is one member, asked once in its session', async () => {
    const roster = [row('support', 'team', 'i-team'), row('finance', 'mine', 'i-mine')]
    const room = await load(undefined, {
      Budget: { ...mine, members: [{ name: 'finance', connectionId: 'mine' }] },
      'Budget 2': {
        ...other,
        members: [elsewhere('support', { connectionId: 'their-name', installId: 'i-team' })],
        sessions: {},
        watermarks: {}
      }
    })

    room.data.$lastRoster.set(roster)
    const meta = Object.fromEntries(roster.map(bot => [room.data.botMetaKey(bot), { groups: ['Budget'] }])) as Record<
      string,
      BotMeta
    >
    room.data.$botMeta.set(meta)
    const { parseGroupChatMentions, sendToGroupChat } = await import('./group-rounds')
    const members = room.membership.groupChatMemberBots('Budget 2', roster, meta)
    expect(members.map(room.data.botRosterKey)).toEqual(['team::support'])
    expect(parseGroupChatMentions('@support hello', members)).toMatchObject({ mentioned: new Set(['team::support']) })

    const scripted = createGroupGateway({ turn: () => 'the answer' })
    const asked: string[] = []

    host.requestProfile = async (route: any, method: string, params: any) => {
      if (method === 'session.create') {
        asked.push(`${route.connectionId}/${params.profile}`)
      }

      return (scripted.host.request as any)(method, params)
    }

    sendToGroupChat('Budget 2', members, '@support hello')
    await drain(() => Boolean(room.chat.$groupChats.get()['Budget 2'].running))
    expect(asked).toEqual(['team/support'])
    expect(room.here()['Budget 2']).toEqual(['private', '@support hello', 'the answer'])
    expect(
      Object.keys(room.chat.$groupChats.get()['Budget 2'].sessions || {}).every(key => key.endsWith('team::support'))
    ).toBe(true)
  })
})

it('an unsent draft follows a renamed "Budget 2" without an id', async () => {
  const second = { ...mine, roomId: undefined, sharedName: 'Budget' }
  const room = await load(undefined, { Budget: mine, 'Budget 2': second })
  const panes = await import('./group-panes')
  const key = (name: string) => panes.groupComposerDraftKey(name, room.chat.$groupChats.get()[name] as never)
  panes.updateGroupComposerDraft(key('Budget 2'), draft => ({ ...draft, revision: 7 }))
  const { revision } = panes.groupComposerDraftSnapshot(key('Budget 2'))
  await room.view.renameGroupChat('Budget 2', 'Plans', [])
  expect(revision).toBeGreaterThan(0)
  expect(panes.groupComposerDraftSnapshot(key('Plans')).revision).toBe(revision)
  // The next test shares this host: its machines must not get this room.
  await room.sync()
})

it('a stored member without any connection stops neither a rename nor a disband', async () => {
  const gone = { name: 'helper', remoteSource: true, sourceMissing: true, sourceScoped: true } as RosterRow
  const support = { name: 'support', connectionId: 'team', remoteSource: true, sourceScoped: true } as RosterRow
  const room = await load({}, { Budget: { ...mine, members: [gone, support] } })
  room.data.$lastRoster.set([support])
  room.data.$botMeta.set({ [room.data.botMetaKey(support)]: { groups: ['Budget'] } })
  expect(await room.view.renameGroupChat('Budget', 'Plans', [gone, support])).toBe('Plans')
  expect(room.data.$botMeta.get()[room.data.botMetaKey(support)].groups).toEqual(['Plans'])
  await room.view.disbandGroupChat('Plans', [gone, support])
  await room.sync()
  expect(room.here()).toEqual({})
  expect(room.data.$botMeta.get()[room.data.botMetaKey(support)].groups).toEqual([])
})

it.each([[true], [false]])(
  'a deleted "Budget 2" without an id is not brought back by a read that began before, and hides no real "Budget 2" (running: %s)',
  async running => {
    const room = await load(
      {},
      { Budget: mine, 'Budget 2': { ...theirs, name: undefined, roomId: undefined, sharedName: 'Budget', running } }
    )
    await room.view.disbandGroupChat('Budget 2', [])
    const old = { ...theirs, roomId: undefined }
    const read = {
      version: 3,
      rooms: { 'name:Budget': old, 'name:Budget 2': { ...old, name: 'Budget 2', log: [line('unrelated', 3)] } }
    }
    room.chat.$groupChats.set(
      room.chat.mergeRemoteGroupChatSnapshotIntoRooms(read as never, room.chat.$groupChats.get(), { readStarted: 0 })
    )
    expect(room.here()).toEqual({ Budget: ['private'], 'Budget 2': ['unrelated'] })
  }
)

it('a running reply follows a renamed "Budget 2" without an id', async () => {
  const room = await load(undefined, {
    Budget: mine,
    'Budget 2': { ...mine, roomId: undefined, sharedName: 'Budget', members: [{ name: 'support' }], sessions: {} }
  })
  let release = () => undefined as void
  const held = new Promise<void>(resolve => {
    release = resolve
  })
  let asked = () => undefined as void
  const submitted = new Promise<void>(resolve => {
    asked = resolve
  })
  const gateway = createGroupGateway({
    turn: async () => {
      asked()
      await held

      return 'the answer'
    }
  })
  Object.assign(host, { request: gateway.host.request })
  const { sendToGroupChat } = await import('./group-rounds')
  sendToGroupChat('Budget 2', [{ name: 'support' }] as RosterRow[], 'hello')
  await submitted
  await room.view.renameGroupChat('Budget 2', 'Plans', [])
  release()
  await drain(() => Boolean(room.chat.$groupChats.get().Plans?.running))

  expect(room.here().Plans).toEqual(['private', 'hello', 'the answer'])
  expect(room.chat.$groupChats.get().Plans.running).toBe(false)
  expect(room.here().Budget).toEqual(['private'])
})

it('an old copy of the oldest layout, kept under the bare name, goes with its room', async () => {
  const room = await load(
    { version: 2, rooms: { Budget: { ...theirs, roomId: undefined } } },
    { Budget: { ...theirs, name: undefined, syncRevision: 9, watermarks: { 't::team::support': 1 } } }
  )
  await room.view.renameGroupChat('Budget', 'Plans', [])
  await room.sync()
  expect(room.there('team')).toEqual({ 'id:y': ['theirs'] })
})

it('two rooms that give up one name each retire only their own old copy', async () => {
  const second = { ...theirs, name: undefined, sharedName: 'Budget', syncRevision: 8 }

  for (const [copy, left] of [
    ['theirs', ['id:y']],
    ['somebody', ['id:y', 'name:Budget']]
  ] as const) {
    vi.resetModules()
    const room = await load(
      { version: 3, rooms: { 'id:y': theirs, 'name:Budget': { ...theirs, roomId: undefined, log: [line(copy, 2)] } } },
      { Budget: mine, 'Budget 2': second }
    )
    // Nothing is sent before both are renamed.
    await Promise.all([
      room.view.renameGroupChat('Budget 2', 'Plans', []),
      room.view.renameGroupChat('Budget', 'Costs', [])
    ])
    await room.sync()
    expect(Object.keys(room.there('team')).sort()).toEqual(left)
    expect(room.here()).toMatchObject({ Costs: ['private'], Plans: ['theirs'] })
  }
})
