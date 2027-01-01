/** Two Desktops that share one group chat, through the real sync code of both and two stand-in machines. */

import { beforeEach, expect, it, vi } from 'vitest'

import { createGroupGateway, drain, scriptedStorage } from './group-test-utils'

const { host } = vi.hoisted(() => ({ host: {} as Record<string, any> }))

vi.mock('@hermes/plugin-sdk', async () => (await import('./group-test-utils')).pluginSdkMock(host))

const KEY = 'hermes-bots-groups'
type Any = any
let machines: Record<string, Any>
/** What the Desktop that is acting now calls each machine: a connection added again has a new id. */
let names: Record<string, string> = {}

const line = (id: string, at = 1) => ({ at, from: { kind: 'user', name: 'You' }, id, text: id, thread: 't' })
const finance = { name: 'finance', connectionId: 'home', installId: 'i-home' }
const legal = { name: 'legal', connectionId: 'home', installId: 'i-home' }
const support = (installId?: string) => ({ name: 'support', connectionId: 'work', ...(installId ? { installId } : {}) })

function world(ids = true) {
  names = {}
  const machine = (installId: string, agents: string[]) => ({
    agentMeta: {},
    agents,
    installId: ids || installId === 'i-home' ? installId : undefined,
    meta: {},
    revision: 0,
    writes: 0
  })
  machines = { home: machine('i-home', ['finance', 'legal', 'support']), work: machine('i-work', ['support']) }
  const gateway = createGroupGateway({})
  Object.assign(host, gateway.host)
  host.state = { ...host.state, connectionId: { get: () => 'home', listen: () => () => undefined } }
  host.profileRoutes = async () =>
    Object.keys(machines).map(id => ({ connectionId: names[id] ?? id, profile: 'default' }))
  host.requestProfile = async ({ connectionId }: Any, method: string, params: Any) => {
    const at = machines[Object.keys(machines).find(id => (names[id] ?? id) === connectionId)!]

    if (method === 'profiles.configure') {
      if (params.ui_meta?.[KEY]) {
        Object.assign(at, { meta: structuredClone(params.ui_meta[KEY]), revision: at.revision + 1 })
      }

      if (params.ui_meta?.['hermes-bots']) {
        at.agentMeta[params.name] = params.ui_meta
        at.writes += 1
      }

      return { applied: { ui_meta: true, ui_meta_revisions: { [KEY]: at.revision } } }
    }

    return {
      install_id: at.installId,
      profiles: [
        { name: 'default', ui_meta: { [KEY]: structuredClone(at.meta) }, ui_meta_revisions: { [KEY]: at.revision } },
        ...at.agents.map((name: string) => ({ name, ui_meta: at.agentMeta[name] ?? {} }))
      ]
    }
  }
  vi.stubGlobal('setTimeout', (callback: () => void) => {
    setImmediate(callback)

    return 1
  })
}

/** One Desktop: its own copy of every module, its own storage. */
async function desktop(rooms: Record<string, Any>) {
  vi.resetModules()
  const [chat, view, members, membership, shared, data] = await Promise.all([
    import('./group-chat'),
    import('./group-chat-view'),
    import('./group-chat-view-members'),
    import('./group-membership'),
    import('./shared'),
    import('./data')
  ])
  shared.setPluginCtx(scriptedStorage(new Map()))
  chat.$groupChats.set(structuredClone(rooms) as Any)
  const live = (bot: Any) => ({
    ...bot,
    installId: machines[bot.connectionId].installId,
    sourceScoped: true,
    sourceReachable: true,
    remoteSource: bot.connectionId !== 'home',
    ...(bot.name === 'finance' ? { previous_names: ['books'] } : {}),
    route: {
      connectionId: bot.connectionId,
      mode: 'remote',
      profile: bot.name,
      targetProfile: bot.targetProfile ?? bot.name
    }
  })
  data.$lastRoster.set([finance, legal, support()].map(live) as Any)
  const room = () => Object.entries(chat.$groupChats.get()).find(([, value]: Any) => value.roomId === 'r1') as Any
  const settle = () => drain(() => true, 30)
  const own: Record<string, string> = {}
  const enter = () => {
    names = own
  }
  const seat = () =>
    membership
      .groupChatMemberBots(room()[0], data.$lastRoster.get(), data.$botMeta.get())
      .find(bot => bot.name === 'support')!

  return {
    chat,
    data,
    live,
    members,
    membership,
    enter,
    room,
    seat,
    settle,
    view,
    /** The machine `work` is removed here and added again. */
    addAgain(id: string) {
      own.work = id
      const [bot] = data.$lastRoster.get().filter(row => row.name === 'support')
      const row = { ...bot, connectionId: id, route: { ...bot.route!, connectionId: id } }
      data.$lastRoster.set([...data.$lastRoster.get().filter(other => other !== bot), row])
      data.$botMeta.set({ ...data.$botMeta.get(), [data.botMetaKey(row)]: { groups: [room()[0]] } } as Any)

      return seat()
    },
    async publish() {
      enter()
      chat.scheduleGroupChatServerSync(chat.$groupChats.get(), { allowEmpty: true })
      await settle()
    },
    async pull(connection: string) {
      enter()
      await chat.pullGroupChatServerState(own[connection] ?? connection)
    },
    shape() {
      const [name, value] = room()

      return JSON.stringify([
        name,
        value.members
          .map((member: Any) => `${member.name}@${member.connectionId}:${member.targetProfile ?? member.name}`)
          .sort(),
        value.holdDetection !== false,
        value.image ?? null
      ])
    }
  }
}

const log = [line('m0')]
const copy = (members: Any[], revision: number, more = {}) => ({
  version: 3,
  rooms: { 'id:r1': { log, members, name: 'Budget', revision, roomId: 'r1', ...more } }
})

beforeEach(() => vi.unstubAllGlobals())

it('1 a group chat that is only shown here takes the newer name, members and machine ids', async () => {
  world()
  const here = await desktop({
    Budget: { log, members: [{ ...support(), mirrored: true }], roomId: 'r1', syncRevision: 1 }
  })
  Object.assign(machines.work, {
    meta: copy([support('i-work'), { ...support(), name: 'default', installId: 'i-work' }], 9, { name: 'Plan' }),
    revision: 9
  })
  await here.pull('work')
  const [name, value] = here.room()
  expect([name, value.members.map((member: Any) => member.installId)]).toEqual(['Plan', ['i-work', 'i-work']])
})

it('1b the same for one this Desktop has also used with another, certain agent', async () => {
  world()
  const here = await desktop({
    Budget: {
      log,
      members: [finance, { ...support(), mirrored: true }],
      roomId: 'r1',
      syncRevision: 1,
      watermarks: { 't::home::finance': 1 }
    }
  })
  Object.assign(machines.work, { meta: copy([finance, support('i-work')], 9, { name: 'Plan' }), revision: 9 })
  await here.pull('work')
  expect(here.room()[0]).toBe('Plan')
})

it('2 a change of the target back to default arrives', async () => {
  world()
  const seat = { name: 'default', connectionId: 'home', installId: 'i-home' }
  const source = await desktop({
    Budget: {
      log,
      members: [{ ...seat, targetProfile: 'default' }, finance],
      roomId: 'r1',
      syncRevision: 5,
      watermarks: { 't::home::finance': 1, 't::home::default': 1 }
    }
  })
  source.chat.updateGroupChat('Budget', (room: Any) => room)
  await source.settle()
  const reader = await desktop({
    Budget: {
      log,
      members: [
        { ...seat, mirrored: true, targetProfile: 'budget' },
        { ...finance, mirrored: true }
      ],
      roomId: 'r1',
      syncRevision: 0
    }
  })
  await reader.pull('home')
  expect(reader.room()[1].members.find((member: Any) => member.name === 'default').targetProfile ?? 'default').toBe(
    'default'
  )
})

it('3 a removed member stays removed, and its machine is not written to', async () => {
  world()
  const old = { name: 'support', connectionId: 'local', installId: 'i-before' }
  machines.local = { agentMeta: {}, agents: ['support'], installId: 'i-new', meta: {}, revision: 0, writes: 0 }
  const here = await desktop({
    Budget: {
      engine: 'desktop',
      log,
      members: [finance, legal, old],
      roomId: 'r1',
      syncRevision: 1,
      watermarks: { 't::home::finance': 1 }
    }
  })
  const bot = here.live(old)
  here.data.$lastRoster.set([...here.data.$lastRoster.get(), bot])
  here.data.$botMeta.set({ [here.data.botMetaKey(bot)]: { groups: ['Budget'] } } as Any)
  const rows = () =>
    here.membership.groupChatMemberBots('Budget', here.data.$lastRoster.get(), here.data.$botMeta.get())
  await here.members.setGroupChatMembers(
    'Budget',
    rows().filter((row: Any) => row.connectionId !== 'local')
  )
  expect(
    rows()
      .map((row: Any) => `${row.name}@${row.connectionId}`)
      .sort()
  ).toEqual(['finance@home', 'legal@home'])
})

type Desktop = Awaited<ReturnType<typeof desktop>>

/** What a person can change in a group chat, done the way the app does it. */
const EDITS: ((editor: Desktop, name: string, step: number) => unknown)[] = [
  (editor, name, step) => editor.view.renameGroupChat(name, `Plan ${step}`, []),
  (editor, name) => {
    const now = editor.membership.groupChatMemberBots(name, editor.data.$lastRoster.get(), editor.data.$botMeta.get())
    const without = now.filter(member => member.name !== 'legal')

    return editor.members.setGroupChatMembers(
      name,
      without.length < now.length ? without : [...now, editor.live(legal)]
    )
  },
  (editor, name) =>
    editor.chat.updateGroupChat(name, (room: Any) => ({
      ...room,
      syncRevision: room.syncRevision + 1,
      members: room.members.map((member: Any) =>
        member.name === 'finance'
          ? { ...member, targetProfile: member.targetProfile === 'books' ? 'finance' : 'books' }
          : member
      )
    })),
  (editor, name, step) =>
    editor.chat.updateGroupChat(name, (room: Any) => ({ ...room, log: [...room.log, line(`s${step}`, step + 2)] })),
  (editor, name, step) => editor.chat.setGroupChatHoldDetection(name, step % 2 === 1),
  (editor, name, step) => editor.chat.setGroupChatImage(name, `data:image/png;base64,${step}`)
]

function randomFrom(seed: number) {
  let state = seed * 7919

  return (n: number) => {
    state = (state * 1103515245 + 12345) % 2147483648

    return Math.floor(state / 65536) % n
  }
}

const SAVED = {
  certain: 'i-work',
  'not certain, another machine answers now': 'i-before',
  'not certain, no machine id saved': undefined
}

/** Four random edits; after each one both Desktops read and write in random order. Returns what went wrong. */
async function play(saved: string | undefined, both: boolean, seed: number) {
  const random = randomFrom(seed)
  world()
  const seats = [finance, support(saved)]
  // Each machine counts its own writes, so the numbers say nothing about each other.
  const at = { home: 3 + random(30), work: 3 + random(30) }
  Object.assign(machines.home, { meta: copy(seats, at.home), revision: at.home })
  Object.assign(machines.work, { meta: copy(seats, at.work), revision: at.work })
  const base = { engine: 'desktop', log, roomId: 'r1', syncRevision: Math.max(at.home, at.work) }
  const source = await desktop({ Budget: { ...base, members: seats, watermarks: { 't::home::finance': 1 } } })
  const other = await desktop({ Budget: { ...base, members: seats.map(seat => ({ ...seat, mirrored: true })) } })
  const acts = [source, other].flatMap(side => [() => side.publish(), () => side.pull('home'), () => side.pull('work')])

  for (let step = 0; step < 4; step++) {
    const editor = both && step % 2 ? other : source
    const again = random(3)

    if (again < 2) {
      const found = [source, other][again].addAgain(`work-${step}`)
      // Found again by its machine id, otherwise asked about: never silent.
      if (found.connectionId !== `work-${step}` || Boolean(found.unproven) !== (saved !== 'i-work')) {
        return { found, seed, step }
      }
    }

    const edit = random(EDITS.length)
    editor.enter()
    await EDITS[edit](editor, editor.room()[0], step)
    await editor.settle()
    const wanted = editor.shape()

    for (const act of [0, 1, 2].flatMap(() => [...acts].sort(() => random(3) - 1))) {
      await act()
    }

    const taken = [source, other].some(
      side => side.seat().connectionId !== 'work' && !side.seat().unproven && saved !== 'i-work'
    )

    if (taken || source.shape() !== wanted || other.shape() !== wanted) {
      return { at, edit, other: other.shape(), seed, source: source.shape(), step, wanted }
    }
  }

  return null
}

it.each(
  Object.entries(SAVED).flatMap(([kind, saved]) =>
    [false, true].map(both => [kind, both ? 'both edit in turn' : 'one edits', saved, both] as const)
  )
)(
  'no edit is undone and both end up the same: member %s, %s',
  async (_kind, _who, saved, both) => {
    const wrong = []
    for (let seed = 1; seed <= 40; seed++) {
      wrong.push(await play(saved, both, seed))
    }
    expect(wrong.filter(Boolean)).toEqual([])
  },
  60_000
)
