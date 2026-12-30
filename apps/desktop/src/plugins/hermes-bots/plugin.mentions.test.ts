// @vitest-environment jsdom
/**
 * The two composer contributions Bot Mode registers, driven through the real
 * `plugin.register()`: @-mention completions and the mention middleware.
 *
 * Both read the roster IMPERATIVELY (a popover must answer per keystroke, and
 * the middleware runs on submit), so both go through the query cache rather
 * than the hook. `useRoster` keys its query on `[...ROSTER_KEY, connectionId]`
 * — one entry per connection the window has been on — and these readers used
 * to call `getQueryData(ROSTER_KEY)` with the BARE key. That is an exact-key
 * match in TanStack Query, so it matched NOTHING: completions offered no
 * roster handles, and a remote `@name-device` mention passed through the
 * middleware unhandled (the local `profiles.list` fallback only knows bare
 * local names). Reproduced on a two-source install where the same profile
 * name exists locally and on an SSH connection ("Vera"): typing
 * `@default-vera` did nothing.
 *
 * The middleware is IDENTIFICATION-ONLY by design. It annotates who a tag
 * resolves to and hands the agent a `message_agent` target; the renderer
 * composes no CLI handoff and delivers nothing itself.
 */

import { queryClient } from '@hermes/plugin-sdk'
import { renderHook, waitFor } from '@testing-library/react'
import { afterEach, beforeAll, beforeEach, describe, expect, it, vi } from 'vitest'

import { useAtCompletions } from '@/app/chat/composer/hooks/use-at-completions'
import { registry } from '@/contrib/registry'

import type { RosterRow } from './types'

interface MentionCompletionItem {
  display: string
  insert: string
  meta: string
  handles?: string[]
}

interface ComposerDraft {
  text: string
  userText?: string
}

interface Contribution {
  area: string
  data: {
    handler?: (draft: ComposerDraft) => Promise<ComposerDraft>
    provide?: (query: string) => MentionCompletionItem[]
  }
  id: string
}

/** One profile name on two sources: locally and on the SSH connection "vera".
 *  The union roster disambiguates the remote row as @default-vera. */
const ROSTER = {
  profiles: [
    { connectionId: 'local', connectionKind: 'local', connectionLabel: 'This device', name: 'default' },
    {
      connectionId: 'vera',
      connectionKind: 'ssh',
      connectionLabel: 'Vera',
      handle: 'default-vera',
      name: 'default',
      remoteSource: true,
      sourceScoped: true
    }
  ]
}

const { hostMock, live } = vi.hoisted(() => {
  const live = {
    connection: 'local',
    focused: 'default',
    owner: null as { connectionId: string; profile: string } | null,
    profile: 'default',
    stored: null as string | null
  }

  return {
    hostMock: {
      notify: vi.fn(),
      request: vi.fn(async () => ({})),
      requestProfile: vi.fn(async () => ({})),
      agents: vi.fn(
        async (): Promise<{ agents: Array<Record<string, unknown>>; sources: Array<Record<string, unknown>> }> => ({
          agents: [],
          sources: []
        })
      ),
      state: {
        connectionId: { get: () => live.connection, listen: () => () => undefined },
        get focusedSessionOwner() {
          return live.owner ? { get: () => live.owner, listen: () => () => undefined } : undefined
        },
        focusedSessionProfile: { get: () => live.focused, listen: () => () => undefined },
        focusedStoredSessionId: { get: () => live.stored, listen: () => () => undefined },
        gateway: { get: () => null, listen: () => () => undefined },
        profile: { get: () => live.profile, listen: () => () => undefined }
      }
    },
    live
  }
})

vi.mock('@hermes/plugin-sdk', async () => {
  const { atom } = await import('nanostores')
  const { QueryClient } = await import('@tanstack/react-query')

  const stub: unknown = new Proxy(function stubbed() {}, {
    apply: () => stub,
    get: (_target, key) => (key === 'then' ? undefined : stub)
  })

  // Exercise the same key matching, query context and cancellation contract as production.
  const queryClient = new QueryClient({ defaultOptions: { queries: { gcTime: Infinity, retry: false } } })

  const known: Record<string, unknown> = {
    atom,
    COMPOSER_AREAS: { atCompletions: 'composer.atCompletions', middleware: 'composer.middleware' },
    host: hostMock,
    PALETTE_AREA: 'palette',
    queryClient
  }

  return new Proxy(known, {
    get: (target, key) =>
      typeof key === 'symbol' || key in target ? target[key as string] : key === 'then' ? undefined : stub,
    has: () => true
  })
})

interface Fixture {
  /** Which connection id the cache entry is filed under — 'local' is the one
   *  the live window would write. */
  cacheKeyConnection?: string
  /** Profile owning the chat on screen; a bot never @s itself. */
  focused?: string
  profiles?: Array<Record<string, unknown>> | null
  t?: (key: string) => string
}

/** Register the plugin and hand back its composer contributions. */
async function contributions({
  cacheKeyConnection = 'local',
  focused = 'default',
  profiles = ROSTER.profiles,
  t
}: Fixture = {}) {
  vi.resetModules()
  queryClient.clear()
  live.focused = focused

  // Exactly where useRoster writes it: suffixed with the connection id. A
  // null `profiles` leaves the cache COLD, as a launch that never mounted the
  // Bots pane does.
  if (profiles) {
    queryClient.setQueryData(['hermes-bots', 'roster', cacheKeyConnection], { profiles })
  }

  const plugin = (await import('./plugin')).default
  const registered: Contribution[] = []

  try {
    plugin.register({
      i18n: { register: () => () => undefined, ...(t ? { t } : {}) },
      onDispose: () => undefined,
      register: (contribution: Contribution) => registered.push(contribution),
      storage: { get: async () => undefined, remove: async () => undefined, set: async () => undefined }
    } as never)
  } catch {
    // Registration walks UI surfaces the stub does not fully model; the
    // contributions registered before any throw are what these tests drive.
  }

  const completions = registered.find(entry => entry.id === 'mention-completions')
  const middleware = registered.find(entry => entry.id === 'mention-middleware')

  expect(completions?.data.provide).toBeTypeOf('function')
  expect(middleware?.data.handler).toBeTypeOf('function')

  return { handler: middleware!.data.handler!, provide: completions!.data.provide! }
}

// The plugin entry pulls in every Bot Mode surface; transforming that graph
// once costs more than a single test's budget.
beforeAll(async () => {
  await import('./plugin')
}, 120_000)

beforeEach(() => {
  vi.clearAllMocks()
  live.connection = 'local'
  live.owner = null
  live.focused = 'default'
  live.profile = 'default'
  live.stored = null
})

describe('Bot Chat reset guard', () => {
  it.each([
    { connectionId: 'local', sourceScoped: true },
    { connectionId: 'remote', remoteSource: true, sourceScoped: true },
    {}
  ])('compacts only the selected bot canonical chat: %j', async source => {
    const { handler } = await contributions()
    const { $lastRoster } = await import('./data')
    const { saveSelectedRosterBot } = await import('./bot-state')

    const selected: RosterRow = {
      ...source,
      name: 'writer',
      canonical_session: { id: 'bot-root', resolved_id: 'bot-tip' }
    }

    // An identically named bot on another connection must not win the lookup.
    $lastRoster.set([
      { name: 'writer', connectionId: 'other', sourceScoped: true, canonical_session: { id: 'other-chat' } },
      selected
    ])
    saveSelectedRosterBot(selected)

    for (const stored of ['bot-root', 'bot-tip']) {
      live.stored = stored

      for (const text of ['/new', '/reset']) {
        hostMock.notify.mockClear()
        expect(await handler({ text })).toEqual({ text: '/compact' })
        expect(hostMock.notify).toHaveBeenCalledOnce()
      }
    }

    for (const stored of ['scratch-chat', 'other-chat', null]) {
      live.stored = stored

      for (const text of ['/new', '/reset']) {
        hostMock.notify.mockClear()
        const draft = { text }
        expect(await handler(draft)).toBe(draft)
        expect(hostMock.notify).not.toHaveBeenCalled()
      }
    }
  })

  it('compacts a Bot Chat restored at launch, before any agent is clicked (#172337)', async () => {
    live.owner = { connectionId: 'local', profile: 'default' }
    const { handler } = await contributions()
    const { $lastRoster } = await import('./data')

    // A hidden chat restored by its id has no owner on record.
    live.owner = null
    $lastRoster.set([
      { name: 'default', canonical_session: { id: 'default-chat' } },
      { name: 'writer', canonical_session: { earlier_ids: ['old-root'], id: 'bot-tip', resolved_id: 'bot-tip' } }
    ])

    live.stored = 'old-root'
    expect(await handler({ text: '/new' })).toEqual({ text: '/compact' })

    live.stored = 'scratch-chat'
    expect(await handler({ text: '/new' })).toEqual({ text: '/new' })
  })
})

describe('@-mention completions', () => {
  it.each([
    { connectionId: 'local', connectionLabel: 'Spark', name: 'default' },
    { connectionId: 'mini', connectionLabel: 'Spark', name: 'default', remoteSource: true, title: 'Lucy' }
  ])('round-trips a profile tag also claimed by a machine on $connectionId', async machine => {
    const { provide, handler } = await contributions({
      focused: 'writer',
      profiles: [
        machine,
        { name: 'spark', connectionId: 'local', connectionLabel: 'Spark' }
      ]
    })
    const item = provide('').find(row => row.insert.startsWith('@spark'))!
    expect((await handler({ text: item.insert })).text).toContain('agent profile "spark"')
  })

  it('still resolves when the only cached roster is under another connection id', async () => {
    // The window moved connections; the stale entry is the only one cached.
    const { provide } = await contributions({ cacheKeyConnection: 'vera' })

    expect(provide('').map(item => item.insert)).toContain('@vera')
  })

  it('surfaces default as @hermes and prefix-filters on the handle', async () => {
    const { provide } = await contributions({
      focused: 'researcher',
      profiles: [
        { name: 'default' },
        { name: 'researcher' },
        { connectionLabel: 'Homelab', handle: 'writer-homelab', name: 'writer' }
      ]
    })

    expect(provide('').map(item => item.insert)).toEqual(expect.arrayContaining(['@hermes', '@writer-homelab']))
    expect(provide('wri').map(item => item.insert)).toEqual(['@writer-homelab'])
  })

  it('filters self by the FOCUSED chat owner, not the gateway socket profile', async () => {
    // The socket stays on `default` while the user is inside another bot's
    // chat; the bot in front of you must not be offered as a handoff target,
    // and a renamed `default` must stay mentionable from there.
    const { provide } = await contributions({
      focused: 'renametest',
      profiles: [{ display_name: 'Lucy', name: 'default' }, { name: 'renametest' }]
    })

    const inserts = provide('').map(item => item.insert)

    expect(inserts).toContain('@lucy')
    expect(inserts).not.toContain('@renametest')
  })

  it('yields nothing, and never throws, on a cold roster cache', async () => {
    const { provide } = await contributions({ profiles: [] })

    expect(provide('')).toEqual([])
  })

  it('never offers the bot whose chat you are already in', async () => {
    const { provide } = await contributions()

    // 'default' on the LIVE connection is the active bot; only the Vera twin
    // is a real handoff target.
    expect(provide('').map(item => item.insert)).toEqual(['@vera'])
  })

  it('offers every bot on a bare @, however large the roster (#144086)', async () => {
    const names = Array.from({ length: 15 }, (_, index) => `bot${String(index + 1).padStart(2, '0')}`)

    const { provide } = await contributions({
      focused: 'default',
      profiles: [{ name: 'default' }, ...names.map(name => ({ name }))]
    })

    expect(provide('').map(item => item.insert)).toEqual(names.map(name => `@${name}`))
  })

  it('narrows on the typed prefix and labels the source device', async () => {
    const { provide } = await contributions()

    expect(provide('v')[0]).toMatchObject({ insert: '@vera', meta: expect.stringContaining('Vera') })
    expect(provide('zzz')).toEqual([])
  })

  /** Local default plus two remote defaults, each titled on its own host
   *  (#103731). Order-flipped so a Map-last-wins slip in the resolver or the
   *  picker would surface as a retargeted local @hermes. */
  const REMOTE_DEFAULTS: Array<Record<string, unknown>> = [
    {
      connectionId: 'vps',
      connectionLabel: 'VPS',
      handle: 'default-vps',
      name: 'default',
      remoteSource: true,
      sourceScoped: true,
      ui_meta: { 'hermes-bots': { title: 'CoS Bot' } }
    },
    {
      connectionId: 'wsl',
      connectionLabel: 'WSL',
      handle: 'default-wsl',
      name: 'default',
      remoteSource: true,
      sourceScoped: true,
      ui_meta: { 'hermes-bots': { title: 'CoS Bot' } }
    }
  ]

  it.each([
    { label: 'local first', profiles: [{ name: 'default' }, { name: 'researcher' }, ...REMOTE_DEFAULTS] },
    {
      label: 'remotes first',
      profiles: [...REMOTE_DEFAULTS].reverse().concat([{ name: 'researcher' }, { name: 'default' }])
    }
  ])(
    'lists titled remote defaults under their slug, qualified on collision, and keeps @hermes local ($label)',
    async ({ profiles }) => {
      const { handler, provide } = await contributions({ focused: 'researcher', profiles })
      const inserts = provide('').map(item => item.insert)

      // Both remote defaults tag as "CoS Bot" — the bare slug names neither, so
      // the picker pins each to its connection; the local default stays @hermes.
      expect(inserts).toEqual(expect.arrayContaining(['@hermes', '@cos-bot@vps', '@cos-bot@wsl']))
      expect(inserts).not.toContain('@cos-bot')
      expect(inserts.filter(insert => insert === '@hermes')).toHaveLength(1)

      const qualified = await handler({ text: 'ask @cos-bot@wsl for the plan' })
      expect(qualified.text).toMatch(/message_agent target: "default@wsl"/)
      expect(qualified.text).not.toMatch(/default@vps/)

      // A bare @hermes is this machine's default in either roster order.
      const local = await handler({ text: '@hermes summarize' })
      expect(local.text).toMatch(/@hermes = agent profile "default"/)
      expect(local.text).not.toMatch(/message_agent target: "default@/)
    }
  )

  it.each(['local', 'vps'])('keeps the remote default when focus is local and the socket is %s', async socket => {
    live.connection = socket
    live.owner = { connectionId: 'local', profile: 'default' }
    const { handler, provide } = await contributions({
      cacheKeyConnection: 'vps',
      profiles: [
        { connectionId: 'local', name: 'default' },
        { ...REMOTE_DEFAULTS[0], remoteSource: undefined }
      ]
    })

    const items = provide('')
    expect(items.map(item => item.insert)).toEqual(['@cos-bot'])
    expect(items[0].handles).toBeUndefined()
    expect((await handler({ text: '@cos-bot status?' })).text).toContain('message_agent target: "default@vps"')
  })

  it.each(['default', 'worker'])('every merged picker row sends to the agent it shows, in a local %s chat', async name => {
    live.connection = 'harbor'
    live.owner = { connectionId: 'local', profile: name }

    const { handler, provide } = await contributions({
      cacheKeyConnection: 'harbor',
      profiles: [
        { connectionId: 'local', handle: `${name}-this-device`, name, remoteSource: true, sourceScoped: true },
        { connectionId: 'harbor', name, sourceScoped: true }
      ]
    })

    const dispose = registry.register({ id: 'bots', area: 'composer.atCompletions', data: { provide } })
    // The chat's own gateway answers complete.path with its raw profile names.
    const gateway = { request: async () => ({ items: [{ text: `@${name}`, display: `@${name}`, meta: 'on this device' }] }) }

    const { result, unmount } = renderHook(() =>
      useAtCompletions({ gateway: gateway as never, sessionId: `chat-${name}`, cwd: '/repo' })
    )

    const pick = (meta: string) =>
      result.current.adapter.search?.('').find(item => item.description?.includes(meta))?.metadata?.rawText as string

    await waitFor(() => expect(pick('on this device')).toBe(`@${name}`))

    const local = (await handler({ text: `${pick('on this device')} ping` })).text
    expect(local).toContain(`agent profile "${name}"`)
    expect(local).not.toContain('@harbor')

    const [remote] = provide('')
    expect((await handler({ text: `${remote.insert} ping` })).text).toContain(`message_agent target: "${name}@harbor"`)

    unmount()
    dispose()
  })

  it('offers a uniquely titled remote default under its title slug', async () => {
    const { handler, provide } = await contributions({ profiles: [{ name: 'default' }, REMOTE_DEFAULTS[0]] })

    expect(provide('cos').map(item => item.insert)).toEqual(['@cos-bot'])

    const result = await handler({ text: '@cos-bot status?' })
    expect(result.text).toMatch(/message_agent target: "default@vps"/)
  })

  it('claims the raw profile name of a local row so the popover drops its gateway twin', async () => {
    // `john-2` titled `John ♥` tags as @john; the live gateway lists the same
    // backend profile by raw name (@john-2). The contributed row claims that
    // name — one row per bot, under the tag the user actually typed.
    const { provide } = await contributions({
      focused: 'default',
      profiles: [
        { name: 'default' },
        { name: 'john-2', ui_meta: { 'hermes-bots': { title: 'John ♥' } } },
        { name: 'eva-2', ui_meta: { 'hermes-bots': { title: 'Eva 🌥' } } }
      ]
    })

    const john = provide('john').find(item => item.insert === '@john')
    const eva = provide('eva').find(item => item.insert === '@eva')

    expect(john?.handles).toEqual(['@john-2'])
    expect(eva?.handles).toEqual(['@eva-2'])
  })

  it('claims its own text when a bot tags as its raw profile name', async () => {
    // No title on the profile, so the mention tag IS the profile name. The
    // picker still needs the claim (it retires the gateway's twin row for
    // that name), and the merge treats a handle matching the row's own text
    // as naming no alias — so this shape must keep offering the bot.
    const { provide } = await contributions({
      focused: 'default',
      profiles: [{ name: 'curio' }, { name: 'default' }]
    })

    const curio = provide('cur').find(item => item.insert === '@curio')

    expect(curio?.handles).toEqual(['@curio'])
  })

  it("never claims a remote row's name — the local gateway's twin is a different bot", async () => {
    const { provide } = await contributions({ profiles: [{ name: 'default' }, REMOTE_DEFAULTS[0]] })

    const contributed = provide('cos').find(item => item.insert === '@cos-bot')

    expect(contributed?.handles).toBeUndefined()
  })
})

describe('the mention middleware', () => {
  it('identifies a remote @name-device mention without delivering anything', async () => {
    const { handler } = await contributions()
    const result = await handler({ text: '@default-vera what is the disk space on the server?' })

    expect(result.text).toMatch(/@mentions resolved from the Bot Mode roster/)
    expect(result.text).toMatch(/@default-vera/)
    // No CLI handoff is composed and the renderer performs NO delivery — the
    // agent owns messaging via its message_agent tool.
    expect(result.text).not.toMatch(/hermes -p '?default/)
    expect(hostMock.requestProfile).not.toHaveBeenCalled()
  })

  it('hands the agent a relay-resolvable canonical target', async () => {
    const { handler } = await contributions()
    const result = await handler({ text: 'ping @default-vera' })

    // The UI alias ('default-vera') is not a relay identity: resolve_remote_target()
    // accepts only a roster row's handle/profile, optionally @connection-qualified.
    // The annotation must carry the canonical profile@connection form (#97678).
    expect(result.text).toMatch(/message_agent target: "default@vera"/)
    expect(result.text).not.toMatch(/message_agent target: "default-vera/)
    expect(result.text).toMatch(/on Vera/)
  })

  it('annotates the resolvable handle for a local row whose UI alias differs', async () => {
    // The reporter's shape (#97678 / Discord video): the LOCAL twin carries
    // the 'default-this-device' alias when the remote gateway is active.
    // The local resolver only knows bare profile names / 'hermes'.
    const { handler } = await contributions({
      focused: 'ops',
      profiles: [
        { connectionId: 'local', connectionKind: 'local', handle: 'default-this-device', name: 'default' },
        { name: 'ops' }
      ]
    })

    const result = await handler({ text: 'ping @default-this-device' })

    expect(result.text).toMatch(/@default-this-device = agent profile "default"/)
    expect(result.text).toMatch(/message_agent target: "hermes"/)
    expect(result.text).not.toMatch(/message_agent target: "default-this-device/)
  })

  it('passes a draft with no mention straight through', async () => {
    const { handler } = await contributions()
    const draft = { text: 'no tags here' }

    expect(await handler(draft)).toBe(draft)
  })

  it('leaves an unresolvable tag alone rather than annotating a guess', async () => {
    const { handler } = await contributions()
    const draft = { text: 'hey @nobody' }

    expect((await handler(draft)).text).toBe('hey @nobody')
  })

  it('names a local bot without inventing a device', async () => {
    const { handler } = await contributions({ focused: 'research', profiles: [{ name: 'research' }, { name: 'ops' }] })
    const result = await handler({ text: 'please @ops review the diff' })

    expect(result.text).toMatch(/@ops = agent profile "ops"/)
    expect(result.text).toMatch(/message_agent/)
    expect(result.text).not.toMatch(/ — on /)
  })

  it("keeps the roster note out of the user's own message", async () => {
    const { handler } = await contributions({ focused: 'research', profiles: [{ name: 'research' }, { name: 'ops' }] })
    const result = await handler({ text: 'please @ops review the diff' })

    // The agent's copy carries the note; the bubble and the stored message keep what was typed.
    expect(result.text).toMatch(/^please @ops review the diff\n\n\[@mentions resolved from the Bot Mode roster/)
    expect(result.userText).toBe('please @ops review the diff')
  })

  it('resends a message that already carries a roster note without a second note', async () => {
    const { handler } = await contributions({ focused: 'research', profiles: [{ name: 'research' }, { name: 'ops' }] })
    const note = '[@mentions resolved from the Bot Mode roster — the user is referring to: @ops = agent profile "ops".]'
    const stored = `please @ops review the diff\n\n${note}`

    // A message stored with its note (before the note stayed agent-only, or by a backend without api_text).
    const result = await handler({ text: stored })

    expect(result).toEqual({ text: stored })
  })

  it('resolves a cross-connection mention cold, before the Bots pane ever mounted (#94018)', async () => {
    // Nothing in the query cache; the active gateway knows only itself, the
    // union enumeration (host.agents) knows the remote default and its title.
    hostMock.requestProfile.mockResolvedValueOnce({ profiles: [{ name: 'default' }] })
    hostMock.agents.mockResolvedValueOnce({
      agents: [
        {
          connectionId: 'local',
          connectionKind: 'local',
          connectionLabel: 'This device',
          handle: 'default-this-device',
          profile: 'default'
        },
        {
          connectionId: 'vps',
          connectionKind: 'remote',
          connectionLabel: 'VPS',
          handle: 'default-vps',
          profile: 'default',
          profileMetadata: { ui_meta: { 'hermes-bots': { title: 'CoS Bot' } } }
        }
      ],
      sources: [
        { connectionId: 'local', kind: 'local' },
        { connectionId: 'vps', kind: 'remote' }
      ]
    })

    const { handler, provide } = await contributions({ profiles: null })
    const result = await handler({ text: '@cos-bot what is on the calendar?' })

    expect(hostMock.agents).toHaveBeenCalled()
    expect(result.text).toMatch(/message_agent target: "default@vps"/)
    // The prime filled the cache: the picker now completes the remote title slug too.
    expect(provide('cos').map(item => item.insert)).toEqual(['@cos-bot'])
  })
})

describe('the local default when a real hermes profile exists', () => {
  const RAW = ['default', 'hermes', 'researcher'].map(name => ({
    connectionId: 'local',
    connectionKind: 'local',
    connectionLabel: 'This device',
    name
  }))

  afterEach(() => {
    hostMock.request.mockImplementation(async () => ({}))
  })

  it.each([
    ['a warm roster cache', 'warm'],
    ['a cold cache primed from the raw backend rows', 'cold']
  ])('hands the agent a target that reaches the profile the user tagged (%s)', async (_label, cache) => {
    if (cache === 'cold') {
      // What the backend's profiles.list and Electron's union roster report: raw names, bare handles.
      hostMock.request.mockImplementation(async () => ({ profiles: RAW }))
      hostMock.agents.mockResolvedValueOnce({
        agents: RAW.map(({ name, ...row }) => ({ ...row, handle: name, profile: name, targetProfile: name })),
        sources: [{ connectionId: 'local', kind: 'local' }]
      })
    }

    const { claimDefaultHandles } = await import('./data')

    const { handler } = await contributions({
      focused: 'researcher',
      profiles: cache === 'warm' ? (claimDefaultHandles(RAW as RosterRow[]) as never) : null
    })

    const toDefault = (await handler({ text: 'please ask @default to review' })).text
    const toHermes = (await handler({ text: 'please ask @hermes to review' })).text

    // message_agent maps 'hermes' to the real hermes profile, so the default must never be handed it.
    expect(toDefault).toMatch(/@default = agent profile "default"/)
    expect(toDefault).not.toMatch(/message_agent target: "hermes"/)
    expect(toHermes).toMatch(/@hermes = agent profile "hermes"/)
    expect(toHermes).not.toMatch(/agent profile "default"/)
  })
})

describe('@-mention completion wording (HADESK-642)', () => {
  it('uses the active shell wording (Agent in Portal) instead of hardcoded Bot in completion meta', async () => {
    const { provide } = await contributions({
      profiles: [
        {
          connectionId: 'girt',
          connectionKind: 'remote',
          connectionLabel: 'Girt Aesthetics',
          handle: 'john',
          name: 'john',
          remoteSource: true,
          sourceScoped: true
        }
      ],
      t: key => (key === 'screen.holderAgent' ? 'Agent' : key)
    })

    expect(provide('john')[0]).toMatchObject({
      insert: '@john',
      meta: 'Agent · John · Girt Aesthetics'
    })
  })
})
