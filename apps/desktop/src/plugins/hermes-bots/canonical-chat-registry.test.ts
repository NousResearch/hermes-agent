/**
 * The canonical-chat REGISTRY contract.
 *
 * A bot's forever-chat has exactly ONE identity: the session titled "Bot Chat"
 * on that bot's profile. The core UNIQUE(title) index makes (profile, "Bot
 * Chat") an exact registry — at most one row, resolved fresh on every open via
 * `session.list { title: 'Bot Chat', include_hidden: true }`.
 *
 * There is NO session-id pin. The previous design stored a pointer in
 * ui_meta['hermes-bots'].chat and spent five hardening waves (#88690, #90732,
 * #90751, the #91791 revert, #92042) guarding its failure modes: rows[0]
 * steals, last_session adoptions, transient clears, drifted-title welds. Every
 * "lost canonical chat" incident traced to that pointer dangling and a later
 * guard welding the wrong session in. Name-as-identity removes the failure
 * class instead of guarding it: a name cannot dangle.
 *
 * This suite pins the whole contract:
 *   1. open = registry lookup → open the row (lineage tip)
 *   2. no row → create (adopt-before-mint lives inside creation)
 *   3. no pointer is ever read or written on the open path
 *
 * It drives the real module. Its predecessor sliced `plugin.js` out of the
 * bundle with string offsets and ran it under `vm`, which meant the tripwire
 * below could only be a regex over source text; here it is an assertion about
 * what the code DOES — no write reaches the metadata store, and no RPC carries
 * an id to verify.
 */

import { beforeEach, describe, expect, it, vi } from 'vitest'

import type { RosterRow } from './types'

const { hostMock, persistMock, requestForBotMock, saveBotMetaMock } = vi.hoisted(() => ({
  hostMock: { openSession: vi.fn(), request: vi.fn() },
  persistMock: vi.fn(),
  requestForBotMock: vi.fn(),
  saveBotMetaMock: vi.fn()
}))

vi.mock('@hermes/plugin-sdk', () => ({
  BOT_CHAT_SESSION_HYDRATION_TIMEOUT_MS: 15_000,
  host: hostMock
}))

vi.mock('./routing', () => ({
  backendTargetProfile: (route: { targetProfile?: string } | null, name: string) => route?.targetProfile ?? name,
  botConnectionRoute: () => null,
  botRosterMeta: () => ({}),
  botWorkspaceOwnerKey: (bot: { connectionId?: string; name?: string } | null) =>
    `bot:${bot?.connectionId ? `${bot.connectionId}::` : ''}${bot?.name || 'default'}`,
  requestForBot: requestForBotMock
}))

vi.mock('./data', () => ({
  $botMeta: { get: () => ({}), set: vi.fn() },
  botMetaKey: (bot: { name?: string }) => bot?.name ?? '',
  // Local bots carry no route, so everything resolves onto the ambient
  // request — the single-connection shape these tests pin.
  botOwner: (owner: RosterRow | string) =>
    typeof owner === 'string'
      ? { bot: { name: owner }, key: owner, name: owner, route: null }
      : { bot: owner, key: owner?.name, name: owner?.name, route: null },
  persistBotMetaSnapshot: persistMock,
  saveBotMeta: saveBotMetaMock
}))

vi.mock('./shared', () => ({ getPluginCtx: () => null }))

/** Route every RPC through one table, recording what was asked. */
function respondWith(handler: (method: string, params: Record<string, unknown>) => unknown) {
  const calls: Array<{ method: string; options?: { spawnPriority?: string }; params: Record<string, unknown> }> = []

  requestForBotMock.mockImplementation(
    async (_bot: unknown, method: string, params: Record<string, unknown>, options?: { spawnPriority?: string }) => {
      calls.push({ method, options, params: structuredClone(params ?? {}) })

      return handler(method, params)
    }
  )

  return calls
}

async function loadModule() {
  vi.resetModules()

  return import('./canonical-chat')
}

beforeEach(() => {
  vi.clearAllMocks()
  hostMock.openSession.mockResolvedValue(undefined)
})

describe('the registry row wins, always', () => {
  it('passes explicit tab intent to the stored canonical chat without creating another session', async () => {
    const calls = respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [{ id: 'root', resolved_id: 'tip', message_count: 10, title: 'Bot Chat' }] }
      }

      return {}
    })

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat('ops', { intent: 'tab' })).resolves.toEqual({
      openedId: 'tip',
      registryId: 'root'
    })
    expect(hostMock.openSession).toHaveBeenCalledWith(
      'tip',
      expect.objectContaining({
        intent: 'tab',
        profile: 'ops',
        workspaceMode: 'bots',
        workspaceOwnerKey: 'bot:ops'
      })
    )
    expect(calls.map(call => call.method)).toEqual(['session.list'])
  })

  it('resolves the profile\u2019s "Bot Chat" row by exact title and opens it', async () => {
    const calls = respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [{ id: 'forever-chat', message_count: 930, title: 'Bot Chat' }] }
      }

      if (method === 'session.create') {
        throw new Error('must not create: the registry row exists')
      }

      return {}
    })

    const { openBotCanonicalChat } = await loadModule()
    const opened = await openBotCanonicalChat('ops')

    expect(opened).toEqual({ openedId: 'forever-chat', registryId: 'forever-chat' })
    expect(hostMock.openSession).toHaveBeenCalledTimes(1)

    const [id, options] = hostMock.openSession.mock.calls[0]

    expect(id).toBe('forever-chat')
    expect(options).toMatchObject({
      profile: 'ops',
      // Opening a bot leaves the Sessions workspace on its current gateway.
      keepAllProfilesScope: true,
      tabTitle: 'Bot Chat',
      workspaceMode: 'bots',
      workspaceOwnerKey: 'bot:ops'
    })
    // Same intent a session row click uses. `tab` stacked a fresh tile on every
    // miss, so bot chats piled up beside each other and beside the untouched
    // "New session" draft.
    expect(options.intent).toBe('in-place')

    const list = calls.find(call => call.method === 'session.list')

    expect(list?.params).toMatchObject({
      profile: 'ops',
      // Canonical chats are always hidden — the lookup must see hidden rows.
      include_hidden: true,
      title: 'Bot Chat'
    })
    // #105104: the click's first RPC is the one that cold-spawns the bot's
    // backend; it must dial foreground or it queues behind roster hydration.
    expect(list?.options).toEqual({ spawnPriority: 'foreground' })
  })

  it('opens the lineage tip of a compression-rotated registry row', async () => {
    respondWith(method =>
      method === 'session.list'
        ? {
            sessions: [
              { id: 'root-1', message_count: 400, resolved_id: 'tip-9', root_title: 'Bot Chat', title: 'Bot Chat' }
            ]
          }
        : {}
    )

    const { openBotCanonicalChat } = await loadModule()
    const opened = await openBotCanonicalChat('ops')

    // The durable registry id names the chat; the tip is what takes focus.
    expect(opened).toEqual({ openedId: 'tip-9', registryId: 'root-1' })
    expect(hostMock.openSession.mock.calls[0][0]).toBe('tip-9')
  })

  it('lets hydration settle on the registry owner after an automatic reset', async () => {
    // Reset shape from the field: the registry row is the ended owner, the
    // tip is the live successor. The resume reply names the owner, so the
    // selection rotates onto it — hydration must accept either id or the
    // portrait open times out with the transcript already painted.
    respondWith(method =>
      method === 'session.list'
        ? { sessions: [{ id: 'owner-root', message_count: 700, resolved_id: 'reset-tip', title: 'Bot Chat' }] }
        : {}
    )

    const { openBotCanonicalChat } = await loadModule()

    await openBotCanonicalChat('ops')

    const [id, options] = hostMock.openSession.mock.calls[0]

    expect(id).toBe('reset-tip')
    expect(options.hydrationAliases).toEqual(['owner-root', 'reset-tip'])
  })

  it('never reads or writes a stored pointer while opening', async () => {
    const calls = respondWith(method =>
      method === 'session.list' ? { sessions: [{ id: 'forever-chat', title: 'Bot Chat' }] } : {}
    )

    const { openBotCanonicalChat } = await loadModule()
    await openBotCanonicalChat('ops')

    expect(saveBotMetaMock).not.toHaveBeenCalled()
    expect(persistMock).not.toHaveBeenCalled()
    // No id-verification RPC: the name IS the identity, so there is nothing to
    // verify a stored id against.
    expect(calls.every(call => !('preferred_session_ids' in call.params))).toBe(true)
    expect(calls.map(call => call.method)).toEqual(['session.list'])
  })
})

describe('no registry row → create', () => {
  it('mints a hidden "Bot Chat" WITHOUT an intro kickoff', async () => {
    // Click-path resolution mints silently. The intro turn fires only from New
    // Bot creation (kickoff: true) — re-firing it on a resolution miss burned a
    // model turn and stamped a user-attributed prompt into the chat.
    const calls = respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [] }
      }

      if (method === 'session.create') {
        return { session_id: 'rt-1', stored_session_id: 'fresh-1' }
      }

      return {}
    })

    const { openBotCanonicalChat } = await loadModule()
    const opened = await openBotCanonicalChat('newbie')

    expect(opened).toEqual({ openedId: 'fresh-1', registryId: 'fresh-1' })
    expect(calls.find(call => call.method === 'session.create')?.params).toMatchObject({
      hidden: true,
      title: 'Bot Chat'
    })
    // Same click gesture as the lookup: the create dials foreground too, while
    // the follow-up title write stays untagged (the socket is already open).
    expect(calls.find(call => call.method === 'session.create')?.options).toEqual({ spawnPriority: 'foreground' })
    expect(calls.find(call => call.method === 'session.title')?.options).toBeUndefined()
    // The eager title write persists the row; no user-attributed intro.
    expect(calls.find(call => call.method === 'session.title')?.params).toMatchObject({ session_id: 'rt-1' })
    expect(calls.find(call => call.method === 'prompt.submit')).toBeUndefined()
  })

  it('never claims an ordinary titled session', async () => {
    respondWith(method => {
      if (method === 'session.list') {
        // An older gateway ignores the title param and returns a windowed
        // listing — the local exact-title scan still applies.
        return {
          sessions: [
            { id: 'scratch', message_count: 40, title: 'help me with x' },
            { id: 'draft', message_count: 0, title: '' }
          ]
        }
      }

      return method === 'session.create' ? { session_id: 'rt-2', stored_session_id: 'fresh-2' } : {}
    })

    const { openBotCanonicalChat } = await loadModule()
    const opened = await openBotCanonicalChat('ops')

    expect(opened).toEqual({ openedId: 'fresh-2', registryId: 'fresh-2' })
    expect(hostMock.openSession.mock.calls.every(([id]) => id !== 'scratch')).toBe(true)
  })

  it('surfaces a failed open of the registry row instead of forking a replacement', async () => {
    respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [{ id: 'forever-chat', message_count: 12, title: 'Bot Chat' }] }
      }

      if (method === 'session.create') {
        throw new Error('must not create: a transient open failure is not ownership loss')
      }

      return {}
    })
    hostMock.openSession.mockRejectedValue(new Error('backend restarting'))

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat('ops')).rejects.toThrow('backend restarting')
  })
})

describe('a failed lookup fails CLOSED — never "no chat exists"', () => {
  // The post-update window: the desktop restarts every profile backend, the
  // first bot click races the warm-up, and the lookup RPC fails transiently.
  // Swallowing that made the failure indistinguishable from "this bot has no
  // Bot Chat yet", so create minted a fresh forever-chat while the real one
  // (data intact, hidden) still held the canonical title — read by users as
  // "my bot lost everything after the update".
  const refuseToMint = (method: string) => {
    if (method === 'session.list') {
      throw new Error('gateway not ready')
    }

    if (method === 'session.create') {
      throw new Error('must not create: a failed lookup is not "no chat exists"')
    }

    return {}
  }

  it('rejects instead of minting a replacement chat', async () => {
    const calls = respondWith(refuseToMint)
    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat('ops')).rejects.toThrow(/Bot Chat registry/)
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
    expect(hostMock.openSession).not.toHaveBeenCalled()
  })

  // #163616: the gateway's JSON-RPC message is the bare `invalid_params`; the
  // refusing field rides in `data`. A toast saying only "invalid_params" left
  // operators unable to tell a stale cwd from any other bad field, so the
  // diagnosis is part of the error message itself.
  it('names the field a refused lookup blamed, alongside the gateway reason', async () => {
    const calls = respondWith(method => {
      if (method === 'session.list') {
        throw Object.assign(new Error('invalid_params'), {
          data: {
            detail: 'must be an absolute path to an existing directory',
            field: 'cwd',
            reason: 'invalid_params'
          }
        })
      }

      throw new Error('must not create: a failed lookup is not "no chat exists"')
    })

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat('ops')).rejects.toThrow(
      /Bot Chat registry \(invalid_params — cwd: must be an absolute path to an existing directory\)/
    )
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
  })

  it('refuses to mint when the adoption lookup inside creation fails', async () => {
    const calls = respondWith(refuseToMint)
    const { createCanonicalChat } = await loadModule()

    await expect(createCanonicalChat('ops')).rejects.toThrow(/Bot Chat registry/)
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
  })

  // #98383: a profile backend mid-restart can answer `session.list`
  // SUCCESSFULLY with an empty list instead of throwing, which used to read
  // as "this bot never had a chat" and minted a replacement. The roster's
  // server-resolved `canonical_session` is probed instead (#139779), and a
  // live "Bot Chat" at that id IS the forever-chat: the click opens it rather
  // than dead-ending on a "try again" toast (#130980).
  it("opens the roster's live Bot Chat when the title lookup comes back empty", async () => {
    const calls = respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [] }
      }

      if (method === 'session.info') {
        return { title: 'Bot Chat' }
      }

      if (method === 'session.create') {
        throw new Error('must not create: a live Bot Chat at the roster id exists')
      }

      return {}
    })

    const bot = {
      canonical_session: { id: 'forever-chat', resolved_id: 'forever-tip', title: 'Bot Chat' },
      name: 'ops'
    } as RosterRow

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat(bot)).resolves.toEqual({ openedId: 'forever-tip', registryId: 'forever-chat' })
    expect(hostMock.openSession).toHaveBeenCalledWith('forever-tip', expect.objectContaining({ profile: 'ops' }))
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
    expect(calls.find(call => call.method === 'session.info')?.params).toEqual({ session_id: 'forever-chat' })
  })

  it('refuses to mint when the roster-id probe itself throws', async () => {
    const calls = respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [] }
      }

      if (method === 'session.info') {
        throw new Error('gateway not ready')
      }

      if (method === 'session.create') {
        throw new Error('must not create: a failed probe is not confirmed absence')
      }

      return {}
    })

    const bot = { canonical_session: { id: 'forever-chat' }, name: 'ops' } as RosterRow
    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat(bot)).rejects.toThrow(/Could not confirm ops's Bot Chat registry/)
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
  })
})

describe('#139779 stale roster canonical_session.id is absent so mint is allowed', () => {
  const stale = { canonical_session: { id: 'retired-1' }, name: 'ops' } as RosterRow

  function mintOnStalePointer(info: () => unknown) {
    return respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [] }
      }

      if (method === 'session.info') {
        return info()
      }

      if (method === 'session.create') {
        return { session_id: 'rt-fresh', stored_session_id: 'fresh-1' }
      }

      return {}
    })
  }

  it('mints when the roster id is archived', async () => {
    const calls = mintOnStalePointer(() => ({ archived: true, title: 'Bot Chat' }))
    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat(stale)).resolves.toEqual({ openedId: 'fresh-1', registryId: 'fresh-1' })
    expect(calls.find(call => call.method === 'session.info')?.params).toEqual({ session_id: 'retired-1' })
    expect(calls.find(call => call.method === 'session.info')?.options).toEqual({ spawnPriority: 'foreground' })
    expect(calls.some(call => call.method === 'session.create')).toBe(true)
  })

  it('mints when the roster id is tombstoned (title no longer Bot Chat)', async () => {
    const calls = mintOnStalePointer(() => ({ title: null }))
    const { createCanonicalChat } = await loadModule()

    await expect(createCanonicalChat(stale)).resolves.toBe('fresh-1')
    expect(calls.some(call => call.method === 'session.create')).toBe(true)
    expect(hostMock.openSession).toHaveBeenCalled()
  })

  it('mints when the roster id is missing (session.info not_found)', async () => {
    const calls = mintOnStalePointer(() => {
      throw Object.assign(new Error('session not found'), { data: { reason: 'not_found' } })
    })

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat(stale)).resolves.toEqual({ openedId: 'fresh-1', registryId: 'fresh-1' })
    expect(calls.some(call => call.method === 'session.create')).toBe(true)
  })

  it('finds the canonical row past a legacy recency window instead of minting', async () => {
    const { openBotCanonicalChat, PROFILE_SESSION_LIST_LIMIT } = await loadModule()

    // A gateway that ignores `title` answers with its newest window; a busy
    // profile pushes the hidden Bot Chat off that page (#130980).
    const sideChats = Array.from({ length: PROFILE_SESSION_LIST_LIMIT + 50 }, (_, index) => ({
      id: `side-${index}`,
      title: `Side chat ${index}`
    }))

    const calls = respondWith((method, params) => {
      if (method === 'session.list') {
        const limit = Number(params.limit)

        return { sessions: [...sideChats, { id: 'forever-chat', title: 'Bot Chat' }].slice(0, limit) }
      }

      if (method === 'session.create') {
        throw new Error('must not create: the Bot Chat exists past the window')
      }

      return {}
    })

    await expect(openBotCanonicalChat({ name: 'ops' } as RosterRow)).resolves.toEqual({
      openedId: 'forever-chat',
      registryId: 'forever-chat'
    })
    expect(hostMock.openSession).toHaveBeenCalledWith('forever-chat', expect.objectContaining({ profile: 'ops' }))
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
  })
})

// #130980 review: a gateway older than the exact-title lookup ignores `title`.
// Its handler applies the row limit BEFORE hiding worker (tool/kanban) rows,
// so on a profile busy with worker runs a 200-row request comes back SHORT.
// The replies below are what the real handler returns for that profile
// (1 visible chat, 450 newer worker rows, the hidden Bot Chat behind them).
describe('a legacy short page is not proof the Bot Chat is absent', () => {
  const unrelated = { id: 'visible1', message_count: 1, source: 'desktop', title: 'Unrelated chat' }
  const botChat = { id: 'canon1', message_count: 1, source: 'tui', title: 'Bot Chat' }

  it('finds the Bot Chat behind a short legacy page instead of minting beside it', async () => {
    const calls = respondWith((method, params) => {
      if (method === 'session.list') {
        return { sessions: Number(params.limit) > 200 ? [unrelated, botChat] : [unrelated] }
      }

      if (method === 'session.create') {
        throw new Error('must not create: the Bot Chat exists behind the short page')
      }

      return {}
    })

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat({ name: 'ops' } as RosterRow)).resolves.toEqual({
      openedId: 'canon1',
      registryId: 'canon1'
    })
    expect(hostMock.openSession).toHaveBeenCalledTimes(1)
    expect(hostMock.openSession).toHaveBeenCalledWith('canon1', expect.objectContaining({ profile: 'ops' }))
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
  })

  it('never greets a fresh row when neither the listing nor the title write proves absence', async () => {
    const calls = respondWith(method => {
      if (method === 'session.list') {
        return { sessions: [unrelated] }
      }

      if (method === 'session.create') {
        return { session_id: 'rt-stray', stored_session_id: 'stray-1' }
      }

      if (method === 'session.title') {
        throw new Error('method not found: session.title')
      }

      return {}
    })

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat({ name: 'ops' } as RosterRow)).rejects.toThrow(/Bot Chat registry/)
    expect(calls.some(call => call.method === 'prompt.submit')).toBe(false)
    expect(hostMock.openSession).not.toHaveBeenCalled()
  })

  it('opens the roster Bot Chat when the full legacy scan is capped', async () => {
    const { openBotCanonicalChat } = await loadModule()

    // A store larger than any request: every page, the full scan included, comes back full.
    const calls = respondWith((method, params) => {
      if (method === 'session.list') {
        const rows = Number(params.limit)

        return { sessions: Array.from({ length: rows }, (_, index) => ({ id: `side-${index}`, title: 'Side chat' })) }
      }

      if (method === 'session.info') {
        return { title: 'Bot Chat' }
      }

      return {}
    })

    const bot = { canonical_session: { id: 'canon1', message_count: 4, resolved_id: 'canon-tip' }, name: 'ops' }

    await expect(openBotCanonicalChat(bot as RosterRow)).resolves.toEqual({
      openedId: 'canon-tip',
      registryId: 'canon1'
    })
    expect(calls.some(call => call.method === 'session.create')).toBe(false)
  })
})

describe('creation that lands on an existing or empty row opens it as it is', () => {
  it('keeps the tip and the tab intent when a title race hands the click an existing chat', async () => {
    let lists = 0

    respondWith(method => {
      if (method === 'session.list') {
        lists += 1

        return lists <= 2
          ? { sessions: [] }
          : { sessions: [{ id: 'root', message_count: 3, resolved_id: 'tip', title: 'Bot Chat' }] }
      }

      if (method === 'session.create') {
        return { session_id: 'rt-stray', stored_session_id: 'stray-1' }
      }

      if (method === 'session.title') {
        throw new Error("Title 'Bot Chat' is already in use by session root")
      }

      return {}
    })

    const { openBotCanonicalChat } = await loadModule()

    await expect(openBotCanonicalChat('ops', { intent: 'tab' })).resolves.toEqual({
      openedId: 'tip',
      registryId: 'root'
    })
    expect(hostMock.openSession).toHaveBeenCalledTimes(1)
    expect(hostMock.openSession).toHaveBeenCalledWith('tip', expect.objectContaining({ intent: 'tab' }))
  })

  it('does not wait for a painted message in the chat it just created empty', async () => {
    let lists = 0

    respondWith(method => {
      if (method === 'session.list') {
        lists += 1

        // The created row reported without counts (roster-hint shape).
        return lists === 1 ? { sessions: [] } : { sessions: [{ id: 'fresh-1', title: 'Bot Chat' }] }
      }

      if (method === 'session.create') {
        return { session_id: 'rt-1' }
      }

      return {}
    })

    const { createCanonicalChat } = await loadModule()

    await expect(createCanonicalChat('ops')).resolves.toBe('fresh-1')
    expect(hostMock.openSession).toHaveBeenCalledWith('fresh-1', expect.objectContaining({ expectHistory: false }))
  })
})
