// @vitest-environment jsdom
import { afterEach, beforeEach, describe, expect, it, vi } from 'vitest'

import { setApiRequestConnection } from '@/api/client'
import { pluginRest } from '@/api/plugins'
import { $focusedBotOwner, focusedMentionProfile, focusedRosterOwner } from '@/plugins/hermes-bots/bot-state'
import { host } from '@/sdk/index'
import * as profile from '@/store/profile'
import * as session from '@/store/session'
import { makeSessionInfo } from '@/test/session-info'

// `host.state.profile` and `ctx.rest` / `ctx.socket` are one answer: a plugin reads the first to decide
// what it may ask of the second.

const api = vi.fn(async (_request: { connectionId?: string; profile?: string }) => ({}))
const LOCAL = { connectionId: 'local', mode: 'local' }

beforeEach(() => {
  api.mockClear()
  Object.assign(window, { hermesDesktop: { api } })
})

afterEach(() => {
  session.$selectedStoredSessionId.set(null)
  session.$sessions.set([])
  session.$messagingSessions.set([])
  session.$cronSessions.set([])
  session.forgetSessionOwnerHintsForSession('twin')
  session.setConnection(null)
  profile.$activeGatewayProfile.set('default')
  setApiRequestConnection(null)
})

function setup(connection: object = LOCAL) {
  session.setConnection(connection as never)
  setApiRequestConnection((connection as { connectionId?: string }).connectionId ?? null)

  return {
    /** What the plugin reads, and where its call really went. */
    async both() {
      const owner = host.state.focusedSessionOwner.get()
      const read = `${owner?.connectionId || host.state.connectionId.get()}/${host.state.profile.get()}`
      await pluginRest('probe', '/who')
      const sent = api.mock.lastCall![0]

      return { read, sent: `${sent.connectionId ?? 'local'}/${sent.profile}` }
    }
  }
}

const row = (id: string, profile: string, connection_id?: string) => makeSessionInfo({ connection_id, id, profile })

describe('the agent a plugin is used for', () => {
  it.each([
    ['work', 'default'],
    ['default', 'work']
  ])('window on %s, chat of %s listed without a machine', async (windowAgent, chatAgent) => {
    const { both } = setup({ mode: 'local' })
    profile.$activeGatewayProfile.set(windowAgent)
    session.$sessions.set([row('chat', chatAgent)])
    session.$selectedStoredSessionId.set('chat')

    expect(host.state.focusedSessionOwner.get()).toBeNull()
    expect(await both()).toEqual({ read: `local/${chatAgent}`, sent: `local/${chatAgent}` })
  })

  it('agrees for chats of other agents and machines, wherever they are listed, and for a new chat', async () => {
    const { both } = setup()
    session.$sessions.set([row('mine', 'default', 'local'), row('work', 'work', 'local'), row('far', 'work', 'studio')])
    session.$messagingSessions.set([{ ...row('telegram', 'ops', 'studio'), source: 'telegram' }])
    session.$cronSessions.set([row('routine', 'work', 'local')])
    const answers: Record<string, unknown> = {}

    for (const id of ['mine', 'work', 'far', 'telegram', 'routine', null]) {
      session.$selectedStoredSessionId.set(id)
      const { read, sent } = await both()
      expect(sent).toBe(read)
      answers[id ?? 'new chat'] = sent
    }

    expect(answers).toEqual({
      far: 'studio/work',
      mine: 'local/default',
      'new chat': 'local/default',
      routine: 'local/work',
      telegram: 'studio/ops',
      work: 'local/work'
    })
  })

  it('never guesses between two machines: both read as the window agent', async () => {
    const { both } = setup()
    session.$sessions.set([row('twin', 'work', 'local')])
    session.setSessionOwnerHint('twin', { connectionId: 'studio', profile: 'work' })
    session.setSessionOwnerHint('twin', { connectionId: 'office', profile: 'work' })
    session.$selectedStoredSessionId.set('twin')

    expect(await both()).toEqual({ read: 'local/default', sent: 'local/default' })
  })

  // A row without a machine is a claim too: the window's own. An approval setting reads this owner as well.
  it.each([
    ['another machine', ['studio', 'work'], 'local/default', null],
    ['another agent', ['local', 'ops'], 'local/default', null],
    ['the same agent', ['local', 'work'], 'local/work', { connectionId: 'local', profile: 'work' }]
  ] as const)('a row without a machine next to one of %s', async (_, [machine, agent], answer, owner) => {
    const { both } = setup()
    const rows = [row('twin', 'work'), row('twin', agent, machine)]
    session.$selectedStoredSessionId.set('twin')

    for (const listed of [rows, [...rows].reverse()]) {
      session.$sessions.set(listed)
      expect(host.state.focusedSessionOwner.get()).toEqual(owner)
      expect(await both()).toEqual({ read: answer, sent: answer })
    }

    session.$sessions.set([rows[0]])
    expect(host.state.focusedSessionOwner.get()).toBeNull()
  })

  it("does not ask the next machine for the last machine's agent while the window moves over", async () => {
    setup()
    session.$sessions.set([row('chat', 'work')])
    session.$selectedStoredSessionId.set('chat')
    setApiRequestConnection('studio')

    await pluginRest('probe', '/who')
    expect(api.mock.lastCall![0]).toMatchObject({ connectionId: 'studio', profile: 'default' })
    expect(host.state.profile.get()).toBe('default')
  })

  // Bot Mode names who is speaking and whose chat is open from the same reads.
  it('gives Bot Mode the same agent', async () => {
    setup()
    session.$sessions.set([row('plain', 'work')])
    session.$messagingSessions.set([{ ...row('telegram', 'ops', 'studio'), source: 'telegram' }])

    session.$selectedStoredSessionId.set('plain')
    expect(focusedMentionProfile()).toBe('work')
    expect(focusedRosterOwner($focusedBotOwner.get())).toBeNull()

    session.$selectedStoredSessionId.set('telegram')
    expect(focusedMentionProfile()).toBe('ops')
    expect(focusedRosterOwner($focusedBotOwner.get())).toMatchObject({ connectionId: 'studio', name: 'ops' })
  })
})
